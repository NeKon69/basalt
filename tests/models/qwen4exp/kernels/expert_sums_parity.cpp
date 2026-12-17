#include "basalt/models/qwen4exp/kernels/expert_sums.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "models/qwen4exp/measure/dump_set.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {
void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(rc));
        std::exit(2);
    }
}

template<class T> T* upload(const std::vector<T>& v) {
    T* p;
    check(cudaMalloc(&p, v.size() * sizeof(T)));
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

// Optional output exercises the full device footprint, prompt reuse and the single final readback.
bool capture(const char* path, const int32_t* ids, const float* weights, const int32_t* slots, const float* rows) {
    using namespace basalt::models::qwen4exp;
    using Clock = std::chrono::steady_clock;
    basalt::core::ModelGeometry g;
    g.n_layers = 40;
    g.n_embd = 2048;
    g.n_expert = 256;
    g.n_expert_used = 8;
    Options o;
    o.dump_expert_sums = path;
    o.dump_layer_positions = "all";
    o.tokens.resize(128);
    o.layer_prompts.resize(16);
    measure::LayerStates states;
    std::string err;
    if (!states.allocate(o, g, err) || states.data || states.routes) {
        std::printf("allocation failed: %s\n", err.c_str());
        return false;
    }
    const auto start = Clock::now();
    for (size_t i = 0; i < o.layer_prompts.size(); ++i) {
        states.select(o.tokens.size());
        for (int l = 0; l < g.n_layers; ++l) {
            const size_t bin = l * g.n_expert;
            check(basalt::kernels::accumulate_experts(states.counts + bin, states.sums + bin * g.n_embd,
                  256, 2048, 128 * 8, ids, weights, slots, rows, true, nullptr));
            check(basalt::kernels::accumulate_shared_expert(states.shared_sums + l * g.n_embd, 2048, 128,
                  reinterpret_cast<const uint16_t*>(rows), weights, nullptr));
        }
        check(cudaStreamSynchronize(nullptr));
    }
    const auto finish = Clock::now();
    if (!states.write(path, err)) {
        std::printf("write failed: %s\n", err.c_str());
        return false;
    }
    std::printf("16 x 128 positions, 40 layers: %.3f ms accumulation, %.3f ms readback + write\n",
                std::chrono::duration<double, std::milli>(finish - start).count(),
                std::chrono::duration<double, std::milli>(Clock::now() - finish).count());
    return true;
}

bool run(bool small, bool bf16, const char* path = nullptr) {
    const int E = small ? 3 : 256, D = small ? 2 : 2048, P = small ? 4 : 128 * 8;
    std::vector<int32_t> ids(P), slots(P);
    std::vector<float> weights(P), rows(P * D);
    if (small) {
        ids = {1, 0, 0, 1};
        slots = {2, 0, 1, 3};
        weights = {.25f, .75f, 1, 0};
        rows = {4, -8, 2, 1, 8, 4, 12, 16};
    } else {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> rand(0, 1);
        std::iota(slots.begin(), slots.end(), 0);
        std::shuffle(slots.begin(), slots.end(), rng);
        for (int p = 0; p < P; ++p) {
            if (p % 8 == 0) ids[p] = rng() % E;
            else ids[p] = (ids[p - 1] + 37) % E;
            weights[p] = rand(rng) / 4;
        }
        for (float& x : rows) x = 2 * rand(rng) - 1;
    }
    std::vector<uint16_t> packed(rows.size());
    if (bf16) {
        for (size_t i = 0; i < rows.size(); ++i) {
            packed[i] = std::bit_cast<uint32_t>(rows[i]) >> 16;
            rows[i] = std::bit_cast<float>(uint32_t(packed[i]) << 16);
        }
    }
    std::vector<uint64_t> counts(E), expected(E);
    std::vector<float> sums(E * D), whole(E * D);
    std::vector<double> ref(E * D);
    for (int p = 0; p < P; ++p) {
        ++expected[ids[p]];
        for (int d = 0; d < D; ++d)
            ref[ids[p] * D + d] += double(weights[p]) * rows[slots[p] * D + d];
    }
    auto* c = upload(counts);
    auto* s = upload(sums);
    auto* id = upload(ids);
    auto* slot = upload(slots);
    auto* w = upload(weights);
    auto* x = bf16 ? reinterpret_cast<float*>(upload(packed)) : upload(rows);
    const auto launch = [&](int start, int n) {
        check(basalt::kernels::accumulate_experts(c, s, E, D, n, id + start, w + start, slot + start,
                                                 x, bf16, nullptr));
    };
    launch(0, P);
    check(cudaMemcpy(whole.data(), s, whole.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemset(c, 0, E * sizeof(uint64_t)));
    check(cudaMemset(s, 0, E * D * sizeof(float)));
    const int split = small ? 2 : 37 * 8;
    launch(0, split);
    launch(split, P - split);
    check(cudaMemcpy(sums.data(), s, sums.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(counts.data(), c, E * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    bool ok = counts == expected && sums == whole;
    if (small) ok &= sums == std::vector<float>{5, -5, 2, 1, 0, 0} && counts == std::vector<uint64_t>{2, 2, 0};
    double absolute = 0, relative = 0;
    for (size_t i = 0; i < sums.size(); ++i) {
        const double delta = std::abs(ref[i] - sums[i]);
        absolute = std::max(absolute, delta);
        if (ref[i]) relative = std::max(relative, delta / std::abs(ref[i]));
        ok &= delta < 1e-6;
    }
    std::printf("%s %s max abs %.3g rel %.3g %s\n", small ? "hand" : "random", bf16 ? "BF16" : "FP32",
                absolute, relative, ok ? "PASS" : "FAIL");
    if (!small) {
        cudaEvent_t a, b;
        check(cudaEventCreate(&a));
        check(cudaEventCreate(&b));
        for (int n : {8, P}) {
            launch(P - n, n);
            check(cudaEventRecord(a));
            for (int i = 0; i < 100; ++i) launch(P - n, n);
            check(cudaEventRecord(b));
            check(cudaEventSynchronize(b));
            float ms;
            check(cudaEventElapsedTime(&ms, a, b));
            const double us = ms * 10;
            std::printf("%d positions %.3f us, %.2f GB/s (input rows only)\n",
                        n / 8, us, double(n) * D * (bf16 ? 2 : 4) / (us * 1000));
        }
        check(cudaEventDestroy(a));
        check(cudaEventDestroy(b));
    }
    if (path) ok &= capture(path, id, w, slot, x);
    check(cudaFree(c));
    check(cudaFree(s));
    check(cudaFree(id));
    check(cudaFree(slot));
    check(cudaFree(w));
    check(cudaFree(x));
    return ok;
}

bool run_shared(bool small) {
    const int width = small ? 3 : 2048, positions = small ? 5 : 128;
    std::vector<float> logits(positions), rows(positions * width);
    if (small) {
        const float log3 = std::log(3.0f);
        logits = {0, -log3, 0, log3, -std::numeric_limits<float>::infinity()};
        rows = {100, 100, 100, 4, -8, 2, -2, 6, 8, 8, 4, -4, 32, -32, 64};
    } else {
        std::mt19937 rng(43);
        std::uniform_real_distribution<float> rand(-1, 1);
        for (float& x : logits) x = 4 * rand(rng);
        for (float& x : rows) x = rand(rng);
    }
    std::vector<uint16_t> packed(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        packed[i] = std::bit_cast<uint32_t>(rows[i]) >> 16;
        rows[i] = std::bit_cast<float>(uint32_t(packed[i]) << 16);
    }
    std::vector<double> ref(width);
    const int first = small ? 1 : 0;
    for (int p = first; p < positions; ++p) {
        const double weight = 1.0 / (1.0 + std::exp(-double(logits[p])));
        for (int d = 0; d < width; ++d) ref[d] += weight * rows[p * width + d];
    }
    std::vector<float> whole(width), sums(width);
    auto* s = upload(sums);
    auto* x = upload(packed);
    auto* gate = upload(logits);
    const auto launch = [&](int start, int n) {
        check(basalt::kernels::accumulate_shared_expert(s, width, n, x + start * width, gate + start, nullptr));
    };
    launch(first, positions - first);
    check(cudaMemcpy(whole.data(), s, width * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemset(s, 0, width * sizeof(float)));
    const int split = small ? 3 : 37;
    launch(first, split - first);
    launch(split, positions - split);
    check(cudaMemcpy(sums.data(), s, width * sizeof(float), cudaMemcpyDeviceToHost));
    bool ok = sums == whole;
    double absolute = 0, relative = 0;
    for (int d = 0; d < width; ++d) {
        const double delta = std::abs(ref[d] - sums[d]);
        absolute = std::max(absolute, delta);
        if (ref[d]) relative = std::max(relative, delta / std::abs(ref[d]));
        ok &= delta < 2e-5;
    }
    if (small) {
        const float hand[] = {6, 4, 1.5f};
        for (int d = 0; d < width; ++d) ok &= std::abs(sums[d] - hand[d]) < 1e-6f;
    }
    std::printf("shared %s max abs %.3g rel %.3g %s\n", small ? "hand" : "random",
                absolute, relative, ok ? "PASS" : "FAIL");
    if (!small) {
        cudaEvent_t a, b;
        check(cudaEventCreate(&a));
        check(cudaEventCreate(&b));
        for (int n : {1, positions}) {
            launch(positions - n, n);
            check(cudaEventRecord(a));
            for (int i = 0; i < 100; ++i) launch(positions - n, n);
            check(cudaEventRecord(b));
            check(cudaEventSynchronize(b));
            float ms;
            check(cudaEventElapsedTime(&ms, a, b));
            const double us = ms * 10;
            const double bytes = n * (width * sizeof(uint16_t) + sizeof(float)) + 2 * width * sizeof(float);
            std::printf("shared %d positions %.3f us, %.2f GB/s\n", n, us, bytes / (us * 1000));
        }
        check(cudaEventDestroy(a));
        check(cudaEventDestroy(b));
    }
    check(cudaFree(s));
    check(cudaFree(x));
    check(cudaFree(gate));
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    return run_shared(true) && run_shared(false) && run(true, false) && run(true, true) && run(false, false) &&
           run(false, true, argc == 2 ? argv[1] : nullptr) ? 0 : 1;
}
