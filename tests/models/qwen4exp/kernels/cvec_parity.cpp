// tests/models/qwen4exp/kernels/cvec_parity.cpp - the control vector kernel (basalt/kernels/cvec.hpp) against a host reference.
//   1. project: h - s (h.v) v per stream and token, against double precision; the steered component is gone.
//   2. add: h + d.
//   3. switched off: R unchanged without a pending write; with one, R is BITWISE the write the fused read folds
//      (fused_gr_read with apply), which is what keeps a loaded-but-off vector identical to the stock engine.
//   4. a layer without a direction is untouched.

#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}

template <typename T>
void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}

void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    constexpr int64_t L = 48, N = 2560, HC = 4, LR = 320, T = 5, D = HC * N;
    constexpr int64_t kLayer = 7, kOff = 3;   // steered / not steered
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // a unit direction at kLayer with a norm-2 scaled one's s = 2; nothing at kOff
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    {
        double nrm = 0.0;
        std::vector<float> v((size_t) N);
        for (auto& x : v) { x = nd(rng); nrm += (double) x * x; }
        nrm = std::sqrt(nrm);
        for (int64_t j = 0; j < N; ++j) dir[(size_t) (kLayer * N + j)] = (float) (v[(size_t) j] / nrm);
        s[(size_t) kLayer] = 2.0f;
    }
    std::string err;
    if (!k::cvec_upload(dir, s, /*project*/ 0, 4, 44, N, HC, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    check(k::cvec().covers(kLayer) && !k::cvec().covers(kOff) && !k::cvec().covers(45), "covers(): steered layers only");

    std::vector<float> R((size_t) (T * D)), bo((size_t) (T * N)), inj((size_t) (T * HC));
    for (auto& x : R) x = nd(rng) * 3.0f;
    for (auto& x : bo) x = nd(rng);
    for (auto& x : inj) x = nd(rng);
    float* dR = dalloc<float>(R.size());
    float* dbo = dalloc<float>(bo.size());
    float* dinj = dalloc<float>(inj.size());
    up(dbo, bo);
    up(dinj, inj);

    // ---- 1. project, no pending write
    std::printf("project\n");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "project");
    {
        const auto got = down(dR, R.size());
        double worst = 0.0, worst_dot = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                const float* h = R.data() + t * D + c * N;
                const float* v = dir.data() + kLayer * N;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j) {
                    const double want = h[j] - 2.0 * dot * v[j];
                    const double g = got[(size_t) (t * D + c * N + j)];
                    worst = std::fmax(worst, std::fabs(g - want));
                    after += g * v[j];
                }
                // s = 2 reflects the component: h.v -> -h.v
                worst_dot = std::fmax(worst_dot, std::fabs(after + dot));
            }
        std::printf("    max |err| %.3g, max |h'.v + h.v| %.3g\n", worst, worst_dot);
        check(worst < 1e-4, "project matches h - s (h.v) v (s = 2)");
        check(worst_dot < 1e-3, "the component along v is reflected (s = 2)");
    }
    // s = 1 removes it
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, err)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "project s=1");
    {
        const auto got = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j) after += (double) got[(size_t) (t * D + c * N + j)] * dir[(size_t) (kLayer * N + j)];
                worst = std::fmax(worst, std::fabs(after));
            }
        std::printf("    max |h'.v| %.3g\n", worst);
        check(worst < 1e-3, "s = 1 projects the direction out");
    }

    // A unit residual projection must not cancel the additional expert correction.
    {
        constexpr int E = 256, K = 8, pick = 3;
        const auto projected = down(dR, R.size());
        std::vector<float> extra(L * E), weights(T * K, 1.f / K), rows(T * K * N);
        std::vector<int> ids(T * K), slots(T * K);
        std::vector<uint16_t> grouped(rows.size());
        extra[kLayer * E + 19] = 0.75f;
        for (int i = 0; i < T * K; ++i) {
            ids[i] = i % K == pick && i >= K ? 19 : i % K;
            slots[i] = T * K - 1 - i;
            for (int j = 0; j < N; ++j) {
                const float f = nd(rng);
                uint32_t bits;
                std::memcpy(&bits, &f, 4);
                bits &= 0xffff0000u;
                grouped[slots[i] * N + j] = (uint16_t) (bits >> 16);
                std::memcpy(&rows[i * N + j], &bits, 4);
            }
        }
        auto* di = dalloc<int>(ids.size());
        auto* ds = dalloc<int>(slots.size());
        auto* dw = dalloc<float>(weights.size());
        auto* dr = dalloc<float>(rows.size());
        auto* dg = dalloc<uint16_t>(grouped.size());
        up(di, ids); up(ds, slots); up(dw, weights); up(dr, rows); up(dg, grouped);
        auto apply = [&](int t, int count) {
            k::cvec_apply_experts(dR + t * D, kLayer, count, K, di + t * K, dw + t * K, dinj + t * HC,
                                  dr + t * K * N, nullptr, false, nullptr);
        };
        apply(0, T);
        check(down(dR, R.size()) == projected, "no expert table: unchanged");
        // Even a zero global mask must leave expert corrections active on every stream.
        if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, err, extra, 0)) return 2;
        k::cvec_apply_post(dR, kLayer, T, nullptr, nullptr, nullptr);
        check(down(dR, R.size()) == projected, "zero global mask with an expert table: residual unchanged");
        apply(0, T);
        const auto got = down(dR, R.size());
        check(!std::memcmp(got.data(), projected.data(), D * 4), "unlisted picks are unchanged");
        const float* v = dir.data() + kLayer * N;
        double absolute = 0, relative = 0;
        for (int t = 1; t < T; ++t) {
            const int i = t * K + pick;
            double dot = 0;
            for (int j = 0; j < N; ++j) dot += (double) v[j] * rows[i * N + j];
            for (int c = 0; c < HC; ++c) {
                const double gate = 2 / (1 + std::exp(-(double) inj[t * HC + c] / HC));
                for (int j = 0; j < N; ++j) {
                    const int d = t * D + c * N + j;
                    const double ref = projected[d] - gate * weights[i] * 0.75 * dot * v[j];
                    const double diff = std::fabs(got[d] - ref);
                    absolute = std::fmax(absolute, diff);
                    relative = std::fmax(relative, diff / std::fmax(1e-12, std::fabs(ref)));
                }
            }
        }
        std::printf("    expert max abs %.3g rel %.3g\n", absolute, relative);
        check(absolute < 1e-6 && got != projected, "only expert 19 contributes the extra projection");
        up(dR, projected);
        for (int t = 0; t < T; ++t) apply(t, 1);
        check(down(dR, R.size()) == got, "single-token and window results match");
        cudaStream_t stream;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        k::cvec_apply_experts(dR, kLayer, T, K, di, dw, dinj, dg, ds, true, stream);
        ck(cudaStreamEndCapture(stream, &graph), "end capture");
        ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        for (bool on : {false, true}) {
            k::cvec_set_enabled(on);
            up(dR, projected);
            ck(cudaDeviceSynchronize(), "upload");
            ck(cudaGraphLaunch(exec, stream), "replay");
            ck(cudaStreamSynchronize(stream), "expert graph");
            check(down(dR, R.size()) == (on ? got : projected), "grouped BF16 rows follow the request switch");
        }
        cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(stream);
        cudaEvent_t start, stop;
        ck(cudaEventCreate(&start), "start");
        ck(cudaEventCreate(&stop), "stop");
        for (int count : {1, (int) T - 1}) {
            constexpr int repeats = 1000;
            apply(1, count);
            ck(cudaEventRecord(start), "start");
            for (int i = 0; i < repeats; ++i) apply(1, count);
            ck(cudaEventRecord(stop), "stop");
            ck(cudaEventSynchronize(stop), "sync");
            float ms;
            ck(cudaEventElapsedTime(&ms, start, stop), "elapsed");
            const double us = ms * 1000 / repeats;
            const double bytes = 4.0 * (count * ((2 * HC + 1) * N + HC + 3 * K) + N);
            std::printf("    expert T=%d N=%d one hit: %.3f us, %.1f GB/s\n", count, (int) N, us, bytes / (us * 1000));
        }
        cudaEventDestroy(start); cudaEventDestroy(stop);
        cudaFree(di); cudaFree(ds); cudaFree(dw); cudaFree(dr); cudaFree(dg);
        if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, err)) return 2;
        check(!k::cvec().projects_experts(kLayer), "reloading without experts clears the table");
    }

    // ---- 4. a layer without a direction
    up(dR, R);
    k::cvec_apply(dR, kOff, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "off layer");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "a layer without a direction is untouched");

    // ---- 3. switched off
    std::printf("switched off\n");
    k::cvec_set_enabled(false);
    check(!k::cvec_enabled(), "cvec_enabled() follows the switch");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "off");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "off, no pending write: R unchanged");
    {
        // the fused read's folded write, one token at a time, against the kernel's write-only pass
        std::vector<uint16_t> wd((size_t) (LR * D)), wu((size_t) (D * LR)), wi((size_t) (HC * D));
        std::vector<float> wn((size_t) D);
        auto bf = [&](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) (u >> 16); };
        for (auto& x : wd) x = bf(nd(rng) * 0.02f);
        for (auto& x : wu) x = bf(nd(rng) * 0.02f);
        for (auto& x : wi) x = bf(nd(rng) * 0.02f);
        for (auto& x : wn) x = 1.0f + 0.1f * nd(rng);
        uint16_t* dwd = dalloc<uint16_t>(wd.size());
        uint16_t* dwu = dalloc<uint16_t>(wu.size());
        uint16_t* dwi = dalloc<uint16_t>(wi.size());
        float* dwn = dalloc<float>(wn.size());
        up(dwd, wd); up(dwu, wu); up(dwi, wi); up(dwn, wn);
        float* lo = dalloc<float>(LR);
        float* rs = dalloc<float>(HC);
        float* inj_out = dalloc<float>(HC);
        float* mixed = dalloc<float>(N);
        float* dF = dalloc<float>(R.size());
        up(dF, R);
        for (int64_t t = 0; t < T; ++t) {
            k::FusedGrArgs a;
            a.R = dF + t * D; a.R_out = dF + t * D; a.apply = true;
            a.bo_prev = dbo + t * N; a.inj_prev = dinj + t * HC;
            a.w_norm = dwn; a.w_down = dwd; a.w_up = dwu; a.w_inject = dwi;
            a.lo = lo; a.rs = rs; a.inject_out = inj_out; a.mixed = mixed;
            k::fused_gr_read(a, nullptr);
        }
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        ck(cudaDeviceSynchronize(), "write only");
        const auto fused = down(dF, R.size()), mine = down(dR, R.size());
        check(std::memcmp(fused.data(), mine.data(), R.size() * 4) == 0,
              "off, pending write: bitwise the fused read's folded write");
        k::cvec_set_enabled(true);
        // on, with the write: the write, then the projection (reference from the fused result)
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        ck(cudaDeviceSynchronize(), "write+project");
        const auto both = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                const float* h = fused.data() + t * D + c * N;
                const float* v = dir.data() + kLayer * N;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                for (int64_t j = 0; j < N; ++j)
                    worst = std::fmax(worst, std::fabs(both[(size_t) (t * D + c * N + j)] - (h[j] - dot * v[j])));
            }
        std::printf("    write + project: max |err| %.3g\n", worst);
        check(worst < 1e-4, "on, pending write: the write, then the projection");

        // Decode one row at a time vs a verify window, with a folded or already materialized FFN write.
        for (int mask : {0, 2, 5, 15}) {
            if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, err, {}, mask)) return 2;
            auto expected = fused;
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < HC; ++c) {
                    if (!(mask & (1 << c))) continue;
                    const int i = t * D + c * N;
                    std::memcpy(expected.data() + i, both.data() + i, N * sizeof(float));
                }
            for (bool pending : {false, true}) {
                std::printf("    mask=%d pending=%d\n", mask, (int) pending);
                up(dR, pending ? R : fused);
                for (int t = 0; t < T; ++t)
                    k::cvec_apply_post(dR + t * D, kLayer, 1, pending ? dbo + t * N : nullptr,
                                       pending ? dinj + t * HC : nullptr, nullptr);
                const auto decode = down(dR, R.size());
                up(dR, pending ? R : fused);
                k::cvec_apply_post(dR, kLayer, T, pending ? dbo : nullptr, pending ? dinj : nullptr, nullptr);
                const auto verify = down(dR, R.size());
                check(!std::memcmp(decode.data(), verify.data(), R.size() * sizeof(float)), "decode == verify (bitwise)");
                check(!std::memcmp(verify.data(), expected.data(), R.size() * sizeof(float)),
                      "each stream matches default projection or stock FFN write (bitwise)");
            }
        }
    }

    // ---- 2. add
    std::printf("add\n");
    for (int64_t j = 0; j < N; ++j) dir[(size_t) (kLayer * N + j)] *= 0.1f;   // d = 0.1 v, s = 1
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, /*add*/ 1, 4, 44, N, HC, err, {}, 2)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "add");
    {
        const auto got = down(dR, R.size());
        bool same = true;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c)
                for (int64_t j = 0; j < N; ++j) {
                    const size_t i = (size_t) (t * D + c * N + j);
                    same = same && got[i] == R[i] + dir[(size_t) (kLayer * N + j)];
                }
        check(same, "add is h + d in every stream (bitwise)");
    }

    // ---- 5. a prompt split's stage on another card: cvec_replicate puts the tables there, and the per-request switch
    // reaches that card too
    int devices = 0;
    ck(cudaGetDeviceCount(&devices), "device count");
    std::printf("replicate\n");
    if (devices < 2) {
        std::printf("  one device, skipped\n");
    } else {
        for (int d = 1; d < devices; ++d) {
            ck(cudaSetDevice(d), "set the stage's device");
            if (!k::cvec_replicate(err)) {
                std::fprintf(stderr, "cvec_replicate: %s\n", err.c_str());
                check(false, "cvec_replicate puts the tables on the stage's device");
                break;
            }
            check(true, "cvec_replicate puts the tables on the stage's device");
            float* dr = dalloc<float>(R.size());
            up(dr, R);
            k::cvec_apply(dr, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
            ck(cudaDeviceSynchronize(), "apply on the stage's device");
            {
                const auto got = down(dr, R.size());
                bool same = true;
                for (size_t i = 0; i < R.size(); ++i)
                    same = same && got[i] == R[i] + dir[(size_t) (kLayer * N + i % (size_t) N)];
                check(same, "the stage's device applies the same add");
            }
            k::cvec_set_enabled(false);
            up(dr, R);
            k::cvec_apply(dr, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
            ck(cudaDeviceSynchronize(), "apply off on the stage's device");
            check(std::memcmp(down(dr, R.size()).data(), R.data(), R.size() * 4) == 0,
                  "the switch reaches the stage's device (off: unchanged)");
            k::cvec_set_enabled(true);
            ck(cudaFree(dr), "free the stage device's buffer");
        }
        ck(cudaSetDevice(0), "back to the first device");
    }

    // ---- 6. the per-request switch: stock and steered requests in turn each get their own bits, whatever the request
    // before them asked for
    std::printf("per request\n");
    {
        k::cvec_set_enabled(true);
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
        ck(cudaDeviceSynchronize(), "steered");
        const auto steered = down(dR, R.size());
        for (const bool on : {true, false, true, false}) {
            k::cvec_set_enabled(on);
            up(dR, R);
            k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
            ck(cudaDeviceSynchronize(), "per request");
            check(k::cvec_enabled() == on &&
                      std::memcmp(down(dR, R.size()).data(), on ? steered.data() : R.data(), R.size() * 4) == 0,
                  on ? "cvec=1: steered, bitwise what the last steered request got"
                     : "cvec=0: the stock model, bitwise unchanged");
        }
        k::cvec_set_enabled(true);
    }

    std::printf(g_fail ? "cvec_parity: %d FAILED\n" : "cvec_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
