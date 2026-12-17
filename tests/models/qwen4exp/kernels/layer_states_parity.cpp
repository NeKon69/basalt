#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "models/qwen4exp/prefill/layer_states.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(rc));
        std::exit(2);
    }
}

int main() {
    using namespace basalt::prefill;
    const int n = basalt::models::qwen4exp::active_shape().embd;
    const int width = 4 * n;
    const size_t bytes = 2 * width * sizeof(uint16_t);
    uint16_t *r, *bo, *legacy, *attn, *final;
    float* inj;
    check(cudaMalloc(&r, bytes));
    check(cudaMalloc(&bo, 2 * n * sizeof(uint16_t)));
    check(cudaMalloc(&inj, 8 * sizeof(float)));
    check(cudaMemset(inj, 0, 8 * sizeof(float)));
    check(cudaMemset(r, 0, bytes));
    check(cudaMalloc(&legacy, bytes));
    check(cudaMalloc(&attn, bytes));
    check(cudaMalloc(&final, bytes));

    // Zero injection gives a unit gate. Add BF16 [1, 2] in both halves: [1, 2] then [2, 4].
    std::vector<uint16_t> block(2 * n, 0x3f80);
    std::fill(block.begin() + n, block.end(), 0x4000);
    check(cudaMemcpy(bo, block.data(), block.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    Prefill defaults;
    for (int half = 0; half < 2; ++half) {
        gr_write(r, bo, inj, 2, nullptr);
        check(capture_layer_states(attn, 1, half, 0, 0, 1, 0, 2, width, r, nullptr));
        check(capture_layer_states(final, defaults.layer_states_half, half, 0, 0, 1, 0, 2, width, r, nullptr));
        if (half == 1) check(cudaMemcpyAsync(legacy, r, bytes, cudaMemcpyDeviceToDevice));
    }
    std::vector<uint16_t> a(2 * width), b(a.size()), ref(a.size());
    check(cudaMemcpy(a.data(), attn, bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b.data(), final, bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(ref.data(), legacy, bytes, cudaMemcpyDeviceToHost));
    for (auto p : {r, bo, legacy, attn, final}) check(cudaFree(p));
    check(cudaFree(inj));
    if (b != ref) return 1;
    for (int i = 0; i < 2 * width; ++i)
        if (a[i] != (i < width ? 0x3f80 : 0x4000) || b[i] != (i < width ? 0x4000 : 0x4080)) return 1;
    return 0;
}
