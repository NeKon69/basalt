#include "basalt/models/qwen4exp/kernels/expert_sums.hpp"
#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

// Each warp owns 256 channels. Visit matches in prompt order so splitting a chunk
// neither changes the addition order nor requires atomics or per-position scratch.
__device__ void sum_stage(int expert, int tile, uint64_t* counts, float* sums, int width, int pairs,
                          const int32_t* ids, const float* weights, const int32_t* slots,
                          const float* rows, bool bf16) {
    const int lane = threadIdx.x % 32;
    const int first = tile * 256 + lane;
    float acc[8];
    int hits = 0;
    for (int base = 0; base < pairs; base += 32) {
        const int i = base + lane;
        unsigned mask = __ballot_sync(0xffffffff, i < pairs && ids[i] == expert);
        if (!mask) continue;
        if (!hits) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = first + j * 32;
                acc[j] = d < width ? sums[(size_t) expert * width + d] : 0;
            }
        }
        hits += __popc(mask);
        while (mask) {
            const int p = base + __ffs(mask) - 1;
            mask &= mask - 1;
            const size_t row = (size_t) slots[p] * width;
            const float w = weights[p];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = first + j * 32;
                if (d >= width) continue;
                const float x = bf16 ? __uint_as_float((unsigned) reinterpret_cast<const uint16_t*>(rows)[row + d] << 16)
                                     : rows[row + d];
                acc[j] = fmaf(w, x, acc[j]);
            }
        }
    }
    if (!hits) return;
    if (first == 0) counts[expert] += hits;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = first + j * 32;
        if (d < width) sums[(size_t) expert * width + d] = acc[j];
    }
}

__global__ void sum_kernel(uint64_t* counts, float* sums, int width, int pairs, const int32_t* ids,
                           const float* weights, const int32_t* slots, const float* rows, bool bf16) {
    sum_stage(blockIdx.x, blockIdx.y * 8 + threadIdx.x / 32, counts, sums, width, pairs,
              ids, weights, slots, rows, bf16);
}

__device__ void shared_sum_stage(int channel, float* sums, int width, int positions, const uint16_t* rows,
                                 const float* gate_logits) {
    if (channel >= width) return;
    float acc = sums[channel];
    for (int p = 0; p < positions; ++p) {
        const float row = __uint_as_float(uint32_t(rows[(size_t) p * width + channel]) << 16);
        const float weight = 1.0f / (1.0f + __expf(-gate_logits[p]));   // same sigmoid as moe_combine
        acc = fmaf(weight, row, acc);
    }
    sums[channel] = acc;
}

__global__ void shared_sum_kernel(float* sums, int width, int positions, const uint16_t* rows,
                                  const float* gate_logits) {
    shared_sum_stage(blockIdx.x * blockDim.x + threadIdx.x, sums, width, positions, rows, gate_logits);
}

}  // namespace

cudaError_t accumulate_experts(uint64_t* counts, float* sums, int experts, int width, int pairs,
                               const int32_t* ids, const float* weights, const int32_t* slots,
                               const float* rows, bool bf16, cudaStream_t stream) {
    sum_kernel<<<dim3(experts, (width + 2047) / 2048), 256, 0, stream>>>(
        counts, sums, width, pairs, ids, weights, slots, rows, bf16);
    return cudaGetLastError();
}

cudaError_t accumulate_shared_expert(float* sums, int width, int positions, const uint16_t* rows,
                                     const float* gate_logits, cudaStream_t stream) {
    shared_sum_kernel<<<(width - 1) / 32 + 1, 32, 0, stream>>>(sums, width, positions, rows, gate_logits);
    return cudaGetLastError();
}

}  // namespace basalt::kernels
