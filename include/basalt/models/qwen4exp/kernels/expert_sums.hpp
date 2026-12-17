#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace basalt::kernels {

// One layer, selected token/rank pairs. Slots index the full chunk's grouped down projections.
cudaError_t accumulate_experts(uint64_t* counts, float* sums, int experts, int width, int pairs,
                               const int32_t* ids, const float* weights, const int32_t* slots,
                               const float* rows, bool bf16, cudaStream_t stream);

// One layer, selected token rows. Gate logits are the shared expert's scalar inputs to sigmoid.
cudaError_t accumulate_shared_expert(float* sums, int width, int positions, const uint16_t* rows,
                                     const float* gate_logits, cudaStream_t stream);

}  // namespace basalt::kernels
