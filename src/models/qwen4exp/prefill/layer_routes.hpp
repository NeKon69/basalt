#pragma once

#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdint>

namespace basalt::prefill {

// Layer-major planes keep both copies contiguous, including chunks within a longer prompt.
inline cudaError_t capture_routes(uint32_t* dst, int64_t first, int64_t end, int64_t layer, int64_t layers,
                                  int64_t p0, int64_t tokens, int64_t k, const int32_t* ids, const float* weights,
                                  cudaStream_t stream) {
    const int64_t start = std::max(first, p0);
    if (start >= p0 + tokens) return cudaSuccess;
    const size_t stride = (end - first) * k;
    const size_t offset = (start - p0) * k;
    const size_t bytes = (p0 + tokens - start) * k * sizeof(uint32_t);
    dst += layer * stride + (start - first) * k;
    auto rc = cudaMemcpyAsync(dst, ids + offset, bytes, cudaMemcpyDeviceToDevice, stream);
    if (rc != cudaSuccess) return rc;
    return cudaMemcpyAsync(dst + layers * stride, weights + offset, bytes, cudaMemcpyDeviceToDevice, stream);
}

}  // namespace basalt::prefill
