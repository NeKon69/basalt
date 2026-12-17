#pragma once

#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdint>

namespace basalt::prefill {

// The layer loop numbers halves from zero; the dump selector numbers them from one.
inline cudaError_t capture_layer_states(uint16_t* dst, int selected, int half, int64_t first,
                                        int64_t layer, int64_t layers, int64_t p0, int64_t tokens,
                                        size_t width, const uint16_t* residual, cudaStream_t stream) {
    if (half + 1 != selected || p0 + tokens <= first) return cudaSuccess;
    const int64_t start = std::max(p0, first);
    const size_t row = width * sizeof(uint16_t);
    const size_t slot = (size_t) (start - first) * layers + layer;
    return cudaMemcpy2DAsync(dst + slot * width, row * layers, residual + (start - p0) * width,
                             row, row, p0 + tokens - start, cudaMemcpyDeviceToDevice, stream);
}

}  // namespace basalt::prefill
