// basalt/program/measure/dump_set.hpp - the activation dumps that run once, after a request.
//
// `--dump-mixed` writes the head's input and `--dump-residual` the final residual: both read one buffer back from the
// device and write it with a small header, and both exist so a Python side can bisect the head against the layers.
// They run at the end of a request, touch nothing else, and are the last of the dump modes to leave `generate.cpp`.
#pragma once

#include "basalt/models/qwen4exp/shared_names.hpp"
#include <cstdint>
#include <string>

namespace basalt::core {
struct ModelGeometry;
struct SessionState;
}  // namespace basalt::core

namespace basalt::models::qwen4exp {

struct Options;

namespace measure {

// Allocated before sizing the expert cache, reused across independent prompts.
struct LayerStates {
    LayerStates() = default;
    LayerStates(const LayerStates&) = delete;
    LayerStates& operator=(const LayerStates&) = delete;
    ~LayerStates();
    bool allocate(const Options& o, const core::ModelGeometry& g, std::string& err);
    void select(size_t tokens);
    bool write(const std::string& path, std::string& err) const;
    uint16_t* data = nullptr;
    uint32_t* routes = nullptr;
    uint64_t* counts = nullptr;
    float* sums = nullptr;
    float* shared_sums = nullptr;
    uint32_t first = 0;
private:
    uint32_t layers = 0, width = 0, streams = 0, positions = 0;
    uint32_t top_k = 0;
    uint32_t experts = 0;
    size_t aggregate_bytes = 0, shared_bytes = 0;
    size_t row_bytes = 0, route_bytes = 0;
    bool all = false, batch = false;
};

struct HostDumpContext {
    const Options* o = nullptr;
    const basalt::core::ModelGeometry* g = nullptr;
    const basalt::core::SessionState* ss = nullptr;
};

/// `--dump-mixed`, `--dump-residual`: read the activation back and write it.  Returns 0, or the exit code on failure
/// (the failure line is logged here, exactly as it was logged inline).
int write_host_dumps(const HostDumpContext& c, std::string& err);

}  // namespace measure
}  // namespace basalt::models::qwen4exp
