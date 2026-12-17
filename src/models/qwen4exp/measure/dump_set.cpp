// basalt/program/measure/dump_set.cpp - see dump_set.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "dump_set.hpp"

#include "basalt/models/qwen4exp/decode/layout.hpp"     // ModelGeometry
#include "basalt/models/qwen4exp/decode/session.hpp"    // SessionState
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <cmath>
#include <cstdio>
#include <memory>
#include <new>
#include <vector>

namespace basalt::models::qwen4exp::measure {

LayerStates::~LayerStates() {
    if (data) cudaFree(data);
    if (routes) cudaFree(routes);
    if (counts) cudaFree(counts);
}

bool LayerStates::allocate(const Options& o, const core::ModelGeometry& g, std::string& err) {
    const uint32_t cap = o.dump_layer_cap_mib ? o.dump_layer_cap_mib : 256;
    const uint64_t limit = uint64_t(cap) << 20;
    all = o.dump_layer_positions == "all";
    batch = !o.layer_prompts.empty();
    row_bytes = sizeof(uint16_t);
    for (int64_t n : {g.n_layers, g.hc, g.n_embd}) {
        if (n <= 0 || n > UINT32_MAX || (uint64_t) n > SIZE_MAX / row_bytes) {
            err = "--dump-layer-states: invalid geometry";
            return false;
        }
        row_bytes *= (size_t) n;
    }
    select(o.tokens.size());
    layers = (uint32_t) g.n_layers;
    streams = (uint32_t) g.hc;
    width = (uint32_t) g.n_embd;
    if (!g.dense()) {
        if (!positions || g.n_expert_used <= 0 || g.n_expert_used > g.n_expert || g.n_expert_used > UINT32_MAX ||
            (uint64_t) g.n_expert_used > SIZE_MAX / 8 / layers / positions) {
            err = "--dump-layer-states: invalid router geometry";
            return false;
        }
        top_k = (uint32_t) g.n_expert_used;
        route_bytes = size_t(8) * layers * top_k;
    } else if (o.dump_layer_routes_only) {
        err = "--dump-layer-routes-only requires a MoE model";
        return false;
    }
    if (!o.dump_expert_sums.empty()) {
        const uint64_t sum_row = uint64_t(width) * sizeof(float);
        const uint64_t stride = sizeof(uint64_t) + sum_row;
        const uint64_t per_layer = limit / layers;
        if (g.dense() || g.n_expert > INT32_MAX || sum_row > per_layer ||
            (uint64_t) g.n_expert > (per_layer - sum_row) / stride) {
            err = "--dump-expert-sums requires MoE aggregates that fit --dump-layer-cap-mib " + std::to_string(cap);
            return false;
        }
        experts = (uint32_t) g.n_expert;
        const size_t bins = size_t(layers) * experts;
        aggregate_bytes = bins * stride;
        shared_bytes = layers * sum_row;
        const size_t bytes = aggregate_bytes + shared_bytes;
        auto rc = cudaMalloc(&counts, bytes);
        if (rc == cudaSuccess) rc = cudaMemset(counts, 0, bytes);
        if (rc == cudaSuccess) rc = cudaStreamSynchronize(nullptr);
        if (rc != cudaSuccess) {
            err = std::string("--dump-expert-sums: initializing aggregates: ") + cudaGetErrorString(rc);
            return false;
        }
        sums = reinterpret_cast<float*>(counts + bins);
        shared_sums = sums + bins * width;
        return true;
    }
    const size_t max_positions = limit / (o.dump_layer_routes_only ? route_bytes : row_bytes);
    if (positions > max_positions) {
        if (batch) {
            size_t i = 0;
            while (i < o.layer_prompts.size() && o.layer_prompts[i].tokens.size() <= max_positions) ++i;
            err = o.dump_layer_batch + " line " + std::to_string(i + 1) + ": ";
        }
        err += "--dump-layer-states: capture exceeds --dump-layer-cap-mib " + std::to_string(cap) +
               "; use last or raise the cap";
        return false;
    }
    const auto reserve = [&](auto** dst, size_t bytes) {
        const auto rc = cudaMalloc(dst, bytes);
        if (rc == cudaSuccess) return true;
        err = "--dump-layer-states: allocating " + std::to_string(bytes) + " device bytes: " + cudaGetErrorString(rc);
        return false;
    };
    if (!o.dump_layer_routes_only && !reserve(&data, positions * row_bytes)) return false;
    return !route_bytes || reserve(&routes, positions * route_bytes);
}

void LayerStates::select(size_t tokens) {
    positions = all ? (uint32_t) tokens : 1;
    first = (uint32_t) tokens - positions;
}

static bool write_dump(const std::string& path, bool batch, const uint32_t (&header)[8], const void* data,
                       size_t bytes, std::string& err, bool* created = nullptr) {
    std::unique_ptr<uint8_t[]> host(new (std::nothrow) uint8_t[bytes]);
    if (!host || core::device_copy(host.get(), data, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "--dump-layer-states: cannot read " + std::to_string(bytes) + " bytes to host";
        return false;
    }
    std::FILE* f = std::fopen(path.c_str(), batch ? "wbx" : "wb");
    if (f) {
        if (created) *created = true;
        const bool ok = std::fwrite(header, sizeof header, 1, f) == 1 && std::fwrite(host.get(), bytes, 1, f) == 1;
        if (std::fclose(f) == 0 && ok) return true;
    }
    err = "--dump-layer-states: cannot write " + path;
    return false;
}

bool LayerStates::write(const std::string& path, std::string& err) const {
    if (counts) {
        const uint32_t header[] = {0x31534542, 1, layers, width, experts, top_k, 0, 0};
        const uint32_t shared_header[] = {0x31535342, 1, layers, width, 0, 0, 0, 0};   // BSS1
        const std::string shared_path = path + ".shared";
        bool routed_created = false, shared_created = false;
        if (write_dump(path, true, header, counts, aggregate_bytes, err, &routed_created) &&
            write_dump(shared_path, true, shared_header, shared_sums, shared_bytes, err, &shared_created))
            return true;
        if (shared_created) std::remove(shared_path.c_str());
        if (routed_created) std::remove(path.c_str());
        return false;
    }
    // BLS1, version, layers, channels, positions, dtype (1 = BF16), streams, first absolute position.
    const uint32_t header[] = {0x31534c42, 1, layers, width, positions, 1, streams, first};
    if (data && !write_dump(path, batch, header, data, positions * row_bytes, err)) return false;
    if (!routes) return true;
    // BLR1 repeats the state geometry with top-k in the dtype slot.
    const uint32_t router[] = {0x31524c42, 1, layers, width, positions, top_k, streams, first};
    return write_dump(path + ".routes", batch, router, routes, positions * route_bytes, err);
}

int write_host_dumps(const HostDumpContext& c, std::string& err) {
    const Options& o = *c.o;
    const basalt::core::ModelGeometry& g = *c.g;
    const basalt::core::SessionState& ss = *c.ss;
    (void) err;

    if (!o.dump_mixed.empty()) {
        std::vector<float> mx((size_t) g.n_embd);
        if (basalt::core::device_copy(mx.data(), ss.block.mixed, mx.size() * sizeof(float), cudaMemcpyDeviceToHost) !=
            cudaSuccess) {
            basalt::log::error("basalt generate", "reading mixed back failed");
            return 1;
        }
        std::FILE* mf = std::fopen(o.dump_mixed.c_str(), "wb");
        if (mf == nullptr) {
            basalt::log::error("basalt generate", "cannot write %s", o.dump_mixed.c_str());
            return 1;
        }
        std::fwrite(mx.data(), sizeof(float), mx.size(), mf);
        std::fclose(mf);
        double s2 = 0, mag = 0;
        for (float v : mx) { s2 += (double) v * (double) v; mag += std::fabs((double) v); }
        std::printf("%-24s %s (n_embd %lld, rms %.5g, mean|.| %.5g)\n", "mixed dumped", o.dump_mixed.c_str(),
                    (long long) g.n_embd, std::sqrt(s2 / (double) mx.size()), mag / (double) mx.size());
    }

    // ---- the residual, for bisecting the head against the layers (see `dump_residual`'s note)
    if (!o.dump_residual.empty()) {
        std::vector<float> R((size_t) g.hc * g.n_embd);
        if (basalt::core::device_copy(R.data(), ss.R, R.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            basalt::log::error("basalt generate", "reading R back failed");
            return 1;
        }
        std::FILE* rf = std::fopen(o.dump_residual.c_str(), "wb");
        if (rf == nullptr) {
            basalt::log::error("basalt generate", "cannot write %s", o.dump_residual.c_str());
            return 1;
        }
        const int32_t hdr[2] = {(int32_t) g.hc, (int32_t) g.n_embd};
        std::fwrite(hdr, sizeof hdr, 1, rf);
        std::fwrite(R.data(), sizeof(float), R.size(), rf);
        std::fclose(rf);
        double mag = 0, mx = 0;
        int bad = 0;
        for (float v : R) {
            if (!std::isfinite(v)) ++bad;
            else { mag += std::fabs((double) v); mx = std::max(mx, (double) std::fabs((double) v)); }
        }
        std::printf("%-24s %s (%d x %lld, nonfinite %d, mean|.| %.4g, max|.| %.4g)\n", "residual dumped",
                    o.dump_residual.c_str(), (int) g.hc, (long long) g.n_embd, bad, mag / (double) R.size(), mx);
    }

    return 0;
}

}  // namespace basalt::models::qwen4exp::measure
