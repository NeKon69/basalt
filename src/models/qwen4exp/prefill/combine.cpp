#include "experts.hpp"
#include "basalt/models/qwen4exp/kernels/expert_sums.hpp"
#include <algorithm>
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::finish() {
    if (cpu_fut.valid()) {   // CPU share: its rows into Dm's tail
        cudaEventRecord(m.cpu_gev[1], m.cs);   // after the GPU's expert work
        if (!cpu_fut.get()) {
            if (peer_now) {
                std::string jerr;
                (void) ppc->share->join(m.cs, jerr);
                peer_now = false;
            }
            err = "prefill: a CPU expert has no blob";
            return false;
        }
        cudaMemcpyAsync(m.Dm + (size_t) (T * K - rows_cpu) * N, m.cpu_rows, (size_t) rows_cpu * N * sizeof(float),
                        cudaMemcpyHostToDevice, m.cs);
        owner.stats_.experts_cpu += n_cpu;
        owner.stats_.cpu_share = m.cpu_share_now;
    }
    if (peer_now && !ppc->share->join(m.cs, err)) return false;   // multi-GPU: the peer's rows are in Dm
    if (!(l == 0 && ple_on)) copy_ahead(l + 1);   // layer 1's upload of its PLE rows goes first
    const bool bf16 = fp4_fused_l && fp4::tma_fits((int) N, (int) FF);
    if (owner.expert_sums && p0 + T > owner.layer_states_first) {
        const int64_t skip = std::max(p0, owner.layer_states_first) - p0;
        const size_t bin = l * g.n_expert;
        const auto rc = basalt::kernels::accumulate_experts(
            owner.expert_counts + bin, owner.expert_sums + bin * N, (int) g.n_expert, (int) N,
            (int) ((T - skip) * K), m.ids + skip * K, m.w + skip * K, m.slot_dev + skip * K, m.Dm, bf16, m.cs);
        if (rc != cudaSuccess) {
            err = std::string("prefill: accumulating expert outputs: ") + cudaGetErrorString(rc);
            return false;
        }
        const auto shared_rc = basalt::kernels::accumulate_shared_expert(
            owner.shared_expert_sums + l * N, (int) N, (int) (T - skip), m.shared + skip * N, m.sg + skip, m.cs);
        if (shared_rc != cudaSuccess) {
            err = std::string("prefill: accumulating shared expert outputs: ") + cudaGetErrorString(shared_rc);
            return false;
        }
    }
    if (bf16) {
        m.comb = HcCombine{reinterpret_cast<const uint16_t*>(m.Dm), m.slot_dev, m.w, m.shared, m.sg, (int) K};   // the layer's hc write sums it
    } else {
        moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, m.cs);
    }
    return true;
}

}  // namespace basalt::prefill
