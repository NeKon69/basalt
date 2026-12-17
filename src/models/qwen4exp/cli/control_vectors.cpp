#include "basalt/models/qwen4exp/shared_names.hpp"
#include "control_vectors.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

namespace basalt::models::qwen4exp::cli {

static bool load_extras_stream(std::istream& input, const std::string& path, int64_t experts, const std::vector<float>& s,
                               std::vector<float>& extra, std::string& err) {
    if (experts <= 0) { err = "--cvec-experts requires routed experts"; return false; }
    extra.assign(s.size() * experts, 0.0f);
    std::vector<bool> seen(extra.size());
    std::string line;
    int number = 0;
    while (std::getline(input, line)) {
        ++number;
        std::istringstream row(line.substr(0, line.find('#')));
        if ((row >> std::ws).eof()) continue;
        int l, e;
        float strength;
        std::string trailing;
        const auto where = path + ":" + std::to_string(number) + ": ";
        if (!(row >> l) || !std::isspace(row.peek()) || !(row >> e) || !std::isspace(row.peek()) ||
            !(row >> strength) || !std::isfinite(strength) || row >> trailing) {
            err = where + "expected layer expert strength";
            return false;
        }
        if (l < 1 || (size_t) l >= s.size() || !s[l] || e < 0 || e >= experts) {
            err = where + "expected a steered layer and a valid routed expert";
            return false;
        }
        const size_t i = l * experts + e;
        if (seen[i]) { err = where + "duplicate layer/expert pair"; return false; }
        seen[i] = true;
        extra[i] = strength;
    }
    if (!input.eof()) { err = "cannot read " + path; return false; }
    return true;
}

static bool load_extras(const std::string& path, int64_t experts, const std::vector<float>& s,
                        std::vector<float>& extra, std::string& err) {
    std::ifstream input(path);
    if (!input) { err = "cannot open " + path; return false; }
    return load_extras_stream(input, path, experts, s, extra, err);
}

// --control-vector-scaled: llama.cpp's `common_control_vector_load` (every file's `direction.<l>` times its scale,
// summed; layer 0 has none) and `llama_adapter_cvec::apply` with the projection-mode patch (project: the unit
// direction and its norm as the scale), into the tables `cvec_upload` takes.  `summary` is what INFO reports.
bool load_control_vectors(const Options& o, const basalt::core::ModelGeometry& g, std::string& summary, std::string& err) {
    const int64_t L = g.n_layers, N = g.n_embd;
    std::vector<float> data((size_t) (L * N), 0.0f);
    std::vector<bool> have((size_t) L, false);
    // Self-contained vectors: the GGUF metadata carries the tested defaults
    // (strength, layer band, mode, stream mask, embedded experts list), so a
    // bare --control-vector-scaled FILE applies the whole configuration.
    struct Meta {
        bool strength = false; float strength_v = 1.5f;
        bool first = false; int first_v = 1;
        bool last = false; int last_v = -1;
        bool mode = false; int mode_v = 1;
        bool stream = false; int stream_v = -1;
        bool experts = false; std::string experts_text;
    } meta;
    bool meta_read = false;
    auto read_meta = [&](const basalt::GgufFile& f) {
        if (meta_read) return;
        meta_read = true;
        if (const basalt::MetaValue* m = f.get("controlvector.strength"); m != nullptr && m->is_num()) {
            meta.strength = true; meta.strength_v = (float) m->num();
        }
        if (const basalt::MetaValue* m = f.get("controlvector.layer_first"); m != nullptr && m->is_num()) {
            meta.first = true; meta.first_v = (int) m->num();
        }
        if (const basalt::MetaValue* m = f.get("controlvector.layer_last"); m != nullptr && m->is_num()) {
            meta.last = true; meta.last_v = (int) m->num();
        }
        if (const basalt::MetaValue* m = f.get("controlvector.mode"); m != nullptr && m->type == basalt::MetaType::STRING) {
            meta.mode = true; meta.mode_v = m->s == "project" ? 0 : 1;
        }
        if (const basalt::MetaValue* m = f.get("controlvector.stream_mask"); m != nullptr && m->is_num()) {
            meta.stream = true; meta.stream_v = (int) m->num();
        }
        if (const basalt::MetaValue* m = f.get("controlvector.experts"); m != nullptr && m->type == basalt::MetaType::STRING) {
            meta.experts = true; meta.experts_text = m->s;
        }
    };
    for (const auto& [path, scale] : o.cvec_files) {
        try {
            basalt::GgufFile f(path);
            const basalt::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            const basalt::MetaValue* hint = f.get("controlvector.model_hint");
            if (hint != nullptr && hint->s != "qwen4exp")
                basalt::log::warn("basalt generate", "%s was made for '%s', not qwen4exp", path.c_str(), hint->s.c_str());
            read_meta(f);
            const float eff_scale = scale < 0 ? (meta.strength ? meta.strength_v : 1.5f) : scale;
            int found = 0;
            for (const basalt::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (l < 1 || l >= L) continue;   // layer 0 has no vector; past the model is ignored, as in llama.cpp
                if (t.type != 0 || t.elements() != (uint64_t) N) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32";
                    return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                for (int64_t j = 0; j < N; ++j) data[(size_t) (l * N + j)] += eff_scale * src[j];
                have[(size_t) l] = true;
                ++found;
            }
            if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    const int first = o.cvec_first <= 0 ? (meta.first ? meta.first_v : 1) : o.cvec_first;
    const int last = o.cvec_last > 0 ? std::min<int>(o.cvec_last, (int) L - 1)
                                     : (meta.last ? std::min<int>(meta.last_v, (int) L - 1) : (int) L - 1);
    const int mode = o.cvec_mode_given ? o.cvec_mode : (meta.mode ? meta.mode_v : o.cvec_mode);
    const int stream_mask = o.cvec_stream_mask >= 0 ? o.cvec_stream_mask : (meta.stream ? meta.stream_v : o.cvec_stream_mask);
    const int single = mode == 0 ? o.cvec_single : -1;
    if (single >= 0 && (single >= L || !have[(size_t) single])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer";
        return false;
    }
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[(size_t) src]) continue;
        const float* d = data.data() + (size_t) (src * N);
        if (mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            for (int64_t j = 0; j < N; ++j) dir[(size_t) (l * N + j)] = (float) (d[j] / nrm);
        } else {
            s[(size_t) l] = 1.0f;
            std::copy(d, d + N, dir.begin() + (size_t) (l * N));
        }
        ++steered;
    }
    if (steered == 0) { err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last); return false; }
    std::vector<float> extra;
    if (!o.cvec_experts.empty()) {
        if (!load_extras(o.cvec_experts, g.n_expert, s, extra, err)) return false;
    } else if (meta.experts) {
        std::istringstream embedded(meta.experts_text);
        if (!load_extras_stream(embedded, "<embedded controlvector.experts>", g.n_expert, s, extra, err)) return false;
    }
    if (!basalt::kernels::cvec_upload(dir, s, mode, first, last, N, g.hc, err, extra, stream_mask))
        return false;
    summary = std::string(mode == 0 ? "project" : "add") + ":" + std::to_string(first) + "-" + std::to_string(last) +
              (single >= 0 ? ":single" + std::to_string(single) : "");
    if (!extra.empty()) summary += ":experts";
    // the line llama.cpp's patched build prints, so a log shows the same thing
    basalt::log::info("basalt generate", "control vector mode = %s, dir = %s, layers %d..%d (%d steered)",
                 mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer", first, last, steered);
    return true;
}

}  // namespace basalt::models::qwen4exp::cli
