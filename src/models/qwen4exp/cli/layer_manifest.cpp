#include "options.hpp"

#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "program/grammar/json_value.hpp"

#include <filesystem>
#include <fstream>
#include <set>

namespace basalt::models::qwen4exp::cli {
namespace {

// Keep one portable filename component; fold case for collisions and reserved device names.
bool filename_key(std::string& key) {
    if (key.empty() || key.size() > 128) return false;
    for (char& c : key) {
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if (!(c >= 'a' && c <= 'z') && !(c >= '0' && c <= '9') && c != '-' && c != '_') return false;
    }
    return key != "con" && key != "prn" && key != "aux" && key != "nul" &&
           !(key.size() == 4 && (key.starts_with("com") || key.starts_with("lpt")) && key[3] >= '0' && key[3] <= '9');
}

}  // namespace

bool read_layer_manifest(Options& o) {
    namespace fs = std::filesystem;
    using basalt::program::grammar::JsonReader;
    using basalt::program::grammar::JsonValue;
    std::ifstream input(o.dump_layer_batch);
    if (!input) {
        basalt::log::error("basalt generate", "cannot open layer manifest %s", o.dump_layer_batch.c_str());
        return false;
    }
    const fs::path dir(o.dump_layer_dir);
    std::set<std::string> ids;
    size_t longest = 0;
    const auto fail = [&](const std::string& why) {
        basalt::log::error("basalt generate", "%s line %zu: %s", o.dump_layer_batch.c_str(),
                           o.layer_prompts.size() + 1, why.c_str());
        return false;
    };
    for (std::string line; std::getline(input, line);) {
        JsonValue row;
        std::string err;
        if (!JsonReader::parse(line, row, err)) return fail(err);
        const auto* id = row.get("id");
        const auto* tokens = row.get("tokens");
        if (!id || !id->is(JsonValue::Type::String) || !tokens || !tokens->is(JsonValue::Type::Array) ||
            tokens->items.empty() || row.members.size() != 2)
            return fail("expected id (string) and tokens (nonempty integer array)");
        std::string key = id->s;
        if (!filename_key(key)) return fail("unsafe id: use 1-128 letters, digits, '-' or '_', no reserved names");
        if (!ids.insert(key).second) return fail("duplicate id: " + id->s);
        if ((int64_t) tokens->items.size() > o.max_context) return fail("prompt exceeds --max-context");
        Options::LayerPrompt prompt;
        if (o.dump_expert_sums.empty()) prompt.path = (dir / (id->s + ".bls")).string();
        if (o.dump_layer_routes_only) {
            std::error_code ec;
            if (fs::exists(prompt.path, ec) || ec) return fail("cannot pair routes with existing path: " + prompt.path);
        }
        prompt.tokens.reserve(tokens->items.size());
        for (const auto& item : tokens->items) {
            int64_t token;
            if (!item.parse_int64(token) || token < 0 || token > INT32_MAX) return fail("invalid token id");
            prompt.tokens.push_back(token);
        }
        if (o.layer_prompts.empty() || prompt.tokens.size() > o.layer_prompts[longest].tokens.size())
            longest = o.layer_prompts.size();
        o.layer_prompts.push_back(std::move(prompt));
    }
    if (input.bad()) return fail("read failed");
    if (o.layer_prompts.empty()) return fail("empty manifest");
    std::error_code ec;
    if (o.dump_expert_sums.empty()) fs::create_directories(dir, ec);
    if (ec) {
        basalt::log::error("basalt generate", "cannot create layer output directory %s", o.dump_layer_dir.c_str());
        return false;
    }
    // Startup validates and sizes one request. The largest payload bounds every row.
    o.tokens = o.layer_prompts[longest].tokens;
    return true;
}

}  // namespace basalt::models::qwen4exp::cli
