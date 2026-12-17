# Decoder outputs from independent prompts

`bin/basalt --model PACK --gpu 0 --tokens 1,2,3,4 --dump-layer-states prompt.bls`
reads the entire prompt once, including its last token, and exits before sampling. This one-shot form
replaces the named file. Both forms are single-GPU qwen4exp CLI diagnostics, without a serve control key.
Control-vector files are ignored for the entire
pass: even a tap before layer L's steering would otherwise include the effects of earlier vectors.

## What a row means

With `--dump-layer-half 2` (default), layer `L` is the residual returned by zero-based decoder
block `model.model.layers[L]` in Hugging Face forward-hook terms. It includes both attention and
FFN residual writes. It precedes the next layer's
PLE update and normalization, and on the last layer precedes the output hyper-connection mix and
final model norm. There is no embedding slot or normalized head slot. Compare with the module output,
not the last `hidden_states` entry if that entry includes final normalization. This is a boundary
convention; quantized Basalt arithmetic need not match a different checkpoint or implementation bitwise.

`--dump-layer-half 1` snapshots the residual after the attention/GDN write (stage 2), before the FFN.
Both one-shot and batch `.bls` dumps support this choice. The header does not encode the half;
use separate paths. Routes and `--dump-residual` still reflect the full computation.

The residual has `hc` streams per token, each `n_embd` wide. The dump preserves them in native order.
A stream mean is a reduction for analysis, **not** the raw hook output. To check the last token's
last block in half 2, add `--dump-residual final.bin` to the **same** invocation. This writes the independent
FP32 prefill handoff row in the existing format. A separate generation run uses the verifier for
the last prompt token and can advance past it. `--dump-mixed` and `--dump-final-r` are incompatible.

## Binary format

Little endian, no padding. The 32-byte header (`<4s7I`) contains, in order, ASCII `BLS1`, version `1`,
`n_layers`, `n_embd`, position count, dtype `1` (BF16), `hc`, and the first zero-based prompt position.
Contiguous BF16 values follow in C order `[position, layer, stream, channel]`, channel fastest.
`--dump-layer-positions last` (default) records position `prompt_length - 1`; `all` starts at 0.
The payload is `2 * positions * n_layers * hc * n_embd` bytes (640 KiB per position for 40 × 4 × 2048).
`--dump-layer-cap-mib 256` permits 409 such positions. The engine checks before allocating, stages
on the prefill stream and reads the payload back once. Budget that size on both GPU and host.

```python
from tools.layer_states import read_layer_states
positions, states = read_layer_states("prompt.bls")  # float32, NumPy only
layer_0 = states[:, 0]                              # [positions, hc, n_embd]
```

### MoE routes

Each MoE capture writes `<path>.routes` (in a batch, `<id>.bls.routes`).
Pass the route file or its `.bls` base path to `read_layer_routes`. When the state file exists,
the reader checks its header and size without loading the residuals. Older and dense captures have no sidecar; `read_layer_routes` raises
`FileNotFoundError` when it is absent.

```python
from tools.layer_states import read_layer_routes
positions, ids, weights = read_layer_routes("prompt.bls")
experts = ids[-1, 0]  # layer 0, last token, in router rank order
```

Both arrays have shape `[position, layer, k]`. IDs are zero-based routed experts, excluding the
shared expert. Weights include the model's top-k normalization when enabled. The little-endian
sidecar header matches BLS1 except for magic `BLR1` and `k` in the dtype field. Two contiguous
C-order `[layer, position, k]` arrays follow: int32 IDs then float32 weights. This costs an extra
`8 * positions * n_layers * k` bytes outside the layer cap (2,560 bytes per position for 40 layers
and 8 picks).

## Batch from JSONL

`--dump-layer-states-batch` loads the model once. Each line of `manifest.jsonl` is one JSON object
with exactly two fields: `id` and `tokens` (one to `--max-context` integer vocabulary IDs). For example:

```jsonl
{"id":"A-000001","tokens":[9419,1814]}
{"id":"B-000002","tokens":[1,2,3]}
```

IDs are 1–128 ASCII letters, digits, hyphens or underscores, unique ignoring case. Reserved names
`CON`, `PRN`, `AUX`, `NUL`, `COM0`–`COM9` and `LPT0`–`LPT9` are excluded. The engine creates the
directory and writes `<id>.bls` preserving case. Use a fresh directory: existing files are refused.
A bad record reports its one-based line and exits nonzero. A write failure can leave earlier files.

```bash
MODEL=~/models/qwen4-basalt-5070/Qwen4-35B-A3B-NVFP4.basalt
bin/basalt --model "$MODEL" --gpu 0 --max-context 4096 \
  --dump-layer-states-batch manifest.jsonl --dump-layer-states-dir captures \
  --dump-layer-positions last --dump-layer-cap-mib 256
```

Each prompt starts at position zero with empty KV, recurrent and PLE state. The position selector
and cap apply per prompt; staging fits the largest selected payload, not the sum. There is no
prefix reuse, generation or steering. Do not combine with `--tokens`, `--tokens-file`,
`--dump-layer-states` or `--dump-residual`.

### Routes-only batches

On MoE models, add `--dump-layer-routes-only` to skip residual staging and write just the
self-contained `<id>.bls.routes` files. The cap then limits the **route payload** per prompt.
Use a fresh directory. The default is still `last`; `all` includes every supplied token,
including assistant and thinking prefixes in the manifest.

```bash
bin/basalt --model "$MODEL" --gpu 0 --max-context 4096 \
  --dump-layer-states-batch manifest.jsonl --dump-layer-states-dir routes \
  --dump-layer-routes-only --dump-layer-positions all
```

```python
from tools.layer_states import read_layer_routes
positions, ids, weights = read_layer_routes("routes/A-000001.bls.routes")
```

### Expert sums

For MoE batches, `--dump-expert-sums PATH` writes `PATH` and `PATH.shared` after the last prompt.
Both paths must be new. It skips residuals and route sidecars, ignores `--dump-layer-states-dir`
and excludes `--dump-layer-routes-only`.
The default `last` selects one position per prompt. Use `all` to include every token:

```bash
bin/basalt --model "$MODEL" --gpu 0 --max-context 4096 \
  --dump-layer-states-batch manifest.jsonl --dump-layer-positions all --dump-expert-sums batch.bes
```

```python
from tools.layer_states import read_expert_sums, read_shared_expert_sums
sums, counts = read_expert_sums("batch.bes")
shared_sums = read_shared_expert_sums("batch.bes.shared")
```

For each selected position and router pick, add the routed expert's down projection times
its final router weight to `sums[layer, expert]` and increment `counts[layer, expert]` once,
even for a zero weight. Unused bins stay zero. For each of the same selected positions, add
the shared expert's down projection times the sigmoid of its scalar gate logit to
`shared_sums[layer]`. Both accumulate in FP32 in manifest and token order, before the
expert outputs are combined or mixed into the residual.

The little-endian `<4s7I` header is `BES1`, version 1, layers, width, routed expert count,
top-k, 0, 0. Next come C-order uint64 counts `[layer, expert]` then float32 sums
`[layer, expert, width]`. The shared file's `<4s7I` header is `BSS1`, version 1, layers,
width, 0, 0, 0, 0, followed by little-endian C-order float32 sums `[layer, width]`.
The cap applies to the combined payload: `layers * (experts * (8 + 4 * width) + 4 * width)` bytes.

`build/expert_sums_parity fresh.bes` checks synthetic rows and times the kernel and a
16-prompt capture with one final write, excluding inference. For engine overhead, compare
the `layer capture` times of routes-only and sums runs in ABBA order with fresh paths,
the same manifest, positions, pinned placement and power limit. This includes output I/O.

### Comparing captures

Full and routes-only modes copy the same router outputs. **Automatic expert placement can produce different
routes**, even for identical prompts and repeatable runs. Full capture reserves the largest
selected residual payload before sizing the expert cache. Routes-only skips that allocation,
so more experts can fit on the GPU. The CPU and GPU round expert outputs differently. A change
in one layer's FFN can change later layers' top-k sets as well as their weights.

For byte comparisons, use the same pack, manifest, expert profile, prefill settings and a
**fixed positive `--expert-cache N`** in both runs. Choose a count that fits full capture.
To reproduce an existing full run, use the count from its `expert cache N slots` log line.
Check that both runs report the same slot count and prompt chunk size. `--expert-cache 0`
selects automatic sizing. For large datasets, pin placement across batches too: in `all` mode
the longest prompt in each batch determines staging size.

### Prepare a manifest from text and compare two sets

From the repository root, use the Basalt Python environment. Each line of `prompts.jsonl` is
`{"set":"A","prompt":"Hello world"}` or a corresponding `B` example. The pack tokenizer reads raw
text without a chat template. `{"set":"A","tokens":[1,2,3]}` supplies exact IDs instead.

```bash
MODEL=~/models/qwen4-basalt-5070/Qwen4-35B-A3B-NVFP4.basalt
.venv/bin/python - "$MODEL" prompts.jsonl > manifest.jsonl <<'PY'
import json, sys
from serve.engine.modelfile import ModelFile, tokenizer_files
from serve.server import tokenizer_of

model, source = sys.argv[1:]
tok = tokenizer_of(tokenizer_files(ModelFile(model)))
with open(source, encoding="utf-8") as lines:
    for i, line in enumerate(lines, 1):
        row = json.loads(line)
        group = row["set"]
        ids = row["tokens"] if "tokens" in row else tok.encode(row["prompt"])
        if group not in ("A", "B") or not 1 <= len(ids) <= 4096:
            raise ValueError(f"check set and prompt length on line {i}")
        print(json.dumps({"id": f"{group}-{i:06}", "tokens": ids}))
PY
bin/basalt --model "$MODEL" --gpu 0 --max-context 4096 \
  --dump-layer-states-batch manifest.jsonl --dump-layer-states-dir captures
.venv/bin/python tools/layer_directions.py --a captures/A-*.bls --b captures/B-*.bls --out directions.json
```

Use the same model and position selector for both sets. The script averages selected positions
within each prompt, weights prompts equally and subtracts B from A. JSON `vectors[L]` is the
unnormalized mean over streams (`n_embd` numbers); `--keep-streams` retains `[hc, n_embd]`.
