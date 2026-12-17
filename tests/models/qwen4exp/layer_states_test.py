"""GPU agreement check: python3 tests/models/qwen4exp/layer_states_test.py --model PACK"""
import argparse
import filecmp
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from layer_states import read_expert_sums, read_layer_routes, read_layer_states, read_shared_expert_sums  # noqa: E402
from model_file import ModelFile  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--engine", default=ROOT / "bin/basalt")
    args = parser.parse_args()
    meta = json.loads(ModelFile(args.model).read("meta"))["gguf_kv"]
    experts = meta.get("qwen4exp.expert_count", 0)
    cmd = [args.engine, "--model", args.model, "--gpu", "0", "--max-context", "512",
           "--expert-cache", "1024", "--prefill", "128"]
    with tempfile.TemporaryDirectory() as tmp:
        dump = Path(tmp) / "states"
        residual = Path(tmp) / "residual"
        manifest = Path(tmp) / "prompts.jsonl"

        def batch(name, lines, *flags, refused=False):
            out = Path(tmp) / name
            manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
            run = subprocess.run([*cmd, "--dump-layer-states-batch", manifest, "--dump-layer-states-dir", out,
                                  *flags], capture_output=True, text=True)
            if refused:
                assert run.returncode and "line 2:" in run.stderr and not list(out.glob("*.bls*")), run.stderr[-500:]
                return
            if run.returncode:
                raise RuntimeError(run.stderr[-1000:])
            assert "output  :" not in run.stdout
            only = "--dump-layer-routes-only" in flags
            if only:
                assert not list(out.glob("*.bls"))
            for label in ("first", "repeat"):
                if not only:
                    assert filecmp.cmp(dump, out / f"{label}.bls", shallow=False), label
                if experts:
                    assert filecmp.cmp(f"{dump}.routes", out / f"{label}.bls.routes", shallow=False), label
            return out

        def aggregate(name, routes, *flags):
            folder = Path(tmp) / name
            folder.mkdir()
            path = folder / "sums"
            run = subprocess.run([*cmd, "--dump-layer-states-batch", manifest, "--dump-expert-sums", path,
                                  *flags], capture_output=True, text=True)
            if run.returncode:
                raise RuntimeError(run.stderr[-1000:])
            shared_path = folder / "sums.shared"
            assert set(folder.iterdir()) == {path, shared_path}
            sums, counts = read_expert_sums(path)
            shared = read_shared_expert_sums(shared_path)
            expected = np.zeros((meta["qwen4exp.block_count"], experts), dtype=np.uint64)
            for sidecar in routes.glob("*.routes"):
                _, ids, _ = read_layer_routes(sidecar)
                for layer, picks in enumerate(ids.swapaxes(0, 1)):
                    expected[layer] += np.bincount(picks.ravel(), minlength=experts).astype(np.uint64)
            np.testing.assert_array_equal(counts, expected)
            assert sums.shape == (*counts.shape, meta["qwen4exp.embedding_length"])
            assert np.isfinite(sums).all()
            np.testing.assert_array_equal(sums.any(axis=2), counts != 0)
            assert shared.shape == (counts.shape[0], sums.shape[2])
            assert np.isfinite(shared).all() and shared.any(axis=1).all()

        def row(label, n):
            return json.dumps({"id": label, "tokens": list(range(1, n + 1))})

        for bad in ["{", '{"id":"b"}', row("b", 0), row("../b", 1), row("A", 1),
                    row("b", 513), '{"id":"b","tokens":[1.25]}']:
            batch("invalid", [row("a", 1), bad], refused=True)
        batch("cap", [row("a", 1), row("b", 5)], "--dump-layer-positions", "all",
              "--dump-layer-cap-mib", "1", refused=True)
        batch("half-cap", [row("a", 1), row("b", 5)], "--dump-layer-positions", "all",
              "--dump-layer-half", "1", "--dump-layer-cap-mib", "1", refused=True)
        only = "--dump-layer-routes-only"
        invalid = subprocess.run([*cmd, "--tokens", "1", "--dump-layer-states", dump, only],
                                 capture_output=True, text=True)
        assert invalid.returncode and only in invalid.stderr and not dump.exists()
        if experts:
            row_bytes = 8 * meta["qwen4exp.block_count"] * meta["qwen4exp.expert_used_count"]
            over = (1 << 20) // row_bytes + 1
            if over <= 512:
                batch("routes-cap", [row("a", 1), row("b", over)], only, "--dump-layer-positions", "all",
                      "--dump-layer-cap-mib", "1", refused=True)

        def capture(n, *flags, refused=False):
            run = subprocess.run([*cmd, "--tokens", ",".join(map(str, range(1, n + 1))),
                                  "--dump-layer-states", dump, *flags], capture_output=True, text=True)
            if refused:
                assert run.returncode and "--dump-layer-cap-mib" in run.stderr and not dump.exists()
                return
            if run.returncode:
                raise RuntimeError(run.stderr[-1000:])
            assert "output  :" not in run.stdout
            pos, rows = read_layer_states(dump)
            assert pos.stop == n and np.isfinite(rows).all() and rows.any(axis=(2, 3)).all()
            if experts:
                rp, ids, weights = read_layer_routes(dump)
                assert rp == pos and ids.shape == weights.shape == (*rows.shape[:2], meta["qwen4exp.expert_used_count"])
                assert ((0 <= ids) & (ids < experts)).all()
                assert (np.diff(np.sort(ids, axis=-1)) > 0).all()
                assert np.isfinite(weights).all() and (weights >= 0).all() and (np.diff(weights) <= 0).all()
                total = weights.sum(axis=-1)
                assert ((0 < total) & (total <= 1.00001)).all()
                if meta.get("qwen4exp.expert_weights_norm", True):
                    np.testing.assert_allclose(total, 1, atol=1e-6)
            else:
                assert not Path(f"{dump}.routes").exists()
            return pos, rows

        capture(129, "--dump-layer-positions", "all", "--dump-layer-cap-mib", "1", refused=True)
        pos, rows = capture(129, "--dump-layer-positions", "all", "--dump-residual", residual)
        assert pos == range(129)
        shape = struct.unpack("<ii", residual.read_bytes()[:8])
        assert rows.shape[2:] == shape
        final = np.fromfile(residual, dtype="<f4", offset=8).reshape(shape)
        np.testing.assert_array_equal(rows[-1, -1], final)
        prompts = [row("first", 129), row("short", 3), row("repeat", 129)]
        out = batch("all", prompts, "--dump-layer-positions", "all", "--control-vector", "unused.gguf")
        assert read_layer_states(out / "short.bls")[0] == range(3)
        if experts:
            assert read_layer_routes(out / "short.bls")[0] == range(3)
            routes = batch("routes-all", prompts, only, "--dump-layer-positions", "all",
                           "--dump-layer-cap-mib", "1")
            assert filecmp.cmp(routes / "short.bls.routes", out / "short.bls.routes", shallow=False)
            assert read_layer_routes(routes / "short.bls.routes")[0] == range(3)
            aggregate("sums-all", routes, "--dump-layer-positions", "all")
        pos, last = capture(129, "--control-vector", "unused.gguf")
        assert pos == range(128, 129)
        np.testing.assert_array_equal(last, rows[-1:])
        if experts:
            _, ids, weights = read_layer_routes(out / "first.bls")
            _, last_ids, last_weights = read_layer_routes(dump)
            np.testing.assert_array_equal(last_ids, ids[-1:])
            np.testing.assert_array_equal(last_weights, weights[-1:])
        batch("last", [row("long", 512), *prompts])
        if experts:
            routes = batch("routes-last", [row("long", 512), *prompts], only)
            assert read_layer_routes(routes / "long.bls")[0] == range(511, 512)
            aggregate("sums-last", routes)
        pos, single = capture(1)
        assert pos == range(1) and single.shape == last.shape
        small = [row("first", 3), row("repeat", 3)]
        all_pos = ("--dump-layer-positions", "all")
        pos, post = capture(3, *all_pos)
        default = batch("post", small, *all_pos, "--dump-layer-half", "2")
        mid_pos, mid = capture(3, *all_pos, "--dump-layer-half", "1", "--dump-residual", residual)
        assert mid_pos == pos and mid.shape == post.shape and (mid != post).any(axis=(2, 3)).all()
        np.testing.assert_array_equal(np.fromfile(residual, dtype="<f4", offset=8).reshape(shape), post[-1, -1])
        half = batch("mid", small, *all_pos, "--dump-layer-half", "1", "--control-vector", "unused.gguf")
        if experts:
            assert filecmp.cmp(default / "first.bls.routes", half / "first.bls.routes", shallow=False)
        mid_pos, mid_last = capture(3, "--dump-layer-half", "1")
        assert mid_pos == range(2, 3)
        np.testing.assert_array_equal(mid_last, mid[-1:])
        print("PASS:", rows.shape, "final residual, last-position taps, isolated batches and manifest errors")


if __name__ == "__main__":
    main()
