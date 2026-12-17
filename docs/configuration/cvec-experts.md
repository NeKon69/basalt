# Extra expert projections

On a Qwen4exp MoE model, add `--cvec-experts experts.txt` to
`--control-vector vector.gguf --cvec-mode project`. For example:

```text
# layer  expert  extra strength
7        12      0.25
7        19     -0.10
11       12      1
```

Use zero-based layer and routed expert IDs, separated by whitespace.
Each pair may appear once. Strengths must be finite. Blank lines and
comments starting with `#` are ignored. Each listed layer needs a nonzero
direction in the selected range, honoring `--cvec-dir`. Layer 0 has none.

For each residual stream, let `h` be the post-FFN residual, `v` the unit
direction and `x_e` the expert output including its router weight and the
stream's injection gate. The result is
`h - s (h · v) v - sum_e extra_e (x_e · v) v`.
The extra strengths are independent of the whole-residual strength `s`.
`--cvec-stream-mask` sets `s` to zero on unselected streams. The expert
term still applies on every stream, even with `--cvec-stream-mask 0`.
Positive values remove more of the component; negative values restore it.
Unlisted, inactive and shared experts have zero extra strength.

The existing request switch `cvec=0` disables both projections.

## Measuring overhead

`build/cvec_parity` times the added kernel with one listed pick per token.
`build/dec_moe_parity --a3b --bench` compares the combine step with and
without retaining CPU and peer rows (`keep=1` and `keep=0`).

For an end-to-end comparison, run `basalt-bench` with a fixed seed, expert
profile and cache size, and `--adapt-swaps 0`. Alternate the base projection
and the same projection with an expert file in A/B/B/A order. To isolate
the cost of applying the projections, use tiny nonzero strengths such as
`1e-20` and check that token counts and verification windows match. Zero
strengths skip the work. Real steering can change the text and draft
acceptance, so compare those runs separately.
