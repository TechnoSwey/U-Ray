# GPT-style U-Ray CPU performance loop

## Target and metric

Reduce the median U-Ray/PyTorch wall-time ratio for one GPT-style decoder
training step to **3.25 or lower**. The user selected this as the revised
target; a ratio below 1 means U-Ray is faster, so this target still allows
U-Ray to be up to 3.25 times slower than PyTorch.
The user removed the previous experiment-count cap; no fixed count is set.

## Frozen workload and conditions

- Workload: one pre-LayerNorm decoder block with causal self-attention, ReLU
  FFN and language-model head.
- Timed step: forward, cross-entropy, backward and one Adam update.
- Fixed input embeddings; tokenization, embedding lookup, dataset I/O,
  `.ur` parsing and GPU are outside this benchmark.
- Shapes: batch 4, sequence 64, embedding 64, 4 heads, FFN 256, vocabulary 256.
- CPU only; PyTorch 2.15.0+cpu, one thread, float32. U-Ray `native` backend,
  Python float/native double.
- Harness: `python3 benchmarks/benchmark_gpt_torch.py --backend native
  --iterations 7 --warmups 2 --json-out
  .benchmarks/gpt-pytorch-cpu-baseline.json` (run from the repository root).
- Primary metric: median of the seven within-process paired
  U-Ray-step/PyTorch-step ratios; retain the individual samples and MAD.
- Frozen harness revision: `b9aed63`.

## Baseline

Measured at harness revision `b9aed63` with seven measured paired runs:

- U-Ray: median 0.220261 s, MAD 0.002473 s.
- PyTorch: median 0.004755 s, MAD 0.000325 s.
- Paired ratio: median 44.7454×, MAD 5.3734× (12.0% relative MAD).
- Correctness: logits, loss, input gradients and parameter gradients passed
  the harness tolerance (`atol=2e-5`, `rtol=2e-4`).

The earlier pre-pairing ratio of 50.1138× is historical and is not used for
experiment decisions. Keep the noise-aware threshold at
**max(15%, twice the relative MAD of the last kept paired-ratio samples)**.
For the current best, MAD is 0.124× on 2.926× (4.2% relative), so the current
minimum keep threshold is 15.0%. Re-measure the baseline if the runner,
hardware, runtime, thread count or workload changes.

## Best retained result

Commit `756260a` retains direct native input buffers, attention-backward GEMM
and the vectorized AVX-512 Adam/finite-check path, with scalar CPU fallback.
Across two runs (14 paired measurements), the paired ratio is **2.926×**, MAD
**0.124×**; median step times are U-Ray **0.013222 s** and PyTorch **0.004540
s**. Logits, loss, input gradients and parameter gradients pass the fixed
tolerance. This is a **10.5% improvement** over the prior kept result and
**93.5%** over the original baseline. The **3.25× target is met for this
specific frozen GPT-style CPU workload**; this does not establish the same
ratio for other architectures, sizes, or machines.

## Experiment rules and guardrails

1. Change one hypothesis-sized piece at a time; do not edit the frozen harness,
   input data, workload shape, tolerance or timing boundaries during the loop.
2. Keep a change if it improves by at least the current noise-aware threshold,
   or if it reaches the explicit 3.25× target on at least 14 paired
   measurements across two runs. In either case, correctness and relevant
   tests must pass. Otherwise discard the experiment and return to the last
   known-good commit.
3. Stop when ratio is at most 3.25. No fixed experiment-count cap is set;
   report any blocker that requires a user decision or unavailable resources.
4. All work remains local. Do not push or publish to GitHub.

## Profiling signals

A separate one-run cProfile diagnostic (not used as a timing baseline) showed
frequent recursive nested-list conversion and Python traversal in autograd and
Adam updates. A later one-step instrumentation diagnostic at the 9.514× best
measured 34.4 ms in forward plus input preparation and 29.6 ms in two
`GradTensor` constructors; the direct-buffer change reduced these instrumented
components to 9.9 ms and 3.4 ms. After attention-backward GEMM, an instrumented
run attributed 2.45 ms to that native wrapper and 4.58 ms to the full 18-call
Adam wrapper. These instrumented times include profiling overhead and are
diagnostic only, not benchmark results. Treat the findings as hypotheses, not
exclusive causes; profile and benchmark each change independently.
