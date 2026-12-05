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
For the current best, MAD is 1.169× on 24.571× (4.8% relative), so the current
minimum keep threshold is 15.0%. Re-measure the baseline if the runner,
hardware, runtime, thread count or workload changes.

## Best retained result

Commit `1ea48c7` preserves native operation results in contiguous buffers and
uses a native same-shape addition for residual paths, alongside the retained
fused affine, autograd and cross-entropy changes. Across two runs (14 paired
measurements), the paired ratio is **24.571×**, MAD **1.169×**; median step
times are U-Ray **0.115509 s** and PyTorch **0.004814 s**. The benchmark's
logits, loss, input gradients and parameter gradients pass its fixed tolerance.
This is a **26.1% improvement** over the prior kept result and **45.1%** over
the original baseline. The target of 3.25× is not yet met.

## Experiment rules and guardrails

1. Change one hypothesis-sized piece at a time; do not edit the frozen harness,
   input data, workload shape, tolerance or timing boundaries during the loop.
2. Keep a change only if the ratio improves by at least the current noise-aware
   threshold over the last kept
   result, the harness correctness checks pass, and relevant tests pass.
   Otherwise discard the experiment and return to the last known-good commit.
3. Stop when ratio is at most 3.25. No fixed experiment-count cap is set;
   report any blocker that requires a user decision or unavailable resources.
4. All work remains local. Do not push or publish to GitHub.

## Initial profiling signal

A separate one-run cProfile diagnostic (not used as a timing baseline) showed
frequent recursive nested-list conversion and Python traversal in autograd and
Adam updates. Treat these as hypotheses, not proven exclusive causes; profile
and benchmark each change independently.
