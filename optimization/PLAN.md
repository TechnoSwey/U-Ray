# GPT-style U-Ray CPU performance loop

## Target and metric

Reduce the median U-Ray/PyTorch wall-time ratio for one GPT-style decoder
training step to **0.95 or lower**. A ratio below 1 means U-Ray is faster.
The agreed first-cycle experiment cap is **10**.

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
- Frozen harness revision: the paired-ratio benchmark commit is recorded in
  the updated baseline row of `optimization/ledger.tsv`.

## Baseline

An initial seven-run measurement with the pre-pairing harness reported:

- U-Ray: median 0.236672 s, MAD 0.015579 s.
- PyTorch: median 0.004723 s, MAD 0.000166 s.
- Ratio: 50.1138×.
- Correctness: logits, loss, input gradients and parameter gradients passed
  the harness tolerance (`atol=2e-5`, `rtol=2e-4`).

The pre-pairing report was superseded after paired process-level validation
showed that separate backend medians could drift independently. Re-record the
baseline with the frozen paired-ratio harness before further experiments. The
minimum keep threshold is **max(15%, twice the relative MAD of the paired
ratio)** so changes inside the measured noise are discarded. Re-measure the
baseline if the runner, hardware, runtime, thread count or workload changes.

## Experiment rules and guardrails

1. Change one hypothesis-sized piece at a time; do not edit the frozen harness,
   input data, workload shape, tolerance or timing boundaries during the loop.
2. Keep a change only if the ratio improves by at least 15% over the last kept
   result, the harness correctness checks pass, and relevant tests pass.
   Otherwise discard the experiment and return to the last known-good commit.
3. Stop when ratio is at most 0.95 or after 10 total experiments. If the cap is
   reached first, report the best measured result and remaining gap.
4. All work remains local. Do not push or publish to GitHub.

## Initial profiling signal

A separate one-run cProfile diagnostic (not used as a timing baseline) showed
frequent recursive nested-list conversion and Python traversal in autograd and
Adam updates. Treat these as hypotheses, not proven exclusive causes; profile
and benchmark each change independently.
