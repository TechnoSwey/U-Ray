# GPT-style U-Ray CPU performance loop

## Current large-model result (2026-12-08)

The target is a median U-Ray/PyTorch wall-time ratio of **1.00 or lower** on
the largest GPT-style CPU profile that both frameworks can complete here.
U-Ray has passed the target on D512, but the larger D768 profile remains slower
and the D1024 PyTorch step exceeds the environment's memory limit:

- One pre-LayerNorm decoder block plus an LM head; batch 1, sequence 64,
  embedding 512, 8 heads, FFN 2048, vocabulary 2048 (about 4.2M parameters).
- PyTorch 2.15 CPU, one thread; U-Ray native CPU backend; double-precision
  math; each timed step includes forward, loss, backward and Adam.
- Every backend ran in fresh processes with a persistent optimizer, two warmups
  and 31 measured steps per process. Each holdout used two fresh processes per
  backend (62 samples each); the second holdout reversed backend/process order.

Four independent fresh-process holdouts passed the target:

| Holdout | U-Ray median | PyTorch median | Wall ratio | CPU-time ratio |
|---|---:|---:|---:|---:|
| U-Ray, PyTorch, PyTorch, U-Ray | 63.120 ms | 68.019 ms | **0.9280×** | **0.9257×** |
| PyTorch, U-Ray, U-Ray, PyTorch | 65.703 ms | 74.350 ms | **0.8837×** | **0.9111×** |
| Final post-cleanup reverse-order run | 63.072 ms | 67.564 ms | **0.9335×** | **0.9366×** |
| Post-generalization reverse-order run | 61.707 ms | 69.839 ms | **0.8836×** | **0.8643×** |

Each holdout's two order-specific wall ratios also favored U-Ray: **0.9518×**
and **0.9168×** in the first, **0.9624×** and **0.8045×** in the reverse-order
confirmation, **0.9027×** and **0.9593×** in the post-cleanup run, and
**0.8581×** and **0.8851×** after generalizing the panel paths. Every
order-specific comparison favored U-Ray. The fast suite passed after removing
temporary A/B selectors and extending the M=128 paths: 47 CLI/script checks and
150 unit tests, with one skipped and no failures.

The expanded D768 profile (batch 1, sequence 64, embed 768, 12 heads, FFN 3072,
vocab 2048; about 8.7M parameters) was measured in isolated backend processes
with persistent Adam state, three warmups, and five measured steps per process.
Pooling three fresh runs per backend gives **150.3 ms U-Ray** and **145.2 ms
PyTorch**, a ratio-of-medians of **1.035×** (unpaired screening, not a pass).
The matching isolated D1024 U-Ray step previously ran at 624.5 ms, but PyTorch
training was OOM-killed under the 1.6 GB limit; no D1024 ratio is claimed.

## Additional profile screening

The specialized AVX-512 panels were extended from exactly 64 rows to row counts
that are multiples of eight. Two-process screening (7 measured steps per
process, 14 samples/backend) showed:

| Profile | Before | After M=128 extension | Status |
|---|---:|---:|---|
| D512, B2, S64 | 1.3343× wall / 1.3502× CPU | **1.1997× / 1.1663×** | Improved, still slower |
| D512, B1, S128 | 1.3102× wall / 1.2867× CPU | **1.1280× / 1.1222×** | Improved, still slower |

The row extension passed exact GEMM parity tests at M=64 and M=128. The harness
now compares large gradient tensors in bounded chunks, clears correctness-pass
gradients, and supports sequential or isolated backend measurements. Persistent
D768 runs complete; paired persistent runs still exceed memory. D1024's U-Ray
step completes only when the PyTorch model is released after correctness, while
PyTorch alone still exceeds the available memory during training.

The native kernel now reuses bounded AVX-512 right-hand-side panels for wide
transposed `matmul_bias` shapes and packs large transposed-right GEMMs in
64-column panels instead of allocating a full transposed copy. Alternative
8x16, N-blocked, 4x32, and 80-column panel experiments were not retained after
measured regressions or no material gain. The 64-column path passed D768
forward/backward/gradient parity. The full fast suite passed afterward: 156
unit tests, one skip, and 47 CLI/script checks. U-Ray remains about 3.5% slower
on the pooled isolated D768 screen, so the target is still open.

The D512 result establishes the target only for that measured profile and
machine. D768 is the largest valid two-framework comparison tried so far; its
current isolated screen remains about 3.5% slower on pooled unpaired medians.
No claim is made about all models, shapes, or CPUs.
All changes remain local and unpublished.

## Target and metric

Reduce the median U-Ray/PyTorch wall-time ratio for one GPT-style decoder
training step to **1.00 or lower** on the same frozen workload. A ratio at or
below 1 means U-Ray is no slower than PyTorch on this benchmark.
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
Re-measure the baseline if the runner, hardware, runtime, thread count or
workload changes.

## Current baseline for the 1.00× target

The current benchmark uses integer class labels for both U-Ray and PyTorch.
U-Ray's `cross_entropy_indices` path avoids expanding them into one-hot rows.
Across two candidate runs (14 paired measurements):

- U-Ray: median **0.010611 s**, MAD **0.000580 s**.
- PyTorch: median **0.004811 s**, MAD **0.000147 s**.
- Paired ratio: median **2.2209×**, MAD **0.1270×**.
- Compared with the prior dense-label U-Ray path, U-Ray wall time fell **23.6%**
  and paired ratio improved **24.4%**; logits and gradients stayed within the
  fixed tolerances.
- The target remains **1.00×**; use this sparse-label result as the reference
  for the next iteration. Keep threshold remains **15.0%**.

Reports: `.benchmarks/ratio-1-sparsece-candidate-a.json` and
`.benchmarks/ratio-1-sparsece-candidate-b.json`; previous dense-label controls
are `.benchmarks/ratio-1-sparsece-control-a.json` and
`.benchmarks/ratio-1-sparsece-control-b.json`.

## Previous target result

Commit `756260a` retains direct native input buffers, attention-backward GEMM
and the vectorized AVX-512 Adam/finite-check path, with scalar CPU fallback.
Across two runs (14 paired measurements), the paired ratio is **2.926×**, MAD
**0.124×**; median step times are U-Ray **0.013222 s** and PyTorch **0.004540
s**. Logits, loss, input gradients and parameter gradients pass the fixed
tolerance. This is a **10.5% improvement** over the prior kept result and
**93.5%** over the original baseline. The **3.25× target is met for this
specific frozen GPT-style CPU workload**. The user has now replaced that goal
with 1.00× on the same workload; no result yet meets the new target.

## Experiment rules and guardrails

1. Change one hypothesis-sized piece at a time; do not edit the frozen harness,
   input data, workload shape, tolerance or timing boundaries during the loop.
2. Keep a change if it improves by at least the current noise-aware threshold,
   or if it reaches the explicit 1.00× target on at least 14 paired
   measurements across two runs. In either case, correctness and relevant
   tests must pass. Otherwise discard the experiment and return to the last
   known-good commit.
3. Stop when ratio is at most 1.00. No fixed experiment-count cap is set;
   report any blocker that requires a user decision or unavailable resources.
4. All work remains local. Do not push or publish to GitHub.

## Profiling signals

A separate one-run cProfile diagnostic (not used as a timing baseline) showed
frequent recursive nested-list conversion and Python traversal in autograd and
Adam updates. A later one-step instrumentation diagnostic at the 9.514× best
measured 34.4 ms in forward plus input preparation and 29.6 ms in two
`GradTensor` constructors; the direct-buffer change reduced these instrumented
components substantially. Current instrumentation attributes much of the
profiled time to attention backward, but inflates the total step from 11.4 ms to
24.0 ms; treat it as directional only.

The first 1.00×-goal experiment tried float32 SIMD for large native GEMMs to
match PyTorch's dtype. Correctness passed, but 14 paired measurements produced
3.2881× (MAD 0.2368×), 11.1% slower than the 2.9587× baseline. It was
discarded; conversion and allocation overhead erased the kernel gain.

The second experiment combined attention-backward matrix gradients across
batch. Correctness passed, but 14 paired measurements produced 3.0645× (MAD
0.2834×), 3.6% slower than baseline; it was discarded.

The third experiment validated attention inputs once and skipped repeated
finite scans inside its internal GEMMs, with checks at intermediate boundaries.
Correctness passed, but 14 paired measurements produced 3.1943× (MAD 0.4033×),
8.0% slower than baseline and with high spread; it was discarded.

A Python cProfile diagnostic over 23 training steps recorded 1,620 calls to
`_flat_numeric_array` (about 68 per step). The profiler distorts wall time, so
this count is diagnostic only. Skipping duplicate Python scans for buffers
validated by C passed correctness but measured 3.2544× (MAD 0.3612×), 10.0%
slower than baseline, so it was discarded.

Function instrumentation (diagnostic only) showed that the fixed attention
forward path issues 48 native matrix calls per step. The 12 Q/K/V projections
and 4 output projections can be combined across batch; the 32 per-head
attention products remain unchanged. The helper `attention_qkv_index` is
already inlined in the normal optimized object.

Combining batch rows for the Q/K/V and output projections passed correctness,
but produced 3.0771× (MAD 0.4268×), only 0.5% slower than the 3.0627× control;
the effect was indistinguishable from noise, so it was discarded.

Packing Q, K and V into one wide projection GEMM passed correctness and
measured 2.9178× (MAD 0.0932×), a 4.7% improvement over the 3.0627× control.
It remains below the 15% keep threshold and was discarded.

Compiling with `-march=native` passed correctness and measured 2.7877× (MAD
0.1586×), a 9.0% improvement, but did not clear the 15% keep threshold alone.
Combining it with fused QKV measured 2.9470× (MAD 0.2434×), only 3.8% better
than control and worse than native compilation alone; both candidates were
discarded.

Next hypothesis: fuse the four per-head attention-backward GEMMs into two
vectorized loops that jointly compute dV/dP and dQ/dK. Keep double precision,
causal masking and validation semantics unchanged; compare with the same
control and retain only a noise-aware win.

The fused backward implementation passed the full correctness suite and the
benchmark's AVX-512 correctness comparison, but 14 paired measurements gave
3.0192× (MAD 0.3019×), only 1.4% better than control and within noise. It was
discarded.

An initial AVX-512 K-loop unroll run appeared 8.6% faster, but host timing had
shifted. Bracketing the candidate with fresh controls produced a 3.0082×
control and a 3.0023× candidate (MAD 0.1711×), only 0.2% faster; the apparent
gain disappeared, so the candidate was discarded.

The AVX-512 16×8 microkernel passed correctness but measured 3.4997× (MAD
0.5625×) against the fresh 3.0082× control, a 16.3% regression; it was
discarded.

A wrapper-level diagnostic over correctness plus one train step identified
`matmul` on a transposed-left 256×256 by 256×64 shape as a high-cost call
(about 2.45 ms per call in the instrumented run). That timing includes Python
conversion and wrapper overhead and is directional, not a benchmark result.
A direct transpose-aware AVX-512 kernel avoided packing that left operand but
measured 3.0045× (MAD 0.2378×) versus 3.0082× control, just 0.1% faster; it was
discarded.

A cold C-level profile initially suggested packing took 6.15 ms versus 1.11 ms
of GEMM for 256×256 by 256×64 `matmul_ex`; a warmed profile corrected that
conclusion. Across correctness, two warmups and seven measured steps, the
instrumented per-step estimate for that shape was 0.320 ms packing and 0.610 ms
GEMM. All captured GEMM phases together were about 2.97 ms per step; this is
diagnostic only, not a benchmark result.

Both 32×32 blocked transpose loop orders passed correctness but failed to
improve the full workload: the source-contiguous order measured 3.0145× and
the destination-contiguous order 3.0580× against 3.0082× control. The
destination-contiguous loop was much faster in an isolated 256×256 transpose
microbenchmark, but that gain did not transfer to the full training step.
Both variants were discarded.

The warmed wrapper-level diagnostic (correctness, two warmups, seven measured
steps) attributed about 2.08 ms/step to attention backward, 1.69 ms to
attention forward, 1.39 ms to softmax-cross-entropy forward, and 2.01 ms to
`_flat_numeric_array` calls. These totals overlap and include wrapper timing
overhead; they guide target selection only.

Skipping `log(probability)` for exact-zero targets preserved soft-target
behavior and passed correctness, but fresh paired runs measured 2.8312× (MAD
0.0719×) against 2.8303× control—no measurable step-level improvement. It was
discarded.

A thread-local Adam bias-correction cache experiment could not load its
temporary native library because the runtime lacked the emitted TLS ABI; the
candidate was reverted, and the clean baseline passes the full suite.

The user chose to keep the CPU path strictly in built-in C, without optional
BLAS. A warmed C-API diagnostic attributed about 1.22 ms/step to direct
`matmul_ex` calls, 1.19 ms to attention backward, 0.85 ms to
softmax-cross-entropy forward, 0.71 ms to attention forward, and 0.63 ms to
`matmul_bias`. These instrumented times are directional and vary with host
load; they identify targets, not benchmark outcomes.

Three additional C-only candidates passed correctness but were not retained:
reciprocal Adam reduced its kernel divisions and measured 4.5% faster over 28
pairs, below the 15% keep threshold; AVX2/AVX-512 ReLU measured 1.8% faster;
and checked vector bias addition measured 0.8% slower. The AVX-512
range-reduced exponential passed a dense accuracy/underflow check (maximum
relative error 3.2e-13), and improved its isolated softmax call, but only
improved the full paired ratio by 1.0% over 28 pairs; it was also discarded.

A warmed C-API shape profile found that transposed-left
`matmul_ex(256,256,64)` accounts for about 1.12 ms per step across two calls;
`matmul_bias(256,64,256, transpose_right=1)` accounts for about 0.41 ms across
two calls. This is diagnostic-only and host-sensitive, but it prioritizes the
transpose/packing path for the next experiment.

Two 16×16 blocked-transpose variants passed the full suite but were discarded.
The destination-contiguous version was 1.2% slower by ratio over 14 pairs.
The source-contiguous version's ratio looked 2.9% better, but U-Ray itself was
4.7% slower; the apparent change came from slower PyTorch samples.

The dedicated AVX-512/AVX2 transposed-left kernel passed correctness and
removed the 512 KiB packing allocation for the dominant 256×256 operand, but
U-Ray wall time was 6.5% slower over 14 paired samples. A small 64×64
specialization was 0.7% slower. Consolidating nine attention-backward scratch
allocations into one block passed tests but did not measurably change U-Ray.

Temporary profiling attributed about 0.51 ms/step to per-head attention
gradients, 0.33 ms to Q/K/V projection gradients and 0.12 ms to output
projection gradients. Inside the per-head phase, softmax-gradient rows took
about 0.143 ms, head-context copies 0.023 ms and weight-gradient accumulation
0.056 ms. These instrumented CPU-clock values are directional, not benchmark
results. AVX-512 softmax-gradient vectorization passed correctness but showed
no paired-ratio gain.

AVX2 4×4 transpose packing was 2.98× faster for an isolated 256×256 copy and
4.63× for 256×64, but the all-shapes implementation made U-Ray 6.0% slower.
The large-only variant was also 3.3% slower; apparent ratio gains came from
slower PyTorch samples. Both runtime candidates were discarded. A regression
test for transposed-left, transposed-right and combined transpose with
non-multiple dimensions remains.

Reusable attention GEMM pack scratch did not improve end-to-end time. Replacing
`calloc` with `malloc` for fully overwritten attention temporaries passed the
full suite with `MALLOC_PERTURB_=165`, but over 28 pairs the ratio changed only
2.4% and U-Ray time 1.9%, both within noise; it was discarded.

Adding sparse-label `cross_entropy_indices` is the first candidate this cycle
that cleared the 15% keep threshold. It passed native/Python parity tests,
invalid-label tests and a direct `.ur` CLI run.

After that change, temporary API-level timings show multi-head attention
forward/backward at about 1.33/1.66 ms per call, dense `matmul` about 1.55 ms
per step and `matmul_bias` about 0.89 ms per step; sparse cross-entropy
forward/backward totals about 0.97 ms. These include warmups and Python wrapper
time and are diagnostic only. The largest individual dense shape is
`(256×256)ᵀ × (256×64)` at about 0.71 ms/call, twice per step.

An instrumented C profile of 14 calls for that shape measured about 0.011 ms
per finite-check, 0.153 ms to pack the transposed operand and 0.123 ms for GEMM
compute. The pack phase is the largest component, but prior direct-GEMM and
AVX2-packing candidates did not improve full-step time. Next, test a different
shape-specific fused path against the 2.2209× sparse-label reference, and keep
it only if U-Ray wall time improves beyond noise. No third-party dependencies
or precision changes were introduced.

## Follow-up experiments after the sparse-label checkpoint

These temporary candidates were tested and reverted because none cleared the
15% noise-aware keep threshold:

- A direct AVX-512 kernel for `(256×256)ᵀ × (256×64)` passed correctness, but
  U-Ray median time was 2.4% slower across 14 samples. The apparent ratio
  improvement came with PyTorch running about 10.5% slower.
- Reusing Adam's mutated native buffer wrappers produced no repeatable ratio
  gain across 63 samples; U-Ray itself was 1.5% slower.
- Replacing two vector bias-correction divisions with reciprocal multiplies
  changed the ratio by about 1.1% across 42 samples, below the keep threshold.
- Skipping duplicate Python finite scans for C-validated inputs changed the
  ratio by about 5.5% in a 32-per-path interleaved test, but U-Ray time changed
  by less than 1%; the result did not clear the threshold.
- Combining linear backward into one C call produced effectively identical
  same-process ratios (2.2615× control, 2.2600× fused; 32 samples each).

No runtime code from the five earlier small-kernel attempts was retained.
Their current-run controls varied from 2.26× to 2.39×; the 2.2209× reference
was the last accepted checkpoint before the newer no-materialization change
below, which now measures 2.020× in matched runs.

A local, uncommitted FP32-GEMM prototype now converts double buffers for each
call and can be toggled internally; it is not a CLI backend and does not change
the default. The 64-feature GPT workload showed only about 1% lower U-Ray
median with FP32 GEMM, inside timing noise. On a larger 128-feature block,
FP32 GEMM was 4.7% slower (17.034 ms vs. 16.276 ms across 21 samples each).
Correctness stayed within the existing tolerance (largest observed logits
error 5.72e-6; gradient error 1.19e-7), but the timing result does not justify
exposing or committing this conversion-based path.

An internal fused causal-attention forward path also passed correctness, but
did not produce a stable full-step win: a 21-sample run showed a 5.4% nominal
gain on the 64-feature block, while a repeated run on the same block showed
0.4%; the 128-feature block showed about 1%. It remains off by default and is
not a kept optimization.

## Kept: avoid materializing native attention input

Profiling found that `GradTensor.multihead_attention` read `self.data` before
checking for the native backend. That eagerly converted a contiguous native
buffer to nested Python lists, even though the native branch passed the raw
buffer instead. Moving the read below the native early return preserves the
Python/NumPy fallback and avoids this conversion for native execution.

Matched 21-sample groups passed the benchmark's logits/gradient checks and
reduced U-Ray median time from 10.262 ms to 9.154 ms (ratio 2.261× to 2.020×)
on the 64-feature workload. On the 128-feature workload, time fell from
16.950 ms to 15.458 ms (ratio 2.768× to 2.584×). This simple behavior-preserving
change is kept because the improvement repeated across both workload sizes and
exceeded their timing spread. The 1.00× goal remains unmet.

The FP32 and fused-attention prototypes remain local, uncommitted, and off by
default; neither is exposed as a CLI backend. Next, re-profile the accepted
native-buffer path and target the remaining Python-to-C data movement without
changing the benchmark workload or numeric precision.

## Kept: native-buffer autograd matmul

Generic `GradTensor.matmul` also materialized both operands through `.data`,
then returned through nested Python lists even when the native backend was
active. The native path now keeps matrix and mixed vector/matrix operands in
contiguous buffers for both forward and backward. The Python/NumPy path and
vector-dot fallback are unchanged. Tests cover matrix×matrix, matrix×vector,
and vector×matrix outputs, gradients, and buffer preservation.

For a 64×128 @ 128×256 matmul followed by sum/backward, the matched 21-sample
median fell from 8.642 ms to 3.607 ms (58.3% faster). On the fixed GPT workload,
the same-session comparison moved from 9.797 ms / 2.164× to 9.453 ms / 2.051×;
logits and gradients remained within benchmark tolerance. Absolute ratios vary
with this single-core host; at that point, the earlier 2.020× matched result
remained the best recorded reference. The later direct-pointer comparison below
supersedes it. The 1.00× target remains unmet.

Next, profile the remaining GPT step, especially optimizer wrappers and
attention backward, and keep numeric precision and benchmark inputs fixed.

## Kept: preserve attention gradients as native buffers

The C attention backward kernel already produced contiguous arrays for all
parameter gradients, but the Python wrapper converted the four weight and four
bias gradients into nested lists before returning them to autograd. When the
caller requests native buffers, the wrapper now returns those arrays directly
as `NativeTensorBuffer` objects. This avoids converting the arrays to Python
objects and flattening them again inside Adam; Python/NumPy callers retain the
existing nested-list behavior.

In a matched 21-sample A/B on the fixed GPT workload, U-Ray median time fell
from 10.305 ms to 8.345 ms (19.0%); the paired ratio fell from 2.211× to
1.830×. The benchmark's logits and gradient comparisons stayed within
tolerance, and the fast suite passed. The 1.00× target is still unmet.

## Kept: pass native array addresses without ctypes view objects

`_array_pointer` previously built a temporary ctypes array view and cast it for
every native call. For `array.array` buffers whose element size matches the
requested C type, it now passes the address returned by `buffer_info()` and
keeps the array itself alive through the call; other buffer types retain the
old checked path.

Matched 21-sample GPT groups reduced U-Ray median time from 8.152 ms to
7.298 ms (10.5%); the paired ratio fell from 1.794× to 1.641×. Correctness
checks remained within tolerance, and the fast suite passed. This is the best
recorded fixed-workload ratio so far, but it remains above the 1.00× goal.

## Rejected after controlled profiling

- Returning LayerNorm parameter gradients as buffers changed the paired ratio
  only from 1.759× to 1.734× across 30 samples per mode, within run variance.
- Skipping the Python finite scan for sparse cross-entropy buffers did not help:
  the checked path measured 1.702× versus 1.728× for the skip path.
- A no-pack transposed-left matmul remained correct but was slower: 10.365 ms
  and 2.312× versus 8.357 ms and 1.865× for the existing packed kernel.

These candidates were discarded; finite checks and the packed transpose path
remain unchanged. Next, profile linear backward and optimizer costs again from
the 1.641× reference, keeping the GPT workload and double precision fixed.

## Kept: fold Adam bias correction into scalar coefficients

The native Adam loop previously divided every element by both bias-correction
factors, then divided again for the update. The scaled kernel computes
`lr * sqrt(correction2) / correction1` and `epsilon * sqrt(correction2)` once
per tensor, preserving Adam's bias-corrected denominator while removing the
two per-element correction divisions. The prior kernel remains available as a
reference path.

In a matched 21-sample GPT A/B, the standard kernel measured 7.725 ms and
2.072×; the scaled kernel measured 6.919 ms and 1.822× (10.4% lower U-Ray
median). Logits/gradients stayed within benchmark tolerance. Across 100 Adam
updates, parameter and moment differences stayed below 9e-16, and the fast
suite passed. The paired ratio still exceeds the 1.00× target; next, focus on
the remaining `linear.backward` calls.

## Rejected: combine dense backward into one C entry point

Combining the existing `dX`, `dW`, and `db` calculations into one wrapper
preserved gradient correctness but did not produce a reliable performance win.
Across 21 samples per mode, U-Ray median time changed from 6.745 ms to 6.683 ms;
the paired ratio changed from 1.771× to 1.796×. The candidate was discarded.
The updated profile points next to attention backward.

## Rejected: specialized rank-3 batch flatten

A row-loop implementation looked faster in an initial grouped benchmark, but a
50-pair U-Ray-only comparison did not confirm it: the current recursive path
measured 7.555 ms median and the manual path 7.619 ms. The existing validated
flatten implementation remains unchanged.

## Rejected: pretranspose attention weights once

Reusing pretransposed projection weights reduced U-Ray median time in one
30-sample run, but the paired ratio was effectively unchanged (1.768× versus
1.770×). The path was removed; next work should target repeated validation and
intermediate traffic inside the attention backward kernel itself.

## Rejected: aggregate attention projections across the batch

Combining batch rows reduced GEMM calls in both attention forward and backward,
but did not improve the paired ratio: backward measured 1.843× versus 1.841×,
and forward 1.893× versus 1.894× across 30 samples per mode. Both variants
passed the Python gradient comparison and benchmark tolerance; the changes were
removed. Continue profiling attention-kernel intermediate traffic and
validation rather than only reducing call count.

## Rejected: cache finite checks in attention backward

The prototype validated external buffers once and checked intermediate buffers
before reuse. It matched Python gradients and rejected a non-finite context.
Across 30 samples per mode, the paired ratio shifted only from 1.704× to 1.700×,
while U-Ray median time regressed from 7.449 ms to 7.557 ms. The change was
removed as noise-level at best; the next candidate should reduce actual
attention compute or data movement, not just validation scans.

## Rejected: fuse Q/K/V projections into one GEMM

Packing the three projection matrices and running one wider GEMM preserved the
benchmark's logits and gradient tolerances, but was slower on the GPT workload.
Across 30 samples per mode, U-Ray median time increased from 7.371 ms to
8.307 ms and the paired ratio worsened from 1.727× to 1.863×. The prototype was
removed; this shape does not benefit from the extra packing and wider output.

## Profiling: segment the measured GPT step

With parameter resets excluded (as they are in the benchmark's timed region),
30 phase-timed steps measured medians of 3.143 ms forward, 3.947 ms backward,
and 0.540 ms Adam. A backward-only profile highlighted the attention backward
wrapper, native matmul calls, and Python finite checks; profiler time is
distorted and is used only to choose candidates, not as a speed claim.

## Rejected: skip duplicate Python finite scans before C kernels

The C kernels still validate every input, so the prototype skipped only the
Python-side pre-scan for native buffers before add, row reduction, matmul, and
linear. Non-finite tests still raised correctly. A 30-sample run appeared
faster, but the 50-sample confirmation reversed: U-Ray median was 7.593 ms
versus 7.302 ms and the paired ratio 1.885× versus 1.871×. The change was
removed; there is no reliable speedup.

## Rejected: pretranspose reusable projection weights in backward

The C-stage profile measured about 0.854 ms per step in per-head attention,
0.463 ms in Q/K/V projection backward, and 0.113 ms in output projection
backward; GEMMs accounted for about 0.803 ms of the attention kernel. Prepacking
the four projection weights once per backward call preserved correctness but
regressed in a 50-sample comparison: U-Ray median was 7.857 ms versus 7.168 ms
and the paired ratio was 1.865× versus 1.727×. The extra copy/allocation path
was removed.

## Kept: AVX-512 per-head attention GEMM

An 8-row by 8-column AVX-512 FMA kernel now handles the three per-head GEMMs
whose output width is the head dimension. It reads transposed left operands
directly instead of allocating a packed copy. The path is enabled for supported
AVX-512 shapes; other shapes and CPUs retain the general kernel.

In a 50-sample GPT A/B, U-Ray median time fell from 7.588 ms to 7.028 ms
(7.4%), and the paired ratio improved from 1.872× to 1.799× (3.9%). Logits and
gradients stayed within tolerance. The fast suite passed 137 tests (one skipped)
and all 47 CLI checks.

### Shape guardrails

The 8×8 AVX-512 kernel was checked on more head widths (batch 4, sequence 64,
four heads, 50 samples per mode). Width 8 improved the paired ratio from
1.489× to 1.453×; width 24 improved it from 2.171× to 2.023×. Width 32
regressed in the first run, so it now uses the general GEMM; the follow-up
flag-on/flag-off comparison was within noise. Dispatch is limited to AVX-512,
sequence length at least 8, and head widths 8, 16, or 24. Other widths and
AVX2/scalar CPUs use the general path.

## Rejected: fused attention forward

The built-in fused softmax/context path passed benchmark correctness checks but
was slower: at sequence 64 the paired ratio rose from 1.776× to 1.908×; at
sequence 128 it rose from 2.262× to 2.297×. The path remains disabled.

## Rejected: native float32 GEMM for GPT step

The native float32 path stayed within benchmark tolerance, but did not improve
the paired ratio: sequence 64 changed from 1.852× to 1.869× and sequence 128
from 2.304× to 2.475×. It remains disabled; the standard double-precision path
is retained.

## Profile: current backward costs

On 50 fixed GPT steps, phase medians were 3.240 ms forward, 3.884 ms backward,
0.533 ms Adam, and 0.019 ms gradient setup. Temporary C timers split the
attention backward call into 0.176 ms allocation/zeroing, 0.104 ms output
projection gradients, 0.830 ms per-head attention, and 0.349 ms Q/K/V projection
gradients. The timers were removed after profiling.

## Rejected: uninitialized attention scratch

Scratch arrays were verified as fully written before use, but replacing
`calloc` with `malloc` did not beat the paired benchmark: with 25 samples per
mode, the ratio changed from 1.786× to 1.811×. The allocator change and its
temporary switch were removed; `calloc` remains.

## Kept: direct AVX-512 GEMM for transposed left operands

For `transpose_a` with an untransposed right operand, AVX-512 now reads the
left matrix in its original layout and skips the temporary packing copy.
Other CPUs and transpose combinations keep the existing pack-and-GEMM path.
Partial rows and columns use scalar tails and are covered by a 11×13 by 13×19
correctness test.

In a 50-sample full GPT A/B, median U-Ray time fell from 7.503 ms to 7.273 ms
and the paired ratio improved from 1.920× to 1.869× (2.7%). Three 25-sample
GEMM microbenchmarks showed paired-ratio gains of 7–18% across the measured
transposed-left shapes. The current default path then passed a separate
50-sample run at 1.873× with logits and gradients within tolerance.

## Benchmark correction: match arithmetic precision

The earlier GPT ratios above used U-Ray double precision against PyTorch
float32. Those absolute ratios are not valid same-precision performance
comparisons; the within-run U-Ray A/B change remains useful only as a relative
kernel experiment. The benchmark now defaults to PyTorch float64, matching
U-Ray's current Python-float/native-double arithmetic, and exposes float32 only
as a clearly warned, precision-mismatched diagnostic.

On the fixed GPT workload, a 100-sample matched-precision run measured U-Ray
7.732 ms, PyTorch 5.706 ms, and paired ratio 1.347× (ratio MAD 0.123×). Two
separate 50-sample runs measured 1.439× and 1.328×, so host/runtime variance is
still material. Correctness errors were at most 9.8e-15 for logits and 1.7e-16
for gradients.

A 50-step native profile attributed about 1.285 ms/step to `matmul`, 1.200 ms
to attention backward, 0.826 ms to attention forward, and 0.728 ms to
`matmul_bias`. The largest measured dense shapes were the FFN affine product
(256×64 by 64×256, 0.550 ms/step including wrapper/packing) and its two backward
products (0.534 and 0.437 ms/step). Next optimization should target these
large shape paths; ratio claims will use the matched-precision harness.

The attempted fast path that skipped the second finite-input scan was rejected:
over 100 paired native training steps, it measured 7.330 ms versus 7.471 ms
with strict checks, but the paired ratio was 0.981 with 0.046 MAD. The apparent
1.9% gain is smaller than the noise, so the trusted path was removed and strict
validation remains enabled.

## Kept: AVX-512 softmax, reductions, and GEMM unrolling

Added an AVX-512 range-reduced polynomial `exp` for indexed cross-entropy and
the normal causal-attention softmax, with scalar fallback on unsupported CPUs.
Correctness checks against PyTorch remained within 1.1e-14 for logits and
1.8e-16 for gradients.
The measured native cross-entropy wrapper fell from 0.628 ms to 0.302–0.372
ms per GPT step; attention forward fell from 0.826 ms to about 0.53 ms.

Row-sum reductions now accumulate eight adjacent features at once on AVX-512;
the wrapper profile dropped from 0.226 ms to 0.097 ms per step. Four-way
compiler unrolling was kept in the AVX-512 GEMM and attention-head inner loops.
With these changes, two 100-sample matched-precision runs measured paired
ratios of 1.193× and 1.199× (MAD 0.095× and 0.064×), versus the prior
1.347× baseline. The target ≤1.00× is still unmet. Full fast tests passed:
137 tests (one skipped) and 47 CLI checks.

This runner exposes only one CPU thread, so parallel GEMM is not a viable local
experiment here. The next large targets are general GEMM and attention backward;
the optional fused-attention path was rechecked but measured 1.287× and remains
off by default.

An AVX-512 elementwise softmax-backward candidate was also removed: its two
100-sample runs (1.178× and 1.220×) averaged to the same ~1.20× level as the
previous build, so the result did not justify the extra path. The retained
changes are the forward softmax, row-sum reduction, and four-way GEMM unrolling.

## Steady-state benchmark: preloaded batch

The fixed embeddings and labels are now converted to backend-native buffers
before the timed loop for both frameworks; their preparation time is reported
separately. This avoids charging each train step for repeatedly converting the
same dataset batch from nested Python lists. It changes the measurement scope,
so the earlier 1.347× number is not directly comparable to this steady-state
baseline.

With unroll 4 restored, two 200-sample matched-precision runs measured paired
ratios 1.072× and 1.094×. The longer run had U-Ray 5.287 ms, PyTorch 4.948 ms,
and ratio MAD 0.059×. Preparation took 0.787 ms for U-Ray and 0.860 ms for
PyTorch in that run.

AVX-512 ReLU forward/backward and indexed cross-entropy backward kernels were
added with scalar fallbacks; tests now exercise vector blocks plus tail values.
Three 500-sample runs after these changes measured 1.012×, 0.970×, and 1.043×.
One run reached parity, but results are too variable to claim a stable ≤1.00×
ratio. Logits and gradients remain within 1.1e-14 and 1.8e-16 respectively.
The next work should reduce native GEMM and attention-backward cost without
moving batch preparation back into the timed step.

A final 1,000-sample run before the Adam batching experiment measured U-Ray
4.853 ms, PyTorch 4.789 ms, paired ratio 1.0105× (MAD 0.0406×). This is close
to parity, but does not establish a stable ≤1.00× result.

Attention experiments that were not retained: merging batch rows into larger
GEMMs measured 1.187×/1.224×; caching transposed weights measured
1.025×/1.137×; bypassing repeated finite-input scans measured 1.169×/1.163×;
and a vectorized bias epilogue measured 1.030×/1.243×. The current attention
scratch buffers use uninitialized allocation only where each buffer is fully
written before any read; gradient accumulators remain explicitly zeroed.

Batching the per-parameter Adam calls was rejected. The candidate passed an
equivalence test but its 250-pair run measured 1.015× (MAD 0.045×); the
individual-update control measured 1.005× (MAD 0.053×). A shorter candidate
run varied from 1.118× to 1.141×, while the control varied substantially with
host conditions. No defensible end-to-end win was measured, so the extra C,
ctypes and autograd paths were removed.

After that rollback, a 1,000-pair run measured U-Ray 5.645 ms, PyTorch 4.922 ms,
and ratio 1.124× (MAD 0.073×). A nearby 250-pair control had measured 1.005×;
the spread between runs is too large to claim stable parity on this host. The
latest run still passed the matched-float64 correctness checks (maximum logits
error 1.02e-14; input/parameter-gradient error 1.8e-16). The ≤1.00× goal is
not met reliably.

AVX-512 vectorization of the indexed cross-entropy row maximum was tested next.
Correctness, including rejection of NaN and infinities, passed. A 350-pair
candidate run measured 1.224×; a 700-pair run measured 0.985× versus a fresh
700-pair scalar control at 0.993×. Despite the candidate's 2.8% lower U-Ray
median time in that latter run, the paired-ratio improvement was only about
0.8% and the shorter run reversed direction. This is below the keep threshold
and too variable to establish stable parity, so the candidate was discarded.

The AVX-512 GEMM tile was then changed from 8×16 to 8×8 to test register
pressure. Matrix, transpose, and linear/autograd correctness tests passed, but
two 700-pair runs measured 1.091× and 1.312×, versus a nearby 8×16 control at
0.993×. The candidate was reverted; the current 8×16 kernel remains the
validated implementation.

After restoring 8×16, a 1,000-pair baseline run measured U-Ray 6.354 ms,
PyTorch 5.179 ms, and ratio 1.209× (MAD 0.113×), versus the earlier 700-pair
8×16 control at 0.993×. This runner is restricted to one CPU with a 100% quota
and does not expose frequency telemetry. The repeated large swings across
unchanged code mean this result is not a reliable speed regression; keep future
decisions based on bracketed same-session controls, not isolated absolute ratios.

The transposed-right GEMM experiment used AVX-512 dot products across the
reduction dimension to avoid packing weights. Its correctness test passed, and a
700-pair candidate run passed benchmark tolerances, but measured 1.279× (U-Ray
6.502 ms). After reverting it to packed GEMM, a fresh 700-pair control measured
1.002× (U-Ray 4.917 ms). The direct path was substantially slower and has been
removed; the validated packed-transpose implementation remains.

Post-rollback wrapper profiling over 40 measured steps plus eight warmups found
attention backward at a 1.130 ms median call time, attention forward at 0.562
ms, and transposed-right `matmul_bias(256,64,256)` at 0.282 ms per call (two
calls per step). These include Python wrapper time and are diagnostic only.
A separate 700-pair C-level comparison at that shape measured 0.172 ms with
transposition/packing and 0.162 ms with prepacked weights, with identical
outputs. Packing itself costs only about 10 μs here; the direct kernel's lost
compute efficiency explains why removing the pack did not help. The next target
is actual attention-backward computation, not more transpose-packing variants.

## Kept: skip masked causal attention-backward products

For causal attention, the probability matrix is lower triangular. The
transposed-left products for `dV` and `dK` therefore need only inner positions
from the output row onward. A guarded AVX-512 head-GEMM path now skips the
structurally zero upper triangle for those two products; noncausal inputs,
unsupported shapes, and CPUs without AVX-512 retain the existing implementation.
The new 16-token native/Python comparison passed for outputs, input gradients,
and all attention parameter gradients.

Two 700-pair matched-float64 GPT runs measured paired ratios **0.999×**
(U-Ray 5.059 ms, PyTorch 5.072 ms; ratio MAD 0.044×) and **0.994×**
(U-Ray 4.948 ms, PyTorch 4.987 ms; ratio MAD 0.038×). The nearest 700-pair
packed-kernel control measured 1.002×. Both candidate runs met the ≤1.00×
threshold, with maximum logits error 1.02e-14 and gradient error 1.8e-16. The
fast suite passed 138 tests (one skipped) and all 47 CLI checks. This is a
verified parity result for the frozen single-thread GPT workload; it does not
establish that U-Ray is faster on every workload or CPU.

## Generalization check: model sizes and generic attention fallback

The same matched-float64 harness was run at additional sizes:

- Mini (B4/S32/D32/H4/FF128/V128): paired ratios **0.785×** at 120 pairs
  and **0.738×** at 300 pairs; correctness passed at ≤7.11e-15 logits and
  3.89e-16 gradient error.
- Longer sequence (B2/S128/D64/H4/FF256/V256): **1.193×** at 120 pairs and
  **1.224×** at 300 pairs. Forcing the generic attention GEMM path measured
  **1.207×** at 300 pairs. The current causal specialization therefore does
  not bring this longer configuration to parity.
- Wider block (B2/S64/D128/H8/FF512/V512): **1.139×** at 120 pairs and
  **1.118×** at 300 pairs.
- Disabling the specialized attention head kernel on the default B4/S64/D64
  workload measured **0.999×** at 120 pairs.

All these runs passed matched-float64 logits and gradient tolerances. The
generic-kernel switch is only a fallback-path check on the same AVX-512 host;
it is not an AVX2-only or scalar-CPU hardware measurement. This runner provides
one CPU with a 100% quota, so testing other ISA hardware remains unavailable.
The ≤1.00× result is currently supported for the mini and fixed default GPT
workloads, not for longer or wider models.

## Cross-workload CPU comparison with PyTorch

Added `benchmarks/benchmark_torch_kernels.py` for matched-float64 GEMM and
Conv2D forward/backward steps. Inputs stay outside the timer; native/PyTorch
order is interleaved; outputs, loss, and gradients are checked before timing.
This is a numerical-kernel comparison, not full CNN/MLP training.

The first run exposed Python elementwise multiply/gradient handling as a large
overhead: 10.013× and 21.676× U-Ray/PyTorch for the two GEMMs, and 32.526× for
single-channel MNIST Conv2D. Added built-in C multiply/scale kernels, kept
same-shaped autograd intermediates in native buffers, and made native Conv2D
forward/backward preserve buffers rather than repeatedly unpacking nested lists.
On 100 interleaved pairs after these changes:

- GEMM fwd+bwd, 64×128×64: **1.343×** (U-Ray 0.222 ms, PyTorch 0.165 ms).
- GEMM fwd+bwd, 256×64×256: **1.512×** (1.141 ms vs 0.755 ms).
- Conv2D fwd+bwd, B4/Cin1/28×28/Cout8: **1.855×** (0.791 ms vs 0.427 ms).
- MNIST dense shapes, 128×784×64 and 128×64×10: **1.291×** and **1.774×**
  over 60 pairs.
- Larger multi-channel Conv2D, B16/Cin3/32×32/Cout16: **4.064×** over 60 pairs.

All tested outputs, losses, and gradients passed the float64 comparison.
An experimental direct-loop Conv2D branch regressed the small benchmark to
5.532× and was removed; the im2col/GEMM path remains. The current result is
substantial progress over the generic Python fallback, but still does not meet
parity on these dense/Conv2D cases. It also does not establish parity for every
task, model shape, CPU, or GPU.

Follow-up profiling found that the AVX-512 GEMM handled a 27-column Conv2D
backward product as 16 vectorized columns plus 11 scalar columns. Added an
8-column vectorized tail, leaving only the final 3 columns scalar, and added a
27-column correctness regression test. An isolated C-kernel A/B measured
GEMM 16384×16×27 at 1.529 ms before and 0.611 ms after (0.399×); the n=19
control was effectively unchanged (0.984×). For full native Conv2D forward +
backward, 10 alternating blocks measured medians of 10.131 ms before and
7.529 ms after (0.735×); output and all gradients matched within 4.9e-15.

A separate end-to-end autograd A/B used complete source copies, four alternating
rounds, and 300 timed pairs per round. Large multi-channel Conv2D had a median
U-Ray/PyTorch ratio of 4.276× before and 3.565× after; the paired U-Ray
runtime median fell from 15.447 ms to 12.817 ms; candidate/baseline was 0.829×,
or about 17% lower runtime. All outputs,
losses, and gradients matched in every run. The fast suite passed (139 tests,
47 CLI checks). This establishes a repeatable win for this Conv2D shape on the
single-CPU AVX-512 runner, not parity across other workloads or hardware.

Two subsequent layout changes targeted the next profiled costs. A tiled
NCHW-gradient gather reduced the paired end-to-end U-Ray median from 13.132 ms
to 12.165 ms (0.925×); a tiled row-major-to-NCHW output write then reduced it
from 12.228 ms to 11.117 ms (0.912×). In that final A/B, the median
U-Ray/PyTorch ratio improved from 3.282× to 3.019×. Each A/B used four
alternating rounds with 300 timed pairs per round, and all outputs, losses, and
gradients matched.
The fast suite again passed (139 tests, 47 CLI checks). A separate 16×8
weight-gradient GEMM prototype showed only a 4.6% isolated-kernel gain, so it
was not retained without a whole-step win.

A 3×3, stride-1, padding-1 im2col fast path now copies the nine contiguous
interior values per input channel and leaves border positions on the general
checked path. In four alternating A/B rounds, it reduced large multi-channel
Conv2D from 10.962 ms to 10.540 ms (0.961×) and MNIST-size Conv2D from 0.616 ms
to 0.578 ms (0.933×). Full outputs, loss, and gradients matched; a dedicated
test covers both interior and border windows. The fast suite passed (140 tests,
one skipped; 47 CLI checks). In this A/B, the median U-Ray/PyTorch ratio moved
from 3.022× to 2.883× for the large shape and from 1.687× to 1.618× for MNIST.

A matching interior fast path was added for 3×3 gradient scatter, with the
general boundary path preserved. Its paired A/B was effectively neutral on the
large shape (0.994× candidate/baseline) and 0.939× on MNIST-size Conv2D, about
6% faster. Outputs, loss, and gradients matched; the full fast suite passed.

Added an AVX-512 8-row × 24-column microkernel for GEMM widths 24–31. It reuses
each broadcast A value across three vector blocks and leaves only columns 24+
to the scalar tail. The tested dW GEMM improved by about 14% and dInput by 5%;
on full native Conv2D forward+backward the gain was 2.5%, and a four-round
autograd A/B measured 1.9% lower U-Ray runtime. Six additional matrix shapes
showed no regression, and the 27-column path remained numerically exact. Current
matched-float64 checks passed for large and MNIST-size Conv2D; broader parity is
still not achieved. A post-change standalone run measured U-Ray/PyTorch at 2.782×
for B16/Cin3/32×32/Cout16 and 1.807× for B4/Cin1/28×28/Cout8; these are
single-run workload ratios, not universal performance claims.

The AVX-512 softmax-cross-entropy path now finds each row maximum with SIMD
instead of a scalar class loop, retaining a checked scalar tail and the existing
non-AVX fallback. On 256 rows × 256 classes, a 12-round native C A/B reduced
forward time from 0.1731 ms to 0.0958 ms (0.553×); probabilities and loss were
bit-identical. A regression test confirms NaN and ±Inf are still rejected in
the tail. The fast suite passed (142 tests, one skipped; 47 CLI checks). Two
15-pair matched-float64 GPT-step runs after this change reported paired ratios
of 0.951× and 1.019×, so this host does not establish a stable end-to-end speed
gain despite the isolated cross-entropy win.

The AVX-512 scaled-Adam kernel now uses `rcp14` plus two Newton refinements for
normal finite denominators, falling back to exact vector division for
subnormal/non-finite denominators. Across 64, 4,096, 16,384, and 65,536 values,
isolated candidate/baseline ratios were 0.976×, 0.830×, 0.743×, and 0.741×;
maximum parameter delta was 3.5e-18. A dedicated subnormal-denominator test
passes. With the new Adam and cross-entropy kernels, a 31-pair matched-float64
GPT train-step run measured 0.980× U-Ray/PyTorch (MAD 0.048×), with logits and
gradients within 1.1e-14. This reaches parity on this single decoder-block
configuration, not across all models or machines.

Native `forward_layers` now fuses adjacent `Linear → ReLU` into one autograd
node. The linear output buffer is rectified in place; backward uses the
activated output as the ReLU mask. A Python-vs-native test checks outputs and
input/weight/bias gradients to 1e-10. On the larger GPT shape
(batch=4, sequence=128, embed=64, FFN=512, vocab=256), a four-run alternating
15-pair A/B moved the median paired ratio from 1.454× unfused to 1.335× fused
(about 8% better, with substantial run-to-run noise); a separate 31-pair fused
run measured 1.279×. Before attention fusion became the default, the default
shape measured 1.000× over 31 pairs (MAD 0.074×), with logits and gradients
within 1.8e-16. The fast suite passed (143 tests, one skipped; 47 CLI checks).

The fused AVX attention path is now the native default for double precision;
float32 GEMM automatically uses the compatible non-fused attention path. In a
four-run alternating 31-pair A/B on the larger GPT shape, paired ratio moved
from 1.378× to 1.334× (about 3.2%, with visible host noise). The current
default shape measured 0.971× over 31 pairs (U-Ray 4.928 ms, PyTorch 5.036 ms,
MAD 0.048×), with logits error 9.33e-15 and gradient error 1.39e-16. The
float32 fallback ran successfully; its smaller-shape ratio was 1.725×, so this
setting is a correctness/compatibility fallback, not a speed win.

Attention backward now reuses `grad_probabilities` as the in-place destination
for `grad_scores` after each row's softmax dot is computed, then reuses
`grad_context` as the projection input-gradient scratch after attention
backpropagation finishes. This removes two allocations (about 2.25 MiB at
batch=4, heads=4, sequence=128, features=64). A two-run-per-side 31-pair A/B
passed logits/gradient checks; median U-Ray step changed from 14.439 ms to
14.362 ms (about 0.5%, within run noise). Treat this as a peak-memory reduction,
not a measured speedup.

An instrumented GPT run (15 iterations plus warmup and correctness checks)
measured native attention backward at 4.57 ms/call and forward at 1.90
ms/call. A temporary combined Q/K/V projection GEMM was bit-identical but
1.22–2.05× slower across four matrix shapes, so it was rejected. A 31-pair
comparison of the specialized attention-head GEMM against the generic path
showed only about a 1% median advantage for the specialized path; retain the
current default and revisit only with a more targeted kernel.

The attention softmax backward now vectorizes the pointwise
`p * (dP - dot)` step with AVX-512 while retaining the existing AVX dot-product
and a scalar fallback. On an isolated 16-head-group × 128-token workload,
outputs were bit-identical; kernel time changed from 0.194 to 0.155 ms
non-causal and 0.178 to 0.157 ms causal (about 20% and 11% faster). Corrected
whole-step A/B runs remained noisy, so no end-to-end speedup is claimed.

An attempt to share the finite-input validation across the `dQ` and `dK`
attention GEMMs improved the isolated pair-kernel by 4–9%, with exact outputs,
but did not produce a reliable end-to-end win. The first long-GPT 100-pair A/B
looked 2.9% faster; expanded 100-pair checks on depth 24 and sequence 70 had
large host variation and contradictory results, including slower U-Ray wall
time. Since the candidate did not clear the 15% noise-aware keep threshold, it
was removed. The checked GEMM wrapper path remains in use.

## Kept: pack long transposed-left GEMMs with scalar row tails

The AVX-512 transposed-left GEMM computes rows in groups of eight, then falls
back to scalar code for the remaining rows. For `n >= 16`, `k >= 8192`, and at
least three tail rows (`m % 8 >= 3`), `uray_matmul_ex` now skips that direct
transpose kernel and uses its checked packing path before the regular GEMM.
Shapes without a sufficiently large tail keep the prior path: packing regressed
by 2.5–3.9× when `m` was divisible by eight, and packing at `k=4096` was 12.5%
slower for `m=27`.

For `m=27, k=16384, n=16`, an 80-pair C-kernel A/B moved from 6.253 to 2.899 ms
(0.462×), with outputs matching PyTorch. The full matched-float64
`16384x27x16` matrix forward/backward benchmark used 60 pairs per run and two
runs per side: median reported U-Ray/PyTorch ratio moved from 5.112× to 3.580×
(about 30% lower); both candidate runs passed output, loss, and gradient
checks. This is a measured gain for the large transpose-tail shape, not a
general GEMM or all-workload parity claim.

On the same one-logical-CPU host, a 100-pair default GPT step measured 0.912×
(U-Ray 5.671 ms, PyTorch 6.018 ms) with matched-float64 logits and gradients.
The latest cross-workload checks still measured 1.280× and 1.457× for the two
general GEMMs, 1.301× and 1.933× for MNIST dense shapes, 1.694× for small
Conv2D, and 2.596× for large multi-channel Conv2D. The fixed default GPT step
is currently below parity on this host; broader dense and Conv2D profiles
remain above 1.00×.

## Kept: vectorize the AVX-512 24–31-column masked tail

The AVX-512 8×24–31 GEMM previously handled columns 24 onward with scalar
loops. It now uses a masked AVX-512 load/FMA/store for those remaining columns,
while retaining the scalar row-tail and non-AVX fallbacks. This covers partial
widths 25 through 31 without reading or writing outside the row. Tests exercise
widths 25, 27, and 31.

On the large Conv2D GEMMs (`16×16384×27` for weight gradient and
`16384×16×27` for input gradient), isolated kernel times moved from 1.043 to
0.599 ms and 0.632 to 0.280 ms, respectively; full output comparisons passed.
For large Conv2D training (B16/Cin3/32×32/Cout16), two 60-pair A/B runs per
side measured median ratio 2.737× before and 2.324× after (15.1% lower), with
median U-Ray step time falling from 9.293 to 7.090 ms. On MNIST-sized Conv2D,
U-Ray wall time was effectively unchanged (0.605 to 0.602 ms), within noise.
These results support the large-shape dispatch on this AVX-512 CPU, not
universal parity. The fast suite passed 145 tests (one skipped) and 47 CLI
checks.

To isolate the two dominant QKV backward GEMM forms, a 31-pair interleaved
kernel benchmark measured transpose-A weight gradient 512×64×512 at 0.613 ms
U-Ray versus 0.751 ms PyTorch (paired ratio 1.130×, MAD 0.457×), so its
cross-framework result was too noisy to interpret. Transpose-B input gradient
64×512×512 measured 1.242 ms versus 0.586 ms (ratio 2.121×, MAD 0.077×),
making it the clearer kernel gap.

For transpose-B, direct AVX-512 4×4 and 4×6 dot-product kernels were tested
against the existing transpose-pack path. A first 4×4 run appeared 4.4% faster,
but a balanced four-way 31-pair rerun measured 4×4 at 1.040× and 4×6 at
1.024× the packed path; neither reproduced a win. Outputs differed from
PyTorch by at most 3.1e-16. Both direct kernels and their temporary dispatch
selector were removed. The final fast suite passed: 147 tests, one skipped,
47 CLI checks.

## Rejected: fuse the gradient for `x * x`

A fused self-multiply backward could theoretically replace two identical
elementwise products plus gradient accumulation with one scaled product. The
first 60-pair comparison looked about 8% faster in U-Ray wall time, below the
keep threshold; the longer 100-pair confirmation reversed, with median U-Ray
time 7.989 ms for the candidate versus 7.169 ms for baseline and substantial
host variation. The fused API and autograd branch were removed. The ordinary
self-multiply correctness test remains.

## Rejected: reorder and fuse large Conv2D gradient data movement

For B16/Cin3/32×32/Cout16, temporary C-only A/B variants tried a row-major
gradient loop order, a 32-position staging tile, and an 8-row dInput GEMM that
scattered each result tile immediately instead of materializing `grad_columns`.
None showed a repeatable whole-step improvement across 60-pair runs; candidate
wall times were often slower, and the fused scatter variant was effectively
neutral. These temporary variants were not retained. The AVX-512 masked-tail
GEMM remains the verified large-Conv2D improvement; further gains need a
different kernel/layout strategy and cleaner isolated measurements.

## Generalization check: approximately 1.05M-parameter GPT block

Added a larger matched-float64 check at B4/S128/D256/H8/FFN1024/V1024
(approximately 1,052,928 parameters), one CPU thread, PyTorch 2.15.0+cpu. A
21-pair run measured U-Ray 147.261 ms, PyTorch 69.897 ms, and paired ratio
2.087× (MAD 0.039×). Logits and all parameter/input gradients passed; maximum
absolute errors were 2.13e-14 for logits and 1.53e-16 for gradients.

Low-overhead method timing on the same shape found native `matmul` and
`matmul_bias` to be the dominant recorded wrappers: roughly 101.5 ms combined
per step, across six `matmul` and three `matmul_bias` calls. This includes
Python wrapper/conversion/validation work and is diagnostic, not isolated C
kernel time. Attention and Adam wrappers were materially smaller.

Three dense-kernel experiments were not retained: a j-major AVX-512 kernel
changed median paired ratio from 1.994× to 1.984× (about 0.5%, below noise);
a 4×32 AVX-512 tile measured 2.193× versus a 2.123× baseline; and
`-march=native` measured 2.019× versus 2.064× (about 2.2%, below noise).
The built-in float32 GEMM mode passed the harness tolerance but measured
2.579× against PyTorch float32 and showed larger errors (1e-5 logits,
1.04e-7 gradients), so it is not a speed path for this shape. The N=128 panel
candidate tested next is documented below; the earlier j-major, 4×32, and
`-march=native` candidates remain rejected.

## Kept: N=128 cache panel for large AVX-512 GEMM

Added a separate 8×16 AVX-512 microkernel schedule that processes a 128-column
N panel across row tiles before moving to the next panel. After shape-specific
A/B checks, dispatch is limited to AVX-512/FMA systems and
`M,K >= 128`, `N >= 1024`, `M % 8 == 0`, `N % 128 == 0`; all other shapes and
non-AVX-512 systems keep the existing paths. A 128×128×1024 identity-matmul
unit test checks the full output and exercises this dispatch.

On the 1.05M-parameter GPT workload, two 21-pair A/B runs per side measured
median paired ratio 2.176× before and 1.957× after (10.1% lower); every
candidate run was below both control ratios, and full logits/gradient checks
passed. After integration, another 21-pair matched-float64 run measured U-Ray
142.218 ms, PyTorch 75.575 ms, paired ratio 1.872× (MAD 0.084×), with logits
error 2.13e-14 and maximum gradient error 1.53e-16. This is a measured
large-GPT improvement on the AVX-512 host, not parity or a universal GEMM win.
The fast suite passed 146 tests (one skipped) and 47 CLI checks.

A shape A/B found that the raw GEMM panel was useful for 512×256×1024
(candidate/general paired ratio 0.544×) but not 512×1024×256 (0.987×), so the
dispatch was narrowed to N≥1024. After narrowing, a 21-pair matched-float64
GPT run measured ratio 1.749× (U-Ray 123.354 ms, PyTorch 70.648 ms), with logits
error 2.13e-14 and gradient error 1.53e-16. These are measured on the AVX-512
host, not a cross-hardware guarantee.

A two-round, 31-pair sweep of N-panel widths 64/128/256/512 on 512×256×1024
kept 128: the other widths measured 1.018×, 1.012×, and 1.066× versus 128,
respectively. Every variant returned the exact same output for the tested
inputs; no wider or narrower panel was retained.

Further 2×31-pair microkernel experiments were rejected: a 4×32 tile was
1.312× slower than 8×16 on 512×256×1024; changing K-loop unrolling from 4 to 2
was only 0.971× by median, below the noise threshold; and swapping the row and
column tile loop order measured 1.066× on 512×256×1024 and 1.005× on
256×512×1024. The 8×16 tile and i-before-j order remain selected.

A row-group sweep (8/16/32/64 rows, two rounds of 31 pairs) also retained 8:
the alternatives measured 1.009×, 1.051×, and 1.051× versus 8 rows on
512×256×1024, with exact outputs. Larger groups do not improve this cache
schedule on the measured host.

## Kept: N=128 cache panel for large transposed-A GEMM

Profiling the standalone 512×256×1024 and 512×1024×256 forward/backward cases
showed that transposed-A weight-gradient GEMMs were slower than forward calls.
Added a separate AVX-512 schedule that keeps a 128-column B panel across row
tiles without materializing A transpose. Dispatch is intentionally narrow:
effective `M,K >= 256`, `N >= 1024`, `M % 8 == 0`, `N % 128 == 0`, and AVX-512F
plus FMA. The prior transposed-A kernel remains for other shapes.

Two 31-pair interleaved C-API A/B runs measured candidate/baseline paired median
ratios of 0.930× for 256×512×1024 and 0.910× for 512×256×1024. The small
128×128×1024 case measured only 0.974× and is excluded by the dispatch guard;
1024×512×256 did not benefit and is likewise excluded. This is an isolated
transposed-A kernel comparison, not a PyTorch ratio.

After integration and narrowing the other GEMM dispatch, 21-pair full
forward/backward checks measured ratios of 2.301× for 512×256×1024 and 2.099×
for 512×1024×256; outputs, loss, and all gradients passed. These are
post-change workload measurements, not a paired before/after delta. The fast
suite passed 146 tests (one skipped) and 47 CLI checks.

## Native call-boundary profile

On the same one-logical-CPU x86_64 host, a 21-pair breakdown compared
`NativeBackend.matmul` on existing native buffers with `uray_matmul_ex` using
preallocated output. Median wrapper-minus-C differences were approximately
0.35 ms for forward 512×256×1024, 0.84 ms for input-gradient 512×1024×256, and
0.12 ms for weight-gradient 256×512×1024. The C API itself took 4.60, 5.69, and
6.22 ms respectively. Separate finite-check timings were 0.09–0.20 ms for the
two input arrays. These component medians are diagnostic, not an additive
accounting; they show that wrapper/allocation savings alone cannot close the
current GEMM gap. Keep input validation enabled.

## Batch-coalesced attention projections

Changed the C attention path to treat contiguous batch/sequence rows as one
matrix for Q/K/V projections, output projection, and the corresponding
backward projection/weight/bias gradients. This reduces repeated per-batch GEMM
calls while keeping the same dense operations. Full matched-float64 GPT
correctness against PyTorch passed; logits error was 2.13e-14, and the maximum
input/parameter gradient error was 2.08e-16.

A same-process 21-pair full train-step A/B measured 110.526 ms baseline versus
109.272 ms batched (paired ratio 0.983×, MAD 0.042×); the effect on the whole
step is below the observed noise. Direct 31-pair attention A/B measured forward
at 0.994× (MAD 0.051×) and backward at 0.920× (MAD 0.037×); output and input
gradient were exact between variants. Retain this modest backward-path gain,
but do not claim a broad speedup from the full-step result. The fast suite
passed 146 tests (one skipped) and 47 CLI checks.

## FFN weight-gradient kernel experiments

Investigated the remaining transposed-A GEMM used twice per GPT training step
for FFN1 and the language-model head (1024×512×256). A transposed-A unroll-2
variant measured 0.948× of unroll-4 locally (MAD 0.014×), but adjacent shapes
did not benefit, and a shape-gated full GPT-step A/B measured 0.999× (MAD
0.020×). It was not added to dispatch.

Other candidates on the dense 512×1024×256 path were also rejected: 4×32
standard GEMM was 1.157× slower than 8×16;
AVX2 was 2.267× slower; 64/128/256-column panels measured 1.024×/1.003×/0.995×
of the current kernel; and reversing the row/column loop order was 1.159×
slower. For the transposed-A target, 4×32 was 1.038× slower. Keep the existing
8×16 AVX-512 kernel for these targets; no transposed-A variant won on the complete
workload.

## Narrow 64-column panel for the D384 FFN projection

The D=384, FFN=1536 profile repeatedly uses an FFN2 GEMM with N=384. At
M=128/256, the existing 64-column panel measured 0.779×/0.788× of the generic
kernel; at M=64 it measured 0.813×. The 64-column width beat 128 and 256 on this
shape. Neighboring N=256/512 shapes and other K:N ratios did not benefit, so the
dispatch is intentionally limited to AVX-512, M>=128 (aligned to 8), K=1536,
N=384. The existing 128-column path remains unchanged for other large GEMMs.

With the integrated dispatch, a 41-pair GPT B=4/S=64 full-step A/B measured
118.976 ms baseline and 114.140 ms optimized (paired ratio 0.959×, MAD 0.033×).
Loss and post-Adam parameters matched exactly. The fast suite passed 147 tests
(one skipped) and 47 CLI checks.

The larger D=512/S=128 PyTorch run hit the container's 1.6 GiB cgroup memory
limit. A D384/B=4 PyTorch timing was also unusable (PyTorch median 3.674 s, MAD
3.486 s); do not infer a U-Ray/PyTorch speed ratio from it. Larger-model speed
claims remain open until a stable host run is available.

## Transposed-right GEMM without a temporary pack

Tested an AVX-512 4×4 dot-product kernel that consumes row-major transposed
weights directly instead of allocating and filling the temporary packed matrix.
For `matmul_bias` M=256, K=384, N=1536 it measured 0.929× of the packed path
(MAD 0.047×, max output delta 5.2e-18). A 41-pair full GPT-step A/B measured
0.989× (MAD 0.050×); loss matched and the maximum post-Adam parameter delta was
7.39e-13. The full-step effect was within noise, so this candidate was rejected.

## U-Ray versus PyTorch snapshot

The benchmark compares one CPU decoder-block + LM-head training step in matched
float64, including forward, cross-entropy, backward, and Adam; input preparation
is outside the timed interval.

For B=4, S=128, D=256, FFN=1024, vocab=1024, two separate 21-pair runs measured
U-Ray/PyTorch ratios of 1.553× (111.414/70.524 ms, MAD of ratio 0.068×) and
1.807× (133.805/71.897 ms, MAD 0.170×). Both correctness checks passed, but the
run-to-run spread is material; use the interval as an observed range, not a
stable speed estimate.

For B=1, S=64, D=384, FFN=1536, vocab=512, the latest 15-pair run measured
49.286/37.358 ms and ratio 1.304× (MAD 0.174×); correctness passed, but the
ratio is noisy. A B=4 PyTorch result had a 3.486 s MAD around a 3.674 s median
and is excluded as anomalous. No valid D=512/S=128 comparison was obtained
because the process hit the container memory limit.

## Precision-matched D64 result from the current local worktree

The current benchmark path preconverts inputs before timing and compares
U-Ray native double with PyTorch float64. On the frozen B=4, S=64, D=64,
heads=4, FFN=256, vocab=256 workload, two independent 14-pair runs measured:

| Run | U-Ray median | PyTorch median | Paired U-Ray/PyTorch ratio | Ratio MAD |
| --- | ---: | ---: | ---: | ---: |
| A | 4.891 ms | 5.010 ms | 0.990× | 0.123× |
| B | 4.641 ms | 4.977 ms | 0.955× | 0.051× |

Both runs passed correctness: logits max absolute error was 9.33e-15 and the
maximum input/parameter gradient error was 2.5e-16. Pooling all 28 paired
ratios gives median 0.964× and MAD 0.070×. The 1.00× target is met for this
specific precision-matched D64 workload in the current local worktree. Individual
pair ratios still vary, so this is not a universal speed claim.

Do not compare this result directly with the earlier 2.2209× figure: that
measurement used PyTorch float32 against U-Ray double and a different timing
setup. Larger matched-float64 profiles remain open; the D256 and D384 results
above are still slower than PyTorch.

## Matched-float64 D128 baseline and rejected candidates

For B=4, S=128, D=128, heads=4, FFN=512, vocab=512, two 14-pair matched-float64
runs on the current local worktree measured paired ratios of 1.344× (MAD
0.045×) and 1.378× (MAD 0.059×). Pooling their 28 paired ratios gives 1.356×
(MAD 0.054×). Correctness passed in both runs; maximum logits error was
1.47e-14 and maximum input/parameter gradient error was 2.5e-16.

A directional wrapper profile attributed the largest measured time to dense
`matmul`/`matmul_bias` calls and attention forward/backward. It includes Python
wrapper and native call time and is not an isolated-kernel benchmark.

Three local candidates did not improve the full workload and were not retained:

- Disabling fused attention measured 1.364× and 1.396×, versus 1.344× and
  1.378× with the current default.
- Extending the specialized attention-head kernel from width 24 to width 32
  measured 1.354× and 1.397×. The width-32 dispatch was removed.
- A 128-column N-panel GEMM schedule for the 512×128×384/512 shapes showed no
  improvement in 15-pair kernel checks; the narrow dispatch was removed.

The current D128 profile remains above parity. Continue from its GEMM and
attention costs rather than promoting any of these noisy or neutral candidates.

## Largest verified profile in the current sandbox: D512

The current one-block decoder + LM head configuration
B=1/S=64/D=512/H=8/FFN=2048/V=2048 has approximately 4,203,008 parameters
and completed matched-float64 logits/gradient checks. It is the largest
parameter width verified to finish a complete train step in this 1.6-GiB
single-CPU sandbox. D640/D768/D896/D1024 feasibility runs at B=1/S=8 were
killed with exit 137; the D576 attempt ended with exit -1 during a sandbox
restart and is unverified. This is the largest verified profile, not proof
that no differently shaped model could fit.

The first D512/B1/S64 run used 7 pairs and measured U-Ray 141.695 ms,
PyTorch 80.019 ms, and paired ratio 2.031× (MAD 0.318×). Correctness passed:
logits max error 2.22e-14 and maximum input/parameter-gradient error
3.33e-16. A later 21-pair run was not a usable timing baseline: paired ratio
was 0.650× (MAD 0.629×), while PyTorch samples ranged from 65 ms to 5.75 s.
The matched-float64 check still passed, but the container showed memory
pressure and repeated file refaults. A smaller S=8 run of the same 4.2M
parameter model measured 1.121× (MAD 1.065×), also too noisy for a target
claim.

On the D512 projection GEMM 64×512×2048, a 15-pair kernel run measured
U-Ray/PyTorch=2.486× (16.498/6.637 ms, both with low MAD). Expanding the
existing 128-column panel to M=64 changed the ratio to 2.468×; a 64-column
panel measured 2.502×. Neither change beat the control beyond noise, so both
dispatch experiments were removed.

A cache-blocked scalar transpose for packed right weights did not improve the
full train step and was removed. To reduce cross-backend memory pressure, a
separate-process runner was then used: each sample constructs only one timed
backend, with the same seed, one warmup, and alternating U-Ray/PyTorch order.
On the first-step D512 profile, the control measured U-Ray 119.266 ms
(MAD 2.582 ms), PyTorch 84.427 ms (MAD 5.960 ms), paired ratio 1.422×
(MAD 0.098×).

A runtime-dispatched AVX-512 gather transpose-pack for right-hand matrices
preserves the scalar fallback and passed matched-float64 checks (logits max
error 2.22e-14; input/parameter-gradient max error 3.33e-16). Its first
isolated 7-pair cross-backend run measured U-Ray 103.645 ms and PyTorch
87.841 ms, paired ratio 1.209× (MAD 0.058×). A later repeat after further
cleanup measured 1.317× wall-time (MAD 0.049×) and 1.343× process-CPU time
(MAD 0.030×), so the earlier 1.209× is not treated as the current stable
cross-backend ratio.

A controlled 15-pair U-Ray-only A/B alternated scalar and AVX-512 gather
packing in the same process. The gather path reduced the complete D512 step
from 121.493 ms to 103.554 ms wall-time (ratio 0.862×, MAD 0.038×); process
CPU-time ratio was 0.862× (MAD 0.040×), and losses matched exactly. This
confirms a 13.8% U-Ray improvement independent of PyTorch timing noise.
Skipping redundant Python finite scans in `matmul_bias`—while retaining full
native C validation—gave a separate 7-pair U-Ray-only A/B ratio of 0.983×
wall-time (MAD 0.008×) and 0.991× process CPU-time (MAD 0.006×).

The persistent-optimizer follow-up measured U-Ray at 75.105 ms (MAD 0.852 ms),
but PyTorch had large wall-time spikes; its median was 95.955 ms with
36.679 ms MAD, making the paired steady-state ratio 1.013× (MAD 0.255×)
unreliable. The final fast suite passed: 147 tests, one skipped, and 47 CLI
checks. The target ratio ≤1.00 is still not met; current isolated
cross-backend process-CPU ratio is 1.343×. Continue from the verified GEMM
improvement and profile remaining GEMM, attention, and optimizer costs with
isolated measurements.

The matched forward/backward GEMM microbenchmark for 64×512×2048 measured
U-Ray 16.694 ms (MAD 0.128 ms) versus PyTorch 7.938 ms (MAD 0.130 ms), a
2.103× ratio; outputs and gradients passed. This remains a concrete kernel
target even though the full train-step ratio is smaller.

N-panel widths 128 and 256 reduced the isolated D512 `matmul_bias` call from
7.471 ms to about 7.04 ms with exact output equality. However, a 21-pair
full-step A/B showed only noisy process-CPU ratios: 0.989× (MAD 0.051×) for
128 and 0.971× (MAD 0.062×) for 256. The experimental dispatch was removed.

Fused versus general attention was also checked in a 15-pair U-Ray-only
full-step A/B. Fused/general measured 0.988× process CPU-time (MAD 0.023×)
and 0.984× wall-time (MAD 0.034×); logits differed by at most 2.4e-14 and
parameter gradients by 2.91e-16. This was within run noise, so the existing
fused-attention default was kept unchanged.

An AVX-512 8×24 output tile was added for large non-transposed GEMMs
(`m >= 64`, `k >= 512`, `n >= 512`); masked 8-wide tail stores cover output
widths that are not multiples of 24. A controlled 21-pair kernel A/B measured
0.894× (MAD 0.015×) at 64×512×2048 and 0.767× (MAD 0.020×) at 64×2048×512,
with exact output equality. A 17-pair U-Ray-only forward/backward A/B for
64×512×2048 measured 15.478 ms control versus 14.125 ms candidate, paired
ratio 0.915× (MAD 0.019×), with identical loss.

Adjacent large GEMMs also passed exact output comparisons: ratios were 0.857×
(MAD 0.009×) for 64×512×512, 0.900× (MAD 0.009×) for 64×2048×2048, and
0.980× (MAD 0.011×) for 128×512×2048 versus their existing kernels. Two
transpose-A panel experiments for the weight-gradient shape did not help:
all tested panel widths were slower than the direct transpose kernel, so no
panel dispatch was retained.

The full D512 GPT-style training benchmark completed correctness checks
(logits max error 2.22e-14; input/parameter gradient max error 3.33e-16) and
reported paired ratio 0.965×, but paired-ratio MAD was 0.759×. This is too
noisy to claim parity; the large-model target remains unverified. The fast
suite passed again: 147 tests, one skipped, and 47 CLI checks.

The transposed-left weight-gradient path gained a matching 8×24 AVX-512
kernel. On the D512 shape 512×64×2048, a 25-pair kernel A/B measured
0.853× (MAD 0.014×) with exact output equality. In a longer 41-pair U-Ray-only
64×512×2048 forward/backward A/B, enabling the transpose-A tile reduced the
complete step from 14.316 ms to 13.893 ms, paired ratio 0.971× (MAD 0.012×);
losses matched exactly. This is a modest but repeatable end-to-end improvement,
so the kernel is retained only for large AVX-512 transpose-A GEMMs.

The final direct GEMM forward/backward check measured U-Ray 12.910 ms
(MAD 0.109 ms) versus PyTorch 6.336 ms (MAD 0.134 ms), ratio 2.038×; outputs,
loss, and gradients passed.

The original full GPT benchmark hit the 1.6-GiB memory limit at both S=64 and
S=16. Inspection found that the harness materialized native parameter and
gradient buffers as nested Python lists during copying and correctness checks.
The benchmark now uses `torch.frombuffer` views for comparisons and compact
native snapshots for parameter resets. The same full D512 S=64 profile then
completed: U-Ray 112.047 ms (MAD 5.029 ms), PyTorch 89.233 ms (MAD 5.262 ms),
paired ratio 1.273× (MAD 0.066×). Logits max error was 2.22e-14 and maximum
input/parameter-gradient error was 3.33e-16. This supersedes the earlier
0.965× estimate from the memory-pressured harness; parity is still not met.

A directional U-Ray-only profile measured about 98.7 ms per D512 step.
Instrumented native calls attributed about 20.1 ms to `matmul`, 16.7 ms to
`matmul_bias`, 11.5 ms to Adam, and 13.0 ms to attention forward/backward.
`cProfile` also attributed about 24 ms to allocating 36 zero-filled buffers
for per-step Adam moments. These are profile diagnostics, not cross-framework
ratios; they suggest testing persistent optimizer-state timing and buffer
allocation paths next.

The benchmark now has an explicit persistent-optimizer mode: it runs
consecutive train steps with the same U-Ray and PyTorch model/Adam state rather
than resetting state before each sample. On D512/S64, this mode measured
U-Ray 81.232 ms (MAD 9.998 ms), PyTorch 66.723 ms (MAD 2.143 ms), paired ratio
1.200× (MAD 0.218×). Initial logits and gradient checks passed, but the
steady-state parity target is still not met and the ratio remains noisy.

A U-Ray-only persistent-state profile measured 72.414 ms median per step
(MAD 1.142 ms). Native-call totals were 21.52 ms for `matmul`, 17.79 ms for
`matmul_bias`, 15.77 ms for Adam, and 12.82 ms for attention. The largest
individual paths included repeated 64×512×2048 linears and 1,048,576-element
Adam updates.

A candidate FMA rearrangement for Adam moments was tested on 1,048,576
elements with 31 paired C-kernel samples. It was 1.8% slower than the current
kernel (ratio 1.018×, MAD 0.028×) and changed values by at most 2.78e-17; the
experimental selector was removed and the existing accurate kernel kept. The
fast suite passed again: 147 tests, one skipped, 47 CLI checks.

The optional built-in float32 GEMM path was also compared against PyTorch
float32 in persistent D512/S64 mode. It measured U-Ray 83.160 ms (MAD
9.326 ms), PyTorch 34.229 ms (MAD 8.977 ms), paired ratio 3.089× (MAD
0.154×). Logits max error was 1.14e-5 and maximum gradient error 1.64e-7,
within the benchmark tolerances, but the mixed scalar/autograd precision path
was substantially slower; it is not a performance solution for this profile.

The AVX-512 8×24 kernel's generated assembly has no vector-register spills.
Changing its K-loop unroll from 4 to 8 measured 15.038 ms U-Ray versus 14.712
ms in the initial unroll-4 control on 64×512×2048 forward/backward; paired
cross-framework ratio was also worse (2.247× versus 2.000×). Unroll 2 measured
13.856 ms and then 14.444 ms across two runs, but its ratios (2.107× and
1.862×) did not consistently beat the two unroll-4 controls (2.000× and
1.821×), and timing variability was substantial. All runs passed output and
gradient checks. No unroll change was retained; the kernel remains at 4.
The final fast suite passed: 147 tests, one skipped, and 47 CLI checks.

Temporary C CPU-time probes split attention into QKV forward projection/layout,
head attention, output projection, output-projection backward, head backward,
and QKV-projection backward. One directional D512/S64 profile put their medians
at 3.54, 0.36, 1.03, 3.66, 0.52, and 7.30 ms respectively; the attention
softmax/context work itself was not the dominant cost. These are diagnostic
phase times from one run, not a cross-framework benchmark.

A fused wide QKV forward GEMM was tested. An initial 14-pair U-Ray-only
comparison looked 8.8% faster (MAD 2.6%), but a later balanced control/fused
cross-framework run reversed direction: fused/control U-Ray step ratio 1.164×
(MAD 0.291×, seven pairs), with larger host variability. The candidate also
adds a per-step weight-pack allocation, so no stable gain was established.
The fused path and all temporary profiling selectors/timers were removed; the
original three-projection path remains. Fused-path correctness checks passed,
and the restored implementation passed 147 tests, one skipped, and 47 CLI
checks.

The two QKV backward GEMMs were then benchmarked directly against PyTorch with
31 interleaved pairs and full output checks. For transpose-A weight gradient
512×64×512, U-Ray measured 0.613 ms (MAD 0.057 ms) versus PyTorch 0.751 ms
(MAD 0.225 ms); paired ratio was 1.130× (MAD 0.457×), too noisy for a speed
claim. For transpose-B input gradient 64×512×512, U-Ray measured 1.242 ms
(MAD 0.033 ms) versus PyTorch 0.586 ms (MAD 0.022 ms), ratio 2.121× (MAD
0.077×).

Temporary direct AVX-512 transpose-B dot-product kernels were checked against
the existing pack-and-GEMM path. They returned correct outputs, but in the
balanced 31-pair comparison the 4×4 and 4×6 candidates were 4.0% and 2.4%
slower than packing; neither met the 15% keep threshold. Both kernels and the
test selector were removed. The restored native path passed the fast suite:
147 tests, one skipped, and 47 CLI checks.

A structurally different QKV input-gradient fusion was tested on D512/S64,
B1 with the native forward context held fixed. It concatenates the three
projected gradients and stacks the transposed Q/K/V weights, then performs one
wide GEMM instead of three. The full backward outputs matched the control
exactly across 1,083,392 values. However, in 12 alternating pairs the entire
attention backward took 8.908 ms median (MAD 0.779 ms) for control versus
13.677 ms (MAD 0.718 ms) fused, a paired fused/control ratio of 1.4227
(MAD 0.2265). The candidate was removed; the full training benchmark was
interrupted by an environment restart and yielded no valid timing. After
restoring the original path, the fast suite passed again: 147 tests, one
skipped, 47 CLI checks.

Temporary CPU-time probes isolated the three QKV input-gradient calls on
D512/S64/B1. Across 20 attention-backward invocations (60 dX GEMMs), their
internal time totaled 63.437 ms: 16.991 ms for allocation plus transposed
weight packing, 41.769 ms for GEMM, and 4.677 ms for input validation and
remaining matmul overhead. Per backward this is 3.172 ms total, split into
0.850 ms packing (26.8%), 2.088 ms GEMM (65.8%), and 0.234 ms residual (7.4%).
The enclosing attention backward measured 10.487 ms median (MAD 0.963 ms,
20 calls). These are diagnostic CPU times, not PyTorch ratios. Probe hooks
were removed, and the restored code passed 147 tests, one skipped, and 47 CLI
checks.

With GEMM identified as the larger component, the existing AVX-512 N-blocked
kernels (N blocks 32/64/128) and generic 8×16 AVX-512 kernel were compared
against the current 8×24 path on 64×512×512. Across 31 interleaved pairs,
medians were 0.930 ms for the control, 1.006/1.007/0.997 ms for N-blocked
32/64/128, and 0.984 ms for generic 8×16. Paired ratios were respectively
1.0761, 1.0591, 1.0697, and 1.0481; all outputs matched exactly. None beat
the existing kernel, so the test dispatch selector was removed. The restored
fast suite passed: 147 tests, one skipped, 47 CLI checks.

## Current larger GPT profile sweep

A matched float64 steady-state sweep used one native U-Ray/PyTorch CPU thread,
batch 2, sequence 64, vocabulary 256, Adam with persistent state, 5 warmups, and
21 paired measurements. Counts below are exact `TransformerEncoderLayer` plus
LM-head parameters. Ratio is paired median U-Ray/PyTorch; lower is faster.

| Embed / FFN | Parameters | U-Ray median | PyTorch median | Ratio (MAD) |
|---|---:|---:|---:|---:|
| 64 / 256 | 66,624 | 2.789 ms | 3.774 ms | 0.775× (0.045×) |
| 128 / 512 | 231,296 | 7.434 ms | 6.297 ms | 1.165× (0.091×) |
| 256 / 1024 | 855,552 | 26.119 ms | 18.932 ms | 1.390× (0.032×) |
| 512 / 2048 | 3,283,712 | 87.831 ms | 74.765 ms | 1.227× (0.111×) |

Correctness checks for logits and input/parameter gradients passed on every
profile. The ratio is not monotonic across these four shapes; the width-512
profile remains slower than PyTorch and has higher measurement spread. A
separate native phase sample on width 512 measured matmul 27.37 ms over six
calls, matmul+bias 12.41 ms over three calls, attention backward 23.12 ms, and
Adam 11.37 ms. GEMM and attention backward remain the dominant tuning targets.
The largest profile in this matched sweep is 3.28M parameters. A separate
previously verified B1/S64/D512/FFN2048/V2048 profile has 4.203M parameters
and passed correctness checks; its 7-pair ratio was 2.031×, while a later
21-pair run was unusably noisy (0.650× MAD 0.629×), so it has no reliable
steady-state ratio. A width-1024 / FFN-2048 run at 8.66M parameters hit the
container memory limit; a width-768 / FFN-1536 attempt did not finish under
memory pressure and has no valid timing ratio. The target ratio <=1.00 is
therefore unmet outside the smallest measured profile; these results do not
establish universal parity.

## Post-graph-primitive order holdouts

After adding the built-in graph operations, the same four CPU profiles were
rechecked with sequential backends in both orders to reduce interleaving and
allocator effects. All runs used float64, one CPU thread, persistent Adam,
batch 2, sequence 64, vocabulary 256, 5 warmups, and 21 measured steps. Ratios
below are unpaired ratios of backend medians; the range is the two launch
orders, and the center is their geometric mean.

| Embed / FFN | Parameters | Ratios by launch order | Geometric center |
|---|---:|---:|---:|
| 64 / 256 | 66,624 | 0.750×–0.866× | 0.806× |
| 128 / 512 | 231,296 | 0.918×–1.148× | 1.027× |
| 256 / 1024 | 855,552 | 1.225×–1.267× | 1.246× |
| 512 / 2048 | 3,283,712 | 1.180×–1.209× | 1.194× |

This agrees that the smallest profile is faster, the 128-width profile is
order-sensitive and near parity, and both larger profiles remain slower. The
interleaved D512 run also produced PyTorch samples from 75 ms to 13 s without
an OOM or cgroup CPU-throttle event; that paired result is discarded as
unstable. The sequential D512 holdouts were stable across order and remain
above 1.00. No universal or all-deployable-model speed claim is established.

Two local attention-backward candidates were evaluated and not retained.
Replacing per-feature head copies with `memcpy` passed all eight attention
tests but gave order-sensitive D512 ratios (1.302× and 1.059×), with no
reproducible step-time win. Restricting the softmax-backward dot product to
causal active keys also passed attention tests; on D512/S64 the order holdouts
were 1.279× and 1.141×, and on D512/S128 they were 1.238× and 1.225×. Neither
series showed a defensible speedup over its control, so both source changes
were reverted rather than keeping complexity without measured benefit.

## Current ML feature regression status

After adding graph gather/scatter and `nn.graph_conv_layer`, the complete
`./run_tests.sh` suite passed: 50 CLI checks, zero failures, and 172 unit tests
with one existing skip. The graph-convolution training/checkpoint test also
passed independently on both Python and native backends. The final source
passed `git diff --check`, Python byte-compilation, and C `-Wall -Wextra`
syntax validation. GPU hardware validation remains unavailable in this
environment; these results cover the CPU/Python/native paths only.

## Trainable Conv1D architecture primitive

Added `nn.conv1d(input, weights, bias?, stride?, padding?)` and
`nn.conv1d_layer(...)` for channels-first `[N,C,L]` inputs (also unbatched
`[C,L]`). The native backend now has self-contained C forward/backward kernels;
the Python backend retains an autograd-composition fallback. There is no added
ML-library dependency. Tests cover finite-difference input/weight gradients,
stride/padding, validation, training, and checkpoint round-trip on both
backends. The runnable sequence example produced the same shape and final loss
on Python and native.

The full suite for the current Conv1D/GEMM implementation passed 51 CLI checks
and 177 unit tests with one existing skip. The native path now uses direct C
loops for small shapes and cached im2col plus the built-in U-Ray GEMM for larger
shapes. A dedicated large-shape gradient test caught and prevented a transposed
gradient-layout error before performance results were accepted.

The optional `benchmark_torch_kernels.py` path checks full outputs, loss, and
all gradients before interleaved timings. On this one-logical-CPU environment,
the 51-sample B4/C4/L128/O8/K3 float64 run measured 0.188 ms for U-Ray and
0.141 ms for PyTorch (ratio 1.326×; MAD 0.015/0.033 ms). Final 21-sample
B4/C16/L256/O32/K5 and B4/C64/L512/O128/K7 runs measured 0.964/0.690 ms
(1.397×; MAD 0.079/0.034 ms) and 21.997/12.203 ms (1.803×; MAD
0.383/0.365 ms), respectively.
The former direct-loop path measured 5.087 ms vs 0.746 ms on the middle profile
(6.823×), so im2col/GEMM is a substantial improvement there, but it does not
yet reach parity. A float32 experiment was slower on the largest shape and was
not retained as the default path. All final output, loss, and gradient checks
passed for the measured profiles.

Convolutional families remain partially covered until Conv3D,
grouped/depthwise/transposed kernels, and additional pooling variants are
implemented and tested.

## MaxPool1D architecture primitive

Added differentiable `GradTensor.max_pool1d`, `nn.max_pool1d`, and
`nn.max_pool1d_layer`, including sequential forward, checkpoint save/load, a
Python fallback, and built-in C forward/backward kernels. The operation accepts
`[C,L]` and `[N,C,L]`, uses the first maximal element on ties, and accumulates
gradient correctly for overlapping windows. Targeted autograd tests and the
CLI example passed on Python and native backends. The complete regression run
passed 52 CLI checks and 180 unit tests (one existing skip); C syntax, Python
compilation, and `git diff --check` also passed.

## Conv1D validated-GEMM scan reduction

The public `uray_matmul_ex` entry point still validates both inputs. Conv1D's
private GEMM calls now bypass only the duplicate finite scans after Conv1D has
already checked its source tensors and constructed the packed matrices from
those values. The Python native wrapper also avoids repeating validation for
contiguous native buffers; C still validates them before computation.

A fresh 31-pair/7-warmup interleaved benchmark measured B4/C16/L256/O32/K5 at
0.884 ms vs 0.666 ms (ratio 1.327×, MAD 0.038/0.049 ms), and B4/C64/L512/O128/K7
at 20.242 ms vs 11.692 ms (ratio 1.731×, MAD 0.188/0.173 ms). Outputs, loss,
and all gradients matched. This is a measurable reduction from the prior
1.397×/1.803× run, but neither profile has reached parity.

The fast regression run passed 49 CLI checks and 181 unit tests (one existing
skip); Python compilation, C syntax, and `git diff --check` passed as well.

## Conv1D packing and backward GEMM tile

Added a boundary-free `memcpy` pack for the common `padding=0` path and selected
the existing AVX-512 8x24 transpose-A tile for the Conv1D weight-gradient shape.
The large weight-gradient GEMM fell from 8.803 ms to 8.180 ms in a focused
interleaved call. A fresh 31-pair/7-warmup full-kernel comparison measured
B4/C16/L256/O32/K5 at 1.011 ms vs 0.842 ms (ratio 1.200×, MAD 0.067/0.072 ms),
and B4/C64/L512/O128/K7 at 19.692 ms vs 11.803 ms (ratio 1.668×, MAD
0.432/0.383 ms). Full output, loss, and gradient checks passed; parity is still
not reached.

## AvgPool1D architecture primitive

Added differentiable functional and sequential AvgPool1D with Python fallback,
built-in C forward/backward kernels, overlapping-window gradient accumulation,
and checkpoint save/load. Batched and unbatched shapes are supported without
third-party ML dependencies. Targeted Python/native gradient and checkpoint
tests plus the CLI example passed.

## AvgPool2D architecture primitive

Added differentiable functional and sequential AvgPool2D with Python fallback,
built-in C forward/backward kernels, overlap-add gradients, and checkpoint
save/load. NCHW and CHW inputs are supported without third-party ML dependencies.
The targeted Python/native overlap-gradient, invalid-shape, serialization, and
CLI checks passed.

## Dilated Conv1D primitive

Extended functional and sequential Conv1D with positive integer dilation.
Output sizing uses the effective kernel; both the direct native path and the
im2col forward/backward path sample and scatter at dilated positions. Older
checkpoints default to dilation 1. Targeted parity, gradient, serialization,
invalid-argument, and CLI tests are added for both backends.
The default `dilation=1` path also passed the full output/loss/gradient
benchmark. This 31-pair/7-warmup run measured B4/C16/L256/O32/K5 at 1.024 ms
vs 0.729 ms (ratio 1.404×) and B4/C64/L512/O128/K7 at 20.290 ms vs 12.429 ms
(ratio 1.632×); runtime medians varied between runs, and parity remains open.
After dilation, the complete suite passed 55 CLI checks and 190 unit tests with
one existing skip; Python compilation, C syntax, and `git diff --check` passed.
