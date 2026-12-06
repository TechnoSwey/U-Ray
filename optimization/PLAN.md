# GPT-style U-Ray CPU performance loop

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
