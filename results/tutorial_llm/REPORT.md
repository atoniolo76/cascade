# Per-kernel timing fit on TVM's `optimize_llm.py` (TinyLlama 1.1B, A100-SXM4-80GB)

Data run: https://modal.com/apps/atoniolo76/main/ap-wsmhkcQ9uDttfAJ8Wf3oHh
(TVM `b6db7ba` built from source, real TinyLlama weights; the tutorial printed `My name is Sarah.</s>`.)

## Bottom line

The unchanged approach does not predict this model well per step: 23-30% mean error, up to 83%.
Request totals look better (10.7% mean) partly because errors cancel. It has no way to represent
cache depth or concurrent streams, and its timer does not work on non-default streams.

## Method

- `profiler.py`, `perf_model.py`, `simulator.py` are unchanged. One `KernelPerfModel` is fit on 13 training steps
  (prefill lengths 16..2048 by powers of two; decode at cache depths 16, 64, 256, 1024, 2000) and evaluated on
  10 held-out steps (prefill 24..1536; decode depths 32, 128, 512, 1536).
- A step is `embed` + `prefill`/`decode`. True time is the median of 10 runs on a separate, uninstrumented VM.
  Min, median and p95 are within about 2% of each other, so the errors below are not timing noise. Each instrumented profile is one pass.
- Predictions call `predict_kernel_us` / `predict_e2e_ms` as the simulator does, but on shapes recorded on the GPU.
  **The CPU simulator itself was not run**: it only replays a `forward` function, not prefill/decode with a KV cache.
- One wiring shim: the tutorial's TVM has no `tvm.runtime.Tensor`, which `profiler.py` uses to find tensor arguments,
  so the eval script aliases it to `tvm_tirx.runtime.Tensor`. Without it every call would have no shapes.
- Requests: one prefill plus N decodes, predicted as `prefill(L) + N * decode`.

## Where and why it struggles

**1. Attention is left out of the model.** The KV-cache attention is a VM builtin
(`vm.builtin.attention_kv_cache_attention_with_fused_qkv`), and `perf_model.py` drops every `vm.builtin.*` call.
The profiler does time it; the fit never sees it. It is 0.9 ms of a 22.6 ms prefill at L=16 and 292 ms of 676 ms at L=2048.

**2. KV cache depth is invisible.** Decode kernel shapes are identical at every depth, so the prediction is a constant 3.38 ms.
True time grows from 2.52 ms (depth 16) to 6.07 ms (depth 2000): +34% error shallow, -44% deep.
The recorded attention time grows 0.73 -> 4.28 ms, matching that growth, while the kernel sum stays at about 4.15 ms.

**3. Short prefills are badly under-predicted** (-83% at L=16, -73% at held-out L=24). True time is nearly flat below L=32.
The calibration learned a slope of 1.71 ms per kernel-ms, which is what long prefills need to cover the missing attention,
and then has to offset it with a large negative correction. The call count (160 for prefill, 158 for decode)
also gets a large weight, acting as a prefill/decode flag. Lengths 1536-2048 come out well (3-4%); lengths 96-1024 are 5-22% off.

**4. Instrumented time is not additive even on one stream.** At decode depth 16, kernels sum to 4.14 ms and builtins to
4.16 ms, against 2.52 ms true. Syncing around each of about 1,290 calls removes asynchronous launch overlap and adds overhead.
The calibration can rescale this but cannot recover which time overlapped.

**5. Request totals hide step errors.** (16 prompt, 512 generated) is within 0.3% although its prefill is predicted at
3.9 ms against 22.6 ms, and the constant decode time is only right around the average depth.
Deep requests fail: 1536 + 256 is -32%. `model_only_ms` excludes the tutorial's per-token host sampling
(about 0.35 ms per token on the 16 + 512 request), matching what was trained on; it gives errors from -28% to +17%.

**6. Concurrent streams.** Each stream ran its own VM, KV cache and requests from its own Python thread.
- The model has no notion of concurrency. Serial summing over-predicts total wall time by up to 131% (8 streams)
  and under-predicts each request's latency by up to 78%. 8 streams gave only 1.8-2.0x the throughput of one.
- **The instrumentation silently breaks off the default stream.** `profiler.py` calls `dev.sync()` with no stream,
  which synchronizes the default stream only, and TVM's `CreateStream` makes non-blocking streams.
  With one request on a non-default stream, the kernel sum is about 112 ms for both a 128 and a 1024 token prompt
  (default stream: 330 and 468 ms), consistent with timing launches instead of execution.
  `measure_e2e_gpu` uses the same call, so it must not be used for off-stream work (the eval syncs the stream explicitly there).
- With more streams the recorded sums rise to about 4,000 ms per request, above the true request latency
  (848-2,417 ms at 8 streams). These are host-side times from competing threads, not GPU kernel times.

**Memory.** VM allocations grow linearly with prefill length (1 to 113 MB) and are constant in decode; the KV cache is
preallocated and not counted. The model has no memory feature. Nothing here isolates memory bandwidth or
allocation cost as a cause of error.

## Not established

- Whether the multi-stream speedup is kernels co-executing on the GPU or host gaps being filled: no kernel timeline
  (CUPTI/Nsight) was collected, and Python thread contention was not measured separately.
- Decode batch > 1 (the tutorial's spec fixes it to 1) and several sequences in one KV cache.
- Run-to-run variation across containers: all numbers come from one data run.

## Reproduce

```
modal run -m cascade_vm.tutorial_modal   # writes results/tutorial_llm/profile.json
python -m cascade_vm.tutorial_eval       # writes evaluation.json and tables.md
```

## Tables

### Error metrics

| set | n | mape_pct | max_ape_pct | mean_signed_pct | mae_ms |
|---|---|---|---|---|---|
| prefill/train | 8 | 29.86 | 82.76 | -17.36 | 17.47 |
| prefill/test | 6 | 23.18 | 73.08 | -4.62 | 15.24 |
| decode/train | 5 | 28.72 | 44.27 | 2.11 | 1.14 |
| decode/test | 4 | 22.99 | 35.71 | 4.45 | 0.84 |
| request workloads (composed) | 7 | 10.66 | 31.75 | -9.10 | 201.05 |

### Per step shape

| phase | split | seq_len | cache_depth | true_ms | pred_ms | err_pct | kernel_ms | attention_ms | other_builtin_ms | peak_alloc_mb |
|---|---|---|---|---|---|---|---|---|---|---|
| decode | train | 1 | 16 | 2.52 | 3.38 | 34.37 | 4.14 | 0.73 | 3.43 | 0.18 |
| decode | test | 1 | 32 | 2.57 | 3.38 | 31.58 | 4.17 | 0.76 | 3.58 | 0.18 |
| decode | train | 1 | 64 | 2.62 | 3.38 | 28.81 | 4.16 | 0.83 | 3.50 | 0.18 |
| decode | test | 1 | 128 | 2.74 | 3.38 | 23.30 | 4.13 | 0.95 | 3.42 | 0.18 |
| decode | train | 1 | 256 | 2.97 | 3.38 | 13.87 | 4.15 | 1.18 | 3.43 | 0.18 |
| decode | test | 1 | 512 | 3.43 | 3.38 | -1.38 | 4.16 | 1.62 | 3.40 | 0.18 |
| decode | train | 1 | 1024 | 4.35 | 3.38 | -22.25 | 4.15 | 2.54 | 3.49 | 0.18 |
| decode | test | 1 | 1536 | 5.26 | 3.38 | -35.71 | 4.10 | 3.47 | 3.37 | 0.18 |
| decode | train | 1 | 2000 | 6.07 | 3.38 | -44.27 | 4.15 | 4.28 | 3.46 | 0.18 |
| prefill | train | 16 | 0 | 22.64 | 3.90 | -82.76 | 24.19 | 0.93 | 5.47 | 1.02 |
| prefill | test | 24 | 0 | 22.96 | 6.18 | -73.08 | 24.41 | 0.95 | 5.39 | 1.46 |
| prefill | train | 32 | 0 | 23.23 | 8.46 | -63.59 | 24.72 | 1.01 | 5.40 | 1.90 |
| prefill | train | 64 | 0 | 26.47 | 17.60 | -33.53 | 27.65 | 1.26 | 5.44 | 3.67 |
| prefill | test | 96 | 0 | 29.85 | 26.77 | -10.33 | 30.44 | 1.83 | 5.39 | 5.44 |
| prefill | train | 128 | 0 | 38.00 | 35.98 | -5.33 | 38.08 | 2.37 | 5.28 | 7.21 |
| prefill | test | 192 | 0 | 46.95 | 54.49 | 16.05 | 45.36 | 4.02 | 5.44 | 10.75 |
| prefill | train | 256 | 0 | 63.20 | 73.14 | 15.74 | 59.45 | 6.22 | 5.36 | 14.29 |
| prefill | test | 384 | 0 | 91.58 | 110.86 | 21.04 | 81.85 | 12.31 | 5.77 | 21.37 |
| prefill | train | 512 | 0 | 122.39 | 149.12 | 21.84 | 104.26 | 20.55 | 5.41 | 28.44 |
| prefill | test | 768 | 0 | 196.84 | 227.28 | 15.46 | 155.51 | 43.81 | 5.32 | 42.60 |
| prefill | train | 1024 | 0 | 273.63 | 307.63 | 12.43 | 201.55 | 75.92 | 5.45 | 56.76 |
| prefill | test | 1536 | 0 | 460.56 | 474.89 | 3.11 | 296.70 | 166.21 | 5.50 | 85.07 |
| prefill | train | 2048 | 0 | 675.56 | 650.91 | -3.65 | 386.26 | 291.78 | 5.60 | 113.38 |

### Request workloads (true = tutorial loop with host sampling)

| prompt_len | new_tokens | true_ms | pred_ms | err_pct | model_only_ms | model_only_err_pct |
|---|---|---|---|---|---|---|
| 16 | 32 | 113.44 | 112.10 | -1.18 | 104.08 | 7.71 |
| 16 | 512 | 1729.73 | 1735.06 | 0.31 | 1548.51 | 12.05 |
| 128 | 128 | 445.82 | 468.77 | 5.15 | 400.61 | 17.01 |
| 512 | 256 | 1175.75 | 1014.70 | -13.70 | 1052.62 | -3.60 |
| 1024 | 64 | 576.69 | 524.03 | -9.13 | 553.92 | -5.40 |
| 1536 | 256 | 1964.04 | 1340.47 | -31.75 | 1859.63 | -27.92 |
| 96 | 1024 | 4029.51 | 3489.09 | -13.41 | 3693.56 | -5.54 |

### Concurrent CUDA streams (true_ms = wall time for all requests)

| streams | prompt_len | new_tokens | true_ms | pred_ms | err_pct | request_latency_ms | pred_request_ms | request_err_pct |
|---|---|---|---|---|---|---|---|---|
| 1 | 128 | 64 | 869.38 | 1009.48 | 16.12 | 217.32 | 252.37 | 16.13 |
| 1 | 1024 | 64 | 2223.35 | 2096.10 | -5.72 | 555.59 | 524.03 | -5.68 |
| 2 | 128 | 64 | 1148.73 | 2018.96 | 75.76 | 286.78 | 252.37 | -12.00 |
| 2 | 1024 | 64 | 3155.59 | 4192.21 | 32.85 | 786.07 | 524.03 | -33.34 |
| 4 | 128 | 64 | 1975.68 | 4037.92 | 104.38 | 497.44 | 252.37 | -49.27 |
| 4 | 1024 | 64 | 5272.81 | 8384.41 | 59.01 | 1319.97 | 524.03 | -60.30 |
| 8 | 128 | 64 | 3490.71 | 8075.85 | 131.35 | 847.73 | 252.37 | -70.23 |
| 8 | 1024 | 64 | 9947.87 | 16768.82 | 68.57 | 2417.26 | 524.03 | -78.32 |

### Instrumented sums by stream (streams=0 is the default stream)

| streams | prompt_len | new_tokens | kernel_sum_ms_per_request | builtin_sum_ms_per_request |
|---|---|---|---|---|
| 0 | 128 | 64 | 330.05 | 307.21 |
| 0 | 1024 | 64 | 467.72 | 475.02 |
| 1 | 128 | 64 | 111.49 | 264.55 |
| 1 | 1024 | 64 | 112.35 | 267.73 |
| 2 | 128 | 64 | 682.99 | 1973.52 |
| 2 | 1024 | 64 | 694.20 | 2368.49 |
| 4 | 128 | 64 | 1950.87 | 5358.94 |
| 4 | 1024 | 64 | 1769.37 | 5148.48 |
| 8 | 128 | 64 | 4277.31 | 14355.15 |
| 8 | 1024 | 64 | 4032.72 | 13586.05 |
