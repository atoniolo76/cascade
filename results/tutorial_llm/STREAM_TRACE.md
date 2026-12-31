# TinyLlama stream activity and profiler overhead

[Modal run](https://modal.com/apps/atoniolo76/main/ap-JMa8ovNUdxeOu0A7gVt0Sg): one A100-SXM4-80GB, TVM `b6db7ba`, CUDA toolkit 12.8.1, CUPTI Python 13.0.0.

## Step latency

Median wall time in ms (25 samples after 8 warmups per workload), from KV-cache
begin-forward through VM prefill/decode, end-forward and device synchronization.
Embedding, filling the initial decode cache, and rewinding the cache are outside
the timed interval. Each mode ran in a separate process on the same GPU, in the
order shown. The baseline did not import CUPTI or NVTX.

| Mode | Prefill 128 | Prefill 1024 | Decode depth 64 | Decode depth 1024 |
|---|---:|---:|---:|---:|
| Baseline | 37.954 | 273.629 | 2.561 | 4.285 |
| No-op VM callback | 38.124 (+0.45%) | 273.758 (+0.05%) | 2.877 (+12.31%) | 4.453 (+3.92%) |
| CUPTI concurrent kernels | 38.099 (+0.38%) | 273.868 (+0.09%) | 2.679 (+4.61%) | 4.398 (+2.64%) |
| VM callback + NVTX | 38.176 (+0.58%) | 273.863 (+0.09%) | 3.292 (+28.53%) | 4.501 (+5.03%) |
| CUPTI concurrent kernels + VM NVTX | 38.364 (+1.08%) | 274.155 (+0.19%) | 4.107 (+60.34%) | 4.676 (+9.11%) |
| CUPTI full activity | 38.070 (+0.31%) | 273.861 (+0.08%) | 2.651 (+3.51%) | 4.372 (+2.02%) |
| Nsight Systems + VM NVTX | 38.575 (+1.63%) | 274.389 (+0.28%) | 4.307 (+68.16%) | 4.781 (+11.57%) |

These are differences between runs, not confidence intervals. The mode order
was not randomized. Small differences between CUPTI modes do not establish that
collecting more activity makes a workload faster. Nsight measured wall time in
the child, but its postprocessing failed in `ConvertGpuTicksToSyncNs`; no
`.nsys-rep` was produced.

## Does NVTX slow down neighboring kernels?

Kernels matched by name and position on each stream across all 25 repeats
(5,575 matched kernels per prefill workload, 5,550 per decode workload). The
reference is CUPTI concurrent-kernel-only, not completely uninstrumented CUDA.
NVTX brackets VM calls, not each launch inside native builtins.

| Workload | Kernel duration delta, median / median absolute (µs) | Same-stream gap delta, median (µs) | Total gaps per step, median: reference → NVTX (µs) |
|---|---:|---:|---:|
| Prefill 128 | 0.000 / 0.096 | −0.128 | 264.29 → 258.56 |
| Prefill 1024 | +0.032 / 0.224 | −0.128 | 266.72 → 252.64 |
| Decode depth 64 | 0.000 / 0.096 | +3.136 | 269.38 → 1,443.65 |
| Decode depth 1024 | 0.000 / 0.127 | −0.096 | 265.60 → 281.63 |

The median kernel duration did not meaningfully increase. In shallow decode,
the extra latency showed up primarily **between kernels**: about 1.17 ms more
total gaps versus about 1.4 µs more summed kernel duration (median paired delta).
A gap is a device-timeline observation, not a direct measurement of CPU time.
At depth 1024 the median gap did not increase, though total gaps did, so the
shallow-decode observation does not generalize to every kernel or workload.
Full CUPTI versus kernel-only changed median kernel durations by 0 to +0.032 µs
and median gaps by −0.160 to −0.128 µs. Neither comparison measures isolated
kernel slowdown caused by CUPTI itself versus an untraced kernel.

## Streams and overlap

Full activity profiling used `CONCURRENT_KERNEL`, not the serializing legacy
`KERNEL` kind. These are process-local CUPTI stream IDs; all work was on one GPU.

| Workload | Stream 7 compute kernels per step | Stream 13 host-to-device copy per step | Overlap median / max (µs) |
|---|---:|---:|---:|
| Prefill 128 | 223 | 2,144 B | 2.048 / 2.112 |
| Prefill 1024 | 223 | 16,480 B | 3.360 / 3.584 |
| Decode depth 64 | 222 | 192 B | 1.952 / 1.984 |
| Decode depth 1024 | 222 | 432 B | 1.952 / 1.984 |

Stream 7 ran all compute, including matmuls, rotary, paged attention, and
KV-cache append. Stream 13 copied KV-cache metadata. Each measured step had
one **13 → 7** event wait before the first rotary kernel and one **14 → 7**
wait at end-forward. Stream 14 had no recorded kernels or copies; TVM's
`EndForward` waits on the allocated KV-transfer stream even when no transfer
ran. The metadata copy completed before the preceding compute kernel finished
in every sample, so no additional device stall was attributable to waiting for
that copy. No kernel–kernel overlap or memset was observed in the measured
steps. The measurements cover a single request and do not rule out greater
overlap with concurrent requests or other cache paths.

A trace replay with one virtual lane per stream, explicit event edges, measured
durations, and correlated host submission timestamps underpredicted the
observed last-kernel finish by **226–236 µs** (median by workload). It reproduced
the dependency structure but not the device scheduling gaps. This is a trace
replay sanity check, not a held-out regression or a change to Cascade's
simulator; the copy used its measured start as a submission proxy.

## Reproduce

```sh
uv run modal run -m cascade_vm.stream_trace_modal --output /path/to/trace.json
python -m cascade_vm.stream_trace_eval /path/to/trace.json
```

Raw per-mode JSON is on the existing `cascade` volume as
`tinyllama-stream-trace-<mode>.json`.
