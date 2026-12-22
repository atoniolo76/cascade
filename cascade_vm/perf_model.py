"""Fit CPU-evaluable runtime estimates to an instrumented GPU profile."""

import json
from dataclasses import asdict, dataclass
from itertools import combinations
from math import isfinite, prod
from pathlib import Path

import numpy as np


def _matmul_flops(shapes):
    if len(shapes) < 3 or len(shapes[-1]) < 2:
        return None

    output = shapes[-1]
    m, n = output[-2:]
    contractions = []
    for left, right in combinations(shapes[:-1], 2):
        if len(left) < 2 or len(right) < 2:
            continue
        for lhs, rhs in ((left, right), (right, left)):
            a, b = lhs[-2:]
            c, d = rhs[-2:]
            if a == m:
                if c == b and d == n:
                    contractions.append(b)
                if d == b and c == n:
                    contractions.append(b)
    if contractions:
        return prod(output[:-2]) * m * n * max(contractions)
    return None


def extract_kernel_features(input_shapes, input_dtypes):
    """Treat the final tensor as the DPS output when deriving shape features."""
    shapes = [tuple(shape) for shape in input_shapes]
    elements = [prod(shape) for shape in shapes]
    sizes = [
        count * (2 if dtype == "bfloat16" else np.dtype(dtype).itemsize)
        for count, dtype in zip(elements, input_dtypes, strict=True)
    ]
    output = shapes[-1] if shapes else ()
    batch_seq = output[0] if output else 0
    seq = 1
    if len(output) == 3:
        seq = output[1]
    elif len(output) >= 4:
        seq = output[-2] if output[-2] == output[-1] else output[1]
    batch_seq *= seq
    matmul_flops = _matmul_flops(shapes)
    return {
        "const": 1.0,
        "total_in_bytes": sum(sizes),
        "total_out_bytes": sizes[-1] if sizes else 0,
        "max_tensor_bytes": max(sizes, default=0),
        "flops_proxy": matmul_flops if matmul_flops is not None else sum(elements),
        "batch_seq_proxy": batch_seq,
        "batch_seq_squared_proxy": batch_seq * seq,
    }


def _kernel_features(input_shapes, input_dtypes):
    return list(extract_kernel_features(input_shapes, input_dtypes).values())


def is_kernel_event(event):
    return not event.get("is_builtin", False) and not event["func_name"].startswith("vm.builtin.")


def profile_shape(row):
    return row["batch_size"], row["seq_len"]


def _e2e_features(kernel_sum_us, num_kernel_calls, batch_size, seq_len):
    return [1.0, kernel_sum_us / 1_000, num_kernel_calls, batch_size, seq_len]


@dataclass
class _Ridge:
    center: list[float]
    scale: list[float]
    weights: list[float]

    @classmethod
    def fit(cls, features, targets, regularization=0.01):
        x = np.asarray(features, dtype=np.float64)
        center = x.mean(axis=0)
        center[0] = 0
        x -= center
        scale = np.max(np.abs(x), axis=0)
        scale[scale == 0] = 1
        x /= scale
        penalty = np.eye(x.shape[1]) * np.sqrt(regularization * len(x))
        penalty[0, 0] = 0
        weights, *_ = np.linalg.lstsq(
            np.vstack((x, penalty)), np.concatenate((targets, np.zeros(x.shape[1]))), rcond=None
        )
        return cls(center.tolist(), scale.tolist(), weights.tolist())

    def predict(self, features):
        return sum(
            (value - center) / scale * weight
            for value, center, scale, weight in zip(
                features, self.center, self.scale, self.weights, strict=True
            )
        )


class KernelPerfModel:
    """Per-symbol ridge regressions with a separate true-latency calibration."""

    def __init__(self):
        self._kernels: dict[str, tuple[_Ridge, float]] = {}
        self._e2e: _Ridge | None = None
        self._e2e_scale = 0.0

    def fit(self, profile_data, train_shapes=None):
        """Fit only the requested (batch_size, seq_len) pairs, or all profiled shapes."""
        profile_rows = profile_data["per_shape"]
        available = {profile_shape(row) for row in profile_rows}
        selected = available if train_shapes is None else {tuple(shape) for shape in train_shapes}
        if not selected:
            raise ValueError("At least one training shape is required")
        missing = selected - available
        if missing:
            raise ValueError(f"Training shapes not present in profile: {sorted(missing)}")
        rows = [row for row in profile_rows if profile_shape(row) in selected]

        samples = {}
        for row in rows:
            for event in row["kernel_events"]:
                if not is_kernel_event(event):
                    continue
                duration = float(event["duration_us"])
                if not isfinite(duration) or duration < 0:
                    raise ValueError("Kernel duration must be finite and nonnegative")
                features = _kernel_features(event["input_shapes"], event["input_dtypes"])
                x, y = samples.setdefault(event["func_name"], ([], []))
                x.append(features)
                y.append(duration)

        kernels = {
            name: (_Ridge.fit(x, y), max(1.0, min(y) * 0.5)) for name, (x, y) in samples.items()
        }
        calibration_x, calibration_y = [], []
        for row in rows:
            events = [event for event in row["kernel_events"] if is_kernel_event(event)]
            predicted_us = sum(
                self._predict_kernel(
                    kernels, event["func_name"], event["input_shapes"], event["input_dtypes"]
                )
                for event in events
            )
            calibration_x.append(_e2e_features(predicted_us, len(events), *profile_shape(row)))
            latency = float(row["e2e_ms_median"])
            if not isfinite(latency) or latency <= 0:
                raise ValueError("End-to-end latency must be finite and positive")
            calibration_y.append(latency)

        kernel_sums_ms = np.asarray(calibration_x)[:, 1]
        latencies_ms = np.asarray(calibration_y)
        centered_sums = kernel_sums_ms - kernel_sums_ms.mean()
        energy = float(centered_sums @ centered_sums)
        covariance = float(centered_sums @ (latencies_ms - latencies_ms.mean()))
        e2e_scale = max(0.0, covariance / energy) if energy else 0.0
        residuals = latencies_ms - e2e_scale * kernel_sums_ms
        e2e = _Ridge.fit(calibration_x, residuals)
        self._kernels, self._e2e, self._e2e_scale = kernels, e2e, e2e_scale
        return self

    @staticmethod
    def _predict_kernel(kernels, func_name, input_shapes, input_dtypes):
        try:
            regression, floor = kernels[func_name]
        except KeyError:
            raise KeyError(f"No training timings for kernel {func_name!r}") from None
        return max(floor, regression.predict(_kernel_features(input_shapes, input_dtypes)))

    def predict_kernel_us(self, func_name, input_shapes, input_dtypes):
        return self._predict_kernel(self._kernels, func_name, input_shapes, input_dtypes)

    def predict_e2e_ms(self, sum_predicted_kernel_us, num_kernel_calls, batch_size, seq_len):
        if self._e2e is None:
            raise ValueError("Fit the end-to-end calibration before predicting")
        features = _e2e_features(sum_predicted_kernel_us, num_kernel_calls, batch_size, seq_len)
        return max(0.001, self._e2e_scale * features[1] + self._e2e.predict(features))

    def save(self, path):
        if self._e2e is None:
            raise ValueError("Fit the performance model before saving")
        data = {
            "version": 1,
            "kernels": {
                name: {"ridge": asdict(regression), "floor_us": floor}
                for name, (regression, floor) in self._kernels.items()
            },
            "e2e": asdict(self._e2e),
            "e2e_scale": self._e2e_scale,
        }
        Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data.get("version") != 1:
            raise ValueError("Unsupported performance model format")
        model = cls()
        model._kernels = {
            name: (_Ridge(**entry["ridge"]), entry["floor_us"])
            for name, entry in data["kernels"].items()
        }
        model._e2e = _Ridge(**data["e2e"])
        model._e2e_scale = data["e2e_scale"]
        return model
