from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import ceil


def analyze_and_render_timings(
    name: str,
    result_rows: Sequence[tuple[str, float, float]],
    output_path: str,
) -> dict[str, float]:
    return analyze_and_render_multiple_timings(
        {name: result_rows},
        output_path,
    )[name]


def analyze_and_render_multiple_timings(
    results: Mapping[str, Sequence[tuple[str, float, float]]],
    output_path: str,
) -> dict[str, dict[str, float]]:
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn

    if not results:
        raise ValueError("At least one function's timing results is required.")
    for name, result_rows in results.items():
        if not result_rows:
            raise ValueError(f"No timing results provided for {name!r}.")

    column_count = min(2, len(results))
    row_count = ceil(len(results) / column_count)
    figure, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(7 * column_count, 5 * row_count),
        squeeze=False,
    )
    mape_by_function: dict[str, dict[str, float]] = {}

    for index, (name, result_rows) in enumerate(results.items()):
        frame = pd.DataFrame(result_rows, columns=("split", "measured", "predicted"))
        frame["error_pct"] = 100 * abs(frame["predicted"] / frame["measured"] - 1)
        mape_by_split = {
            split: frame.loc[frame["split"] == split, "error_pct"].mean()
            for split in ("train", "test")
        }
        mape_by_function[name] = mape_by_split

        axis = axes[index // column_count][index % column_count]
        seaborn.scatterplot(
            data=frame,
            x="measured",
            y="predicted",
            hue="split",
            style="split",
            ax=axis,
        )
        limit = max(frame["measured"].max(), frame["predicted"].max())
        axis.plot((0, limit), (0, limit), "k--", alpha=0.5)
        axis.set(
            title=(
                f"{name}\n"
                f"Train MAPE: {mape_by_split['train']:.2f}% | "
                f"Test MAPE: {mape_by_split['test']:.2f}%"
            ),
            xlabel="GPU time (ms)",
            ylabel="Simulated time (ms)",
        )

    for index in range(len(results), row_count * column_count):
        axes[index // column_count][index % column_count].set_visible(False)

    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)
    return mape_by_function
