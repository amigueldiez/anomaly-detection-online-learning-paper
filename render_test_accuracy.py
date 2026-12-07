#!/usr/bin/env python3
"""Plot pointwise cumulative test accuracy from the multi-seed runners."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

import accuracy_curves as ac

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import EngFormatter, MaxNLocator

MODEL_COLORS = {"OCSVM": "#0072B2", "LODA": "#C84E16", "SAD": "#008365"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--unsw-dir",
        type=Path,
        required=True,
        help="Output directory passed to multiexecution_sad_loda.py",
    )
    parser.add_argument(
        "--cic-dir",
        type=Path,
        required=True,
        help="Output directory passed to multiexecution_cic.py",
    )
    parser.add_argument("--num-executions", type=int, default=12)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("test_accuracy.pdf"),
        help="Figure filename (.pdf or .png)",
    )
    parser.add_argument(
        "--full-y-axis",
        action="store_true",
        help="Show the full 0–100%% accuracy scale",
    )
    args = parser.parse_args()
    if args.num_executions < 1:
        parser.error("--num-executions must be at least 1")
    if args.output.suffix.lower() not in (".pdf", ".png"):
        parser.error("--output must end in .pdf or .png")

    unsw_raw = args.unsw_dir / "multisemilla_sad_loda" / "raw"
    cic_raw = args.cic_dir / "multisemilla_cic_ids2018" / "raw"
    panels = [
        ("(a) NF-UNSW-NB15", "NF-UNSW-NB15", unsw_raw),
        ("(b) NF-UNSW-NB15-v2", "NF-UNSW-NB15-v2", unsw_raw),
        ("(c) NF-CSE-CIC-IDS2018", "NF-CSE-CIC-IDS2018", cic_raw),
    ]
    seeds = range(args.seed_start, args.seed_start + args.num_executions)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, len(panels), figsize=(10.5, 4))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.78, bottom=0.26, wspace=0.34)
    for ax, (title, dataset, raw_dir) in zip(axes, panels):
        test_size = None
        zoom_bounds = []
        for model, color in MODEL_COLORS.items():
            paths = [raw_dir / f"{model}_{dataset}_seed{seed}.json" for seed in seeds]
            try:
                mean, std = ac.aggregate_curves(paths)
            except (OSError, ValueError, KeyError) as error:
                parser.error(str(error))
            if test_size is not None and len(mean) != test_size:
                parser.error(f"{dataset}: test stream length differs between models")
            test_size = len(mean)
            flows = np.arange(1, test_size + 1)
            lower = 100 * np.maximum(mean - std, 0)
            upper = 100 * np.minimum(mean + std, 1)
            ax.fill_between(
                flows,
                lower,
                upper,
                color=color,
                alpha=0.16,
                linewidth=0,
                rasterized=True,
            )
            ax.plot(
                flows,
                100 * mean,
                color=color,
                linestyle="-",
                linewidth=1.6,
                label=model,
            )
            # Keep the initial points but zoom to the range after the first 1%.
            zoom_start = test_size // 100
            zoom_bounds.append((lower[zoom_start:].min(), upper[zoom_start:].max()))
        low = min(lower for lower, _ in zoom_bounds)
        high = max(upper for _, upper in zoom_bounds)
        padding = max(0.5, (high - low) * 0.1)
        ax.set_ylim(
            (0, 100)
            if args.full_y_axis
            else (max(0, low - padding), min(100, high + padding))
        )
        ax.set_xlim(0, max(2, test_size))
        ax.set_title(title, fontsize=10.4, fontweight="bold", pad=11)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.xaxis.set_major_formatter(EngFormatter(sep=""))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d7dce1", linewidth=0.6)

    # fig.suptitle('Cumulative test accuracy', y=.96, fontsize=16, fontweight='semibold')
    fig.text(0.022, 0.52, "Accuracy (%)", rotation=90, ha="center", va="center")
    fig.text(0.53, 0.15, "Test flows processed", ha="center")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=(0.39, 0.061),
        ncol=3,
        frameon=False,
        handlelength=2.6,
    )
    if args.num_executions > 1:
        fig.text(
            0.63,
            0.061,
            f"Shading: ±1 SD over {args.num_executions} runs",
            ha="left",
            va="center",
            color="#4c5661",
            fontsize=9,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, facecolor="white")
    print(f"Figure saved to {args.output}")


if __name__ == "__main__":
    main()
