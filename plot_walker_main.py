#!/usr/bin/env python3

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd

from ablation_plot import (
    COLORS as BASE_COLORS,
    LABELS as BASE_LABELS,
    LINESTYLES as BASE_LINESTYLES,
    LINEWIDTHS as BASE_LINEWIDTHS,
    compute_curve,
)


BASE = str(Path(__file__).resolve().parent)
OUT_DIR = os.path.join(BASE, "figures")
DEFAULT_RUN_NAME = "outputs_Walker2d-v5_workers10_rounds4000_shuffle_500_single_attacker_False_attack_0.3_seed2_attack_style_grad_noise"


def default_run_dir() -> str:
    for root in (BASE, os.path.join(BASE, "outputs")):
        candidate = os.path.join(root, DEFAULT_RUN_NAME)
        if os.path.isdir(candidate):
            return candidate
    return os.path.join(BASE, DEFAULT_RUN_NAME)


DEFAULT_RUN_DIR = default_run_dir()

COLORS = dict(BASE_COLORS)
COLORS.update(
    {
        "fltg": BASE_COLORS["fltrust"],
        "stackelberg_fltg": BASE_COLORS["stackelberg_fltrust"],
        "ucb_fltg": BASE_COLORS["ucb_fltrust"],
        "thompson_fltg": BASE_COLORS["thompson_fltrust"],
    }
)

LABELS = dict(BASE_LABELS)
LABELS.update(
    {
        "fltg": "FLTG",
        "stackelberg_fltg": "FRL-CDPS + FLTG",
        "ucb_fltg": "UCB + FLTG",
        "thompson_fltg": "TS + FLTG",
    }
)

LINEWIDTHS = dict(BASE_LINEWIDTHS)
LINEWIDTHS.update(
    {
        "fltg": BASE_LINEWIDTHS["fltrust"],
        "stackelberg_fltg": 3.2,
        "ucb_fltg": BASE_LINEWIDTHS["ucb_fltrust"],
        "thompson_fltg": BASE_LINEWIDTHS["thompson_fltrust"],
    }
)

LINESTYLES = dict(BASE_LINESTYLES)
LINESTYLES.update(
    {
        "fltg": "-",
        "stackelberg_fltg": "-",
        "ucb_fltg": "--",
        "thompson_fltg": ":",
    }
)

CLIENT_STRATEGIES = [
    "clean_baseline",
    "no_defense",
    "random",
    "ucb",
    "thompson_sampling",
    "true_stackelberg",
]

COMBINED_STRATEGIES = [
    "clean_baseline",
    "no_defense",
    "fltg",
    "fedgreed",
    "stackelberg_fltg",
    "ucb_fltg",
    "thompson_fltg",
    "stackelberg_fedgreed",
    "ucb_fedgreed",
    "thompson_fedgreed",
]


def load_walker_csv(run_dir: str) -> pd.DataFrame:
    csv_path = os.path.join(run_dir, "performance_csv", "grand_all_strategies_all_seeds.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing CSV: {csv_path}")
    return pd.read_csv(csv_path)


def available_strategies(df: pd.DataFrame, strategies: list[str]) -> list[str]:
    present = set(df["strategy"].unique())
    return [s for s in strategies if s in present]


def legend_handles(strategies: list[str]) -> list[mpatches.Patch]:
    return [mpatches.Patch(color=COLORS[s], label=LABELS[s]) for s in strategies]


def plot_walker_main(df: pd.DataFrame, out_dir: str, out_stem: str) -> None:
    panels = [
        ("Client Placement Strategies", available_strategies(df, CLIENT_STRATEGIES)),
        ("Server Aggregation Strategies", available_strategies(df, COMBINED_STRATEGIES)),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    fig.suptitle(
        "Walker2d-v5 — Learning Curves Under Adversarial Attack",
        fontsize=13,
        fontweight="bold",
    )

    y_min = float(df["training_return"].min())
    y_max = float(df["training_return"].max())
    pad = max(5.0, 0.05 * (y_max - y_min))

    for ax, (panel_title, strategies) in zip(axes, panels):
        ax.set_title(panel_title, fontsize=11)
        for strategy in strategies:
            steps, mean_s, _ = compute_curve(df, strategy)
            if steps is None:
                continue
            ax.plot(
                steps,
                mean_s,
                color=COLORS[strategy],
                linewidth=LINEWIDTHS[strategy],
                linestyle=LINESTYLES[strategy],
                label=LABELS[strategy],
                alpha=0.92,
            )

        ax.set_xlabel("Training Round", fontsize=10)
        ax.set_xlim(left=0)
        ax.set_ylim(y_min - pad, y_max + pad)
        ax.grid(True, alpha=0.25, linestyle=":")
        ax.legend(
            handles=legend_handles(strategies),
            loc="upper left",
            ncol=2,
            fontsize=8,
            framealpha=0.9,
        )

    axes[0].set_ylabel("Mean Return", fontsize=11)
    plt.tight_layout()

    for ext in ("pdf", "png"):
        out_path = os.path.join(out_dir, f"{out_stem}.{ext}")
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {out_path}")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--out-stem", default="fig_walker2d_main_attack_0.3")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = load_walker_csv(args.run_dir)
    plot_walker_main(df, args.out_dir, args.out_stem)


if __name__ == "__main__":
    main()
