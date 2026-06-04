"""
ablation_plot.py
================
Generate ablation study figures for the FRL-SCDP paper.

Two strategy groups are plotted separately per ablation:
  A) Client Placement only  (no server-side aggregation)
  B) Server Aggregation     (standalone + combined with client selection)

Output tree:
  ablation_figures/
    1_learning_curves/
      ablation_{group}_client_curves.png
      ablation_{group}_combined_curves.png
    2_bar_charts/
      ablation_{group}_client_bar.png
      ablation_{group}_combined_bar.png
"""

import argparse
import os
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE = str(Path(__file__).resolve().parent)
OUT  = os.path.join(BASE, 'ablation_figures')
OUTPUT_ROOTS = (BASE, os.path.join(BASE, 'outputs'))


def find_performance_dir(run_dir_name: str) -> str:
    """Return a performance_csv dir from either root-level or outputs/ layout."""
    for root in OUTPUT_ROOTS:
        candidate = os.path.join(root, run_dir_name, 'performance_csv')
        if os.path.isdir(candidate):
            return candidate
    return os.path.join(BASE, run_dir_name, 'performance_csv')

# ── Shared plot styling ───────────────────────────────────────────────────────

PLOT_DPI = 600
FIG_TITLE_SIZE = 20
AX_TITLE_SIZE = 17
AX_LABEL_SIZE = 18
TICK_LABEL_SIZE = 15
LEGEND_FONT_SIZE = 12
MAIN_LEGEND_FONT_SIZE = 11
PAPER_ABLATION_LEGEND_FONT_SIZE = 15

plt.rcParams.update({
    'font.size': TICK_LABEL_SIZE,
    'axes.titlesize': AX_TITLE_SIZE,
    'axes.labelsize': AX_LABEL_SIZE,
    'xtick.labelsize': TICK_LABEL_SIZE,
    'ytick.labelsize': TICK_LABEL_SIZE,
    'legend.fontsize': LEGEND_FONT_SIZE,
    'figure.titlesize': FIG_TITLE_SIZE,
    'axes.linewidth': 1.35,
    'grid.linewidth': 1.0,
    'xtick.major.width': 1.2,
    'ytick.major.width': 1.2,
    'xtick.major.size': 5.5,
    'ytick.major.size': 5.5,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.dpi': PLOT_DPI,
})

# ── All 14 strategy metadata ──────────────────────────────────────────────────

COLORS = {
    # ── References ──────────────────────────────────────
    'clean_baseline':      '#2ca02c',   # green
    'no_defense':          '#d62728',   # red
    # ── Client placement only ───────────────────────────
    'random':              '#7f7f7f',   # gray
    'ucb':                 '#1f77b4',   # blue
    'thompson_sampling':   '#17becf',   # cyan
    'true_stackelberg':    '#000000',   # black (bold)
    # ── Server aggregation standalone ───────────────────
    'fltrust':             '#ff7f0e',   # orange
    'fedgreed':            '#9467bd',   # purple
    # ── Combined: FLTG base ──────────────────────────
    'stackelberg_fltrust': '#8c564b',   # brown
    'ucb_fltrust':         '#bcbd22',   # yellow-green
    'thompson_fltrust':    '#aec7e8',   # light blue
    # ── Combined: DivFL base ────────────────────────────
    'stackelberg_fedgreed':'#e377c2',   # pink
    'ucb_fedgreed':        '#ffbb78',   # light orange
    'thompson_fedgreed':   '#c5b0d5',   # light purple
}

LABELS = {
    'clean_baseline':      'Clean Baseline',
    'no_defense':          'No Defense',
    'random':              'Random',
    'ucb':                 'UCB',
    'thompson_sampling':   'Thompson Sampling',
    'true_stackelberg':    'FRL-CDPS (Ours)',
    'fltrust':             'FLTG',
    'fedgreed':            'FedGreed',
    'stackelberg_fltrust': 'FRL-CDPS + FLTG',
    'ucb_fltrust':         'UCB + FLTG',
    'thompson_fltrust':    'TS + FLTG',
    'stackelberg_fedgreed':'FRL-CDPS + FedGreed',
    'ucb_fedgreed':        'UCB + FedGreed',
    'thompson_fedgreed':   'TS + FedGreed',
}

LINEWIDTHS = {s: 3.0 for s in COLORS}
LINEWIDTHS['true_stackelberg']     = 4.6
LINEWIDTHS['stackelberg_fltrust']  = 4.6
LINEWIDTHS['stackelberg_fedgreed'] = 4.6

LINESTYLES = {s: '-' for s in COLORS}
LINESTYLES['ucb']               = '--'
LINESTYLES['thompson_sampling'] = '--'
LINESTYLES['ucb_fltrust']       = '--'
LINESTYLES['ucb_fedgreed']      = '--'
LINESTYLES['thompson_fltrust']  = ':'
LINESTYLES['thompson_fedgreed'] = ':'

WALKER_STRATEGY_ALIASES = {
    'fltg': 'fltrust',
    'stackelberg_fltg': 'stackelberg_fltrust',
    'ucb_fltg': 'ucb_fltrust',
    'thompson_fltg': 'thompson_fltrust',
}

# ── Strategy groups ───────────────────────────────────────────────────────────

STRATEGY_GROUPS = {
    'client': {
        'title_suffix': 'Client Placement Strategies',
        'strategies': [
            'clean_baseline',
            'no_defense',
            'random',
            'ucb',
            'thompson_sampling',
            'true_stackelberg',
        ],
    },
    'combined': {
        'title_suffix': 'Server Aggregation Strategies',
        'strategies': [
            'clean_baseline',
            'no_defense',
            'fltrust',
            'fedgreed',
            'stackelberg_fltrust',
            'ucb_fltrust',
            'thompson_fltrust',
            'stackelberg_fedgreed',
            'ucb_fedgreed',
            'thompson_fedgreed',
        ],
    },
}

# ── Ablation group definitions ────────────────────────────────────────────────

ABLATION_GROUPS = {
    'aint': {
        'title':  'Attack Intensity Ablation',
        'xlabel': 'Attack Intensity',
        'configs': [
            ('aint_03', 'AI = 0.3'),
            ('aint_05', 'AI = 0.5'),
            ('aint_07', 'AI = 0.7'),
        ],
    },
    'bud': {
        'title':  'Defense / Attack Budget Ablation',
        'xlabel': 'Budget Regime',
        'configs': [
            ('bud_def_gt', 'Def > Atk'),
            ('bud_def_eq', 'Def = Atk'),
            ('bud_def_lt', 'Def < Atk'),
        ],
    },
    'oacc': {
        'title':  'Observation Accuracy Ablation',
        'xlabel': 'Observation Accuracy',
        'configs': [
            ('oacc_06', 'Obs = 0.6'),
            ('oacc_08', 'Obs = 0.8'),
            ('oacc_10', 'Obs = 1.0'),
        ],
    },
    'rshu': {
        'title':  'Reshuffle Frequency Ablation',
        'xlabel': 'Reshuffle Frequency',
        'configs': [
            ('rshu_50',   'R = 50'),
            ('rshu_100',  'R = 100'),
            ('rshu_500',  'R = 500'),
            ('rshu_5000', 'R = 5000'),
        ],
    },
    'satk': {
        'title':  'Attack Type Ablation',
        'xlabel': 'Attack Type',
        'configs': [
            ('satk_multi',  'Multi-Attacker'),
            ('satk_single', 'Single-Attacker'),
        ],
    },
    'ncli': {
        'title':  'Number of Clients Ablation',
        'xlabel': 'Number of Clients',
        'configs': [
            ('ncli_20',   'N = 20'),
            ('satk_multi','N = 30'),
            ('ncli_50',   'N = 50'),
            ('ncli_100',  'N = 100'),
        ],
    },
    'astyle': {
        'title':  'Attack Style Ablation',
        'xlabel': 'Attack Style',
        'configs': [
            ('satk_multi',    'Grad Noise'),
            ('astyle_action', 'Action Flip'),
            ('astyle_reward', 'Reward Poison'),
        ],
    },
}

# ── Data helpers ──────────────────────────────────────────────────────────────

def load_grand_csv(label: str) -> pd.DataFrame | None:
    """Return the grand combined CSV for *label*, or None if not found."""
    paths = []
    for root in OUTPUT_ROOTS:
        pattern = os.path.join(
            root,
            f'outputs_*__{label}',
            'performance_csv',
            'grand_all_strategies_all_seeds.csv',
        )
        paths.extend(glob.glob(pattern))
    if not paths:
        return None
    return pd.read_csv(paths[0])


def final_return(df: pd.DataFrame, strategy: str, tail_frac: float = 0.10):
    """Mean validation return in last tail_frac of steps. Returns (mean, std)."""
    sub = df[df['strategy'] == strategy]
    if sub.empty:
        return np.nan, np.nan
    cutoff = sub['step'].max() * (1.0 - tail_frac)
    tail = sub[sub['step'] >= cutoff]
    per_seed = tail.groupby('seed')['training_return'].mean()
    return float(per_seed.mean()), float(per_seed.std(ddof=0) if len(per_seed) > 1 else 0.0)


def ewm_smooth(values: np.ndarray, span: int = 60) -> np.ndarray:
    return pd.Series(values).ewm(span=span, min_periods=1).mean().to_numpy()


def compute_curve(df: pd.DataFrame, strategy: str):
    """Return (steps, smoothed_mean, smoothed_std) across seeds."""
    sub = df[df['strategy'] == strategy].copy()
    if sub.empty:
        return None, None, None
    grp = sub.groupby('step')['training_return']
    mean_raw = grp.mean()
    std_raw  = grp.std(ddof=0).fillna(0)
    steps    = mean_raw.index.to_numpy()
    return steps, ewm_smooth(mean_raw.to_numpy()), ewm_smooth(std_raw.to_numpy())


def canonicalize_strategy_names(df: pd.DataFrame, aliases: dict[str, str]) -> pd.DataFrame:
    """Rename strategy ids to reuse shared plotting metadata."""
    df = df.copy()
    df['strategy'] = df['strategy'].replace(aliases)
    return df


# ── Plot helpers ──────────────────────────────────────────────────────────────

def _legend_handles(strategies: list) -> list:
    return [
        mpatches.Patch(color=COLORS[s], label=LABELS[s])
        for s in strategies
    ]


def plot_learning_curves(group_name: str, group_info: dict,
                         sg_key: str, sg_info: dict, data: dict):
    configs    = group_info['configs']
    strategies = sg_info['strategies']
    n = len(configs)

    fig, axes = plt.subplots(1, n, figsize=(6.8 * n, 5.8), sharey=True)
    if n == 1:
        axes = [axes]

    fig.suptitle(
        f"{group_info['title']} — {sg_info['title_suffix']}",
        fontsize=FIG_TITLE_SIZE, fontweight='bold', y=1.03,
    )

    for ax, (label, display) in zip(axes, configs):
        ax.set_title(display, fontsize=AX_TITLE_SIZE)
        df = data.get(label)

        if df is None:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                    transform=ax.transAxes, color='gray')
            ax.set_xlabel('Training Step')
            continue

        for strategy in strategies:
            steps, mean_s, std_s = compute_curve(df, strategy)
            if steps is None:
                continue
            ax.plot(steps, mean_s,
                    color=COLORS[strategy],
                    linewidth=LINEWIDTHS[strategy],
                    linestyle=LINESTYLES[strategy],
                    label=LABELS[strategy],
                    alpha=0.92)
            ax.fill_between(steps,
                            mean_s - std_s,
                            mean_s + std_s,
                            color=COLORS[strategy],
                            alpha=0.12)

        ax.set_xlabel('Training Step', fontsize=AX_LABEL_SIZE)
        ax.grid(True, alpha=0.25, linestyle=':')
        ax.tick_params(labelsize=TICK_LABEL_SIZE)

    axes[0].set_ylabel('Mean Return', fontsize=AX_LABEL_SIZE)

    ncol = min(4, len(strategies))
    fig.legend(handles=_legend_handles(strategies),
               loc='lower center', ncol=ncol, fontsize=LEGEND_FONT_SIZE,
               bbox_to_anchor=(0.5, -0.14),
               framealpha=0.9)

    plt.tight_layout()
    fname = f'ablation_{group_name}_{sg_key}_curves.png'
    out_path = os.path.join(OUT, '1_learning_curves', fname)
    plt.savefig(out_path, dpi=PLOT_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {out_path}')


def plot_line_chart(group_name: str, group_info: dict,
                   sg_key: str, sg_info: dict, data: dict):
    """Line + marker chart (no std) — used for aint and oacc ablations."""
    configs    = group_info['configs']
    strategies = sg_info['strategies']

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    fig.suptitle(
        f"{group_info['title']} — {sg_info['title_suffix']}",
        fontsize=FIG_TITLE_SIZE, fontweight='bold', y=1.03,
    )

    x_pos = np.arange(len(configs))
    for strategy in strategies:
        means = []
        for label, _ in configs:
            df = data.get(label)
            means.append(final_return(df, strategy)[0] if df is not None else np.nan)
        ax.plot(x_pos, means,
                color=COLORS[strategy],
                linewidth=LINEWIDTHS[strategy],
                linestyle=LINESTYLES[strategy],
                marker='o', markersize=7.5,
                label=LABELS[strategy],
                alpha=0.92)

    ax.set_xticks(x_pos)
    ax.set_xticklabels([d for _, d in configs], fontsize=TICK_LABEL_SIZE)
    ax.set_xlabel(group_info['xlabel'], fontsize=AX_LABEL_SIZE)
    ax.set_ylabel('Mean Final Return', fontsize=AX_LABEL_SIZE)
    ax.grid(True, alpha=0.25, linestyle=':')
    ax.tick_params(labelsize=TICK_LABEL_SIZE)

    ncol = min(4, len(strategies))
    fig.legend(handles=_legend_handles(strategies),
               loc='lower center', ncol=ncol, fontsize=LEGEND_FONT_SIZE,
               bbox_to_anchor=(0.5, -0.14),
               framealpha=0.9)

    plt.tight_layout()
    fname = f'ablation_{group_name}_{sg_key}_line.png'
    out_path = os.path.join(OUT, '2_bar_charts', fname)
    plt.savefig(out_path, dpi=PLOT_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {out_path}')


def plot_bar_chart(group_name: str, group_info: dict,
                   sg_key: str, sg_info: dict, data: dict):
    configs    = group_info['configs']
    strategies = sg_info['strategies']
    n_cfg = len(configs)
    n_s   = len(strategies)

    fig, ax = plt.subplots(figsize=(max(11, 2.4 * n_cfg * n_s / 4), 6.6))
    ax.set_title(
        f"{group_info['title']} — {sg_info['title_suffix']} — Final Performance",
        fontsize=AX_TITLE_SIZE, fontweight='bold',
    )

    x     = np.arange(n_cfg)
    width = 0.8 / n_s

    for i, strategy in enumerate(strategies):
        means = []
        for label, _ in configs:
            df = data.get(label)
            if df is None:
                means.append(np.nan)
            else:
                m, _ = final_return(df, strategy)
                means.append(m)

        offset = (i - n_s / 2 + 0.5) * width
        is_ours = strategy in ('true_stackelberg', 'stackelberg_fltrust', 'stackelberg_fedgreed')
        ax.bar(x + offset, means, width,
               color=COLORS[strategy],
               label=LABELS[strategy],
               alpha=0.85,
               edgecolor='black' if is_ours else 'none',
               linewidth=2.2 if is_ours else 1.0)

    ax.set_xticks(x)
    ax.set_xticklabels([d for _, d in configs], fontsize=TICK_LABEL_SIZE)
    ax.set_xlabel(group_info['xlabel'], fontsize=AX_LABEL_SIZE)
    ax.set_ylabel('Mean Final Return', fontsize=AX_LABEL_SIZE)
    ax.grid(True, axis='y', alpha=0.25, linestyle=':')
    ax.tick_params(labelsize=TICK_LABEL_SIZE)
    ncol = min(4, len(strategies))
    fig.legend(handles=_legend_handles(strategies),
               loc='lower center', ncol=ncol, fontsize=LEGEND_FONT_SIZE,
               bbox_to_anchor=(0.5, -0.10),
               framealpha=0.9)

    plt.tight_layout()
    fname = f'ablation_{group_name}_{sg_key}_bar.png'
    out_path = os.path.join(OUT, '2_bar_charts', fname)
    plt.savefig(out_path, dpi=PLOT_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {out_path}')


# ── Paper figures (saved to figures/ for tmlr.tex) ────────────────────────────

FIGURES_DIR = os.path.join(BASE, 'figures')

PAPER_FIGS = {
    'fig1_cartpole_main': ('aint_05',  'client'),   # single-panel main result
    'fig3_reshuffle':     ('rshu',     'client'),   # bar chart
    'fig4_attack_style':  ('astyle',   'client'),   # bar chart
    'fig5_budget':        ('bud',      'client'),   # bar chart
    'fig6_ncli':          ('ncli',     'client'),   # bar chart
}


def plot_main_result_curves(df: pd.DataFrame, out_dir: str):
    """Two-panel CartPole-v1 learning curves: client placement (L) | combined (R). No std shading."""
    panels = [
        ('Client Placement Strategies',       STRATEGY_GROUPS['client']['strategies']),
        ('Server Aggregation Strategies',      STRATEGY_GROUPS['combined']['strategies']),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.0), sharey=True)

    for ax, (panel_title, strategies) in zip(axes, panels):
        for strategy in strategies:
            steps, mean_s, _ = compute_curve(df, strategy)
            if steps is None:
                continue
            ax.plot(steps, mean_s,
                    color=COLORS[strategy],
                    linewidth=LINEWIDTHS[strategy],
                    linestyle=LINESTYLES[strategy],
                    label=LABELS[strategy],
                    alpha=0.92)
        ax.set_xlabel('Training Round', fontsize=AX_LABEL_SIZE)
        ax.set_xlim(left=0); ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.25, linestyle=':')
        ax.tick_params(labelsize=TICK_LABEL_SIZE)
        ncol = min(3, len(strategies))
        ax.legend(handles=_legend_handles(strategies),
                  loc='upper left', ncol=2, fontsize=MAIN_LEGEND_FONT_SIZE,
                  framealpha=0.9, borderpad=0.45, labelspacing=0.42,
                  handlelength=2.1, columnspacing=1.1)

    axes[0].set_ylabel('Mean Return', fontsize=AX_LABEL_SIZE)
    plt.tight_layout()
    for ext in ('pdf', 'png'):
        p = os.path.join(out_dir, f'fig1_cartpole_main.{ext}')
        plt.savefig(p, dpi=PLOT_DPI, bbox_inches='tight')
        print(f'  Saved: {p}')
    plt.close(fig)


CP_MAIN_PERF_DIR = find_performance_dir(
    'outputs_CartPole-v1_workers30_rounds5000_shuffle_100_'
    'single_attacker_False_attack_0.5_seed0_attack_style_grad_noise__aint_05'
)


def load_cp_main_csv() -> pd.DataFrame | None:
    """Merge individual CartPole main-result CSVs into one DataFrame."""
    dfs = []
    for csv_path in glob.glob(os.path.join(CP_MAIN_PERF_DIR, '*_all_seeds.csv')):
        if 'grand' in os.path.basename(csv_path):
            continue
        df = pd.read_csv(csv_path)
        dfs.append(df[['strategy', 'seed', 'step', 'training_return']])
    if not dfs:
        return None
    return pd.concat(dfs, ignore_index=True)


def save_paper_line(group_name: str, sg_key: str, data: dict, out_dir: str, fig_name: str):
    """Line + marker chart (no std) saved as PDF+PNG to figures/."""
    group_info = ABLATION_GROUPS[group_name]
    sg_info    = STRATEGY_GROUPS[sg_key]
    configs    = group_info['configs']
    strategies = sg_info['strategies']

    fig, ax = plt.subplots(figsize=(8.3, 6.1))

    # Strategies that are unaffected by the x-axis variable are drawn as flat
    # horizontal reference lines (no markers) to avoid implying spurious trends.
    FLAT_STRATEGIES = {'clean_baseline'} if group_name in ('oacc', 'aint') else set()

    x_pos = np.arange(len(configs))
    for strategy in strategies:
        means = []
        for label, _ in configs:
            df = data.get(label)
            means.append(final_return(df, strategy)[0] if df is not None else np.nan)

        if strategy in FLAT_STRATEGIES:
            # Draw as a flat horizontal dashed reference line at the mean value
            flat_val = float(np.nanmean(means))
            ax.axhline(flat_val,
                       color=COLORS[strategy],
                       linewidth=LINEWIDTHS[strategy],
                       linestyle='--',
                       alpha=0.7,
                       label=LABELS[strategy])
        else:
            ax.plot(x_pos, means,
                    color=COLORS[strategy],
                    linewidth=LINEWIDTHS[strategy],
                    linestyle=LINESTYLES[strategy],
                    marker='o', markersize=8.8,
                    label=LABELS[strategy],
                    alpha=0.92)

    ax.set_xticks(x_pos)
    ax.set_xticklabels([d for _, d in configs], fontsize=TICK_LABEL_SIZE)
    ax.set_xlabel(group_info['xlabel'], fontsize=AX_LABEL_SIZE)
    ax.set_ylabel('Mean Final Return', fontsize=AX_LABEL_SIZE)
    ax.grid(True, alpha=0.25, linestyle=':')
    ax.tick_params(labelsize=TICK_LABEL_SIZE)
    ncol = min(3, len(strategies))
    fig.legend(handles=_legend_handles(strategies),
               loc='lower center', ncol=ncol, fontsize=PAPER_ABLATION_LEGEND_FONT_SIZE,
               bbox_to_anchor=(0.5, -0.12), framealpha=0.9,
               borderpad=0.5, labelspacing=0.45, handlelength=2.2,
               columnspacing=1.15)

    plt.tight_layout()
    for ext in ('pdf', 'png'):
        p = os.path.join(out_dir, f'{fig_name}.{ext}')
        plt.savefig(p, dpi=PLOT_DPI, bbox_inches='tight')
        print(f'  Saved: {p}')
    plt.close(fig)


def save_paper_bar(group_name: str, sg_key: str, data: dict, out_dir: str, fig_name: str):
    """Re-render a bar chart and save as PDF+PNG to figures/ dir."""
    group_info = ABLATION_GROUPS[group_name]
    sg_info    = STRATEGY_GROUPS[sg_key]
    configs    = group_info['configs']
    strategies = sg_info['strategies']
    n_cfg = len(configs); n_s = len(strategies)

    fig, ax = plt.subplots(figsize=(max(10.4, 2.45 * n_cfg * n_s / 4), 6.2))

    x     = np.arange(n_cfg)
    width = 0.8 / n_s

    for i, strategy in enumerate(strategies):
        means = []
        for label, _ in configs:
            df = data.get(label)
            means.append(final_return(df, strategy)[0] if df is not None else np.nan)
        offset = (i - n_s / 2 + 0.5) * width
        is_ours = strategy in ('true_stackelberg', 'stackelberg_fltrust', 'stackelberg_fedgreed')
        ax.bar(x + offset, means, width,
               color=COLORS[strategy], label=LABELS[strategy],
               alpha=0.85,
               edgecolor='black' if is_ours else 'none',
               linewidth=2.6 if is_ours else 1.15)

    ax.set_xticks(x)
    ax.set_xticklabels([d for _, d in configs], fontsize=TICK_LABEL_SIZE)
    ax.set_xlabel(group_info['xlabel'], fontsize=AX_LABEL_SIZE)
    ax.set_ylabel('Mean Final Return', fontsize=AX_LABEL_SIZE)
    ax.grid(True, axis='y', alpha=0.25, linestyle=':')
    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=TICK_LABEL_SIZE)
    ncol = min(3, len(strategies))
    fig.legend(handles=_legend_handles(strategies),
               loc='lower center', ncol=ncol, fontsize=PAPER_ABLATION_LEGEND_FONT_SIZE,
               bbox_to_anchor=(0.5, -0.12), framealpha=0.9,
               borderpad=0.5, labelspacing=0.45, handlelength=2.2,
               columnspacing=1.15)

    plt.tight_layout()
    for ext in ('pdf', 'png'):
        p = os.path.join(out_dir, f'{fig_name}.{ext}')
        plt.savefig(p, dpi=PLOT_DPI, bbox_inches='tight')
        print(f'  Saved: {p}')
    plt.close(fig)


# ── HalfCheetah main figure ───────────────────────────────────────────────────

HC_PERF_DIR = find_performance_dir(
    'outputs_HalfCheetah-v2_workers30_rounds5000_shuffle_100_'
    'single_attacker_False_attack_0.5_seed0_attack_style_grad_noise__hc_satk_multi'
)

HC_CLIENT_STRATEGIES = STRATEGY_GROUPS['client']['strategies']


def load_hc_grand_csv() -> pd.DataFrame | None:
    """Merge individual HC strategy CSVs into one grand DataFrame."""
    dfs = []
    for csv_path in glob.glob(os.path.join(HC_PERF_DIR, '*_all_seeds.csv')):
        if 'grand' in os.path.basename(csv_path):
            continue
        df = pd.read_csv(csv_path)
        dfs.append(df[['strategy', 'seed', 'step', 'training_return']])
    if not dfs:
        return None
    return pd.concat(dfs, ignore_index=True)


def plot_hc_main_result_curves(df: pd.DataFrame, out_dir: str):
    """Two-panel HalfCheetah-v2 learning curves: client placement (L) | combined (R)."""
    panels = [
        ('Client Placement Strategies',  HC_CLIENT_STRATEGIES),
        ('Server Aggregation Strategies', STRATEGY_GROUPS['combined']['strategies']),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.0), sharey=True)

    for ax, (panel_title, strategies) in zip(axes, panels):
        for strategy in strategies:
            steps, mean_s, _ = compute_curve(df, strategy)
            if steps is None:
                continue
            ax.plot(steps, mean_s,
                    color=COLORS[strategy],
                    linewidth=LINEWIDTHS[strategy],
                    linestyle=LINESTYLES[strategy],
                    label=LABELS[strategy],
                    alpha=0.92)
        ax.set_xlabel('Training Round', fontsize=AX_LABEL_SIZE)
        ax.set_xlim(left=0)
        ax.grid(True, alpha=0.25, linestyle=':')
        ax.tick_params(labelsize=TICK_LABEL_SIZE)
        ax.legend(handles=_legend_handles(strategies),
                  loc='upper left', ncol=2, fontsize=MAIN_LEGEND_FONT_SIZE,
                  framealpha=0.9, borderpad=0.45, labelspacing=0.42,
                  handlelength=2.1, columnspacing=1.1)

    axes[0].set_ylabel('Mean Return', fontsize=AX_LABEL_SIZE)
    plt.tight_layout()
    for ext in ('pdf', 'png'):
        p = os.path.join(out_dir, f'fig2_halfcheetah_main.{ext}')
        plt.savefig(p, dpi=PLOT_DPI, bbox_inches='tight')
        print(f'  Saved: {p}')
    plt.close(fig)


# ── Walker2d main figure ──────────────────────────────────────────────────────

WALKER_PERF_DIR = find_performance_dir(
    'outputs_Walker2d-v5_workers30_rounds5000_shuffle_100_'
    'single_attacker_False_attack_0.5_seed0_attack_style_grad_noise'
)


def load_walker_grand_csv() -> pd.DataFrame | None:
    """Merge individual Walker2d strategy CSVs into one grand DataFrame."""
    dfs = []
    for csv_path in glob.glob(os.path.join(WALKER_PERF_DIR, '*_all_seeds.csv')):
        if 'grand' in os.path.basename(csv_path):
            continue
        df = pd.read_csv(csv_path)
        dfs.append(df[['strategy', 'seed', 'step', 'training_return']])
    if not dfs:
        return None
    return canonicalize_strategy_names(pd.concat(dfs, ignore_index=True),
                                       WALKER_STRATEGY_ALIASES)


def plot_walker_main_result_curves(df: pd.DataFrame, out_dir: str):
    """Two-panel Walker2d-v5 learning curves: client placement (L) | combined (R)."""
    panels = [
        ('Client Placement Strategies',  HC_CLIENT_STRATEGIES),
        ('Server Aggregation Strategies', STRATEGY_GROUPS['combined']['strategies']),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.0), sharey=True)

    for ax, (panel_title, strategies) in zip(axes, panels):
        for strategy in strategies:
            steps, mean_s, _ = compute_curve(df, strategy)
            if steps is None:
                continue
            ax.plot(steps, mean_s,
                    color=COLORS[strategy],
                    linewidth=LINEWIDTHS[strategy],
                    linestyle=LINESTYLES[strategy],
                    label=LABELS[strategy],
                    alpha=0.92)
        ax.set_xlabel('Training Round', fontsize=AX_LABEL_SIZE)
        ax.set_xlim(left=0)
        ax.grid(True, alpha=0.25, linestyle=':')
        ax.tick_params(labelsize=TICK_LABEL_SIZE)
        ax.legend(handles=_legend_handles(strategies),
                  loc='upper left', ncol=2, fontsize=MAIN_LEGEND_FONT_SIZE,
                  framealpha=0.9, borderpad=0.45, labelspacing=0.42,
                  handlelength=2.1, columnspacing=1.1)

    axes[0].set_ylabel('Mean Return', fontsize=AX_LABEL_SIZE)
    plt.tight_layout()
    for ext in ('pdf', 'png'):
        p = os.path.join(out_dir, f'fig9_walker2d_main.{ext}')
        plt.savefig(p, dpi=PLOT_DPI, bbox_inches='tight')
        print(f'  Saved: {p}')
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--paper-out-dir', default=FIGURES_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.join(OUT, '1_learning_curves'), exist_ok=True)
    os.makedirs(os.path.join(OUT, '2_bar_charts'),      exist_ok=True)
    os.makedirs(args.paper_out_dir, exist_ok=True)

    # Load all unique config CSVs once
    all_labels = {
        label
        for group_info in ABLATION_GROUPS.values()
        for label, _ in group_info['configs']
    }
    data: dict[str, pd.DataFrame] = {}
    for label in sorted(all_labels):
        df = load_grand_csv(label)
        if df is not None:
            data[label] = df
            print(f'Loaded  {label}: {len(df):,} rows')
        else:
            print(f'Missing {label}')

    print()

    # Generate ablation figures
    LINE_GROUPS = {'aint', 'oacc'}
    for group_name, group_info in ABLATION_GROUPS.items():
        print(f'── {group_name} ──')
        for sg_key, sg_info in STRATEGY_GROUPS.items():
            plot_learning_curves(group_name, group_info, sg_key, sg_info, data)
            if group_name in LINE_GROUPS:
                plot_line_chart(group_name, group_info, sg_key, sg_info, data)
            else:
                plot_bar_chart(group_name, group_info, sg_key, sg_info, data)

    # Generate paper figures → figures/
    print('\n── Paper figures ──')
    # Fig 1: CartPole main result
    cp_df = load_cp_main_csv()
    if cp_df is not None:
        plot_main_result_curves(cp_df, args.paper_out_dir)
    else:
        print('Missing CartPole main-result data — skipping fig1')

    # Fig 2: HalfCheetah main result
    hc_df = load_hc_grand_csv()
    if hc_df is not None:
        plot_hc_main_result_curves(hc_df, args.paper_out_dir)
    else:
        print('Missing HalfCheetah data — skipping fig2')

    # Fig 9: Walker2d main result
    walker_df = load_walker_grand_csv()
    if walker_df is not None:
        plot_walker_main_result_curves(walker_df, args.paper_out_dir)
    else:
        print('Missing Walker2d data — skipping fig9')

    # Fig 3-6: bar charts
    save_paper_bar('rshu',   'client', data, args.paper_out_dir, 'fig3_reshuffle')
    save_paper_bar('astyle', 'client', data, args.paper_out_dir, 'fig4_attack_style')
    save_paper_bar('bud',    'client', data, args.paper_out_dir, 'fig5_budget')
    save_paper_bar('ncli',   'client', data, args.paper_out_dir, 'fig6_ncli')
    # Fig 7-8: line charts
    save_paper_line('aint',  'client', data, args.paper_out_dir, 'fig7_attack_intensity')
    save_paper_line('oacc',  'client', data, args.paper_out_dir, 'fig8_obs_accuracy')

    print('\nAll done.')


if __name__ == '__main__':
    main()
