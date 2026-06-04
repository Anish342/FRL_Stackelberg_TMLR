import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent

def normalize_returns_df(df: pd.DataFrame) -> pd.DataFrame:
    """Support both old long format and new wide format CSV exports."""
    id_cols = ['step', 'strategy'] + (['seed'] if 'seed' in df.columns else [])
    if {'step', 'strategy', 'type', 'return'}.issubset(df.columns):
        keep = id_cols + ['type', 'return']
        return df[[c for c in keep if c in df.columns]].copy()
    if {'step', 'strategy', 'training_return', 'validation_return'}.issubset(df.columns):
        long_df = df[id_cols + ['training_return', 'validation_return']].melt(
            id_vars=id_cols,
            value_vars=['training_return', 'validation_return'],
            var_name='type',
            value_name='return',
        )
        long_df['type'] = long_df['type'].map({
            'training_return': 'training',
            'validation_return': 'validation',
        })
        return long_df
    raise ValueError(f"Unsupported CSV format. Columns found: {list(df.columns)}")

# Config  —  bud_def_lt: 30 workers, attack=0.5, grad_noise, defense < attack
seeds = [2]
attack_value = 0.5
num_workers = 30
num_rounds = 5000

RUN_DIR_NAME = 'outputs_Walker2d-v5_workers30_rounds5000_shuffle_100_single_attacker_False_attack_0.5_seed0_attack_style_grad_noise'
BASE_DIR = BASE / RUN_DIR_NAME / 'performance_csv'
if not BASE_DIR.is_dir():
    BASE_DIR = BASE / 'outputs' / RUN_DIR_NAME / 'performance_csv'

# Group 1: client-selection strategies (plain mean aggregation)
GROUP1_STRATEGIES = [
    'clean_baseline',
    'no_defense',
    'random',
    'true_stackelberg',
    'ucb',
    'thompson_sampling',
]

# Group 2: gradient aggregation strategies and combinations
GROUP2_STRATEGIES = [
    'fltrust',
    'divfl',
    'stackelberg_fltrust',
    'ucb_fltrust',
    'thompson_fltrust',
    'stackelberg_divfl',
    'ucb_divfl',
    'thompson_divfl',
]

# Human-readable legend labels
LABELS = {
    'clean_baseline':    'Clean Baseline',
    'no_defense':        'No Defense',
    'random':            'Random',
    'true_stackelberg':  'Stackelberg',
    'ucb':               'UCB',
    'thompson_sampling': 'Thompson Sampling',
    'fltrust':           'FLTrust',
    'divfl':             'DivFL',
    'stackelberg_fltrust': 'Stackelberg + FLTrust',
    'ucb_fltrust':         'UCB + FLTrust',
    'thompson_fltrust':    'Thompson + FLTrust',
    'stackelberg_divfl':   'Stackelberg + DivFL',
    'ucb_divfl':           'UCB + DivFL',
    'thompson_divfl':      'Thompson + DivFL',
}

ALL_STRATEGIES = GROUP1_STRATEGIES + GROUP2_STRATEGIES

# Load all available CSVs
all_data = []
for strategy in ALL_STRATEGIES:
    fpath = BASE_DIR / f'{strategy}_all_seeds.csv'
    try:
        df = normalize_returns_df(pd.read_csv(fpath))
        all_data.append(df)
        print(f"Loaded {strategy}")
    except FileNotFoundError:
        print(f"Warning: not found — {strategy}_all_seeds.csv")

if not all_data:
    raise ValueError("No data files were found!")

combined_df = pd.concat(all_data, ignore_index=True)


def plot_group(strategies, fig_title_suffix, filename):
    """Plot training and validation returns for a given list of strategies."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(fig_title_suffix, fontsize=13, y=1.01)

    for ax, data_type, title in [
        (axes[0], 'training',   'Training Returns (Smoothed)'),
        (axes[1], 'validation', 'Validation Returns (Smoothed)'),
    ]:
        for strategy in strategies:
            subset = combined_df[
                (combined_df['strategy'] == strategy) &
                (combined_df['type'] == data_type)
            ].copy()

            if len(subset) == 0:
                continue

            grouped = subset.groupby('step')['return'].agg(['mean', 'std', 'count']).reset_index()
            grouped['std'] = grouped['std'].fillna(0.0)

            smoothed_mean = grouped['mean'].ewm(alpha=0.1, adjust=False).mean()
            smoothed_std  = grouped['std'].ewm(alpha=0.1, adjust=False).mean()
            ci = 1.96 * smoothed_std / np.sqrt(grouped['count'])

            label = LABELS.get(strategy, strategy)
            line = ax.plot(grouped['step'], smoothed_mean, label=label, linewidth=2)
            color = line[0].get_color()
            # ax.fill_between(grouped['step'],
            #                 smoothed_mean - ci,
            #                 smoothed_mean + ci,
            #                 color=color, alpha=0.2)

        ax.set_title(title)
        ax.set_xlabel('Training Steps')
        ax.set_ylabel('Episode Return')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=600, bbox_inches='tight')
    print(f"Saved: {filename}")
    plt.show()


prefix = 'bud_def_lt_workers30_attack0.5_gradnoise_def_lt_atk'

# Fig 1 — client-selection strategies
plot_group(
    GROUP1_STRATEGIES,
    fig_title_suffix='Client Placement Defenses — Defense < Attack Budget (30 workers, grad_noise, α=0.5)',
    filename=BASE / f"{prefix}_client_selection.pdf",
)

# Fig 2 — aggregation strategies and combinations
plot_group(
    GROUP2_STRATEGIES,
    fig_title_suffix='Server Aggregation Defenses & Combinations — Defense < Attack Budget (30 workers, grad_noise, α=0.5)',
    filename=BASE / f"{prefix}_aggregation_combined.pdf",
)

# Summary statistics for all strategies
print("\n=== Summary Statistics ===")
for data_type in ['training', 'validation']:
    print(f"\n{data_type.capitalize()} - Final Returns:")
    for strategy in ALL_STRATEGIES:
        strategy_data = combined_df[
            (combined_df['strategy'] == strategy) &
            (combined_df['type'] == data_type)
        ]
        if len(strategy_data) == 0:
            continue
        final_returns = []
        for seed in seeds:
            seed_data = strategy_data[strategy_data['seed'] == seed]
            if len(seed_data) > 0:
                final_returns.append(seed_data.loc[seed_data['step'].idxmax(), 'return'])
        if final_returns:
            label = LABELS.get(strategy, strategy)
            print(f"  {label:30s}: {np.mean(final_returns):.2f} ± {np.std(final_returns):.2f}")
