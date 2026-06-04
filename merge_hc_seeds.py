#!/usr/bin/env python3
"""
Rebuild *_all_seeds.csv and grand_all_strategies_all_seeds.csv
from all seed_X subfolders in the hc_satk_multi performance_csv directory.
"""

import argparse
import glob
import os
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
DEFAULT_RUN_NAME = (
    'outputs_HalfCheetah-v2_workers30_rounds5000_shuffle_100_'
    'single_attacker_False_attack_0.5_seed0_attack_style_grad_noise__hc_satk_multi'
)
DEFAULT_PERF_DIR = (
    BASE
    / DEFAULT_RUN_NAME
    / 'performance_csv'
)
if not DEFAULT_PERF_DIR.is_dir():
    DEFAULT_PERF_DIR = BASE / 'outputs' / DEFAULT_RUN_NAME / 'performance_csv'

parser = argparse.ArgumentParser()
parser.add_argument(
    '--perf-dir',
    default=str(DEFAULT_PERF_DIR),
    help='Directory containing seed_X subfolders with per-strategy performance CSVs.',
)
args = parser.parse_args()

PERF_DIR = args.perf_dir
seed_dirs = sorted(glob.glob(os.path.join(PERF_DIR, 'seed_*')))
print(f"Found {len(seed_dirs)} seed dirs: {[os.path.basename(d) for d in seed_dirs]}")

if not seed_dirs:
    raise SystemExit(f"No seed_* directories found in {PERF_DIR}")

strategies = [
    os.path.basename(f).replace('_performance.csv', '')
    for f in glob.glob(os.path.join(seed_dirs[0], '*_performance.csv'))
]
print(f"Strategies: {sorted(strategies)}\n")

# Rebuild *_all_seeds.csv
for strategy in sorted(strategies):
    rows = []
    for seed_dir in seed_dirs:
        csv_path = os.path.join(seed_dir, f'{strategy}_performance.csv')
        if not os.path.exists(csv_path):
            print(f"  WARNING: missing {csv_path}")
            continue
        rows.append(pd.read_csv(csv_path))
    if rows:
        combined = pd.concat(rows, ignore_index=True)
        out_path = os.path.join(PERF_DIR, f'{strategy}_all_seeds.csv')
        combined.to_csv(out_path, index=False)
        print(f"  {strategy}_all_seeds.csv — {combined['seed'].nunique()} seeds, {len(combined)} rows")

# Rebuild grand CSV
print("\nRebuilding grand CSV...")
grand_rows = []
for path in glob.glob(os.path.join(PERF_DIR, '*_all_seeds.csv')):
    if 'grand' in os.path.basename(path):
        continue
    df = pd.read_csv(path)
    keep = [c for c in ('strategy', 'seed', 'step', 'training_return', 'validation_return') if c in df.columns]
    grand_rows.append(df[keep])

grand = pd.concat(grand_rows, ignore_index=True)
cols = [c for c in ('strategy', 'seed', 'step', 'training_return', 'validation_return') if c in grand.columns]
grand = grand[cols].sort_values(['strategy', 'seed', 'step'])
out = os.path.join(PERF_DIR, 'grand_all_strategies_all_seeds.csv')
grand.to_csv(out, index=False)
print(f"  grand CSV: {grand['seed'].nunique()} seeds, {grand['strategy'].nunique()} strategies, {len(grand)} rows")
print("\nDone! Re-run ablation_plot.py to regenerate fig2.")
