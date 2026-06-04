# FRL-CDPS: Stackelberg Defense for Federated Reinforcement Learning

This repository contains a PyTorch implementation of federated reinforcement learning experiments with Stackelberg game-theoretic client defense and placement. The code evaluates how a budget-constrained defender should protect clients when a strategic attacker observes defenses imperfectly and chooses attacks against high-impact workers.

The implementation supports CartPole, HalfCheetah, and Walker2d experiments, adversarial attacks at the action, reward, observation, and gradient levels, and comparisons against random, bandit, Stackelberg, and robust aggregation baselines.

<p align="center">
  <img src="figures/fig1_cartpole_main.png" width="31%" alt="CartPole main result">
  <img src="figures/fig2_halfcheetah_main.png" width="31%" alt="HalfCheetah main result">
  <img src="figures/fig9_walker2d_main.png" width="31%" alt="Walker2d main result">
</p>

## Algorithms

### Client defense / placement

| Strategy id | Description |
| --- | --- |
| `clean_baseline` | No attack and no defense. |
| `no_defense` | Attack enabled with no defender response. |
| `random` | Budget-constrained random defense assignment. |
| `ucb` | UCB-style online defense selection from attack observations. |
| `thompson_sampling` | Thompson sampling defense selection from attack observations. |
| `true_stackelberg` | Stackelberg defender that commits first and anticipates the attacker's budgeted response. |

### Server-side aggregation and combined defenses

| Strategy id | Description |
| --- | --- |
| `fltg` / `fltrust` | FLTrust/FLTG-style robust aggregation baseline, depending on the environment file. |
| `fedgreed` | Greedy robust aggregation based on gradient distance. |
| `stackelberg_fltg`, `ucb_fltg`, `thompson_fltg` | Client defense combined with FLTG aggregation. |
| `stackelberg_fltrust`, `ucb_fltrust`, `thompson_fltrust` | Client defense combined with FLTrust-style aggregation. |
| `stackelberg_fedgreed`, `ucb_fedgreed`, `thompson_fedgreed` | Client defense combined with FedGreed aggregation. |

## Environments

| File | Default environment | Notes |
| --- | --- | --- |
| `cartpole.py` | `CartPole-v1` | Discrete-control benchmark. |
| `halfcheetah.py` | `HalfCheetah-v2` | MuJoCo continuous-control benchmark. |
| `walker2d.py` | `Walker2d-v5` | MuJoCo/Gymnasium continuous-control benchmark. |

## Attacks and game parameters

Supported attack styles:

| Argument | Description |
| --- | --- |
| `grad_noise` | Adds damage-scaled random noise to attacker gradients. |
| `action_flip` | Flips discrete actions for attacked workers. |
| `reward_poison` | Scales or corrupts worker rewards. |
| `obs_noise` | Adds observation noise for attacked workers. |

Important experiment arguments:

| Argument | Meaning |
| --- | --- |
| `--defense-budget` | Defender budget ratio. |
| `--attack-budget` | Attacker budget ratio. |
| `--attack-intensity` | Base attack strength. |
| `--reshuffle-freq` | Number of rounds between game-parameter reshuffles. |
| `--obs-accuracy` | Probability that attacker/defender observations are correct. |
| `--defense-strength` | Probability that a defended client blocks an attack. |
| `--single-attacker` | Restrict attacks to the single best attacker when true. |
| `--num-clients` | Number of federated workers. |
| `--multiple-run` | Number of seeds to run. |
| `--seed` | First random seed. |
| `--label` | Suffix appended to the output directory. |
| `--only-strategy` | Run one strategy instead of the full comparison suite. |

## Installation

Create a Python environment and install the common dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For CUDA, install the PyTorch build that matches your driver and CUDA version. For MuJoCo tasks, make sure the MuJoCo backend for the selected Gym/Gymnasium version is working before running `halfcheetah.py` or `walker2d.py`.

## Quick start

Run a short CartPole smoke test with only the Stackelberg strategy:

```bash
python cartpole.py \
  --only-strategy true_stackelberg \
  --multiple-run 1 \
  --max-rounds 200 \
  --num-clients 10 \
  --attack-style grad_noise \
  --attack-intensity 0.5 \
  --label smoke_test
```

Run the default full CartPole comparison:

```bash
python cartpole.py \
  --multiple-run 3 \
  --seed 0 \
  --num-clients 30 \
  --attack-style grad_noise \
  --attack-intensity 0.5 \
  --reshuffle-freq 100 \
  --label aint_05
```

Run HalfCheetah and Walker2d main experiments:

```bash
python halfcheetah.py \
  --multiple-run 3 \
  --seed 0 \
  --num-clients 30 \
  --attack-style grad_noise \
  --attack-intensity 0.5 \
  --reshuffle-freq 100 \
  --label hc_satk_multi

python walker2d.py \
  --multiple-run 3 \
  --seed 0 \
  --num-clients 30 \
  --attack-style grad_noise \
  --attack-intensity 0.5 \
  --reshuffle-freq 100
```

Each run writes an `outputs_*` directory with per-strategy checkpoints, summaries, and CSVs. The plotting-ready CSVs are written under:

```text
outputs_*/performance_csv/
```

Generated outputs and checkpoints are intentionally ignored by git. They are large and should be regenerated, archived separately, or tracked with Git LFS if needed.

## Reproducing figures

The paper-ready figures are stored in `figures/`. To regenerate them after producing the required experiment outputs:

```bash
python ablation_plot.py --paper-out-dir figures
```

For Walker2d-only plotting:

```bash
python plot_walker_main.py \
  --run-dir outputs_Walker2d-v5_workers30_rounds5000_shuffle_100_single_attacker_False_attack_0.5_seed0_attack_style_grad_noise \
  --out-dir figures \
  --out-stem fig9_walker2d_main
```

To rebuild HalfCheetah all-seed CSVs from `seed_*` subdirectories:

```bash
python merge_hc_seeds.py \
  --perf-dir outputs_HalfCheetah-v2_workers30_rounds5000_shuffle_100_single_attacker_False_attack_0.5_seed0_attack_style_grad_noise__hc_satk_multi/performance_csv
```

## Repository layout

| Path | Purpose |
| --- | --- |
| `cartpole.py` | CartPole FRL Stackelberg experiment driver. |
| `halfcheetah.py` | HalfCheetah FRL Stackelberg experiment driver. |
| `walker2d.py` | Walker2d FRL Stackelberg experiment driver. |
| `ablation_plot.py` | Generates the main and ablation figures from experiment CSVs. |
| `plot_walker_main.py` | Regenerates Walker2d main learning-curve figures. |
| `plots.py` | Legacy helper for selected comparison plots. |
| `merge_hc_seeds.py` | Rebuilds HalfCheetah combined CSVs from per-seed CSV folders. |
| `figures/` | Paper-ready PNG/PDF figures. |
| `FRL.png` | Additional project image asset. |

## Citation

The paper metadata is not finalized in this checkout. Add the final TMLR title, author list, and BibTeX entry here before public release.
