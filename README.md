# Learn to Match

Code for the paper **"Learn to Match: Two-Sided Matching with Temporally
Extended Feedback"** (AAAI 2027). The extended version with the appendix is at
[arXiv:2606.06744](https://arxiv.org/abs/2606.06744).

The repository holds the matching-market environment, the two multi-agent RL
methods (IPPO and MAPPO), the four bandit baselines (RR-ETC, CA-ETC, UCB-D4,
CA-TS), and the scripts that produce every figure and table of the main text
and the appendix.

## Contents

```
learn2match/
  hirerl/                  the market environment (JAX): phases, action masks,
                           observation models, metrics, policy network
  asym-pref-hirerl/        the environment used in the paper, in which the two
                           sides of a pair value each other differently, and
                           one entry point per method on it
  examples/                IPPO trainer, evaluation, multi-seed runner, and the
                           script that merges all methods into one figure
  mappo-hirerl/            MAPPO: centralized critic and trainer
  ca-etc-hirerl/           CA-ETC
  adaptive-bandit-hirerl/  UCB-D4 and CA-TS
Decentralized Two-Sided Bandit Learning in Matching Market/rr-etc-hirerl/
                           RR-ETC (the folder is named after the paper it
                           implements)
jax_pbt/                   PPO and network building blocks used by the trainers
graphs/                    scripts for the figure PDFs and the significance tests
reproduce/                 one shell script per stage, with the exact commands
```

All experiments in the paper run on the environment in
`learn2match/asym-pref-hirerl/`. It subclasses the environment in
`learn2match/hirerl/`, in which both sides of a pair share one value, and the
baselines there are ported the same way. Code comments call that shared-value
environment and its baselines "the submitted model" or "the submitted code";
setting the tastes equal to the types (`u = x`, `v = y`) recovers it, and the
`test_asym_*.py` files check this.

## Installation

```bash
git clone https://github.com/Nashisaishi/Learn2Match.git
cd Learn2Match
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the paper's runs (Python 3.11).
For GPU training install the CUDA build of JAX, for example
`pip install "jax[cuda12]==0.8.2"`. All commands below are run from the
repository root.

To check the installation, run

```bash
bash reproduce/smoke_test.sh
```

It runs the unit tests of the environment and the baselines, and then a 5x5
market for 30 periods through every stage (baselines, IPPO and MAPPO training,
merge, figures). It needs no GPU and takes about ten minutes. The scripts use
the `python` on the path; set `PY=/path/to/python` to choose another.

## Experiments

Every figure compares six methods on the same 32 markets and shows five
panels: worker regret, firm regret, friction loss, execution loss, and social
welfare. A setting is a market size, a horizon, and an observation model.

| Setting | Size | T | Observation model | Where in the paper |
|---|---|---|---|---|
| `nonoise_20x20` | 20x20 | 600 | low noise | main text (small market, low noise) |
| `100x100` | 100x100 | 800 | sigmoid revelation | main text (large market) |
| `shrink_100x100` | 100x100 | 800 | shrinking noise | main text (large market, shrinking noise) |
| `20x20` | 20x20 | 600 | sigmoid revelation | Appendix A, small market |
| `shrink_20x20` | 20x20 | 600 | shrinking noise | Appendix A, small market |
| `100x100_T20k` | 100x100 | 20,000 | sigmoid revelation | Appendix A, long horizon |
| `shrink_100x100_T20k` | 100x100 | 20,000 | shrinking noise | Appendix A, long horizon |

The observation models are set by these flags (`reproduce/common.sh`):

| Model | Flags |
|---|---|
| sigmoid revelation | `--revelation_model scaled_noisy --sigma_interview 1 --sigma_match 0.6 --lambda_reveal 1` |
| shrinking noise | `--revelation_model shrinking_noise --sigma_reveal 3.0 --sigma_interview 1 --sigma_match 0.6 --lambda_reveal 1` |
| low noise | `--revelation_model scaled_noisy --sigma_interview 0.000001 --sigma_match 0 --lambda_reveal 100` |

Markets have profile dimension `d = 3`, non-negative profiles, and no outside
option (`--d 3 --non_negative_features --outside_option=-1e9`). The
environment has a third value of `--revelation_model`, `carryover`, which the
paper does not use.

## Reproducing the results

The scripts in `reproduce/` hold the commands. Each takes setting names as
arguments and runs all of its settings when given none. Run outputs go to
`eval_runs/`.

| Step | Script | What it does | Hardware and time |
|---|---|---|---|
| 1 | `01_baselines.sh` | RR-ETC, CA-ETC (both versions), UCB-D4 and CA-TS in the seven settings, and RR-ETC at T = 60,000 | T = 600 and 800: minutes on a CPU. T >= 20,000: about half an hour per run on a GPU, an hour for T = 60,000 |
| 2 | `02_train_marl.sh` | trains IPPO and MAPPO in the five settings with T = 600 or 800 and evaluates the final policies | two 24 GB GPUs: about 1 hour per 20x20 setting, about 7.5 hours per 100x100 setting |
| 3 | `03_eval_long_horizon.sh` | evaluates the T = 800 policies of the 100x100 market for 20,000 periods, without retraining | about 20 minutes per policy on a GPU |
| 4 | `04_figures.sh` | merges the runs of each setting, draws the figures, the learning curves, and runs the significance tests | minutes on a CPU |
| 5 | `05_rr_etc_5x5.sh` | the 5x5 comparison of RR-ETC and CA-ETC that checks the RR-ETC port (Appendix C) | CPU |

```bash
bash reproduce/01_baselines.sh
bash reproduce/02_train_marl.sh
bash reproduce/03_eval_long_horizon.sh
bash reproduce/04_figures.sh
bash reproduce/05_rr_etc_5x5.sh
```

One setting on its own, for example the low-noise figure of the main text:

```bash
bash reproduce/01_baselines.sh nonoise_20x20
bash reproduce/02_train_marl.sh nonoise_20x20
bash reproduce/04_figures.sh nonoise_20x20
```

Environment variables: `GPUS` (GPU ids for IPPO and MAPPO, default `0,1`;
`GPUS=0` for a single GPU), `PY` (python interpreter), `USE_WANDB=1` (log to
your Weights & Biases account; off by default). The IPPO and MAPPO runner
starts one process per seed on CUDA; set `JAX_PLATFORMS=cpu` to run without a
GPU, as the smoke test does. The baselines run on whatever device JAX picks.

### Outputs

| Path | Content |
|---|---|
| `eval_runs/<method>_asym_<setting>/` | one run: per-period CSVs (`cumulative_regret_welfare.csv`, `cumulative_sides.csv`, `cumulative_friction.csv`, ...). IPPO and MAPPO have one `seed<i>/` folder per training seed and the policies in `checkpoints/` |
| `eval_runs/figures/<setting>/` | the figure of that setting with CA-ETC's decentralized search (main text and Appendix A): one CSV and PDF per panel, `<setting>_grid.pdf` as printed in the paper, and `summary_final.csv` with the values at t = T |
| `eval_runs/figures_central_ca_etc/<setting>/` | the same figure with the centrally computed CA-ETC variant (Appendix C) |
| `eval_runs/figures/rr_etc_100x100_T60k/` | RR-ETC at T = 60,000 (Appendix A) |
| `eval_runs/figures/learning_curves/` | IPPO and MAPPO learning curves (Appendix C) |
| `eval_runs/figures/final_regret_tests.txt` | seed-level significance tests for the final-regret tables (Appendix A) |
| `eval_runs/rr_etc_vs_ca_etc_5x5/` | the 5x5 RR-ETC and CA-ETC comparison (Appendix C) |

The panels of a figure are these files:

| Panel | File |
|---|---|
| worker regret | `cumulative_worker_regret_true.csv` |
| firm regret | `cumulative_firm_regret_true.csv` |
| friction loss | `cumulative_friction_loss.csv` |
| execution loss | `cumulative_execution_loss.csv` |
| social welfare | `cumulative_social_welfare_true.csv` |

All five are cumulative over periods and valued at the true pair values.
Friction and execution loss are means of the two sides, so friction loss +
execution loss = (worker regret + firm regret) / 2 in every period. Columns
are `ppo_*` (IPPO) and `mappo_*` with the mean and a 95% Student-t interval
across training seeds, and `rretc_mean`, `caetc_mean`, `ucbd4_mean`,
`cats_mean` for the baselines. `cumulative_worker_regret.csv`,
`cumulative_firm_regret.csv` and `cumulative_social_welfare.csv` (without
`_true`) value matches at the agents' beliefs and are not used in the paper.

### The methods

| Method | Entry point (in `learn2match/asym-pref-hirerl/`) | Notes |
|---|---|---|
| IPPO | `run_asym_multiseed.py --train_script train_asym_ippo.py` | 6 training seeds at 20x20, 5 at 100x100 |
| MAPPO | `run_asym_multiseed.py --train_script train_asym_mappo.py` | centralized critic during training only |
| RR-ETC | `run_asym_rr_etc.py` | oracle-assisted; exact ranking rule at T = 600 and 800, tolerance 1.3 (`--eps_w 1.3 --eps_f 1.3`) at T >= 20,000 |
| CA-ETC | `run_asym_ca_etc.py --gs_search` | Gale-Shapley is played out in the market from each agent's own estimates; no oracle |
| CA-ETC, centrally computed matching | `run_asym_ca_etc.py` | appendix variant: one-step Gale-Shapley on all agents' estimated rankings |
| UCB-D4, CA-TS | `run_asym_bandit.py --algo ucb_d4` / `--algo ca_ts` | oracle-assisted; `--friction_every 25` at T = 20,000 |

`run_asym_multiseed.py` trains one policy per seed, saves it, and evaluates it
with `eval_asym.py`. With `--skip_train` it only evaluates saved policies,
which is how the T = 20,000 results are produced.

### Same markets for every method

All methods are evaluated on the same 32 markets: IPPO and MAPPO with
`--eval_seed 0 --num_eval_envs 32`, the baselines with
`--seed 0 --unified_seeds --num_seeds 32`. As a check, the column
`two_v_per_period` of every `summary_final.csv` (the welfare of the
worker-optimal stable matching per period) must hold the same value in all
rows: 89.62 at 20x20 and 471.59 to 471.61 at 100x100. UCB-D4 and CA-TS at
T = 20,000 may read up to 0.57 lower, because with `--friction_every 25` they
record no regret in periods 1 to 24.

### Reference values

Cumulative regret at t = T, as in the final-regret tables of the appendix
(IPPO and MAPPO: mean over training seeds; baselines: mean over the 32
markets). CA-ETC is the version with the decentralized search.

20x20 market, T = 600, worker regret / firm regret:

| Method | low noise | sigmoid | shrinking noise |
|---|---|---|---|
| IPPO | 4,073 / 4,244 | 4,092 / 4,347 | 4,075 / 4,321 |
| MAPPO | 5,840 / 7,297 | 6,152 / 7,818 | 5,051 / 6,317 |
| RR-ETC | 9,994 / 10,396 | 26,353 / 27,421 | 26,353 / 27,421 |
| CA-ETC | 15,577 / 16,240 | 15,917 / 16,699 | 15,917 / 16,699 |
| UCB-D4 | 5,026 / 5,231 | 15,264 / 14,434 | 15,869 / 14,909 |
| CA-TS | 8,699 / 13,577 | 12,071 / 15,928 | 12,424 / 16,217 |

100x100 market, worker regret / firm regret:

| Method | T = 800, sigmoid | T = 800, shrinking noise | T = 20,000, sigmoid | T = 20,000, shrinking noise |
|---|---|---|---|---|
| IPPO | 50,581 / 44,996 | 39,864 / 38,255 | 1,252,316 / 1,145,964 | 729,811 / 824,575 |
| MAPPO | 27,094 / 35,135 | 31,085 / 35,598 | 375,331 / 531,723 | 471,192 / 560,535 |
| RR-ETC | 187,897 / 189,372 | 187,897 / 189,372 | 4,697,432 / 4,734,319 | 4,697,432 / 4,734,319 |
| CA-ETC | 156,606 / 159,845 | 156,606 / 159,845 | 2,606,848 / 2,649,962 | 2,602,072 / 2,639,642 |
| UCB-D4 | 146,866 / 137,497 | 147,686 / 138,376 | 2,416,796 / 1,979,153 | 2,546,294 / 2,055,904 |
| CA-TS | 105,001 / 118,322 | 105,405 / 118,331 | 2,770,402 / 3,324,154 | 2,866,634 / 3,401,602 |

The baselines involve no training, so a rerun gives these values again up to
floating-point differences between devices: on a second machine (CPU instead
of GPU), the regret curves of the five baseline runs of `nonoise_20x20` came
out within 3e-5 of ours in relative terms. Retrained IPPO and MAPPO policies
are not bit-identical across hardware and library builds, so their numbers
differ slightly when the whole pipeline is rerun.

## Citation

If you use this code, please cite the paper (arXiv:2606.06744).
