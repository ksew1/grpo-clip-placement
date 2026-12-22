# Place of clipping with two rewards in GRPO

Small experiment on one design choice in policy-gradient post-training of a language model with
several rewards: where the PPO clip sits.

## The two forms

Each response gets one signed term per reward, `c_k` (the reward standardized inside its group,
times its weight). With the probability ratio `rho` of a token there are two ways to write the
clipped term:

- joint: `min(rho * A, clip(rho) * A)` with `A = sum_k c_k`
- per reward (`sep` in the code): `sum_k min(rho * c_k, clip(rho) * c_k)`

The two are equal on the first gradient step of a batch, where `rho = 1`. They can differ on later
steps on the same batch, for responses whose rewards disagree in sign. The code measures how far
the two gradients drift apart and whether the choice changes the result of training.

## Setup

Qwen2.5-0.5B-Instruct on GSM8K, full fine-tuning in fp32. Two rewards: correctness (weight 1.0) and
brevity (weight 0.5, no extra reward below 128 tokens), each standardized per group of 8 responses.
16 prompts per batch, clip 0.2, learning rate 1e-6, K gradient steps per sampled batch, 200 batches,
accuracy on 300 test problems every 25 batches. `--w_brevity 0` gives the single-reward baseline.

## Files

| File | What |
|---|---|
| `clip_pilot/grpo.py` | one training run, `--arm joint` or `--arm sep` |
| `clip_pilot/diagnose.py` | both gradients at the same weights after 0..K updates on fixed batches |
| `clip_pilot/common.py` | arguments, sampling, token log-probabilities, one pass over a batch, evaluation |
| `clip_pilot/losses.py`, `clip_pilot/rewards.py` | the two clipped terms, the two rewards |
| `clip_pilot/prepare.py` | downloads the model and the data once |
| `clip_pilot/aggregate.py` | tables from the run logs in `results/` |
| `run.sbatch` | SLURM job for one run |
| `tests/` | reward tests (no dependencies) and loss tests (need torch) |

## Running

```
python3 -m unittest discover -s tests

pip install -r requirements.txt
python clip_pilot/prepare.py $WORK
python clip_pilot/grpo.py --model $WORK/models/qwen05 --data $WORK/data --out $WORK/runs/joint_k4_s0 --arm joint --k 4 --seed 0
python clip_pilot/diagnose.py --model $WORK/models/qwen05 --data $WORK/data --out $WORK/runs/diagnose
```

With SLURM, from the repository root (`mkdir -p logs` first):

```
export WORK=<directory with venv, models and data> SBATCH_ACCOUNT=<account> SBATCH_PARTITION=<gpu partition>
sbatch --export=ALL,OUT=runs/joint_k4_s0,ARGS="--arm joint --k 4 --seed 0" -t 05:00:00 run.sbatch
sbatch --export=ALL,SCRIPT=diagnose,OUT=runs/diagnose -t 02:00:00 run.sbatch
```

A run of 200 batches takes about 1.5 hours at K = 1 and up to 6 hours at K = 8 on one V100 (32 GB).
Each run writes `config.json`, `train.jsonl` (per batch and gradient step: share of tokens outside
the clip, both surrogates, their gap, KL, gradient norm), `eval.jsonl` and `done.json`.
`python3 clip_pilot/aggregate.py` turns folders of runs under `results/` into `results/summary.md`.
