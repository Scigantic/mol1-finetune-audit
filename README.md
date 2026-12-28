# mol1-finetune-audit

Measurements of what fine-tuning does to the [Mol-1](https://github.com/molence/Mol-1)
`mol-1-base` checkpoint at three learning rates, on one GPU. Scripts, logs and
parsed results.

## Method

Checkpoint: `mol-1-base`, 576.79M parameters, SHA of Mol-1 source
`442a4df50f0b299c52dc89d0fd30491cae39f0a8`.

Data: 38 PDB structures, 480 to 2,186 modeled residues, 1 to 6 chains. 32 used
for training (337 entries), 6 held out (40 entries). MSAs enabled, from Mol-1's
own `mmcif_msa_template` archive, 7,074 sequences, 0 shards missing.

Runs, in order:

1. `--eval_only` on the untouched checkpoint, scoring the 6 held-out
   structures.
2. Three fine-tuning runs of 150 steps each, varying only `--lr`: 1e-3, 1e-4,
   1e-5. Warmup 20 steps, `--train_crop_size 256`, `--diffusion_batch_size 8`,
   evaluated on the same 6 structures at step 0 and step 149.

Metric: LDDT, `lddt/complex/mean.avg`, averaged over the held-out structures.
Range 0 to 1, higher is closer to the measured structure.

Hardware: one `ml.g6e.xlarge` (NVIDIA L40S, 44.44 GiB usable) per run, as
SageMaker training jobs. `PYTORCH_ALLOC_CONF=expandable_segments:True` set in
all runs.

## Results

Untouched checkpoint: 0.9148.

Live weights:

| `--lr` | step 0 | step 149 | change |
|---|---|---|---|
| 1e-3 | 0.9147 | 0.8663 | -0.0484 |
| 1e-4 | 0.9138 | 0.9031 | -0.0107 |
| 1e-5 | 0.9149 | 0.9022 | -0.0127 |

EMA weights (decay 0.999):

| `--lr` | step 0 | step 149 | change |
|---|---|---|---|
| 1e-3 | 0.9139 | 0.9079 | -0.0060 |
| 1e-4 | 0.9144 | 0.9174 | +0.0030 |
| 1e-5 | 0.9143 | 0.9164 | +0.0021 |

At 1e-3, step 149, live weights, by aggregate: best 0.8721, worst 0.8598,
median 0.8665, mean 0.8663, random 0.8620.

Training loss, mean of the last 5 steps: 1.50 at 1e-3, 1.33 at 1e-4, 1.35 at
1e-5.

Spread across the four independent step-0 evaluations: 0.9147, 0.9138, 0.9149,
0.9148.

All three runs exited 0. No NaN or Inf in any log. Median step time 7.6 to
7.7 s.

## Learning rate in `finetune_demo.sh`

Read from Mol-1 source at the commit above:

- `finetune_demo.sh` passes `--lr 0.001 --warmup_steps 2000 --max_steps 100000`.
- It does not set `finetune_params_with_substring`, which defaults to `[""]`.
- `train.py:246` computes `is_finetune = len(finetune_params[0]) > 0`, which is
  false for that default, so `FinetuneLRScheduler` (cosine annealing,
  `min_lr_ratio` 0.1) is not constructed.
- The `af3` schedule runs instead: linear warmup to `lr`, then
  `lr * 0.95 ** (step // decay_every_n_steps)` with `decay_every_n_steps`
  50,000. The rate reaches 1e-3 at step 2,000 and holds there until step
  50,000.
- `grad_clip_norm` defaults to 10.
- `adam.use_adamw` is false: plain Adam, `weight_decay` 1e-8.
- EMA at decay 0.999 is on by default.

## Limits

1. No collapse was observed. 150 steps is 7.5% of the demo's 2,000-step warmup.
2. The 1e-4 and 1e-5 changes, -0.0107 and -0.0127, are within 0.002 of each
   other. A 10x learning rate reduction between them changed the result by less
   than the gap to zero, so roughly 0.012 of both is not attributable to the
   learning rate. Each arm was evaluated once at step 149, which does not
   distinguish a floor from evaluation noise.
3. The EMA figures do not establish that EMA prevents degradation.
   `0.999 ** 150 = 0.861`, so after 150 steps the EMA weights remain 86% the
   starting checkpoint by that weighting.
4. Scope: 32 training structures, 150 steps, crop size 256, one GPU, one seed.

## Memory

On one L40S (44.44 GiB usable), with `expandable_segments:True`:

| configuration | result | peak |
|---|---|---|
| crop 256, `diffusion_batch_size` 8 | completed 150 steps | 31.8 GiB |
| crop 384, `diffusion_batch_size` 8 | OOM at step 14 | 43.54 GiB |
| crop 384, `diffusion_batch_size` 48 | OOM at step 11 | 43.87 GiB |

At the crop 384 failures the allocator reported 34.56 GiB and 31.86 GiB
allocated against 8.45 GiB and 11.47 GiB reserved but unallocated. The
configuration that allocated less failed earlier and held more unallocated
reserve.

Baseline evaluation alone peaked at 10.13 GiB.

## Running the scripts

Each script runs as a single-GPU SageMaker training job in a PyTorch 2.10 /
CUDA 13.0 container and takes no arguments. It clones Mol-1, installs it,
downloads the checkpoint and the 9.8 GB MSA archive, fetches its structures
from RCSB, runs the arms, and writes a JSON summary plus one log per arm to the
job's output path. The job behind the results here billed 6,020 s, of which
about 930 s was downloading the checkpoint and the MSA archive. Compute cost
for every run behind this repository, including the failed attempts: $7.48.

## Contents

```
stability_probe.py   the learning rate runs and the baseline evaluation
memory_probe.py      the crop 384 memory runs
VERIFICATION.md      parser bugs found, and the checks run against them
results/
  baseline_eval.log            untouched checkpoint
  lr1e-3_demo_default.log
  lr1e-4.log
  lr1e-5.log
  stability_probe.json         parsed metrics, per-step GPU occupancy summary
```
