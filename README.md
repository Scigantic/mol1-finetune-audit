# mol1-finetune-audit

Fine-tuning [Mol-1](https://github.com/molence/Mol-1) on one GPU, and what it
does to the checkpoint. Scripts, logs, and measured results.

Fine-tuning at the learning rate Mol-1's own demo script uses makes the model
worse within 150 steps. Lowering the learning rate by 10x removes most of that.

## Method

1. Start from the public `mol-1-base` checkpoint.
2. Take 38 PDB structures. Train on 32, hold 6 back.
3. Score the untouched checkpoint on the 6 held-out structures. This is the
   control.
4. Fine-tune three copies for 150 steps, varying only the learning rate:
   `1e-3` (the demo script's value), `1e-4`, `1e-5`.
5. Score each on the same 6 structures.

Scoring is LDDT: how close the predicted shape is to the measured one. Higher
is better, 1.0 is perfect. Figures below are the average over the held-out
structures.

## Results

The untouched checkpoint scores 0.9148.

| learning rate | score after 150 steps | change |
|---|---|---|
| 1e-3 (demo default) | 0.8663 | -0.0484 |
| 1e-4 | 0.9031 | -0.0107 |
| 1e-5 | 0.9022 | -0.0127 |

At 1e-3 every aggregate the evaluator reports moves together: best 0.8721,
worst 0.8598, median 0.8665, mean 0.8663. Training loss ends highest at 1e-3 of
the three arms. No run crashed and no NaN appeared in any log.

## Learning rate schedule in the shipped recipe

From Mol-1's source:

- `finetune_demo.sh` passes `--lr 0.001`.
- Mol-1 includes `FinetuneLRScheduler` (cosine annealing), but it is only
  constructed when `finetune_params_with_substring` is set. The demo does not
  set it, so `is_finetune` is false and the scheduler is skipped.
- The pretraining schedule runs instead: warm up to 1e-3, hold flat at 1e-3
  until step 50,000, then decay 5%.
- `grad_clip_norm` defaults to 10.

So `finetune_demo.sh` trains at a pretraining learning rate on a schedule that
does not decay, with the fine-tuning scheduler inactive.

To fine-tune Mol-1: set `--lr` to 1e-4 or below, set
`finetune_params_with_substring` if you want the cosine schedule, and consider
lowering `--grad_clip_norm`.

## Limits

1. No collapse was observed. 150 steps is 7.5% of the demo's 2,000-step warmup.
   These figures show degradation starting, not a model failing.
2. 1e-4 and 1e-5 came out the same, -0.011 against -0.013. A further 10x cut
   changed nothing, so roughly 0.012 of the drop is not caused by the learning
   rate. Either there is a floor from training on 32 structures, or the final
   scoring run is noisier than the spread across four independent step-0
   evaluations (0.0006) indicates. Each arm was scored once, which cannot
   separate the two. Only the 1e-3 figure, four times larger, is firm.
3. EMA cannot be credited. Mol-1 keeps an averaged copy of the weights at decay
   0.999, and it held its score in every arm, but `0.999 ** 150 = 0.86`, so
   after 150 steps that copy is still 86% the original checkpoint.
4. Scale: 32 training structures, 6 held out, 150 steps, crop size 256.

## Hardware

One NVIDIA L40S (48 GB, 44.44 GiB usable):

- Crop size 256, diffusion batch 8: fits. Peak 31.8 GiB, about 13 GiB spare,
  7.7 s per step.
- Crop size 384: out of memory, from fragmentation rather than demand. At
  failure it held 34.6 GiB of live tensors with 8.5 GiB reserved and unused.
  `PYTORCH_ALLOC_CONF=expandable_segments:True` is what made crop 256 viable.

Our first sizing estimate said crop 384 would fit. It was wrong because the run
that would have shown otherwise was too short. A short run can show that a
configuration fails; it cannot show that one works.

## Contents

```
stability_probe.py   learning rate experiment, runs on the GPU host
memory_probe.py      memory and fragmentation experiment
results/
  baseline_eval.log            scoring the untouched checkpoint (control)
  lr1e-3_demo_default.log      full log, 150 steps
  lr1e-4.log
  lr1e-5.log
  stability_probe.json         parsed metrics
```

The scripts download the Mol-1 checkpoint and MSA data themselves, and ran as
single-GPU SageMaker training jobs. Total compute cost for the above: about
$7.50.

## Note on the figures

An earlier version of the parser selected the headline score by taking the
shortest metric name containing `lddt`. On real output that is `plddt_loss`, a
loss, which rises as the model gets worse, so both low-learning-rate arms
appeared to have damaged the model. The same bug also mislabeled which blocks
were EMA. Every figure here was recomputed against `lddt/complex/mean.avg`, and
the parser now names that key. See the history of `stability_probe.py`.
