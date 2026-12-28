# mol1-finetune-audit

We tried to fine-tune [Mol-1](https://github.com/molence/Mol-1) on one GPU and
measured what happened to the model. This repo is the scripts we ran, the logs
they produced, and the numbers that came out.

## The short version

**Fine-tuning Mol-1 with the learning rate its own demo script uses makes the
model measurably worse within 150 steps.** Lowering the learning rate by 10x
cuts most of that damage. So some of Mol-1's reputation for being "hard to
fine-tune without collapsing" looks like it comes from the example recipe
rather than from the model.

## What we actually did

1. Took the public `mol-1-base` checkpoint.
2. Picked 38 protein structures from the PDB. Kept **32 for training** and hid
   **6 away** so the model never saw them.
3. **Scored the untouched checkpoint on those 6 hidden structures first.** This
   is the control. Without it the rest of the numbers mean nothing.
4. Fine-tuned three separate copies for 150 steps, changing **only** the
   learning rate: `1e-3` (what the demo script uses), `1e-4`, and `1e-5`.
5. Scored each one on the same 6 hidden structures.

Scoring is LDDT, which asks "how close is the predicted shape to the real
shape". **Higher is better. 1.0 is perfect.** We report the average over the
hidden structures.

## The numbers

The untouched checkpoint scores **0.9148**.

After 150 steps of fine-tuning:

| learning rate | score after | change |
|---|---|---|
| **1e-3** — the demo's own default | **0.8663** | **-0.0484** |
| 1e-4 | 0.9031 | -0.0107 |
| 1e-5 | 0.9022 | -0.0127 |

The 1e-3 result is not one unlucky structure. Every way the evaluator slices it
falls together: best 0.8721, worst 0.8598, median 0.8665, mean 0.8663.
Training loss agrees independently — 1e-3 ends worst of the three.

Nothing crashed, and there were no NaNs anywhere in any run.

## Why we think the recipe is part of the problem

Reading Mol-1's own source:

- `finetune_demo.sh` passes `--lr 0.001`.
- Mol-1 ships a dedicated fine-tuning scheduler (`FinetuneLRScheduler`, cosine
  annealing) — **but it never runs.** It is only built when
  `finetune_params_with_substring` is set, and the demo does not set it, so
  `is_finetune` evaluates to false and the scheduler is skipped.
- What runs instead is the **pretraining** schedule: warm up to 1e-3, then hold
  **flat at 1e-3 until step 50,000**, where it drops by 5%.
- `grad_clip_norm` defaults to **10**, which is loose for fine-tuning.

So the script named "finetune" trains with a pretraining learning rate on a
schedule that never decays, using a fine-tuning scheduler that is switched off.
That is enough on its own to explain a strong checkpoint degrading.

**If you are fine-tuning Mol-1:** drop `--lr` to 1e-4 or below, set
`finetune_params_with_substring` if you want the cosine schedule to actually
exist, and consider tightening `--grad_clip_norm`.

## What these numbers do NOT show

This matters as much as the table, so it is not in a footnote.

1. **We never saw a collapse.** 150 steps is 7.5% of the demo's own 2,000-step
   warmup. What we measured is damage starting, not a model falling over.
2. **1e-4 and 1e-5 came out the same** (-0.011 vs -0.013). Cutting the learning
   rate another 10x bought nothing, so about 0.012 of the drop is not caused by
   the learning rate at all. Either there is a floor of damage from fine-tuning
   on only 32 structures, or our final scoring run is noisier than our
   repeat-measurements suggest. **We only scored each arm once and cannot tell
   these apart.** Only the 1e-3 number, four times larger, is solid.
3. **We cannot credit EMA.** Mol-1 keeps an averaged copy of the weights
   (decay 0.999), and that copy held its score in every arm. But
   `0.999 ^ 150 = 0.86`, so after 150 steps that copy is still 86% the original
   checkpoint. It held up mostly because it had barely moved.
4. **Small and short.** 32 training structures, 6 hidden ones, 150 steps,
   crop size 256. This is a probe, not a training run.

## Hardware, for anyone sizing this

One NVIDIA L40S (48 GB, 44.44 GiB usable):

- **Crop size 256, diffusion batch 8: fits.** Peaked at 31.8 GiB, about 13 GiB
  spare, ~7.7 s per step.
- **Crop size 384: runs out of memory**, and does so from *fragmentation*, not
  from needing too much. When it died it had 34.6 GiB of live tensors but
  8.5 GiB reserved-and-unused. Setting
  `PYTORCH_ALLOC_CONF=expandable_segments:True` is what made crop 256 viable.

A thing we got wrong and had to correct: a short run can prove a configuration
*fails*, but it can never prove one *works*. Our first memory estimate said
crop 384 would fit, because the run that would have disproved it had not gone
on long enough.

## What is in here

```
stability_probe.py   the learning-rate experiment (runs on the GPU box)
memory_probe.py      the memory/fragmentation experiment
results/
  baseline_eval.log            scoring the untouched checkpoint (the control)
  lr1e-3_demo_default.log      full log, 150 steps
  lr1e-4.log
  lr1e-5.log
  stability_probe.json         every metric, parsed
```

The scripts download the Mol-1 checkpoint and its MSA data themselves and were
run as single-GPU SageMaker training jobs. Total compute cost for everything
above: about $7.50.

## Honesty note on the numbers in this README

An earlier version of our parser picked the "headline" score by taking the
shortest metric name containing `lddt`. On real output that selected
`plddt_loss` — a **loss**, which goes *up* as the model gets worse. It made the
two low-learning-rate arms look like they had wrecked the model. Every figure
in this README was recomputed against the explicit `lddt/complex/mean.avg` key,
and the parser now names that key instead of guessing. The same bug also
mislabeled which blocks were EMA. See the commit history of `stability_probe.py`.
