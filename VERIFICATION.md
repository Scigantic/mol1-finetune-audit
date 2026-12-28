# Verification

Bugs found in these scripts, and the checks run against them. Recorded because
three of them produced plausible numbers rather than errors.

## Parser selected a loss as the LDDT headline

`headline_lddt()` chose the aggregate metric by taking the shortest key
containing `lddt`. Mol-1 also emits `plddt_loss`, `weighted_plddt_loss`,
`smooth_lddt_loss` and `weighted_smooth_lddt_loss`. All four contain the
substring, all four rise as the model degrades, and `plddt_loss.avg` is the
shortest key of the set. The reported `lddt_before` and `lddt_after` were
therefore a loss, which made the 1e-4 and 1e-5 arms appear to have degraded the
model.

`parse_eval()` built the candidate pool with the same substring test, so the
four losses were in the pool to begin with.

Fixed by requiring the `lddt/` path and excluding any key containing `loss`,
and by naming the headline key (`lddt/complex/mean.avg`) rather than inferring
it. `headline_lddt()` now returns `None` if neither preferred key is present,
which aborts the sweep upstream.

## EMA blocks were all labeled as non-EMA

The EMA test was `k.startswith("ema")`, but keys begin with the test set name,
as in `recentPDB_1536_sample384_0925/ema0.999_lddt/complex/mean.avg`. Every EMA
evaluation block was recorded with `ema: false`. Fixed by matching the
`ema<decay>_` infix after stripping the test set prefix.

## Only one of the two weight sets was reported

The before/after split took the last matching entry, which was always the EMA
block, so the live weights' result did not appear in the summary. Both are now
reported separately.

## Checks run

The three arm logs and the baseline log in `results/` are the positive control.
Replaying them through the fixed parser reproduces all twelve figures in the
README to 5e-5, selects `lddt/complex/mean.avg` in every case, identifies 2 of
4 blocks per arm as EMA, and rejects each of the four loss decoys. A negative
control confirms the old shortest-key heuristic still selects `plddt_loss.avg`
on the same input.

## Other bugs found during these runs

`STEP_LINE` and `LOAD_LINE` were anchored with `^` and recovered 1 of 14 step
markers from the first real log. tqdm writes its progress bar without a
trailing newline, so log timestamps land mid-line. The synthetic test fixture
used clean line starts and passed. Fixed by dropping the anchors and searching
the whole text; the fixture now carries a tqdm prefix.

Per-step memory was first reported as a median and p95 over per-step peaks.
Under a caching allocator, occupancy does not fall between steps, so those
statistics describe allocator history rather than demand. Replaced with a
growth curve, a plateau step, and growth after warmup.

The raw `nvidia-smi` series was not persisted, only the running maximum, so
when the attribution metric was found to be wrong there was nothing to
recompute from. The series is now written to the JSON.

`finetune_demo.sh` tests for `${FINETUNE_DATA_DIR}/indices.csv` before `exec`.
The split wrote `train/indices.csv` and `test/indices.csv` with nothing at the
top level, and the `--data.<slot>.base_info.indices_fpath` overrides cannot
reach a shell test. That guard sits after the script's `DRY_RUN` exit, so a dry
run returns 0 regardless of the paths. Reproduced locally by running the real
script with `PYTHON=true`, which exercises the guard without a GPU.

The checkpoint download had no retry and failed once with
`OpenSSL SSL_read: Connection reset by peer` after the 9.8 GB MSA archive had
already been fetched. Now retried with an exact byte-count check, with the
partial file removed between attempts, and ordered before the archive.

## Sizing claim that was wrong

An earlier sweep concluded that crop 384 with `diffusion_batch_size` 8 fit in
44.44 GiB, measured at 39.32 GiB. It does not: it OOMs at step 14 of 150. The
sweep's measurements were correct and its inference was not, because the run
was too short to reach the failure. A short run can establish that a
configuration fails and cannot establish that one works.
