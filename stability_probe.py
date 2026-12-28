"""Mol-1 fine-tuning STABILITY: does it collapse, and is that the recipe's fault?

The question changed. The memory probes asked whether fine-tuning RUNS on a
48 GB L40S; the answer was no, on fragmentation rather than demand. But the
feedback that matters more came from outside: Mol-1 is "very brittle to train /
very strong checkpoint but hard to fine-tune (in terms of not collapsing as a
model)". None of our memory numbers speak to that. A configuration that fits
perfectly and destroys the checkpoint is still a dead end.

Reading the source turns that feedback from a rumour into a mechanism, and the
mechanism is a bug-shaped default:

  - finetune_demo.sh passes --lr 0.001 --warmup_steps 2000 --max_steps 100000.
  - It does NOT set finetune_params_with_substring, which defaults to [""].
    train.py computes is_finetune = len(finetune_params[0]) > 0, which is FALSE
    for the default, so FinetuneLRScheduler -- the cosine-annealing schedule
    with min_lr_ratio 0.1 that exists precisely for fine-tuning -- is never
    constructed. It is dead code unless you opt in.
  - What runs instead is the af3 PRETRAINING schedule: linear warmup to lr,
    then lr * 0.95 ** (step // decay_every_n_steps) with decay_every_n_steps
    50000. The learning rate therefore reaches 1e-3 at step 2000 and stays flat
    at 1e-3 until step 50000, where it decays all of 5%.
  - grad_clip_norm defaults to 10, loose for fine-tuning. The only stability
    aid on by default is EMA at 0.999.

A flat 1e-3 for tens of thousands of steps on a converged checkpoint is a
textbook way to destroy it. So the hypothesis is not "Mol-1 is brittle" but
"the shipped recipe is a pretraining recipe", and those make different
predictions: the first says nothing helps, the second says a sane learning rate
fixes it. This probe distinguishes them.

Design. Three arms at lr 1e-3 (the demo's own value, the control we expect to
degrade), 1e-4 and 1e-5, each 150 steps with warmup cut to 20 so the run
actually REACHES its target rate instead of dying in warmup -- the memory soak
OOMed at step 14 of a 2000-step warmup, having reached 7e-6, which is 0.7% of
the demo's peak and the reason it was silent on stability.

Measurement is Mol-1's OWN evaluator, not a metric of ours: train.py has an
evaluate() that computes LDDT against ground truth, reached with --eval_only
and --eval_interval. Six structures are held out of training for it. Collapse
shows up as held-out LDDT falling away from the base checkpoint's.

The baseline runs FIRST and alone, with --eval_only, before any training. That
ordering is deliberate: the test-set wiring is the most intricate thing here and
therefore the most likely to be misconfigured, so it is proved in about five
minutes at the start rather than discovered after two hours of training. If the
baseline yields no LDDT the sweep is abandoned without burning the GPU.

Memory settings here are a MEANS, not the subject: crop 256 at
--diffusion_batch_size 8 (27.50 GiB in the sweep) with
PYTORCH_ALLOC_CONF=expandable_segments:True, chosen to stay clear of the
fragmentation ceiling so the runs survive long enough to say something about
stability. Do not read them as a memory result.

Writes mol1_stability_probe.json and exits 0 whatever happens.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

ROOT = "/opt/ml/data"
SRC = "/opt/ml/mol1-src"
DATA = "/opt/ml/finetune_data"
LOGS = "/opt/ml/trainlogs"
OUT = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
CKPT = f"{ROOT}/checkpoint/mol-1-base.pt"
CKPT_URL = "https://mol-1-release.oss-cn-shanghai.aliyuncs.com/checkpoint/mol-1-base.pt"
CKPT_BYTES = 2393615173  # verified twice, byte-exact, on earlier probes

MAX_CIF_BYTES = 30 * 1024 * 1024
MSA_ON = ["--data.msa.enable_prot_msa", "true"]

# Held out of training and used only by Mol-1's own evaluator. The SMALLEST six
# of the verified 38 on purpose: the test slot's cropping_configs.crop_size
# defaults to -1, i.e. NO crop at eval time, so a 2186-residue assembly would be
# evaluated whole and would cost more than the training it is meant to judge.
# Eval crop and test_max_n_token are pinned below as well, belt and braces.
HELD_OUT = ["9wjk", "8ra0", "8j5u", "9t26", "9sd6", "9pxj"]

# The test slot is an EXISTING dataset entry whose paths get repointed, exactly
# as finetune_demo.sh does for the training slot. Defining a new named dataset
# is not reachable from the command line; repointing one is.
TEST_SLOT = "recentPDB_1536_sample384_0925"
TRAIN_SLOT = "weightedPDB_before210930_v20260101"

STEPS = 150
# Warmup cut from the demo's 2000 to 20 so each arm actually reaches its target
# rate. At 2000 the memory soak died at step 14 having reached 7e-6 -- 0.7% of
# the demo's 1e-3 -- which is why it could say nothing about stability.
WARMUP = 20
# lr 1e-3 is the demo's OWN value and the control: if the recipe is the problem,
# this is the arm that degrades. 1e-4 and 1e-5 are the sane fine-tuning range.
ARMS = [
    ("lr1e-3_demo_default", "0.001"),
    ("lr1e-4", "0.0001"),
    ("lr1e-5", "0.00001"),
]

RESULT = {"steps": [], "runs": {}, "structures": [], "msa_enabled": True,
          "baseline": None, "held_out": HELD_OUT}


def log(msg):
    print(f"[stability] {msg}", flush=True)


def run(cmd, timeout=3600, cwd=None, env=None, check=True, tail=40):
    log(f"$ {cmd if isinstance(cmd, str) else ' '.join(cmd)}")
    t0 = time.time()
    p = subprocess.run(
        cmd, shell=isinstance(cmd, str), cwd=cwd, timeout=timeout,
        env={**os.environ, **(env or {})},
        capture_output=True, text=True,
    )
    took = round(time.time() - t0, 1)
    out = (p.stdout or "") + (p.stderr or "")
    step = {
        "cmd": cmd if isinstance(cmd, str) else " ".join(cmd),
        "exit": p.returncode, "seconds": took,
        "tail": out.strip().splitlines()[-tail:],
    }
    RESULT["steps"].append(step)
    log(f"  exit={p.returncode} in {took}s")
    if p.returncode != 0:
        for line in step["tail"]:
            log(f"  | {line}")
        if check:
            raise RuntimeError(f"command failed: {step['cmd']}")
    return p


def gpu_mib():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        )
        return int(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


class Sampler(threading.Thread):
    """Samples the card from OUTSIDE the training process and KEEPS the series.

    The sweep kept only a running maximum, which cannot distinguish a
    configuration that sits at 39 GiB from one that sits at 30 and spikes to 39
    on one batch in fifty. Those two have very different safety margins, so the
    series is retained and bucketed per training step below.
    """

    def __init__(self, period=0.5):
        super().__init__(daemon=True)
        self.period, self.peak, self.stop = period, 0, False
        self.series = []  # (epoch_seconds, mib)

    def run(self):
        while not self.stop:
            m = gpu_mib()
            if m is not None:
                self.peak = max(self.peak, m)
                self.series.append((time.time(), m))
            time.sleep(self.period)


def environment():
    env = {}
    try:
        import torch
        env["torch"] = torch.__version__
        env["torch_cuda"] = torch.version.cuda
        env["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["device"] = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            env["compute_capability"] = f"{major}.{minor}"
            env["device_total_mib"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1024**2)
    except Exception as e:  # noqa: BLE001
        env["torch_error"] = repr(e)
    env["python"] = sys.version.split()[0]
    try:
        env["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=20,
        ).stdout.strip()
    except Exception as e:  # noqa: BLE001
        env["nvidia_smi_error"] = repr(e)
    env["disk_free_gb"] = round(shutil.disk_usage("/opt/ml").free / 1024**3, 1)
    return env


def install():
    run(f"git clone --depth 1 https://github.com/molence/Mol-1 {SRC}")
    RESULT["mol1_commit"] = run("git rev-parse HEAD", cwd=SRC).stdout.strip()
    log(f"Mol-1 at {RESULT['mol1_commit']}")
    before = run('python -c "import torch; print(torch.__version__)"').stdout.strip()
    run('pip install --no-cache-dir -e ".[cuda12]"', cwd=SRC, timeout=2400)
    after = run(
        'python -c "import torch; print(torch.__version__, torch.version.cuda)"'
    ).stdout.strip()
    RESULT["torch_before_install"], RESULT["torch_after_install"] = before, after
    assert after.split()[0] == before, f"torch changed: {before} -> {after}"


def fetch_data():
    os.makedirs(f"{ROOT}/checkpoint", exist_ok=True)
    # Checkpoint FIRST, archive second, and the order is the point. A run died on
    # the checkpoint download having already paid 746 s for the 9.8 GB MSA
    # archive; reversed, the same failure costs 20 seconds. Cheapest fragile step
    # first is the rule whenever one step can invalidate everything after it.
    fetch_checkpoint()
    run("bash scripts/database/download_mol_data.sh --full", cwd=SRC, timeout=5400,
        env={"MOL_ROOT_DIR": ROOT})
    for need in ("common/seq_to_pdb_index.json", "mmcif_msa_template"):
        assert os.path.exists(f"{ROOT}/{need}"), f"--full did not produce {need}"


def fetch_checkpoint(attempts=5):
    """Download the base checkpoint, retrying, and verify its exact size.

    This needs retries because it HAS failed: a run died here with
    `curl: (56) OpenSSL SSL_read: Connection reset by peer` 19.7 s in, after
    paying 746 s for the 9.8 GB MSA archive and everything before it. The whole
    job was lost to a transient reset on a 2.2 GB download from Alibaba OSS,
    with no retry anywhere in the path.

    --retry alone is not enough. curl does not retry a connection reset
    mid-transfer unless told to treat every error as retryable, and a partial
    file left behind would otherwise be resumed or, worse, kept. So each attempt
    removes any partial file first and the size is asserted exactly: a truncated
    checkpoint loads far enough to waste the run that follows it.
    """
    last = None
    for attempt in range(1, attempts + 1):
        if os.path.exists(CKPT):
            os.remove(CKPT)
        p = run(
            f'curl -sSL --fail --retry 5 --retry-delay 10 --retry-all-errors '
            f'--retry-connrefused --connect-timeout 30 '
            f'-H "Accept-Encoding: identity" -o {CKPT} "{CKPT_URL}"',
            timeout=3600, check=False, tail=5,
        )
        size = os.path.getsize(CKPT) if os.path.exists(CKPT) else 0
        if p.returncode == 0 and size == CKPT_BYTES:
            RESULT["checkpoint_bytes"] = size
            RESULT["checkpoint_attempts"] = attempt
            log(f"checkpoint {size} bytes on attempt {attempt}")
            return
        last = f"attempt {attempt}: exit={p.returncode} size={size}"
        log(f"  checkpoint {last}, retrying" if attempt < attempts else f"  checkpoint {last}")
        time.sleep(15)
    RESULT["checkpoint_attempts"] = attempts
    raise RuntimeError(f"checkpoint download failed after {attempts} attempts ({last})")




def pick_structures():
    """The verified 38, split into training and held-out sets.

    Verified on a workstation on 2026-12-27: every entry downloaded from RCSB,
    parsed, and its residue/ligand/chain counts taken from the atom_site loop,
    so these are MODELED counts rather than seqres advertisements. One earlier
    candidate was dropped for advertising 887 residues and modelling 284.
    """
    picked = [
        {"pdb_id": "9wjk", "residues": 480, "het": 4, "chains": 2, "msa_shard": "000/005/541"},
        {"pdb_id": "8ra0", "residues": 484, "het": 3, "chains": 1, "msa_shard": "000/003/528"},
        {"pdb_id": "8j5u", "residues": 543, "het": 0, "chains": 2, "msa_shard": "000/003/207"},
        {"pdb_id": "9t26", "residues": 619, "het": 16, "chains": 3, "msa_shard": "001/023/829"},
        {"pdb_id": "9sd6", "residues": 686, "het": 8, "chains": 3, "msa_shard": "000/005/345"},
        {"pdb_id": "9xmm", "residues": 689, "het": 16, "chains": 5, "msa_shard": "001/033/051"},
        {"pdb_id": "9pxj", "residues": 696, "het": 0, "chains": 2, "msa_shard": "000/005/189"},
        {"pdb_id": "9s6t", "residues": 708, "het": 4, "chains": 3, "msa_shard": "000/005/330"},
        {"pdb_id": "9xg1", "residues": 753, "het": 0, "chains": 1, "msa_shard": "000/005/582"},
        {"pdb_id": "9k30", "residues": 775, "het": 2, "chains": 4, "msa_shard": "000/004/956"},
        {"pdb_id": "9yg4", "residues": 831, "het": 0, "chains": 2, "msa_shard": "000/005/609"},
        {"pdb_id": "8cd0", "residues": 837, "het": 2, "chains": 2, "msa_shard": "000/004/188"},
        {"pdb_id": "9twv", "residues": 886, "het": 3, "chains": 2, "msa_shard": "001/023/881"},
        {"pdb_id": "37ib", "residues": 892, "het": 2, "chains": 1, "msa_shard": "001/023/635"},
        {"pdb_id": "9xf4", "residues": 911, "het": 1, "chains": 5, "msa_shard": "000/009/695"},
        {"pdb_id": "9goe", "residues": 924, "het": 0, "chains": 2, "msa_shard": "000/001/010"},
        {"pdb_id": "7pwd", "residues": 1023, "het": 5, "chains": 3, "msa_shard": "000/006/256"},
        {"pdb_id": "8c9d", "residues": 1032, "het": 7, "chains": 1, "msa_shard": "000/006/766"},
        {"pdb_id": "9mb7", "residues": 1140, "het": 10, "chains": 4, "msa_shard": "000/005/039"},
        {"pdb_id": "9mb6", "residues": 1142, "het": 9, "chains": 4, "msa_shard": "000/005/038"},
        {"pdb_id": "11ed", "residues": 1165, "het": 0, "chains": 3, "msa_shard": "001/023/413"},
        {"pdb_id": "9ms8", "residues": 1189, "het": 0, "chains": 3, "msa_shard": "000/001/823"},
        {"pdb_id": "9z7b", "residues": 1192, "het": 0, "chains": 3, "msa_shard": "000/005/648"},
        {"pdb_id": "12sn", "residues": 1199, "het": 5, "chains": 6, "msa_shard": "000/004/705"},
        {"pdb_id": "9wfu", "residues": 1210, "het": 4, "chains": 1, "msa_shard": "000/005/537"},
        {"pdb_id": "9r8g", "residues": 1211, "het": 0, "chains": 2, "msa_shard": "000/005/269"},
        {"pdb_id": "9wuf", "residues": 1212, "het": 0, "chains": 1, "msa_shard": "000/005/548"},
        {"pdb_id": "9mvs", "residues": 1261, "het": 0, "chains": 4, "msa_shard": "000/005/051"},
        {"pdb_id": "9h4l", "residues": 1279, "het": 0, "chains": 4, "msa_shard": "000/004/879"},
        {"pdb_id": "7dw7", "residues": 1290, "het": 63, "chains": 1, "msa_shard": "000/005/976"},
        {"pdb_id": "8xfs", "residues": 1419, "het": 0, "chains": 6, "msa_shard": "000/004/481"},
        {"pdb_id": "31mr", "residues": 1634, "het": 0, "chains": 4, "msa_shard": "001/023/603"},
        {"pdb_id": "6pai", "residues": 1649, "het": 4, "chains": 4, "msa_shard": "000/982/608"},
        {"pdb_id": "9wyt", "residues": 1758, "het": 24, "chains": 4, "msa_shard": "000/005/553"},
        {"pdb_id": "8ror", "residues": 1789, "het": 0, "chains": 3, "msa_shard": "000/000/043"},
        {"pdb_id": "9zgf", "residues": 1896, "het": 3, "chains": 4, "msa_shard": "000/005/675"},
        {"pdb_id": "9yz4", "residues": 2074, "het": 2, "chains": 3, "msa_shard": "000/005/624"},
        {"pdb_id": "9dc4", "residues": 2186, "het": 2, "chains": 4, "msa_shard": "000/004/835"},
    ]
    index_path = f"{ROOT}/common/seq_to_pdb_index.json"
    with open(index_path) as fh:
        index = json.load(fh)
    RESULT["msa_index_sequences"] = len(index)
    shards = set(index.values())

    missing_idx, missing_dir = [], []
    for p in picked:
        p["held_out"] = p["pdb_id"] in HELD_OUT
        if p["msa_shard"] not in shards:
            missing_idx.append(p["pdb_id"])
        shard_dir = f"{ROOT}/mmcif_msa_template/{p['msa_shard']}"
        if os.path.isdir(shard_dir):
            p["msa_depth"] = msa_depth(shard_dir)
        else:
            missing_dir.append(p["pdb_id"])
    RESULT["msa_shard_missing_from_index"] = missing_idx
    RESULT["msa_shard_missing_on_disk"] = missing_dir
    assert len(missing_dir) < len(picked), "no MSA shard present"
    # A held-out entry that never made it into the list would silently shrink the
    # evaluation set to nothing and make every arm look identical.
    ids = {p["pdb_id"] for p in picked}
    missing_held = [h for h in HELD_OUT if h not in ids]
    assert not missing_held, f"held-out ids absent from the picked set: {missing_held}"
    log(f"{len(picked)} structures, {len(HELD_OUT)} held out for evaluation")
    return picked


def msa_depth(shard_dir):
    """Sequence count across the shard's alignments, a cheap depth proxy."""
    total, files = 0, 0
    try:
        for dirpath, _dirnames, filenames in os.walk(shard_dir):
            for fn in filenames:
                if fn.endswith((".a3m", ".sto", ".fasta")):
                    files += 1
                    with open(f"{dirpath}/{fn}", errors="replace") as fh:
                        total += sum(1 for line in fh if line.startswith(">"))
    except Exception:  # noqa: BLE001
        return None
    return {"files": files, "sequences": total}


def fetch_structures(picked):
    cif_root = f"{DATA}/mmcif"
    os.makedirs(f"{cif_root}/train", exist_ok=True)
    os.makedirs(f"{cif_root}/test", exist_ok=True)
    kept = []
    for p in picked:
        sub = "test" if p["held_out"] else "train"
        dest = f"{cif_root}/{sub}/{p['pdb_id']}.cif"
        r = run(f'curl -sSfL -o {dest} "https://files.rcsb.org/download/{p["pdb_id"]}.cif"',
                timeout=600, check=False, tail=3)
        if r.returncode != 0 or not os.path.exists(dest) or os.path.getsize(dest) < 10000:
            log(f"  {p['pdb_id']}: not retrievable, skipped")
            continue
        if os.path.getsize(dest) > MAX_CIF_BYTES:
            log(f"  {p['pdb_id']}: too big, skipped")
            os.remove(dest)
            continue
        p["cif_bytes"] = os.path.getsize(dest)
        kept.append(p)
    RESULT["structures"] = kept
    n_test = sum(1 for p in kept if p["held_out"])
    n_train = len(kept) - n_test
    RESULT["n_train_structures"], RESULT["n_test_structures"] = n_train, n_test
    log(f"kept {len(kept)}/{len(picked)}: {n_train} train, {n_test} held out")
    assert n_train >= 25, f"only {n_train} training structures"
    # Without held-out structures there is no collapse signal at all, so this is
    # fatal rather than degraded.
    assert n_test >= 4, f"only {n_test} held-out structures, need at least 4"
    return cif_root, kept


def prepare_split(cif_root, sub):
    """Run Mol-1's own preparation over one side of the split."""
    listing = f"{DATA}/structures_{sub}.txt"
    out_dir = f"{DATA}/{sub}"
    os.makedirs(out_dir, exist_ok=True)
    run(f"ls {cif_root}/{sub}/*.cif > {listing}")
    run([
        "python3", "scripts/prepare_training_data.py",
        "-i", listing,
        "-b", f"{out_dir}/bioassembly",
        "-o", f"{out_dir}/indices.csv",
        "-c", f"{ROOT}/common/clusters-by-entity-40.txt",
        "-n", "4",
    ], cwd=SRC, timeout=3600, env={"MOL_ROOT_DIR": ROOT})
    with open(f"{out_dir}/indices.csv") as fh:
        rows = max(0, len(fh.read().strip().splitlines()) - 1)
    RESULT[f"{sub}_rows"] = rows
    log(f"  {sub}: {rows} entries")
    assert rows > 0, f"{sub} split produced no entries"
    return out_dir


def prepare_dataset():
    os.makedirs(DATA, exist_ok=True)
    picked = pick_structures()
    cif_root, _kept = fetch_structures(picked)
    train_dir = prepare_split(cif_root, "train")
    test_dir = prepare_split(cif_root, "test")
    # finetune_demo.sh guards on "${FINETUNE_DATA_DIR}/indices.csv" existing, and
    # that guard sits AFTER its DRY_RUN exit, so a dry run cannot catch a wrong
    # path -- a run died in 0.5 s on exactly this, after paying 830 s for the MSA
    # archive, because the split wrote train/indices.csv and test/indices.csv and
    # left nothing at the top level. FINETUNE_DATA_DIR is therefore pointed at
    # the TRAIN split, and this assertion mirrors the script's own guard so the
    # failure surfaces here, named, instead of as a one-line subprocess error.
    assert os.path.exists(f"{train_dir}/indices.csv"), (
        f"finetune_demo.sh will refuse to start: no {train_dir}/indices.csv")
    # The MSA index is resolved relative to FINETUNE_DATA_DIR as well, so it is
    # the train split that must not carry one; finding none, the script appends
    # --data.msa.enable_prot_msa false, which each arm then overrides to true.
    assert not os.path.exists(f"{train_dir}/msa/seq_to_msa_dir.json")
    return train_dir, test_dir


# Memory settings are a MEANS here, not the subject: the soak showed this
# model dies of allocator fragmentation rather than demand, so every arm runs
# with PyTorch's own mitigation on, to stay alive long enough to say something
# about stability. Do not read these runs as a memory result.
EXPANDABLE = {"PYTORCH_ALLOC_CONF": "expandable_segments:True"}


OOM = re.compile(r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED", re.I)
# "Training:   3%|...| 5/150 [01:55<48:35, 20.10s/step]2026-12-27 16:36:38,172
#  [...] INFO root: Step 5 train metrics: {...}"
#
# NOT anchored at the start of the line, and that is the whole point. tqdm
# writes its progress bar to the same stream without a trailing newline, so the
# log's timestamp lands in the MIDDLE of the line for every step but the first.
# An earlier version of this anchored both patterns with ^ and recovered exactly
# one step out of fourteen, because step 0 was the only line that happened to
# begin cleanly. The synthetic test fixture used clean line starts, so it passed
# while the real log did not -- see test_per_step_attribution below, which now
# carries a tqdm prefix for that reason.
STEP_LINE = re.compile(
    r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3})[^\n]*?Step (\d+) train metrics")
LOAD_LINE = re.compile(
    r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3})[^\n]*?Finish loading checkpoint")


def _epoch(date_s, ms):
    # The training process and this one share a clock and a timezone, so parsing
    # the log's own stamps as local time lines them up with time.time() samples.
    return time.mktime(time.strptime(date_s, "%Y-%m-%d %H:%M:%S")) + int(ms) / 1000.0


def per_step_peaks(log_path, series):
    """Bucket the nvidia-smi series into training steps and measure GROWTH.

    A caveat that decides how this is read: nvidia-smi reports what the process
    holds, and torch's caching allocator does not hand memory back between
    steps. Occupancy is therefore close to monotonic within a run -- step 0's
    autotuning high-water stays on the card through step 1 and beyond. So a
    "per-step peak distribution" would mostly describe the allocator's history
    rather than any single step's demand, and a median or p95 over it would be
    close to meaningless.

    What IS decision-grade under that constraint is the GROWTH CURVE. A run that
    reaches 39 GiB by step 5 and never moves again has found its working set. A
    run that is still climbing at step 140 is fragmenting or leaking, and its
    headroom is a countdown rather than a margin. The second shape is the one
    that OOMs in production on a long job, and the only way to see it is to run
    long enough for the curve to flatten -- which is what this probe is for.

    So: per-step occupancy is reported as a curve, plus where it plateaued and
    how much it grew after warmup. The first sample of each window is dropped,
    because a sample taken just after a step's log line can still have been read
    while the previous step was finishing.
    """
    # Scanned over the whole text, not line by line: tqdm's bar and the logger's
    # output share lines freely, so more than one marker can land on a single
    # line and a per-line search would silently keep only the first.
    try:
        with open(log_path, errors="replace") as fh:
            text = fh.read()
    except FileNotFoundError:
        return None
    lm = LOAD_LINE.search(text)
    start = _epoch(lm.group(1), lm.group(2)) if lm else None
    marks = [(int(m.group(3)), _epoch(m.group(1), m.group(2)))
             for m in STEP_LINE.finditer(text)]
    if not marks or start is None:
        return None
    marks.sort(key=lambda t: t[0])

    curve, prev = [], start
    for step_no, ts in marks:
        window = [mib for t, mib in series if prev < t <= ts]
        if len(window) > 1:
            window = window[1:]  # may have been read while the last step finished
        if window:
            curve.append({"step": step_no, "occupancy_mib": max(window),
                          "seconds": round(ts - prev, 1), "samples": len(window)})
        prev = ts
    if not curve:
        return None

    occ = [c["occupancy_mib"] for c in curve]
    # Where the working set settled: the last step that added more than 64 MiB,
    # which is noise-sized next to a 45 GiB card.
    GROW = 64
    plateau = 0
    for i in range(1, len(occ)):
        if occ[i] - max(occ[:i]) > GROW:
            plateau = curve[i]["step"]
    # Growth after warmup is the leak signal. Steps 0-4 are autotuning and first
    # allocations; everything after should be flat if the working set is stable.
    warm = 5
    after = occ[warm:]
    growth_after_warmup = (max(after) - occ[warm]) if len(after) > 1 else None

    return {
        "note": ("occupancy is nvidia-smi, which a caching allocator makes "
                 "near-monotonic; read the curve and plateau_step, not a median"),
        "steps_measured": len(curve),
        "step0_occupancy_mib": occ[0],
        "final_occupancy_mib": occ[-1],
        "max_occupancy_mib": max(occ),
        "plateau_step": plateau,
        "steps_after_plateau": curve[-1]["step"] - plateau,
        "growth_after_warmup_mib": growth_after_warmup,
        "warmup_steps_excluded": warm,
        "median_step_seconds": round(
            sorted(c["seconds"] for c in curve[1:] or curve)[len(curve[1:] or curve) // 2], 1),
        "curve": curve,
    }


# "Step 150, eval recentPDB_1536_sample384_0925: {'lddt.avg': np.float64(0.81), ...}"
# Unanchored, like the step regexes above and for the same reason: tqdm writes
# its progress bar without a trailing newline, so a logger timestamp -- and
# anything after it -- can land in the middle of a line. An ^-anchored pattern
# recovered 1 training step out of 14 in the soak.
EVAL_LINE = re.compile(r"Step (\d+), eval ([A-Za-z0-9_.-]+): (\{[^}]*\})")
METRIC_KV = re.compile(r"'([A-Za-z0-9_./]+)': (?:np\.float64\()?(-?[0-9.]+(?:e[+-]?\d+)?)")


# Keys arrive as "<test_set>/lddt/complex/mean.avg", and the EMA shadow's as
# "<test_set>/ema0.999_lddt/complex/mean.avg". Both the test-set prefix and the
# ema<decay>_ infix have to come off before any key can be recognised by name.
EMA_PREFIX = re.compile(r"(?:^|/)ema[\d.]+_")


def norm_metric(key):
    """Strip the test-set prefix and the ema<decay>_ infix off a metric key."""
    tail = key.split("/", 1)[1] if "/" in key else key
    return EMA_PREFIX.sub("", "/" + tail).lstrip("/")


def is_lddt_metric(key):
    """True only for an actual LDDT score, never for a loss derived from one.

    Mol-1 emits plddt_loss, weighted_plddt_loss, smooth_lddt_loss and
    weighted_smooth_lddt_loss alongside the real lddt/* scores. Every one of
    those contains the substring "lddt", and every one of them RISES as the
    model gets worse, so a substring filter collects four decoys that move the
    wrong way. Requiring the lddt/ path and excluding "loss" keeps the scores.
    """
    n = norm_metric(key)
    return n.startswith("lddt/") and "loss" not in n


def parse_eval(log_path):
    """Pull Mol-1's own eval metrics out of a run's log.

    Returns one entry per (step, test set, EMA-or-not) block. EMA matters: the
    runner evaluates the live weights AND the EMA shadow, and with ema_decay
    0.999 those can diverge sharply -- the EMA copy is the one most likely to
    survive a bad learning rate, so reporting only one of them would hide half
    the story.
    """
    try:
        with open(log_path, errors="replace") as fh:
            text = fh.read()
    except FileNotFoundError:
        return []
    out = []
    for m in EVAL_LINE.finditer(text):
        metrics = {k: float(v) for k, v in METRIC_KV.findall(m.group(3))}
        if not metrics:
            continue
        lddt = {k: v for k, v in metrics.items() if is_lddt_metric(k)}
        ema = any(EMA_PREFIX.search(k) for k in metrics)
        out.append({
            "step": int(m.group(1)),
            "test_set": m.group(2),
            "ema": ema,
            "lddt": lddt,
            "metrics": metrics,
        })
    return out


# The one number arms are compared by, named exactly. An earlier version of
# this probe took "the shortest key containing lddt" as the aggregate, which on
# real output selected ema0.999_plddt_loss.avg -- a LOSS. It made both low-LR
# arms look like they had damaged the model. Name the metric; do not infer it.
HEADLINE_KEYS = ("lddt/complex/mean.avg", "lddt/complex/median.avg")


def headline_lddt(entries):
    """One number to compare arms by: mean LDDT over the held-out complexes.

    Returns None rather than guessing if the evaluator emitted neither
    preferred key -- a missing headline aborts the sweep upstream, which is the
    correct outcome, where a plausible-looking wrong number is not.
    """
    best = None
    for e in entries:
        if not e["lddt"]:
            continue
        by_norm = {norm_metric(k): k for k in e["lddt"]}
        key = next((by_norm[n] for n in HEADLINE_KEYS if n in by_norm), None)
        if key is None:
            continue
        best = {"step": e["step"], "key": key, "value": e["lddt"][key],
                "ema": e["ema"], "test_set": e["test_set"]}
    return best


def train_flags(train_dir, test_dir):
    """Dataset wiring, repointing the existing slots as finetune_demo.sh does."""
    return [
        "--data.train_sets", TRAIN_SLOT,
        f"--data.{TRAIN_SLOT}.base_info.bioassembly_dict_dir", f"{train_dir}/bioassembly",
        f"--data.{TRAIN_SLOT}.base_info.indices_fpath", f"{train_dir}/indices.csv",
        # The test slot, repointed at the held-out split.
        "--data.test_sets", TEST_SLOT,
        f"--data.{TEST_SLOT}.base_info.bioassembly_dict_dir", f"{test_dir}/bioassembly",
        f"--data.{TEST_SLOT}.base_info.indices_fpath", f"{test_dir}/indices.csv",
        # Its default pdb_list names a file of RCSB ids we do not have; empty
        # means "use every row in indices_fpath".
        f"--data.{TEST_SLOT}.base_info.pdb_list", "",
        # Two independent guards on evaluation cost. The slot's
        # cropping_configs.crop_size defaults to -1 -- no crop at all -- which on
        # a large assembly costs more than the training it is judging.
        f"--data.{TEST_SLOT}.cropping_configs.crop_size", "384",
        "--test_max_n_token", "768",
    ]


def baseline(train_dir, test_dir):
    """Evaluate the UNTOUCHED checkpoint, first and alone.

    This runs before any training on purpose. The test-set wiring is the most
    intricate thing in this probe and therefore the likeliest to be wrong, so it
    is proved in minutes rather than discovered after hours of training. It is
    also the control every arm is compared against: without it, a low LDDT after
    fine-tuning cannot be told apart from a low LDDT to begin with.
    """
    log_path = f"{LOGS}/baseline_eval.log"
    os.makedirs(LOGS, exist_ok=True)
    base = "/opt/ml/ft/baseline"
    os.makedirs(base, exist_ok=True)
    s = Sampler()
    s.start()
    t0 = time.time()
    try:
        with open(log_path, "w") as fh:
            p = subprocess.run(
                ["bash", "finetune_demo.sh",
                 *train_flags(train_dir, test_dir),
                 "--eval_only", "true",
                 "--eval_first", "true",
                 "--train_crop_size", "256",
                 "--diffusion_batch_size", "8",
                 "--max_steps", "1",
                 "--log_interval", "1",
                 "--data.msa.enable_prot_msa", "true"],
                cwd=SRC, timeout=5400, stdout=fh, stderr=subprocess.STDOUT,
                env={**os.environ, "MOL_ROOT_DIR": ROOT, "CHECKPOINT_PATH": CKPT,
                     "FINETUNE_DATA_DIR": train_dir, "BASE_DIR": base,
                     "RUN_NAME": "baseline", **EXPANDABLE},
            )
        exit_code = p.returncode
    except Exception as e:  # noqa: BLE001
        exit_code = -1
        log(f"  baseline raised: {e!r}")
    finally:
        s.stop = True
        s.join(timeout=10)
        took = round(time.time() - t0, 1)

    entries = parse_eval(log_path)
    tail = []
    try:
        with open(log_path, errors="replace") as fh:
            tail = fh.read().splitlines()[-40:]
    except FileNotFoundError:
        pass
    RESULT["baseline"] = {
        "exit": exit_code,
        "seconds": took,
        "peak_mib": s.peak,
        "peak_gib": round(s.peak / 1024, 2),
        "eval_entries": entries,
        # The live weights, to match what each arm's "raw" headline reports.
        # At step 0 the EMA shadow IS the checkpoint, so the two agree here;
        # taking raw keeps the control and the arms on one definition.
        "headline_lddt": headline_lddt([e for e in entries if not e["ema"]]),
        "tail": tail,
    }
    shutil.rmtree(base, ignore_errors=True)
    log(f"  baseline: exit={exit_code} in {took}s, {len(entries)} eval blocks, "
        f"headline={RESULT['baseline']['headline_lddt']}")
    # Fail fast and loudly. Training three arms whose results cannot be compared
    # to anything is the expensive mistake this check exists to prevent.
    assert entries, (
        "baseline evaluation produced no metrics: the test set is misconfigured, "
        "and the sweep is abandoned rather than run without a control")
    assert RESULT["baseline"]["headline_lddt"], (
        "baseline produced eval blocks but no LDDT key; nothing to compare arms by")


def sweep(train_dir, test_dir):
    for name, lr in ARMS:
        base = f"/opt/ml/ft/{name}"
        log_path = f"{LOGS}/{name}.log"
        os.makedirs(base, exist_ok=True)
        log(f"=== {name}: lr={lr}, {STEPS} steps, warmup {WARMUP} ===")
        s = Sampler()
        s.start()
        t0 = time.time()
        try:
            with open(log_path, "w") as fh:
                p = subprocess.run(
                    ["bash", "finetune_demo.sh",
                     *train_flags(train_dir, test_dir),
                     "--lr", lr,
                     "--warmup_steps", str(WARMUP),
                     "--max_steps", str(STEPS),
                     # Evaluate the base checkpoint again at step 0 and the
                     # trained weights at the end. The step-0 eval repeated per
                     # arm is not waste: identical values across arms are what
                     # prove the evaluator is deterministic and the arms
                     # comparable.
                     "--eval_first", "true",
                     "--eval_interval", str(STEPS),
                     "--train_crop_size", "256",
                     "--diffusion_batch_size", "8",
                     "--log_interval", "1",
                     "--checkpoint_interval", str(STEPS + 1000),
                     "--data.msa.enable_prot_msa", "true"],
                    cwd=SRC, timeout=10800, stdout=fh, stderr=subprocess.STDOUT,
                    env={**os.environ, "MOL_ROOT_DIR": ROOT, "CHECKPOINT_PATH": CKPT,
                         "FINETUNE_DATA_DIR": train_dir, "BASE_DIR": base,
                         "RUN_NAME": name, **EXPANDABLE},
                )
            exit_code = p.returncode
        except Exception as e:  # noqa: BLE001
            exit_code = -1
            log(f"  raised: {e!r}")
        finally:
            s.stop = True
            s.join(timeout=10)
            took = round(time.time() - t0, 1)

        try:
            with open(log_path, errors="replace") as fh:
                lines = fh.read().splitlines()
        except FileNotFoundError:
            lines = []
        oom = any(OOM.search(line) for line in lines)
        entries = parse_eval(log_path)
        # Report the live weights and the EMA shadow SEPARATELY. They are the
        # two different answers to "did this wreck the model", and with
        # ema_decay 0.999 the shadow after 150 steps is still 0.999**150 = 86%
        # the base checkpoint, so an EMA that holds its LDDT mostly shows the
        # shadow has barely moved. Collapsing both into one headline would
        # report that as stability.
        kinds = {
            "raw": [e for e in entries if not e["ema"]],
            "ema": [e for e in entries if e["ema"]],
        }

        RESULT["runs"][name] = {
            "lr": lr,
            "steps": STEPS,
            "warmup": WARMUP,
            "exit": exit_code,
            "seconds": took,
            "oom": oom,
            "completed": exit_code == 0,
            "peak_mib": s.peak,
            "peak_gib": round(s.peak / 1024, 2),
            "loss_curve": loss_curve(log_path),
            "eval_entries": entries,
            "lddt": {
                kind: {
                    "before": headline_lddt([e for e in es if e["step"] == 0]),
                    "after": headline_lddt([e for e in es if e["step"] > 0]),
                }
                for kind, es in kinds.items()
            },
            "per_step_stats": per_step_peaks(log_path, s.series),
            "series": [[round(t, 2), mib] for t, mib in s.series],
            "tail": lines[-30:],
        }
        shutil.rmtree(base, ignore_errors=True)
        RESULT["runs"][name]["disk_free_gb_after"] = round(
            shutil.disk_usage("/opt/ml").free / 1024**3, 1)

        RESULT["runs"][name]["lddt_delta"] = {}
        for kind in kinds:
            b = RESULT["runs"][name]["lddt"][kind]["before"]
            a = RESULT["runs"][name]["lddt"][kind]["after"]
            if b and a:
                d = round(a["value"] - b["value"], 4)
                RESULT["runs"][name]["lddt_delta"][kind] = d
                log(f"  {name} [{kind}]: LDDT {b['value']:.4f} -> "
                    f"{a['value']:.4f} (delta {d:+.4f}) oom={oom}")
            else:
                RESULT["runs"][name]["lddt_delta"][kind] = None
                log(f"  {name} [{kind}]: exit={exit_code} oom={oom}, "
                    f"LDDT before={b} after={a}")


LOSS_LINE = re.compile(r"Step (\d+) train metrics: (\{[^}]*\})")


def loss_curve(log_path):
    """Total training loss per step: the cheap, in-band collapse signal.

    Held-out LDDT is the verdict, but it is only sampled twice. The loss curve
    is sampled every step and a blow-up or a flatline shows there first. It is
    reported in full because 150 points is small and because a summary of a
    curve nobody can see is exactly how the last probe lost its data.
    """
    try:
        with open(log_path, errors="replace") as fh:
            text = fh.read()
    except FileNotFoundError:
        return None
    curve = []
    for m in LOSS_LINE.finditer(text):
        vals = {k: float(v) for k, v in METRIC_KV.findall(m.group(2))}
        # The runner namespaces its training metrics: the key is
        # "train/loss.avg", not "loss.avg". Checking for the bare name found
        # nothing at all and returned an empty curve that looked like a run with
        # no logging rather than a parser looking for the wrong key.
        total = vals.get("train/loss.avg", vals.get("loss.avg"))
        if total is not None:
            curve.append([int(m.group(1)), round(total, 5)])
    if not curve:
        return None
    losses = [v for _s, v in curve]
    first5 = losses[:5]
    last5 = losses[-5:]
    return {
        "points": len(curve),
        "first5_mean": round(sum(first5) / len(first5), 4),
        "last5_mean": round(sum(last5) / len(last5), 4),
        "min": min(losses),
        "max": max(losses),
        "curve": curve,
    }


def main():
    try:
        RESULT["environment"] = environment()
        log(json.dumps(RESULT["environment"], indent=2))
        install()
        fetch_data()
        train_dir, test_dir = prepare_dataset()
        baseline(train_dir, test_dir)
        sweep(train_dir, test_dir)
        RESULT["ok"] = True
    except Exception as e:  # noqa: BLE001
        RESULT["ok"] = False
        RESULT["error"] = repr(e)
        log(f"FAILED: {e!r}")
    finally:
        os.makedirs(OUT, exist_ok=True)
        with open(f"{OUT}/mol1_stability_probe.json", "w") as fh:
            json.dump(RESULT, fh, indent=2)
        for fn in os.listdir(LOGS) if os.path.isdir(LOGS) else []:
            shutil.copy(f"{LOGS}/{fn}", f"{OUT}/{fn}")
        log(f"wrote {OUT}/mol1_stability_probe.json")
    sys.exit(0)


if __name__ == "__main__":
    main()
