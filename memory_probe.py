"""Mol-1 fine-tuning SOAK: does the sized configuration hold past a few batches?

The sizing sweep (backend/scripts/mol1-finetune-probe) answered the question it
was built for: on an L40S, stock fine-tuning peaks at 43.25 GiB of the card's
44.44, and crop 384 with --diffusion_batch_size 8 peaks at 39.32. It did that
over THREE steps on SIX structures, which samples the middle of the
distribution and says nothing about its tail. Two claims were left resting on
that: that 39.32 GiB is a safe operating point, and that stock at 97.3% would
OOM on an unlucky batch. Neither was tested; both are what a user would hit.

What this changes, and why each change is the one that matters:

  - 38 structures instead of 6, spanning 480-2186 modeled residues, 1-6 chains
    and 0-63 ligand groups. Once --train_crop_size binds, chain LENGTH stops
    driving the per-step peak: every chain of 384+ residues yields the same
    token count. What still varies is MSA depth, how many chains the bioassembly
    carries, and the ligand content of whichever window gets cropped. So breadth
    here is breadth of ASSEMBLY, not of length, and it comes from taking many
    entries rather than from stretching the length range.

  - 150 steps on the sized configuration and 80 on stock, instead of 3. The
    sampler already recorded a card-wide peak; this run also attributes samples
    to individual steps, so the output is a DISTRIBUTION (median, p95, max, and
    the worst single step) rather than one number that could have been a fluke
    either way.

  - MSA depth is recorded per structure. If the peak correlates with depth, the
    precomputed archive's depth becomes the thing that has to be checked before
    anyone trusts these numbers on a different dataset -- upstream's 95 GiB
    claim is most easily explained by deeper MSAs than this archive carries.

Every structure below was verified locally on 2026-12-27 before this job was
submitted: downloaded from RCSB, parsed, and its residue, ligand and chain
counts counted. One candidate (9sa8) was dropped because seqres advertises 887
residues while only 284 are modeled, so it would not have bound the crop. That
check exists because an earlier version of this probe guessed at runtime and
cost a GPU run to disprove.

Writes mol1_finetune_soak.json and exits 0 whatever happens.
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

# What the first soak found, and why these arms follow from it.
#
# Both original arms OOMed on the broader dataset: the sized configuration at
# step 14 of 150 and stock at step 11 of 80, where the three-step sweep had put
# them at 39.32 and 43.25 GiB with no failure. The sweep was not wrong; three
# steps on six structures never met a hard batch.
#
# The decisive number is in the OOM text, not in the peak. At the moment of
# death the sized arm held 34.56 GiB ALLOCATED and 8.45 GiB "reserved by
# PyTorch but unallocated"; stock held 31.86 allocated and 11.47 reserved. Stock
# allocated LESS than the sized arm and died SOONER, with more stranded reserve.
# That is the signature of fragmentation rather than demand: the diffusion
# batch's variable-sized allocations chop the pool into blocks too small to
# satisfy the next 1.12 GiB request, while the card still shows several GiB
# notionally free.
#
# True tensor demand at d8 is therefore about 34.6 GiB against a 44.44 GiB card.
# If the stranded reserve can be recovered, the configuration has roughly 10 GiB
# of real headroom; if it cannot, the L40S is out regardless of flags. PyTorch
# names its own mitigation in the error -- expandable_segments:True, which backs
# the allocator with growable virtual mappings instead of fixed segments -- so
# every arm below sets it. That is a HYPOTHESIS these runs test, not a fix this
# code claims; the control is the first soak, already measured.
#
# c256_d8 is carried as a fallback: the sweep put it at 27.50 GiB, far enough
# below the fragmentation ceiling that it should survive even if the recovery
# fails, which keeps a shippable answer in reach from one job.
EXPANDABLE = {"PYTORCH_ALLOC_CONF": "expandable_segments:True"}
CONFIGS = [
    ("sized_c384_d8_expandable",
     ["--train_crop_size", "384", "--diffusion_batch_size", "8"] + MSA_ON, 150, EXPANDABLE),
    ("stock_c384_d48_expandable",
     ["--train_crop_size", "384", "--diffusion_batch_size", "48"] + MSA_ON, 80, EXPANDABLE),
    ("fallback_c256_d8_expandable",
     ["--train_crop_size", "256", "--diffusion_batch_size", "8"] + MSA_ON, 100, EXPANDABLE),
]

RESULT = {"steps": [], "runs": {}, "structures": [], "msa_enabled": True}


def log(msg):
    print(f"[soak] {msg}", flush=True)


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
    """38 entries, each verified on a workstation before this job existed.

    residues/het/chains were counted from the RCSB mmCIF by parsing its
    atom_site loop, so they are MODELED counts, not seqres advertisements. The
    distinction cost a candidate: 9sa8 advertises 887 residues and models 284.

    msa_shard is the directory the precomputed MSA lives in, taken from joining
    common/seq_to_pdb_index.json against
    search_database/pdb_seqres_20261001.fasta. The index itself maps a SEQUENCE
    to a shard and carries no PDB id anywhere, which is why the join is needed
    and why it is done offline.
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
        if p["msa_shard"] not in shards:
            missing_idx.append(p["pdb_id"])
        shard_dir = f"{ROOT}/mmcif_msa_template/{p['msa_shard']}"
        if os.path.isdir(shard_dir):
            # Depth is the point of recording this: if the peak tracks MSA depth,
            # then these numbers are a property of THIS archive's depth and do
            # not transfer to a dataset with deeper alignments.
            p["msa_depth"] = msa_depth(shard_dir)
        else:
            missing_dir.append(p["pdb_id"])
    RESULT["msa_shard_missing_from_index"] = missing_idx
    RESULT["msa_shard_missing_on_disk"] = missing_dir
    log(f"index holds {len(index)} sequences; "
        f"{len(picked) - len(missing_dir)}/{len(picked)} MSA shards on disk")
    assert len(missing_dir) < len(picked), "no MSA shard present: that is the no-MSA run again"
    return picked


def msa_depth(shard_dir):
    """Sequence count across the shard's alignments, as a cheap depth proxy."""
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
    cif_dir = f"{DATA}/mmcif"
    os.makedirs(cif_dir, exist_ok=True)
    kept = []
    for p in picked:
        dest = f"{cif_dir}/{p['pdb_id']}.cif"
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
    log(f"kept {len(kept)}/{len(picked)} structures")
    # All 38 were retrievable from a workstation on 2026-12-27. Losing a few to a
    # transient 5xx is survivable; losing most means RCSB is refusing this host
    # and the dataset is no longer the one that was verified.
    assert len(kept) >= 30, f"only {len(kept)} structures retrieved, expected 38"
    return cif_dir, kept


def prepare_dataset():
    os.makedirs(DATA, exist_ok=True)
    picked = pick_structures()
    cif_dir, kept = fetch_structures(picked)
    run(f"ls {cif_dir}/*.cif > {DATA}/structures.txt")
    run([
        "python3", "scripts/prepare_training_data.py",
        "-i", f"{DATA}/structures.txt",
        "-b", f"{DATA}/bioassembly",
        "-o", f"{DATA}/indices.csv",
        "-c", f"{ROOT}/common/clusters-by-entity-40.txt",
        "-n", "4",
    ], cwd=SRC, timeout=3600, env={"MOL_ROOT_DIR": ROOT})
    with open(f"{DATA}/indices.csv") as fh:
        rows = max(0, len(fh.read().strip().splitlines()) - 1)
    RESULT["dataset_rows"] = rows
    log(f"prepared {rows} training entries from {len(kept)} structures")
    assert rows > 0, "prepare_training_data produced no entries"
    # finetune_demo.sh appends --data.msa.enable_prot_msa false when it finds no
    # index of its own here; each config appends its own value afterwards, which
    # wins. The MSA paths already default to the precomputed archive.
    assert not os.path.exists(f"{DATA}/msa/seq_to_msa_dir.json")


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


def soak():
    os.makedirs(LOGS, exist_ok=True)
    for name, flags, max_steps, extra_env in CONFIGS:
        base = f"/opt/ml/ft/{name}"
        log_path = f"{LOGS}/{name}.log"
        os.makedirs(base, exist_ok=True)
        log(f"=== {name}: {' '.join(flags)} for {max_steps} steps, env={extra_env} ===")
        idle = gpu_mib()
        s = Sampler()
        s.start()
        t0 = time.time()
        try:
            # Output goes to a file, not a pipe: every "Step N" line is needed to
            # attribute samples, and only the tail is wanted in the JSON.
            with open(log_path, "w") as fh:
                p = subprocess.run(
                    ["bash", "finetune_demo.sh", *flags,
                     "--max_steps", str(max_steps),
                     "--checkpoint_interval", str(max_steps + 1000),
                     "--log_interval", "1"],
                    cwd=SRC, timeout=10800, stdout=fh, stderr=subprocess.STDOUT,
                    env={**os.environ,
                         "MOL_ROOT_DIR": ROOT, "CHECKPOINT_PATH": CKPT,
                         "FINETUNE_DATA_DIR": DATA, "BASE_DIR": base,
                         "RUN_NAME": name, **extra_env},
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
        tail = lines[-30:]
        oom = any(OOM.search(line) for line in lines)
        stats = per_step_peaks(log_path, s.series)

        RESULT["runs"][name] = {
            "flags": flags,
            "max_steps": max_steps,
            "extra_env": extra_env,
            "exit": exit_code,
            "seconds": took,
            "idle_mib_before": idle,
            "peak_mib": s.peak,
            "peak_gib": round(s.peak / 1024, 2),
            "samples": len(s.series),
            "oom": oom,
            "completed": exit_code == 0,
            "per_step_stats": stats,
            "disk_free_gb_after": None,
            "tail": tail,
            # The RAW series, kept whatever happens above. The first soak lost
            # every occupancy curve to a regex that matched one step in
            # fourteen, and because only the running maximum had been persisted
            # there was nothing to re-derive them from -- a parsing bug destroyed
            # 35 minutes of GPU time that the saved logs could otherwise have
            # rebuilt offline. Samples are small (two numbers at 0.5 s), so the
            # cost of keeping them is nothing against the cost of a rerun.
            "series": [[round(t, 2), mib] for t, mib in s.series],
        }
        # train.py writes weights and an EMA copy at the END of every run no
        # matter what --checkpoint_interval says, ~4.6 GB a run. /opt/ml has
        # ~87 GB free whatever the volume claims, and the MSA archive takes 46 GB
        # of it extracted plus 9.8 as a tarball. Left in place this shows up as
        # a torch.save "unexpected pos" crash that reads like corruption.
        shutil.rmtree(base, ignore_errors=True)
        RESULT["runs"][name]["disk_free_gb_after"] = round(
            shutil.disk_usage("/opt/ml").free / 1024**3, 1)

        if stats:
            log(f"  {name}: exit={exit_code} oom={oom} steps={stats['steps_measured']} "
                f"max={stats['max_occupancy_mib']} MiB "
                f"plateau@step{stats['plateau_step']} "
                f"(+{stats['growth_after_warmup_mib']} MiB after warmup, "
                f"{stats['steps_after_plateau']} steps flat since)")
        else:
            log(f"  {name}: exit={exit_code} oom={oom} peak={s.peak} MiB (no per-step data)")


def main():
    try:
        RESULT["environment"] = environment()
        log(json.dumps(RESULT["environment"], indent=2))
        install()
        fetch_data()
        prepare_dataset()
        soak()
        RESULT["ok"] = True
    except Exception as e:  # noqa: BLE001
        RESULT["ok"] = False
        RESULT["error"] = repr(e)
        log(f"FAILED: {e!r}")
    finally:
        os.makedirs(OUT, exist_ok=True)
        with open(f"{OUT}/mol1_finetune_soak.json", "w") as fh:
            json.dump(RESULT, fh, indent=2)
        for name, _flags, _steps, _env in CONFIGS:
            src = f"{LOGS}/{name}.log"
            if os.path.exists(src):
                shutil.copy(src, f"{OUT}/{name}.log")
        log(f"wrote {OUT}/mol1_finetune_soak.json")
    # Exit 0 even on failure: a non-zero exit makes SageMaker discard the model
    # artifact, which is the only thing this job produces.
    sys.exit(0)


if __name__ == "__main__":
    main()
