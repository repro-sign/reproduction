"""T2P pretraining with pinned Progressive Transformers (PT) plus our SignNet II triplet term (pt_triplet.py).

  ATTEMPT=2 modal run papers/chaudhary-2022-signnet-ii/t2p_pretrain.py                                # study-image smoke
  MODE=preflight ATTEMPT=1 modal run --detach papers/chaudhary-2022-signnet-ii/t2p_pretrain.py         # PHOENIX preflight
  MODE=full modal run --detach papers/chaudhary-2022-signnet-ii/t2p_pretrain.py                         # the stage (resumes)

The smoke only checks the environment (pt.Dockerfile on the study base image): imports, the triplet selftest, and 5
training updates on PT's own bundled 5-sentence sample (Data/tmp, Configs/Base.yaml), with the resume patch saving and the
triplet term active.

The preflight builds PT's data files from the lifted skeletons, runs the declared resume test on a 24-sentence training
subset, and measures 200 updates on the full data with PT's own validation every 10 updates (a measurement only, never
reused as the stage). A non-preemptible CPU driver runs every call, keeps a ledger on the results volume and enforces the
ceilings: each GPU call gets a hard time bound that fits the remaining budget and is cancelled when the budget is spent.
"""
import datetime as dt
import hashlib
import json
import os
import re
import resource
import statistics
import subprocess
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
MODE = os.environ.get("MODE", "smoke")
ATTEMPT = os.environ.get("ATTEMPT", "1")
HF_ENV = {"HF_HOME": "/cache/huggingface", "HF_HUB_CACHE": "/cache/huggingface/hub"}
PYTHON = "/root/miniconda3/bin/python"
TRIPLET_MARGIN = 0.2  # guess triplet-margin
SMOKE_STEPS = 5

CEILINGS = {"preflight": {"gpu_hours": 0.5, "usd": 1.0, "wall_hours": 1.0},  # run_contracts.common
            "full": {"gpu_hours": 12.0, "usd": 15.0, "wall_hours": 16.0}}  # stages t2p-pretraining, ledger terms
# Modal list prices read 2026-12-20: T4 $0.000150/s, CPU $0.0000131/core/s, memory $0.00000222/GiB/s; non-preemptible 3x.
CORE_H, GIB_H = 0.0000131 * 3600, 0.00000222 * 3600
RATE_GPU = 0.000150 * 3600 + 2 * CORE_H + 16 * GIB_H  # pt_train: T4, 2 cores, 16 GiB
RATE_CPU = 4 * CORE_H + 16 * GIB_H  # pt_cpu: 4 cores, 16 GiB
RATE_DRIVER = 3 * (CORE_H + GIB_H)  # drive: 1 core, 1 GiB, non-preemptible
ALL_IN_USD_PER_GPU_HOUR = 1.93  # measured in run p2t-preflight-attempt-1 (run_contracts.stages p2t-pretraining.reprojection)
STARTUP_MARGIN_S = 180  # container start and data loading happen outside the subprocess time bound
T2P_CEILINGS = {"gpu_hours": 12, "usd": 15, "wall_hours": 16}  # run_contracts.stages t2p-pretraining

DATA = "/results/pt-data"
CSV_DIR = "/datasets/rwth-phoenix-2014-t/raw/PHOENIX-2014-T-release-v3/PHOENIX-2014-T/annotations/manual"
# Changes to the pinned Configs/Base.yaml, each from a recorded guess; every other value stays as upstream
# (Adam lr 1e-3, batch 8, plateau factor 0.7 patience 7 down to 2e-4 on dev DTW, validation every 10 updates, seed 27).
T2P = {
    "data.src": "text",  # t2p-codebase: text source (PT's sample uses glosses)
    "data.train": DATA + "/train", "data.dev": DATA + "/dev", "data.test": DATA + "/test",
    "data.src_vocab": None,  # PT builds the source vocabulary from the training text; the bundled file is the sample's glosses
    "training.weight_decay": 0.001,  # pretraining-optimizer (Sec. 6.2)
    "model.encoder.num_heads": 2, "model.decoder.num_heads": 2,  # t2p-codebase (Sec. 6.2: 2 heads for text-to-pose)
    "training.latest_ckpt_every": 10,  # patches/02-pt-resume-state.patch: resume state at every validation
}
# resume_test (declared 2026-12-20; T2P preflight plan approved 2026-12-20): a fixed 24-sentence training subset (3 updates
# per epoch, so 20 updates cross 6 epoch boundaries and the stop after update 10 falls mid-epoch) and a fixed 64-sentence
# dev subset; PT's validation evaluates only the first 32 dev sentences (4 batches of 8, prediction.py). Test-only scores.
RESUME_TEST = {"data.train": DATA + "/resume-test/train24", "data.dev": DATA + "/resume-test/dev64"}
PATCH_KEYS = ("training.latest_ckpt_every", "training.stop_after_steps", "training.batch_log_file")
MEASURE_STEPS = 200

SETTINGS = "import sys, torch; torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False\n"
HOOK = ("import sys\nsys.path.insert(0, '/opt')\nimport pt_triplet\npt_triplet.install(float(%r))\n" % TRIPLET_MARGIN)
# train() ends with test(cfg_file), which raises TypeError at ff8b28c (test() requires ckpt) and would evaluate the test
# split. Pretraining replaces it (after train_and_validate has returned, so training is unchanged); the stub writes the
# marker that tells the driver PT's own stopping rule has fired, so the stage is never relaunched.
ENDED = "training_ended.json"
SKIP_TEST = ("import json, os, time, yaml\nimport training\n"
             "def skipped(cfg_file, ckpt=None):\n"
             "    model_dir = yaml.safe_load(open(cfg_file))['training']['model_dir']\n"
             "    with open(os.path.join(model_dir, '" + ENDED + "'), 'w') as marker:\n"
             "        json.dump({'ended_epoch_s': time.time()}, marker)\n"
             "training.test = skipped\n")
# Measurement only: wall-clock events around PT functions, written next to the model directory; nothing is computed
# differently (each wrapper calls the original and returns its result).
TIMING = ("import json, time, prediction\n"
          "TIMINGS = sys.argv[2] + '.timings.jsonl'\n"
          "def note(**event):\n"
          "    with open(TIMINGS, 'a') as log:\n"
          "        log.write(json.dumps(event) + '\\n')\n"
          "def timed(owner, name, label):\n"
          "    original = getattr(owner, name)\n"
          "    def wrapper(*args, **kwargs):\n"
          "        started = time.time()\n"
          "        out = original(*args, **kwargs)\n"
          "        note(event=label, seconds=time.time() - started, t=time.time())\n"
          "        return out\n"
          "    setattr(owner, name, wrapper)\n"
          "note(event='start', t=time.time())\n"
          "timed(training, 'load_data', 'load_data')\n"
          "timed(training, 'validate_on_data', 'validate')\n"
          "timed(prediction, 'calculate_dtw', 'dtw')\n"
          "timed(training.TrainManager, 'produce_validation_video', 'video')\n"
          "timed(training.TrainManager, '_save_checkpoint', 'checkpoint')\n"
          "timed(training.TrainManager, '_train_batch', 'update')\n"
          "timed(training.TrainManager, '_save_latest', 'latest')  # patches/02 resume state, after each validation\n")
LAUNCHERS = {
    "patched": HOOK + SKIP_TEST + "training.train(sys.argv[1])\n",
    "patched-measure": HOOK + SKIP_TEST + TIMING + "training.train(sys.argv[1])\n",
    "patched-deterministic": SETTINGS + HOOK + "import training\ntraining.train(sys.argv[1])\n",
    # Unpatched PT (cwd /pt-upstream) with the same hook: record each update's samples and stop after update N with model
    # and Adam state, from outside the published code.
    "upstream-deterministic": SETTINGS + HOOK + (
        "import training\n"
        "config, model_dir, last = sys.argv[1], sys.argv[2], int(sys.argv[3])\n"
        "original = training.TrainManager._train_batch\n"
        "def logged(self, batch, update=True):\n"
        "    out = original(self, batch, update=update)\n"
        "    with open(model_dir + '/batches.tsv', 'a') as log:\n"
        "        log.write('{}\\t{}\\n'.format(self.steps, ' '.join(sorted(batch.file_paths))))\n"
        "    if self.steps >= last:\n"
        "        torch.save({'steps': self.steps, 'model_state': self.model.state_dict(),\n"
        "                    'optimizer_state': self.optimizer.state_dict()}, model_dir + '/latest.ckpt')\n"
        "        sys.exit(0)\n"
        "    return out\n"
        "training.TrainManager._train_batch = logged\n"
        "training.train(config)\n"),
}

pt_image = modal.Image.from_dockerfile(HERE / "pt.Dockerfile", context_dir=HERE, add_python="3.11").env(HF_ENV)
driver_image = modal.Image.debian_slim(python_version="3.11").env(HF_ENV)
app = modal.App("chaudhary-2022-signnet-ii-t2p")
datasets = modal.Volume.from_name("datasets").with_mount_options(read_only=True)
hf_cache = modal.Volume.from_name("huggingface-cache")
results = modal.Volume.from_name("chaudhary-2022-signnet-ii-results")
VOLUMES = {"/datasets": datasets, "/cache/huggingface": hf_cache, "/results": results}

# Runs under PT's Python: versions, CUDA, and whether PT's training module (and with it cv2, torchtext, scipy) imports.
REPORT = ("import json, sys, torch, torchtext, numpy, scipy, yaml, cv2\n"
          "sys.path.insert(0, '/opt'); import pt_triplet; pt_triplet.selftest()\n"
          "import training\n"
          "info = {'python': sys.version.split()[0], 'torch': torch.__version__, 'torch_cuda': torch.version.cuda,\n"
          "        'cudnn': torch.backends.cudnn.version(), 'cuda_available': torch.cuda.is_available(),\n"
          "        'torchtext': torchtext.__version__, 'numpy': numpy.__version__, 'scipy': scipy.__version__,\n"
          "        'opencv': cv2.__version__}\n"
          "if torch.cuda.is_available():\n"
          "    x = torch.randn(256, 256, device='cuda')\n"
          "    info.update(device=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),\n"
          "                matmul_finite=bool(torch.isfinite(x @ x).all()))\n"
          "print(json.dumps(info))\n")
# PT's own train() with the triplet hook installed first; patch 02 saves latest.ckpt and exits after SMOKE_STEPS.
LAUNCHER = ("import sys\nsys.path.insert(0, '/opt')\nimport pt_triplet\npt_triplet.install(float(sys.argv[2]))\n"
            "import training\ntraining.train(sys.argv[1])\n")


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def pt_env():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    # Compatibility: drop NGC PyTorch's library folders, which would shadow torch 1.3.0's own (smoke attempt 1).
    libs = ":".join(x for x in os.environ.get("LD_LIBRARY_PATH", "").split(":") if "/python3.12/dist-packages/" not in x)
    return {**env, **HF_ENV, "PYTHONNOUSERSITE": "1", "CUDA_VISIBLE_DEVICES": "0", "LD_LIBRARY_PATH": libs}


def run(command, **kwargs):
    out = subprocess.run(command, cwd="/pt", env=pt_env(), capture_output=True, text=True, **kwargs)
    return {"returncode": out.returncode, "stdout_tail": out.stdout[-3000:], "stderr_tail": out.stderr[-3000:]}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def provenance(pt_dir="/pt"):
    return {"pt_head": subprocess.run(["git", "-C", pt_dir, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "pt_diff_sha256": hashlib.sha256(subprocess.run(["git", "-C", pt_dir, "diff"], capture_output=True).stdout).hexdigest(),
            "pip_freeze_sha256": sha256("/pt-pip-freeze.txt"), "pt_triplet_sha256": sha256("/opt/pt_triplet.py"),
            "pt_tools_sha256": sha256("/opt/pt_tools.py"), "image_id": os.environ.get("MODAL_IMAGE_ID")}


@app.function(image=pt_image, cpu=2, memory=4096, timeout=900, volumes={"/cache/huggingface": hf_cache})
def cpu_check():
    started = time.time()
    return {"report": run([PYTHON, "-c", REPORT], timeout=600), "seconds": round(time.time() - started, 1), **provenance()}


@app.function(image=pt_image, gpu="T4", cpu=2, memory=8192, timeout=1200, single_use_containers=True, volumes=VOLUMES)
def gpu_check(attempt):
    started = time.time()
    out_dir = Path(f"/results/pt/smoke-study-image-attempt-{attempt}")
    assert not out_dir.exists(), f"{out_dir} exists: each smoke attempt starts empty"
    out_dir.mkdir(parents=True)
    report = run([PYTHON, "-c", REPORT], timeout=600)
    config = out_dir / "smoke.yaml"
    overrides = {"training.model_dir": str(out_dir / "model"), "training.stop_after_steps": SMOKE_STEPS,
                 "training.latest_ckpt_every": SMOKE_STEPS, "training.validation_freq": 1000, "training.logging_freq": 1}
    built = run([PYTHON, "/opt/slt_tools.py", "config", "--base", "/pt/Configs/Base.yaml", "--out", str(config),
                 "--overrides", json.dumps(overrides)])
    train = run([PYTHON, "-c", LAUNCHER, str(config), str(TRIPLET_MARGIN)], timeout=600)
    reload = run([PYTHON, "-c", "import sys, torch; s = torch.load(sys.argv[1], map_location='cpu'); "
                  "print({'steps': s['steps'], 'epoch_no': s['epoch_no'], 'tensors': len(s['model_state'])})",
                  str(out_dir / "model" / "latest.ckpt")])
    log = out_dir / "model" / "train.log"
    summary = {"report": report, "config": built, "train": train, "reload": reload,
               "loss_lines": [l for l in log.read_text().splitlines() if "Batch Loss" in l] if log.exists() else None,
               "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.used", "--format=csv,noheader"],
                                     capture_output=True, text=True).stdout.strip(),
               "seconds": round(time.time() - started, 1), **provenance()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    results.commit()
    return summary


def tools(*args):
    out = subprocess.run([PYTHON, "/opt/pt_tools.py", *args], cwd="/pt", env=pt_env(), capture_output=True, text=True)
    return {"returncode": out.returncode, "json": [json.loads(l) for l in out.stdout.splitlines() if l.startswith("{")],
            "stderr_tail": out.stderr[-3000:]}


# 16 GiB (reproducer decision 2026-12-21, the stage setting): PT holding the full training split peaked at 7,133 MiB of 8 GiB.
@app.function(image=pt_image, cpu=4, memory=16384, timeout=3600, volumes=VOLUMES)
def pt_cpu(args):
    results.reload()
    out = tools(*args)
    results.commit()
    return out


@app.function(image=pt_image, gpu="T4", cpu=2, memory=16384, timeout=86400, single_use_containers=True, volumes=VOLUMES)
def pt_train(overrides, model_dir, label, code, max_seconds, upstream_stop=0):
    results.reload()
    started = time.time()
    manifest = json.loads(Path(DATA, "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        assert sha256(f"{DATA}/{name}") == digest, name
    configs = Path(model_dir).parent / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    config = configs / f"{label}-{int(started)}.yaml"
    built = run([PYTHON, "/opt/slt_tools.py", "config", "--base", "/pt/Configs/Base.yaml", "--out", str(config),
                 "--overrides", json.dumps({**overrides, "training.model_dir": model_dir})])
    assert built["returncode"] == 0, built
    stop, peak = threading.Event(), {"mib": 0}

    def background():  # commit the volume (resume state) and track GPU memory
        last = time.time()
        while not stop.wait(5):
            used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.split()
            peak["mib"] = max([peak["mib"]] + [int(u) for u in used if u.isdigit()])
            if time.time() - last > 120:
                results.commit()
                last = time.time()

    thread = threading.Thread(target=background, daemon=True)
    thread.start()
    pt_dir = "/pt-upstream" if code.startswith("upstream") else "/pt"
    command = [PYTHON, "-c", LAUNCHERS[code], str(config), model_dir, str(upstream_stop)]
    log = configs / f"{label}-{int(started)}.stdout.log"
    with open(log, "w") as handle:
        try:
            returncode = subprocess.run(command, cwd=pt_dir, env=pt_env(), stdout=handle, stderr=subprocess.STDOUT,
                                        timeout=max_seconds).returncode
        except subprocess.TimeoutExpired:
            returncode = "time_bound_reached"
    stop.set()
    thread.join()
    results.commit()
    model_bytes = sum(p.stat().st_size for p in Path(model_dir).rglob("*") if p.is_file()) if Path(model_dir).exists() else 0
    return {"label": label, "code": code, "pt_dir": pt_dir, "returncode": returncode, "seconds": round(time.time() - started, 1),
            "peak_gpu_mib": peak["mib"], "peak_host_rss_mib": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024),
            "model_dir_bytes": model_bytes, "config": str(config), "config_sha256": sha256(config), "stdout_log": str(log),
            "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                  capture_output=True, text=True).stdout.strip(),
            **provenance(pt_dir), "finished_at_utc": utc_now()}


def next_action(ended, returncode, call_number, max_calls=2):
    """Full stage: what the driver does after (or before) a training call.

    done: PT's stopping rule fired (the test() stub wrote the marker first), whatever the exit code; never relaunched.
    stop: a ceiling or time bound was reached, the calls are used up, or the exit was 0 without the marker.
    relaunch: the call failed before training ended; continue from latest.ckpt.
    """
    if ended:
        return "done"
    if returncode in ("cancelled_at_ceiling", "time_bound_reached") or returncode == 0 or call_number >= max_calls:
        return "stop"
    return "relaunch"


def rules(validations_text, patience=7, factor=0.7, lr0=1e-3, lr_min=2e-4):
    """PT's plateau and stop rules replayed over validations.txt: when they fire, and whether the logged lr agrees.

    ReduceLROnPlateau (builders.py, threshold 'abs' 1e-8) counts validations without a new best and multiplies the lr by
    `factor` at the validation where that count exceeds `patience`, then resets it; _add_report sets stop when the lr
    (logged after the scheduler step) falls below learning_rate_min.
    """
    rows, bad, lr, first = [], 0, lr0, {"reduction": None, "stop": None}
    for line in validations_text.splitlines():
        m = re.match(r"Steps: (\d+) Loss: ([\d.]+)\| DTW: ([\d.]+)\| LR: ([\d.]+) ?(\*?)", line.strip())
        if not m:
            continue
        step, best = int(m.group(1)), m.group(5) == "*"
        bad = 0 if best else bad + 1
        reduced = bad > patience
        if reduced:
            lr, bad = lr * factor, 0
            first["reduction"] = first["reduction"] or step
        stop = lr < lr_min
        if stop:
            first["stop"] = first["stop"] or step
        rows.append({"step": step, "dtw": float(m.group(3)), "new_best": best, "non_improving_run": bad,
                     "reduction": reduced, "lr_replayed": round(lr, 8), "lr_logged": float(m.group(4)),
                     "lr_agrees": abs(lr - float(m.group(4))) < 5e-7, "stop": stop})
    reductions = sum(r["reduction"] for r in rows)
    needed = 0
    while lr0 * factor ** (reductions + needed) >= lr_min:
        needed += 1
    return {"validations": rows, "first_reduction_step": first["reduction"], "stop_step": first["stop"],
            "reductions": reductions, "reductions_still_needed_for_stop": needed,
            "earliest_stop_validations_from_here": needed * (patience + 1) - (rows[-1]["non_improving_run"] if rows else 0),
            "all_lr_agree": all(r["lr_agrees"] for r in rows)}


def measure(timings_text, train_log_text):
    """Seconds per update (validation intervals excluded) and per validation, from the measurement's events."""
    events = [json.loads(l) for l in timings_text.splitlines() if l.strip()]
    updates = [e["t"] for e in events if e["event"] == "update"]
    pauses = [(e["t"] - e["seconds"], e["t"]) for e in events if e["event"] == "validate"]
    gaps = [b - a for a, b in zip(updates, updates[1:]) if not any(a <= s <= b for s, _ in pauses)]
    # PT's own validation duration: decoding, DTW, checkpoints and, on a new best, videos (training.py, valid_duration)
    durations = [(int(s), float(d)) for s, d in re.findall(r"Validation result at epoch\s+\d+, step\s+(\d+):.*duration: ([\d.]+)s",
                                                         train_log_text)]
    kinds = {k: [e["seconds"] for e in events if e["event"] == k] for k in ("load_data", "validate", "dtw", "video", "checkpoint", "latest")}
    start = next((e["t"] for e in events if e["event"] == "start"), None)
    return {"updates": len(updates), "seconds_per_update_median": round(statistics.median(gaps), 4) if gaps else None,
            "seconds_per_update_mean": round(statistics.mean(gaps), 4) if gaps else None,
            "validation_durations": durations, "event_seconds": {k: [round(v, 3) for v in vs] for k, vs in kinds.items()},
            "startup_to_first_update_s": round(updates[0] - start, 1) if updates and start is not None else None}


def project(seconds_per_update, validation_seconds_new_best, validation_seconds_other, startup_s):
    """GPU-hours and USD for E epochs of 885 updates (7,073 kept training sequences / 8) with a validation every 10."""
    out = {}
    for epochs in (10, 20, 40):
        updates = epochs * 885
        for case, valid in (("all_new_best", validation_seconds_new_best), ("no_new_best", validation_seconds_other)):
            hours = (updates * seconds_per_update + updates / 10 * valid + startup_s) / 3600
            out[f"{epochs}_epochs_{case}"] = {"gpu_hours": round(hours, 2), "usd_all_in": round(hours * ALL_IN_USD_PER_GPU_HOUR, 2),
                                             "exceeds_t2p_ceiling": hours > T2P_CEILINGS["gpu_hours"]
                                             or hours * ALL_IN_USD_PER_GPU_HOUR > T2P_CEILINGS["usd"]
                                             or hours > T2P_CEILINGS["wall_hours"]}
    return out


@app.function(image=driver_image, cpu=1, memory=1024, timeout=86400, nonpreemptible=True, volumes=VOLUMES)
def drive(mode, attempt, ceilings):
    start = time.time()
    run_dir = Path("/results/pt") / (f"preflight-attempt-{attempt}" if mode == "preflight" else "full")
    if mode == "preflight":
        assert not run_dir.exists(), f"{run_dir} exists: each preflight attempt starts empty"
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_file = run_dir / "logs" / f"driver-{stamp}.log"
    ledger_file = run_dir / "ledger.jsonl"
    ledger = [json.loads(l) for l in ledger_file.read_text().splitlines()] if ledger_file.exists() else []  # across launches

    def say(message):
        line = f"{utc_now()} {message}"
        print(line, flush=True)
        with open(log_file, "a") as handle:
            handle.write(line + "\n")
        results.commit()

    def spend(extra_gpu_s=0.0):
        gpu_s = sum(r["seconds"] for r in ledger if r["kind"] == "gpu") + extra_gpu_s
        cpu_s = sum(r["seconds"] for r in ledger if r["kind"] == "cpu")
        driver_s = sum(r["seconds"] for r in ledger if r["kind"] == "driver") + time.time() - start
        return {"gpu_hours": gpu_s / 3600, "usd": gpu_s / 3600 * RATE_GPU + cpu_s / 3600 * RATE_CPU + driver_s / 3600 * RATE_DRIVER,
                "wall_hours": (time.time() - start) / 3600}

    def remaining_gpu_seconds():
        now = spend()
        left = min((ceilings["gpu_hours"] - now["gpu_hours"]) * 3600,
                   (ceilings["usd"] - now["usd"]) / (RATE_GPU + RATE_DRIVER) * 3600,
                   (ceilings["wall_hours"] - now["wall_hours"]) * 3600)
        return left - STARTUP_MARGIN_S

    def record(entry):
        ledger.append(entry)
        with open(ledger_file, "a") as handle:
            handle.write(json.dumps(entry) + "\n")
        say(f"{entry['kind']} {entry['label']}: {json.dumps(entry)[:400]} | spend {json.dumps({k: round(v, 3) for k, v in spend().items()})}")

    def cpu(label, args):
        started = time.time()
        out = pt_cpu.remote(args)
        record({"kind": "cpu", "label": label, "seconds": round(time.time() - started, 1), "started_utc": utc_now(), **out})
        return out

    def gpu(label, overrides, model_dir, code, want_seconds, upstream_stop=0):
        bound = min(want_seconds, remaining_gpu_seconds())
        if bound < 60:
            raise RuntimeError(f"ceiling: no budget left for {label}")
        started = time.time()
        call = pt_train.spawn(overrides, model_dir, label, code, int(bound), upstream_stop)
        say(f"gpu {label}: spawned {call.object_id}, time bound {int(bound)} s")
        while True:
            try:
                out = call.get(timeout=60)
                break
            except TimeoutError:
                now = spend(extra_gpu_s=time.time() - started)
                if any(now[k] >= ceilings[k] for k in ceilings):
                    call.cancel()
                    out = {"returncode": "cancelled_at_ceiling", "spend": now}
                    break
            except Exception as error:  # the call failed in its container: keep the evidence, the driver decides
                out = {"returncode": f"call_failed: {type(error).__name__}: {error}"[:500]}
                break
        record({"kind": "gpu", "label": label, "call_id": call.object_id, "seconds": round(time.time() - started, 1),
                "time_bound_s": int(bound), **out})
        return out

    say(f"driver {modal.current_function_call_id()} mode {mode} attempt {attempt} ceilings {json.dumps(ceilings)} "
        f"rates/h gpu {RATE_GPU:.4f} cpu {RATE_CPU:.4f} driver {RATE_DRIVER:.4f}")
    summary = {"mode": mode, "attempt": attempt, "ceilings": ceilings, "driver_call_id": modal.current_function_call_id(),
               "started_utc": utc_now(), "stop_reason": None}
    try:
        prep = cpu("prep", ["prep", "--csv", CSV_DIR, "--lifted", "/results/pose-full/lifted",
                            "--chunks", "/results/pose-full/chunks", "--out", DATA, "--workers", "4"])
        assert prep["returncode"] == 0, prep
        summary["data"] = prep["json"]
        if mode == "preflight":
            for name, split, n in (("train24", "train", 24), ("dev64", "dev", 64)):
                made = cpu(f"subset-{name}", ["subset", "--src", f"{DATA}/{split}", "--out", f"{DATA}/resume-test/{name}", "--n", str(n)])
                assert made["returncode"] == 0, made
                summary[f"subset_{name}"] = made["json"]
            base = {**T2P, **RESUME_TEST}
            batches = lambda d: {"training.batch_log_file": f"{run_dir}/{d}/batches.tsv"}
            runs = {}
            for name in ("control-a", "control-b"):
                runs[name] = gpu(name, {**base, **batches(name), "training.stop_after_steps": 20},
                                 f"{run_dir}/{name}", "patched-deterministic", 900)
            runs["resumed-part-1"] = gpu("resumed-part-1", {**base, **batches("resumed"), "training.stop_after_steps": 10},
                                         f"{run_dir}/resumed", "patched-deterministic", 900)
            runs["resumed-part-2"] = gpu("resumed-part-2", {**base, **batches("resumed"), "training.stop_after_steps": 20},
                                         f"{run_dir}/resumed", "patched-deterministic", 900)
            unpatched = {k: v for k, v in base.items() if k not in PATCH_KEYS}
            runs["upstream-control"] = gpu("upstream-control", unpatched, f"{run_dir}/upstream-control",
                                           "upstream-deterministic", 900, upstream_stop=20)
            summary["gpu_calls"] = runs
            summary["noise_floor"] = cpu("compare-controls", ["compare", "--a", f"{run_dir}/control-b",
                                                              "--b", f"{run_dir}/control-a", "--label", "noise-floor"])
            summary["resume"] = cpu("compare-resumed", ["compare", "--a", f"{run_dir}/resumed",
                                                        "--b", f"{run_dir}/control-a", "--label", "resume"])
            summary["patched_vs_upstream"] = cpu("compare-upstream", [
                "compare", "--a", f"{run_dir}/upstream-control", "--b", f"{run_dir}/control-a",
                "--label", "patched-vs-upstream", "--scope", "params"])
            # Measurement only (never the stage): the full data, PT's validation every 10 updates, rules untouched.
            runs["measure"] = gpu("measure", {**T2P, "training.stop_after_steps": MEASURE_STEPS},
                                  f"{run_dir}/measure", "patched-measure", 1800)
            results.reload()  # the GPU containers' files are visible to this container only after a reload
            model = run_dir / "measure"
            timings = Path(f"{model}.timings.jsonl")
            summary["measurement"] = measure(timings.read_text() if timings.exists() else "",
                                             (model / "train.log").read_text() if (model / "train.log").exists() else "")
            valid = model / "validations.txt"
            summary["rules"] = rules(valid.read_text()) if valid.exists() else None
            m, r = summary["measurement"], summary["rules"]
            if m["seconds_per_update_median"] and m["validation_durations"] and r:
                best = {v["step"] for v in r["validations"] if v["new_best"]}
                with_best = [d for s, d in m["validation_durations"] if s in best] or [max(d for _, d in m["validation_durations"])]
                other = [d for s, d in m["validation_durations"] if s not in best] or [min(d for _, d in m["validation_durations"])]
                latest = statistics.mean(m["event_seconds"]["latest"] or [0.0])  # saved after each validation
                summary["per_10_updates_seconds"] = {
                    "with_new_best": round(10 * m["seconds_per_update_median"] + statistics.mean(with_best) + latest, 2),
                    "without_new_best": round(10 * m["seconds_per_update_median"] + statistics.mean(other) + latest, 2)}
                summary["projection"] = project(m["seconds_per_update_median"], statistics.mean(with_best) + latest,
                                                statistics.mean(other) + latest, m["startup_to_first_update_s"] or 0)
        else:
            marker = run_dir / "model" / ENDED
            action, call_number, out = ("done" if marker.exists() else "relaunch"), 0, {}
            while action == "relaunch":  # a relaunched call continues from latest.ckpt (patches/02)
                call_number += 1
                out = gpu(f"train-{call_number}", T2P, f"{run_dir}/model", "patched", 86400 - 3600)
                results.reload()
                action = next_action(marker.exists(), out["returncode"], call_number)
                say(f"after train-{call_number}: returncode {out['returncode']}, marker {marker.exists()} -> {action}")
            summary["stage_outcome"] = action
            if action == "stop":
                summary["stop_reason"] = f"training not ended by PT's rule; last returncode {out.get('returncode')}"
            elif call_number == 0:
                say(f"{marker} exists: PT's stopping rule already fired; not relaunched")
            summary["gpu_calls"] = [r for r in ledger if r["kind"] == "gpu"]
            results.reload()
            log, valid = run_dir / "model" / "train.log", run_dir / "model" / "validations.txt"
            summary["train_log_end"] = [l for l in log.read_text().splitlines()
                                        if re.search(r"Training ended|Best validation result", l)] if log.exists() else None
            summary["rules"] = rules(valid.read_text()) if valid.exists() else None
    except Exception as error:
        summary["stop_reason"] = f"{type(error).__name__}: {error}"[:1000]
        say(f"STOPPED: {summary['stop_reason']}")
    driver_seconds = round(time.time() - start, 1)
    start = time.time()  # from here the driver's time is counted through its ledger record
    record({"kind": "driver", "label": "drive", "seconds": driver_seconds, "call_id": modal.current_function_call_id()})
    summary.update({"finished_utc": utc_now(), "driver_seconds": driver_seconds, "spend": spend()})
    (run_dir / "summaries").mkdir(exist_ok=True)
    (run_dir / "summaries" / f"summary-{stamp}.json").write_text(json.dumps(summary, indent=1))
    say(f"DONE summary-{stamp}.json stop_reason={summary['stop_reason']}")
    return summary


@app.local_entrypoint()
def main():
    if MODE in CEILINGS:
        call = drive.spawn(MODE, ATTEMPT, CEILINGS[MODE])
        print(json.dumps({"mode": MODE, "attempt": ATTEMPT, "ceilings": CEILINGS[MODE], "driver_call_id": call.object_id,
                          "app_id": app.app_id, "launched_utc": utc_now()}))
        return
    assert MODE == "smoke", MODE
    print(json.dumps({"app_id": app.app_id, "attempt": ATTEMPT, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    cpu = cpu_check.remote()
    print(json.dumps({"cpu_check": cpu}))
    if cpu["report"]["returncode"] != 0:
        print(json.dumps({"stopped": "cpu check failed; GPU check not started"}))
        return
    print(json.dumps({"gpu_check": gpu_check.remote(ATTEMPT)}))
