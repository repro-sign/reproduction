"""P2T pretraining with pinned neccam/slt (translation only) on the lifted 3D skeletons of the full pose extraction.

  MODE=preflight ATTEMPT=1 modal run --detach papers/chaudhary-2022-signnet-ii/p2t_pretrain.py   # data prep, resume test, throughput
  MODE=full                modal run --detach papers/chaudhary-2022-signnet-ii/p2t_pretrain.py   # the pretraining stage (resumes)

A non-preemptible CPU driver runs every call, keeps a ledger on the results volume and enforces the ceilings: each GPU
call is spawned with a hard time bound that fits the remaining budget and is cancelled when the budget is spent.
"""
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
MODE = os.environ.get("MODE", "preflight")
ATTEMPT = os.environ.get("ATTEMPT", "1")
CEILINGS = {"preflight": {"gpu_hours": 0.5, "usd": 1.0, "wall_hours": 1.0},  # run_contracts.common
            "full": {"gpu_hours": 6.0, "usd": 8.0, "wall_hours": 8.0}}  # run_contracts.stages p2t-pretraining
# Modal list prices read 2026-12-20: T4 $0.000150/s, CPU $0.0000131/core/s, memory $0.00000222/GiB/s; non-preemptible 3x.
CORE_H, GIB_H = 0.0000131 * 3600, 0.00000222 * 3600
RATE_GPU = 0.000150 * 3600 + 2 * CORE_H + 8 * GIB_H  # slt_train: T4, 2 cores, 8 GiB
RATE_CPU = 4 * CORE_H + 8 * GIB_H  # slt_cpu: 4 cores, 8 GiB
RATE_DRIVER = 3 * (CORE_H + GIB_H)  # drive: 1 core, 1 GiB, non-preemptible
STARTUP_MARGIN_S = 180  # container start and data loading happen outside the subprocess time bound

HF_ENV = {"HF_HOME": "/cache/huggingface", "HF_HUB_CACHE": "/cache/huggingface/hub"}
PYTHON = "/root/miniconda3/bin/python"
DATA = "/results/p2t-data"
CSV_DIR = "/datasets/rwth-phoenix-2014-t/raw/PHOENIX-2014-T-release-v3/PHOENIX-2014-T/annotations/manual"

# Changes to the pinned configs/sign.yaml, each from a recorded guess; every other value stays as upstream
# (pretraining-optimizer, p2t-ff-dropout-embedding, text-preprocessing, max-input-length, seed-and-runs).
P2T = {
    "data.data_path": DATA + "/",
    "data.train": "phoenix14t.pose.train", "data.dev": "phoenix14t.pose.dev", "data.test": "phoenix14t.pose.test",
    "data.feature_size": 150,  # p2t-codebase, pose-format-scaling
    "training.recognition_loss_weight": 0.0,  # p2t-codebase: translation only
    "model.encoder.num_layers": 2, "model.encoder.num_heads": 4,  # p2t-parameter-count
    "model.decoder.num_layers": 2, "model.decoder.num_heads": 4,
    "training.latest_ckpt_every": 100,  # patches/01-slt-resume-state.patch: resume state at every validation
}
# resume_test (declared 2026-12-20, amended and approved 2026-12-20): a fixed 96-sentence training subset
# (3 updates per epoch, so 20 updates cross 6 epoch boundaries and the stop after update 10 falls mid-epoch) and
# validation every 10 updates on a fixed 64-sentence dev subset, so that the scheduler, best scores and checkpoints
# are exercised. These test-only validation scores decide nothing.
RESUME_TEST = {"training.validation_freq": 10, "training.logging_freq": 10, "training.latest_ckpt_every": 10,
               "data.random_dev_subset": 64, "data.random_train_subset": 96}
PATCH_KEYS = ("training.latest_ckpt_every", "training.stop_after_steps", "training.batch_log_file")
SETTINGS = "import sys, torch; torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False\n"
# train() ends with test(): a beam search on dev and a test-set evaluation. Pretraining skips it (it runs after
# train_and_validate has returned, so training is unchanged); the P2T test score is evaluated only in the final step.
# The stub first writes the marker that tells the driver the upstream stopping rule has fired (never relaunch).
ENDED = "training_ended.json"
SKIP_TEST = ("import json, os, sys, time\nfrom signjoey import training\n"
             "def skipped(cfg_file, ckpt, output_path=None, logger=None):\n"
             "    with open(os.path.join(os.path.dirname(ckpt), '" + ENDED + "'), 'w') as marker:\n"
             "        json.dump({'ended_epoch_s': time.time(), 'best_checkpoint': ckpt}, marker)\n"
             "    logger.info('REPRO-SIGN: test() after training skipped; best checkpoint %s', ckpt)\n"
             "training.test = skipped\n")
LAUNCHERS = {
    "patched": SKIP_TEST + "training.train(sys.argv[1])\n",
    "patched-deterministic": SETTINGS + "from signjoey.training import train; train(sys.argv[1])\n",
    # Unpatched slt (cwd /slt-upstream): record each update's samples and stop after update N with model and Adam
    # state, from outside the published code.
    "upstream-deterministic": SETTINGS + (
        "from signjoey import training\n"
        "config, model_dir, last = sys.argv[1], sys.argv[2], int(sys.argv[3])\n"
        "original = training.TrainManager._train_batch\n"
        "def logged(self, batch, update=True):\n"
        "    out = original(self, batch, update=update)\n"
        "    with open(model_dir + '/batches.tsv', 'a') as log:\n"
        "        log.write('{}\\t{}\\n'.format(self.steps, ' '.join(sorted(batch.sequence))))\n"
        "    if self.steps >= last:\n"
        "        torch.save({'steps': self.steps, 'model_state': self.model.state_dict(),\n"
        "                    'optimizer_state': self.optimizer.state_dict()}, model_dir + '/latest.ckpt')\n"
        "        sys.exit(0)\n"
        "    return out\n"
        "training.TrainManager._train_batch = logged\n"
        "training.train(config)\n"),
}

slt_image = modal.Image.from_dockerfile(HERE / "slt.Dockerfile", context_dir=HERE, add_python="3.11").env(HF_ENV)
driver_image = modal.Image.debian_slim(python_version="3.11").env(HF_ENV)
app = modal.App("chaudhary-2022-signnet-ii-p2t")
datasets = modal.Volume.from_name("datasets").with_mount_options(read_only=True)
hf_cache = modal.Volume.from_name("huggingface-cache")
results = modal.Volume.from_name("chaudhary-2022-signnet-ii-results")
VOLUMES = {"/datasets": datasets, "/cache/huggingface": hf_cache, "/results": results}


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def slt_env():
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return {**env, **HF_ENV, "PYTHONNOUSERSITE": "1", "CUDA_VISIBLE_DEVICES": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}


def tools(*args):
    out = subprocess.run([PYTHON, "/opt/slt_tools.py", *args], env=slt_env(), capture_output=True, text=True)
    return {"returncode": out.returncode, "json": [json.loads(l) for l in out.stdout.splitlines() if l.startswith("{")],
            "stderr_tail": out.stderr[-3000:]}


@app.function(image=slt_image, cpu=4, memory=8192, timeout=3600, volumes=VOLUMES)
def slt_cpu(args):
    results.reload()
    out = tools(*args)
    results.commit()
    return out


@app.function(image=slt_image, gpu="T4", cpu=2, memory=8192, timeout=86400, single_use_containers=True, volumes=VOLUMES)
def slt_train(overrides, model_dir, label, code, max_seconds, upstream_stop=0):
    results.reload()
    started = time.time()
    manifest = json.loads(Path(DATA, "manifest.json").read_text())
    for split in manifest["splits"].values():
        assert sha256(f"{DATA}/{split['file']}") == split["sha256"], split
    configs = Path(model_dir).parent / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    config = configs / f"{label}-{int(started)}.yaml"
    built = tools("config", "--base", "/slt/configs/sign.yaml", "--out", str(config),
                  "--overrides", json.dumps({**overrides, "training.model_dir": model_dir}))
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
    slt_dir = "/slt-upstream" if code.startswith("upstream") else "/slt"
    command = [PYTHON, "-c", LAUNCHERS[code], str(config), model_dir, str(upstream_stop)]
    log = configs / f"{label}-{int(started)}.stdout.log"
    with open(log, "w") as handle:
        try:
            returncode = subprocess.run(command, cwd=slt_dir, env=slt_env(), stdout=handle, stderr=subprocess.STDOUT,
                                        timeout=max_seconds).returncode
        except subprocess.TimeoutExpired:
            returncode = "time_bound_reached"
    stop.set()
    thread.join()
    results.commit()
    return {"label": label, "code": code, "slt_dir": slt_dir, "returncode": returncode, "seconds": round(time.time() - started, 1), "peak_gpu_mib": peak["mib"],
            "config": str(config), "config_sha256": built["json"][0]["sha256"], "stdout_log": str(log),
            "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                  capture_output=True, text=True).stdout.strip(),
            "slt_head": subprocess.run(["git", "-C", slt_dir, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "slt_diff_sha256": hashlib.sha256(subprocess.run(["git", "-C", slt_dir, "diff"], capture_output=True).stdout).hexdigest(),
            "pip_freeze_sha256": sha256("/slt-pip-freeze.txt"),
            "image_id": os.environ.get("MODAL_IMAGE_ID"), "finished_at_utc": utc_now()}


def next_action(ended, returncode, call_number, max_calls=2):
    """Full stage: what the driver does after (or before) a training call.

    done: the upstream stopping rule fired (marker written), whatever the exit code; never relaunched.
    stop: a ceiling or time bound was reached, the calls are used up, or the exit was 0 without the marker.
    relaunch: the call failed before training ended; continue from latest.ckpt.
    """
    if ended:
        return "done"
    if returncode in ("cancelled_at_ceiling", "time_bound_reached") or returncode == 0 or call_number >= max_calls:
        return "stop"
    return "relaunch"


def throughput(train_log):
    """Seconds per update and per full-dev validation, from slt's train.log (steps 100 to 300)."""
    stamps, validations = {}, []
    for line in Path(train_log).read_text().splitlines():
        when = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})", line)
        step = re.search(r"Step:\s+(\d+)", line)
        if when and step:
            stamps[int(step.group(1))] = dt.datetime.strptime(when.group(1), "%Y-%m-%d %H:%M:%S,%f").timestamp()
        valid = re.search(r"Validation result at epoch\s+\d+, step\s+(\d+): duration: ([\d.]+)s", line)
        if valid:
            validations.append((int(valid.group(1)), float(valid.group(2))))
    between = sum(d for s, d in validations if 100 <= s < 300)
    return {"seconds_per_update": round((stamps[300] - stamps[100] - between) / 200, 4),
            "full_dev_validation_seconds": [d for s, d in validations if s % 100 == 0], "validations": validations}


@app.function(image=driver_image, cpu=1, memory=1024, timeout=86400, nonpreemptible=True, volumes=VOLUMES)
def drive(mode, attempt, ceilings):
    start = time.time()
    run_dir = Path("/results/p2t") / (f"preflight-attempt-{attempt}" if mode == "preflight" else "full")
    if mode == "preflight":
        assert not run_dir.exists(), f"{run_dir} exists: each preflight attempt starts empty"
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_file = run_dir / "logs" / f"driver-{stamp}.log"
    ledger_file = run_dir / "ledger.jsonl"
    ledger = [json.loads(l) for l in ledger_file.read_text().splitlines()] if ledger_file.exists() else []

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
        out = slt_cpu.remote(args)
        record({"kind": "cpu", "label": label, "seconds": round(time.time() - started, 1), "started_utc": utc_now(), **out})
        return out

    def gpu(label, overrides, model_dir, code, want_seconds, upstream_stop=0):
        bound = min(want_seconds, remaining_gpu_seconds())
        if bound < 60:
            raise RuntimeError(f"ceiling: no budget left for {label}")
        started = time.time()
        call = slt_train.spawn(overrides, model_dir, label, code, int(bound), upstream_stop)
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
            base = {**P2T, **RESUME_TEST}
            batches = lambda d: {"training.batch_log_file": f"{run_dir}/{d}/batches.tsv"}
            # batches.tsv sits in the model dir, which slt creates; the half run keeps it (latest.ckpt exists)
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
            runs["throughput"] = gpu("throughput", {**P2T, "training.stop_after_steps": 300},
                                     f"{run_dir}/throughput", "patched", 1200)
            results.reload()  # the GPU containers' files are visible to this container only after a reload
            summary["throughput"] = throughput(f"{run_dir}/throughput/train.log")
            per_100 = 100 * summary["throughput"]["seconds_per_update"] + max(summary["throughput"]["full_dev_validation_seconds"])
            summary["projection_training_only"] = {
                f"{steps}_steps": {"gpu_hours": round(steps / 100 * per_100 / 3600, 2),
                                   "usd": round(steps / 100 * per_100 / 3600 * RATE_GPU, 2)} for steps in (21000, 40000, 60000)}
        else:
            marker = Path(f"{run_dir}/model/{ENDED}")
            action, call_number = ("done" if marker.exists() else "relaunch"), 0
            while action == "relaunch":  # a relaunched call continues from latest.ckpt (patched slt)
                call_number += 1
                out = gpu(f"train-{call_number}", P2T, f"{run_dir}/model", "patched", 86400 - 3600)
                results.reload()
                action = next_action(marker.exists(), out["returncode"], call_number)
                say(f"after train-{call_number}: returncode {out['returncode']}, marker {marker.exists()} -> {action}")
            summary["stage_outcome"] = action
            if action == "stop":
                summary["stop_reason"] = f"training not ended by slt's rule; last returncode {out['returncode']}"
            elif call_number == 0:
                say(f"{marker} exists: the upstream stopping rule already fired; not relaunched")
            summary["gpu_calls"] = [r for r in ledger if r["kind"] == "gpu"]
            results.reload()
            log = Path(f"{run_dir}/model/train.log")
            summary["train_log_end"] = [l for l in log.read_text().splitlines()
                                        if re.search(r"Training ended|Best validation result|test\(\) after training skipped", l)] if log.exists() else None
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
    assert MODE in CEILINGS, MODE
    call = drive.spawn(MODE, ATTEMPT, CEILINGS[MODE])
    print(json.dumps({"mode": MODE, "attempt": ATTEMPT, "ceilings": CEILINGS[MODE], "driver_call_id": call.object_id,
                      "app_id": app.app_id, "launched_utc": utc_now()}))
