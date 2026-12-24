"""P2T evaluation with pinned neccam/slt's own test(): dev grid of beam size x length penalty, then one decode of the
partition named data.test with the dev-selected setting.

  MODE=preflight ATTEMPT=1 modal run --detach papers/chaudhary-2022-signnet-ii/p2t_evaluate.py   # dev only (ran 2026-12-21)
  MODE=eval      ATTEMPT=1 modal run --detach papers/chaudhary-2022-signnet-ii/p2t_evaluate.py   # the final evaluation (ran 2026-12-21)
  MODE=supplement ATTEMPT=1 modal run --detach papers/chaudhary-2022-signnet-ii/p2t_evaluate.py  # sacrebleu from its saved files, CPU only

The preflight points data.test at the DEV file and uses a 2 x 2 grid, so no test sentence is decoded. The evaluation runs
slt's pinned 70-setting grid on dev and decodes the 642 test sentences once per system: the dual-learned P2T (primary),
then the pretrained P2T (labelled extra evidence). Test-once guard: a system with any test output under /eval/main-attempt-*/
is never decoded again; an attempt that crashed before its test output may be followed by one more attempt (ATTEMPT=2).
A non-preemptible CPU driver runs the calls, keeps a ledger on the results volume and enforces the ceilings.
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
CEILINGS = {"preflight": {"gpu_hours": 0.25, "usd": 0.30, "wall_hours": 0.5},  # final evaluation plan, 2026-12-21
            "eval": {"gpu_hours": 1.0, "usd": 1.25, "wall_hours": 2.0}}  # run eval-main-attempt-N, declared 2026-12-21
MAX_EVAL_ATTEMPTS = 2  # attempt 2 only after a crash before any test output (infrastructure; recorded)
# Modal list prices read 2026-12-20 (as p2t_pretrain.py): T4 $0.000150/s, CPU $0.0000131/core/s, memory $0.00000222/GiB/s.
CORE_H, GIB_H = 0.0000131 * 3600, 0.00000222 * 3600
RATE_GPU = 0.000150 * 3600 + 2 * CORE_H + 8 * GIB_H  # slt_test: T4, 2 cores, 8 GiB
RATE_DRIVER = 3 * (CORE_H + GIB_H)  # drive: 1 core, 1 GiB, non-preemptible
STARTUP_MARGIN_S = 180
HF_ENV = {"HF_HOME": "/cache/huggingface", "HF_HUB_CACHE": "/cache/huggingface/hub"}
PYTHON = "/root/miniconda3/bin/python"
RESULTS = "/results"
DATA = "/results/p2t-data"
TEST_FILE = ("phoenix14t.pose.test", "9caaae99f83dfd1cf6c91858344e1e3ee68c0429373bff4ce70b3d0d9ef475ce")
COUNTS = {"dev": 519, "test": 642}  # official v3 (guess test-split-count)
CONFIG = ("/results/p2t/full/model/config.yaml", "528c713d124055e91089e5b2df489636ec7c995120eebb1b87e0c240282befd1")
PRETRAINED = ("/results/p2t/full/model/8600.ckpt", "4cf4434e775c4ecc2133a4007e707daed76e2bc5d1f28f8c12733659b57b77f8")
DUAL = ("/results/dual/full/stage/best-p2t.ckpt",  # round 51, picked by the dual stage's declared rule (dual-stage-attempt-1)
        "3024ca3afe6e4b3e012debf3a3e8bfa5fb4104bf258e6ab72ffe3f43efce5191")
SYSTEMS = (("dual", DUAL), ("pretrained", PRETRAINED))  # primary first; the pretrained P2T is labelled extra evidence
PRETRAINED_DEV_BLEU4 = 8.77  # p2t-pretraining-attempt-1, update 8,600 (slt validations.txt, 2 decimals)
# slt's pinned configs/sign.yaml, section testing (left unchanged in the evaluation; checked in the container)
GRID = {"translation_beam_sizes": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "translation_beam_alphas": [-1, 0, 1, 2, 3, 4, 5]}
PUBLISHED = {"bleu1": 39.17, "bleu2": 24.57, "bleu3": 16.94, "bleu4": 12.34}  # Table 3, last row (targets)
PREFLIGHT_GRID = {"testing.translation_beam_sizes": [1, 10], "testing.translation_beam_alphas": [-1, 5],
                  "data.test": "phoenix14t.pose.dev"}  # no test sentence is decoded in the preflight
# Our glue, not an upstream change: time every validate_on_data call of slt's test() and print one JSON line for it.
# The call after the dev grid is the data.test decode: its scores and hypotheses/references are written to files first.
LAUNCHER = (
    "import json, os, sys, time, yaml\nfrom signjoey import prediction\nvalidate = prediction.validate_on_data\n"
    "cfg = yaml.safe_load(open(sys.argv[1]))['testing']\n"
    "grid_size, calls = len(cfg['translation_beam_sizes']) * len(cfg['translation_beam_alphas']), []\n"
    "def write(path, obj):\n"
    "    with open(path + '.tmp', 'w') as handle:\n"
    "        json.dump(obj, handle)\n"
    "    os.replace(path + '.tmp', path)\n"
    "def timed(*args, **kwargs):\n"
    "    started = time.time()\n"
    "    result = validate(*args, **kwargs)\n"
    "    line = {'beam': kwargs.get('translation_beam_size'), 'alpha': kwargs.get('translation_beam_alpha'),\n"
    "            'sentences': len(kwargs['data']), 'seconds': round(time.time() - started, 2),\n"
    "            'bleu_scores': result['valid_scores'].get('bleu_scores'), 'call': len(calls)}\n"
    "    calls.append(line)\n"
    "    if len(calls) == grid_size + 1:  # the data.test decode\n"
    "        write(sys.argv[3] + '.test-decoded.json', line)\n"
    "        write(sys.argv[3] + '.test-hyp-ref.json', {'hyp': list(result['txt_hyp']), 'ref': list(result['txt_ref'])})\n"
    "    print(json.dumps({'grid': line}), flush=True)\n"
    "    return result\n"
    "prediction.validate_on_data = timed\n"
    "prediction.test(cfg_file=sys.argv[1], ckpt=sys.argv[2], output_path=sys.argv[3])\n")
# Run in slt's Python on the built config before decoding: the testing grid, the test file and the sentence counts.
CONFIG_CHECK = ("import gzip, json, pickle, sys, yaml\ncfg = yaml.safe_load(open(sys.argv[1]))\nd = cfg['data']\n"
                "print(json.dumps({'testing': cfg['testing'], 'test_file': d['test'],\n"
                "    'counts': {s: len(pickle.load(gzip.open(d['data_path'] + d[s]))) for s in ('dev', 'test')}}))\n")

slt_image = modal.Image.from_dockerfile(HERE / "slt.Dockerfile", context_dir=HERE, add_python="3.11").env(HF_ENV)
driver_image = (modal.Image.debian_slim(python_version="3.11").pip_install("sacrebleu==2.6.0")
                .run_commands("python -c \"import sacrebleu; assert sacrebleu.__version__ == '2.6.0', sacrebleu.__version__\"")
                .env(HF_ENV))
app = modal.App("chaudhary-2022-signnet-ii-p2t-eval")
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
    return {**env, **HF_ENV, "PYTHONNOUSERSITE": "1", "CUDA_VISIBLE_DEVICES": "0"}


@app.function(image=slt_image, gpu="T4", cpu=2, memory=8192, timeout=7200, single_use_containers=True, volumes=VOLUMES)
def slt_test(label, checkpoint, checkpoint_sha256, overrides, out_dir, max_seconds, expect=None):
    results.reload()
    started = time.time()
    manifest = json.loads(Path(DATA, "manifest.json").read_text())
    data = {split["file"]: sha256(f"{DATA}/{split['file']}") == split["sha256"] for split in manifest["splits"].values()}
    assert all(data.values()), data
    assert sha256(f"{DATA}/{TEST_FILE[0]}") == TEST_FILE[1], "P2T test file changed"
    assert sha256(CONFIG[0]) == CONFIG[1], "P2T config changed"
    ckpt_sha = sha256(checkpoint)
    assert ckpt_sha == checkpoint_sha256, f"{checkpoint}: {ckpt_sha}"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = out / f"{label}.yaml"
    built = subprocess.run([PYTHON, "/opt/slt_tools.py", "config", "--base", CONFIG[0], "--out", str(config),
                            "--overrides", json.dumps(overrides)], env=slt_env(), capture_output=True, text=True)
    assert built.returncode == 0, built.stderr[-2000:]
    checked = None
    if expect:  # before any decode: the grid, the test file and the counts the evaluation relies on
        run = subprocess.run([PYTHON, "-c", CONFIG_CHECK, str(config)], env=slt_env(), capture_output=True, text=True)
        assert run.returncode == 0, run.stderr[-2000:]
        checked = json.loads(run.stdout.strip().splitlines()[-1])
        assert {k: checked["testing"].get(k) for k in expect["testing"]} == expect["testing"], checked["testing"]
        assert checked["test_file"] == TEST_FILE[0] and checked["counts"] == expect["counts"], checked
    stop, peak = threading.Event(), {"mib": 0}

    def watch_gpu():
        while not stop.wait(2):
            used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.split()
            peak["mib"] = max([peak["mib"]] + [int(u) for u in used if u.isdigit()])

    thread = threading.Thread(target=watch_gpu, daemon=True)
    thread.start()
    log, grid = out / f"{label}.stdout.log", []
    with open(log, "w") as handle:
        process = subprocess.Popen([PYTHON, "-c", LAUNCHER, str(config), checkpoint, str(out / label)], cwd="/slt",
                                   env=slt_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        timer = threading.Timer(max_seconds, process.kill)
        timer.start()
        for line in process.stdout:
            handle.write(f"{time.time() - started:9.1f} {line}")
            if line.startswith('{"grid"'):
                grid.append(json.loads(line)["grid"])
                if Path(f"{out / label}.test-decoded.json").exists():  # written before this line: commit it now (test once)
                    results.commit()
        returncode = process.wait()
        timer.cancel()
    stop.set()
    thread.join()
    results.commit()
    return {"label": label, "returncode": returncode, "seconds": round(time.time() - started, 1), "peak_gpu_mib": peak["mib"],
            "checkpoint": checkpoint, "checkpoint_sha256": ckpt_sha, "data_sha256_ok": data, "config": str(config),
            "config_sha256": sha256(config), "config_check": checked, "stdout_log": str(log), "stdout_log_sha256": sha256(log),
            "grid": grid, "outputs": {p.name: sha256(p) for p in sorted(out.glob(label + ".*")) if p.suffix in (".txt", ".pkl", ".json")},
            "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                  capture_output=True, text=True).stdout.strip(),
            "slt_head": subprocess.run(["git", "-C", "/slt", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "slt_diff_sha256": hashlib.sha256(subprocess.run(["git", "-C", "/slt", "diff"], capture_output=True).stdout).hexdigest(),
            "image_id": os.environ.get("MODAL_IMAGE_ID"), "finished_at_utc": utc_now()}


def projection(grid):
    """Seconds for slt's full dev grid (beams 1-10 x 7 alphas), interpolating linearly between the measured beams 1 and 10."""
    dev = {g["beam"]: g["seconds"] for g in grid[:-1]}  # the last call is the data.test partition
    per_beam = lambda b: dev[1] + (dev[10] - dev[1]) * (b - 1) / 9
    return round(sum(per_beam(b) for b in range(1, 11)) * 7)


def select(dev_grid):
    """slt's rule (prediction.py lines 454-490): beams outer, alphas inner, in config order; a setting replaces the best only
    with a strictly higher dev BLEU-4, so a tie keeps the earlier setting (smaller beam, then smaller alpha)."""
    best = None
    for g in dev_grid:
        if best is None or g["bleu_scores"]["bleu4"] > best["bleu_scores"]["bleu4"]:
            best = g
    return best


def test_outputs(system):
    """Every test output of a system in any evaluation attempt: the scores file, hypotheses/references, slt's files."""
    return sorted(str(p) for p in Path(RESULTS, "eval").glob(f"main-attempt-*/{system}.*") if ".test" in p.name)


def supplement(hyp_ref_file, expected_sha256=None):
    """Labelled supplement: sacrebleu 2.6.0 BLEU (default 13a tokenisation, exp smoothing) on slt's own test hypotheses."""
    from sacrebleu.metrics import BLEU
    results.reload()  # the file was written by another container: refresh this container's view of the volume first
    if expected_sha256:
        assert sha256(hyp_ref_file) == expected_sha256, f"{hyp_ref_file} differs from its recorded hash"
    pairs = json.loads(Path(hyp_ref_file).read_text())
    out = {}
    for n in (1, 2, 3, 4):
        metric = BLEU(max_ngram_order=n)
        out[f"bleu{n}"] = {"score": metric.corpus_score(pairs["hyp"], [pairs["ref"]]).score, "signature": str(metric.get_signature())}
    return out


def check_eval(system, out):
    """After a system's call: 70 dev settings and one test decode with the expected counts; slt's selection equals ours."""
    n_dev = len(GRID["translation_beam_sizes"]) * len(GRID["translation_beam_alphas"])
    grid = out["grid"]
    assert len(grid) == n_dev + 1, f"{system}: {len(grid)} decodes"
    dev, test = grid[:n_dev], grid[n_dev]
    assert [(g["beam"], g["alpha"]) for g in dev] == [(b, a) for b in GRID["translation_beam_sizes"] for a in GRID["translation_beam_alphas"]]
    assert all(g["sentences"] == COUNTS["dev"] for g in dev) and test["sentences"] == COUNTS["test"], f"{system}: sentence counts"
    chosen = select(dev)
    named = [re.match(rf"{system}\.BW_(\d+)\.A_(-?\d+)\.test\.txt$", k) for k in out["outputs"]]
    named = [(int(m.group(1)), int(m.group(2))) for m in named if m]
    assert named == [(chosen["beam"], chosen["alpha"])] and (test["beam"], test["alpha"]) == named[0], f"{system}: selection {named} {chosen}"
    return {"selected": {"beam": chosen["beam"], "alpha": chosen["alpha"], "dev_bleu_scores": chosen["bleu_scores"]},
            "test_slt_bleu": test["bleu_scores"], "dev_grid": [{k: g[k] for k in ("beam", "alpha", "seconds", "bleu_scores")} for g in dev]}


@app.function(image=driver_image, cpu=1, memory=1024, timeout=7200, nonpreemptible=True, volumes=VOLUMES)
def drive(mode, attempt, ceilings):
    start = time.time()
    run_dir = Path(RESULTS, "eval", f"{'main' if mode == 'eval' else mode}-attempt-{attempt}")
    assert not run_dir.exists(), f"{run_dir} exists: each attempt starts empty"
    (run_dir / "logs").mkdir(parents=True)
    log_file, ledger_file, ledger = run_dir / "logs" / "driver.log", run_dir / "ledger.jsonl", []

    def say(message):
        with open(log_file, "a") as handle:
            handle.write(f"{utc_now()} {message}\n")
        print(message, flush=True)
        results.commit()

    def spend(extra_gpu_s=0.0):
        gpu_s = sum(r["seconds"] for r in ledger if r["kind"] == "gpu") + extra_gpu_s
        return {"gpu_hours": gpu_s / 3600, "usd": gpu_s / 3600 * RATE_GPU + (time.time() - start) / 3600 * RATE_DRIVER,
                "wall_hours": (time.time() - start) / 3600}

    def record(entry):
        ledger.append(entry)
        with open(ledger_file, "a") as handle:
            handle.write(json.dumps(entry) + "\n")
        say(f"{entry['kind']} {entry['label']}: {json.dumps(entry)[:300]} | spend {json.dumps({k: round(v, 3) for k, v in spend().items()})}")

    def gpu(label, checkpoint, checkpoint_sha256, overrides, want_seconds, expect=None):
        now = spend()
        bound = min(want_seconds, (ceilings["gpu_hours"] - now["gpu_hours"]) * 3600,
                    (ceilings["usd"] - now["usd"]) / (RATE_GPU + RATE_DRIVER) * 3600,
                    (ceilings["wall_hours"] - now["wall_hours"]) * 3600) - STARTUP_MARGIN_S
        if bound < 60:
            raise RuntimeError(f"ceiling: no budget left for {label}")
        started = time.time()
        call = slt_test.spawn(label, checkpoint, checkpoint_sha256, overrides, str(run_dir), int(bound), expect)
        say(f"gpu {label}: spawned {call.object_id}, time bound {int(bound)} s")
        while True:
            try:
                out = call.get(timeout=30)
                break
            except TimeoutError:
                if any(v >= ceilings[k] for k, v in spend(extra_gpu_s=time.time() - started).items()):
                    call.cancel()
                    out = {"returncode": "cancelled_at_ceiling"}
                    break
            except Exception as error:
                out = {"returncode": f"call_failed: {type(error).__name__}: {error}"[:500]}
                break
        record({"kind": "gpu", "label": label, "call_id": call.object_id, "seconds": round(time.time() - started, 1),
                "time_bound_s": int(bound), **{k: v for k, v in out.items() if k != "grid"}})
        assert out["returncode"] == 0, f"{label}: {out['returncode']}"
        return out

    say(f"driver {modal.current_function_call_id()} mode {mode} attempt {attempt} ceilings {json.dumps(ceilings)}")
    summary = {"mode": mode, "attempt": attempt, "ceilings": ceilings, "driver_call_id": modal.current_function_call_id(),
               "started_utc": utc_now(), "stop_reason": None}
    try:
        if mode == "preflight":
            pre = gpu("pretrained", *PRETRAINED, PREFLIGHT_GRID, 900)
            beam1 = next(g for g in pre["grid"] if g["beam"] == 1)["bleu_scores"]["bleu4"]
            summary["pretrained_beam1_dev_bleu4"] = {"value": beam1, "logged": PRETRAINED_DEV_BLEU4,
                                                     "equal_at_2_decimals": round(beam1, 2) == PRETRAINED_DEV_BLEU4}
            assert summary["pretrained_beam1_dev_bleu4"]["equal_at_2_decimals"], "beam 1 does not give the logged dev BLEU-4; stopped"
            dual = gpu("dual", *DUAL, PREFLIGHT_GRID, 900)
            summary["calls"] = {"pretrained": pre, "dual": dual}
            summary["projected_full_grid_seconds"] = {k: projection(v["grid"]) for k, v in summary["calls"].items()}
        else:
            assert mode == "eval" and int(attempt) <= MAX_EVAL_ATTEMPTS, (mode, attempt)
            summary["systems"] = {}
            try:  # the supplement must never stop the evaluation
                summary["sacrebleu"] = {"version": __import__("sacrebleu").__version__}
            except Exception as error:
                summary["sacrebleu"] = {"error": f"{type(error).__name__}: {error}"[:500]}
            summary["driver_pip_freeze"] = subprocess.run(["pip", "freeze"], capture_output=True, text=True).stdout.split()
            for system, (checkpoint, checkpoint_sha256) in SYSTEMS:
                existing = test_outputs(system)
                if existing:  # test once: never decode the test set again for this system
                    summary["systems"][system] = {"skipped": "test output exists; no rerun", "existing": existing}
                    say(f"{system}: test output exists, not decoded again: {existing}")
                    continue
                out = gpu(system, checkpoint, checkpoint_sha256, {}, 1800, {"testing": GRID, "counts": COUNTS})
                result = {"call": {k: v for k, v in out.items() if k != "grid"}, **check_eval(system, out)}
                if system == "dual":  # mechanical differences to the published values, no judgement
                    result["difference_to_published"] = {k: {"slt": result["test_slt_bleu"][k], "published": v,
                                                             "difference": round(result["test_slt_bleu"][k] - v, 4),
                                                             "difference_at_2_decimals": round(round(result["test_slt_bleu"][k], 2) - v, 2)}
                                                         for k, v in PUBLISHED.items()}
                summary["systems"][system] = result
                (run_dir / "summary.partial.json").write_text(json.dumps(summary, indent=1))  # primary slt scores first
                results.commit()
                try:  # labelled supplement: a failure is recorded, never fatal
                    result["test_sacrebleu_supplement"] = supplement(run_dir / f"{system}.test-hyp-ref.json")
                except Exception as error:
                    result["test_sacrebleu_supplement"] = {"error": f"{type(error).__name__}: {error}"[:500]}
                    say(f"{system}: sacrebleu supplement failed (recorded, not fatal): {result['test_sacrebleu_supplement']['error']}")
                (run_dir / "summary.partial.json").write_text(json.dumps(summary, indent=1))
                results.commit()
    except Exception as error:
        summary["stop_reason"] = f"{type(error).__name__}: {error}"[:1000]
        say(f"STOPPED: {summary['stop_reason']}")
    record({"kind": "driver", "label": "drive", "seconds": round(time.time() - start, 1), "call_id": modal.current_function_call_id()})
    summary.update({"finished_utc": utc_now(), "spend": spend(), "rates_per_hour": {"gpu": RATE_GPU, "driver": RATE_DRIVER}})
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    say(f"DONE stop_reason={summary['stop_reason']}")
    return summary


# eval-supplement-attempt-N: the sacrebleu supplement from the saved files of eval-main-attempt-1 (hashes recorded there).
SUPPLEMENT_INPUTS = {
    "dual": ("/results/eval/main-attempt-1/dual.test-hyp-ref.json", "64ead84de3ed3d154392f1d32f4d05f18b1a2986f0abc4c3392127fcc8a7a208"),
    "pretrained": ("/results/eval/main-attempt-1/pretrained.test-hyp-ref.json",
                   "24b1529e2ba24cba7cb880f654e989459422077f0c756c67fb6155ec7ada07fa")}


@app.function(image=driver_image, cpu=1, memory=1024, timeout=600, volumes=VOLUMES)  # CPU only; the timeout is the 10 min ceiling
def supplement_run(attempt):
    started = time.time()
    run_dir = Path(RESULTS, "eval", f"supplement-attempt-{attempt}")
    results.reload()
    assert not run_dir.exists(), f"{run_dir} exists: each attempt starts empty"
    run_dir.mkdir(parents=True)
    summary = {"attempt": attempt, "call_id": modal.current_function_call_id(), "started_utc": utc_now(), "stop_reason": None,
               "inputs": {k: {"path": p, "sha256": h} for k, (p, h) in SUPPLEMENT_INPUTS.items()}, "systems": {}}
    try:
        summary["sacrebleu_version"] = __import__("sacrebleu").__version__
        summary["pip_freeze"] = subprocess.run(["pip", "freeze"], capture_output=True, text=True).stdout.split()
        for system, (path, digest) in SUPPLEMENT_INPUTS.items():
            summary["systems"][system] = supplement(path, digest)
    except Exception as error:
        summary["stop_reason"] = f"{type(error).__name__}: {error}"[:1000]
    summary.update({"finished_utc": utc_now(), "seconds": round(time.time() - started, 1)})
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    results.commit()
    return summary


@app.local_entrypoint()
def main():
    if MODE == "supplement":
        call = supplement_run.spawn(ATTEMPT)
        print(json.dumps({"mode": MODE, "attempt": ATTEMPT, "call_id": call.object_id, "app_id": app.app_id, "launched_utc": utc_now()}))
        return
    assert MODE in CEILINGS, MODE
    call = drive.spawn(MODE, ATTEMPT, CEILINGS[MODE])
    print(json.dumps({"mode": MODE, "attempt": ATTEMPT, "ceilings": CEILINGS[MODE], "driver_call_id": call.object_id,
                      "app_id": app.app_id, "launched_utc": utc_now()}))
