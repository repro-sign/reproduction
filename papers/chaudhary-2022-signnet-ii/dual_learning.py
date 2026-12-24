"""SignNet II dual learning (Algorithm 1, Eq. 15-18) between the pretrained P2T (neccam/slt) and T2P (Progressive Transformers).

  MODE=preflight ATTEMPT=1 modal run --detach papers/chaudhary-2022-signnet-ii/dual_learning.py   # dual preflight
  python3 papers/chaudhary-2022-signnet-ii/dual_learning.py                                        # local selftest

Our code (preference level 3): the coordinator below runs under Modal's Python 3.11 and imports no torch; each model runs
unchanged in its own Python 3.7 venv as a worker process (dual_slt_worker.py, dual_pt_worker.py, dual.Dockerfile). Per
mini-batch of 32 samples, as recorded in reproduction.json (dual-objective-reading, dual-n-minibatch, dual-pass2-candidates):
  pass 1 (A = P2T, B = T2P): 2 beam candidates per sample; fw = P2T cross-entropy of each candidate given the poses,
         bw = T2P triplet term reading the candidate; z-scores over the sample's 2 candidates; r = alpha*z(fw) + (1-alpha)*z(bw)
  pass 2 (A = T2P, B = P2T): fw = T2P triplet term per sample, bw = P2T cross-entropy of the sample's sentence given T2P's
         free-running poses; z-scores over the mini-batch
  L_A = mean(fw * r) (times REWARD_SIGN), L_B = mean(bw * (1 - alpha)); rewards are constants; one Adam step per model per pass.
Rounds draw a fresh seeded 10% of the training sentences both models hold; dev BLEU-4 (P2T) and dev DTW (T2P) after each
round; stop after PATIENCE rounds in which neither improved, or MAX_ROUNDS (dual-rounds-and-stopping).
"""
import datetime as dt
import hashlib
import json
import os
import random
import resource
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODE = os.environ.get("MODE", "preflight")
ATTEMPT = os.environ.get("ATTEMPT", "1")

# Dual-learning settings, each from a recorded guess (gate dual-learning-protocol); fixed before any dual run.
ALPHA = 0.5  # dual-alpha-values
MARGIN = 0.2  # triplet-margin
LR = 1e-7  # lr-1e-7-phase (constant; Adam moments continue, dual-optimizer-state)
BATCH = 32  # dual-rounds-and-stopping (slt's batch size)
BEAM = 2  # dual-n-minibatch: N = 2 candidates per sample from P2T's beam search
ROUND_FRACTION = 0.10  # train-subset-10pct
PATIENCE, MAX_ROUNDS = 5, 100  # dual-rounds-and-stopping
SEED = 42  # dual-data-order: the coordinator's seed, declared before any run
REWARD_SIGN = 1  # Algorithm 1 as written; negated rewards (-1) only as a separately labelled variant (gate dual-learning-protocol)

# Starting points (dual-start-checkpoints) with the hashes recorded in runs p2t-pretraining-attempt-1 and t2p-pretraining-attempt-1.
P2T = {"config": "/results/p2t/full/model/config.yaml",
       "config_sha256": "528c713d124055e91089e5b2df489636ec7c995120eebb1b87e0c240282befd1",
       "checkpoint": "/results/p2t/full/model/8600.ckpt",
       "checkpoint_sha256": "4cf4434e775c4ecc2133a4007e707daed76e2bc5d1f28f8c12733659b57b77f8",
       "vocab_file": "/results/p2t/full/model/txt.vocab", "pretraining_dev": {"bleu4": 8.77, "step": 8600}}
T2P = {"config": "/results/pt/full/configs/train-1-1797813411.yaml",
       "config_sha256": "0c8bed8b746219e88a2816321b747d49d4c7beffffbaa1cf44603ce09ee8dbe1",
       "checkpoint": "/results/pt/full/model/70_best.ckpt",
       "checkpoint_sha256": "716856a1ac835126f18fdf57d13a294b672fc094a8ba94a174d260d41248daab", "pretraining_dev": {"dtw": 23.40, "step": 70}}

CEILINGS = {"preflight": {"gpu_hours": 0.75, "usd": 1.0, "wall_hours": 1.0},  # ledger terms; 0.75 GPU-h declared 2026-12-21 UTC
            "compare": {"gpu_hours": 0.0, "usd": 0.25, "wall_hours": 0.5},  # gate dual-preflight-compare, CPU only
            "full": {"gpu_hours": 9.0, "usd": 10.0, "wall_hours": 12.0}}  # dual stage, ledger terms (declared 2026-12-21 UTC)
# Inputs the workers read, with the hashes recorded by the pretraining stages (p2t-preflight-attempt-1 result.data, the T2P stage summary).
DATA_SHA256 = {
    "/results/p2t-data/phoenix14t.pose.train": "474efb948d7fc32a63ed243ec42564485ec2789ed434b761b15e05e46f875c54",
    "/results/p2t-data/phoenix14t.pose.dev": "79bb83e161d9e5eb49667807b04f33addd9bca15323a7006fe85adeb39be090a",
    "/results/p2t-data/phoenix14t.pose.test": "9caaae99f83dfd1cf6c91858344e1e3ee68c0429373bff4ce70b3d0d9ef475ce",
    "/results/pt-data/train.skels": "729098d400cdc6fbc143454623bd24b7873bc267e65b1a124f7357dd6891efb6",
    "/results/pt-data/train.text": "eaf16b1d830173de4ce1d753540debb5dec60a21e0357af841cc251ea688404d",
    "/results/pt-data/train.files": "b3904ad8937aafcd327603c63744d1b6716f0554c090d80b128557b2e3185dbd",
    "/results/pt-data/dev.skels": "009ba9ee7077a370ba7604b305854d57de20d012f46495bcfa8d270496fd1139",
    "/results/pt-data/dev.text": "9dd75b1e0c4ce24637603347418cec3961860a48e290e7e528f789f73692256d",
    "/results/pt-data/dev.files": "fb86e0f3580568758c5a1675c4fae09c995f6ac6945aea3a67457f634edac16b",
    "/results/pt-data/test.skels": "78baed78d11c73d13f8b98918684619a2e047da628247e6bea82847997a54b64",
    "/results/pt-data/test.text": "58c71bb9ade241261fb7e005c83471899d37ae8b5e8c26f9388c2da8f113f630",
    "/results/pt-data/test.files": "54fa6b7852c34cffcbe5e5b393809577e43aa7697d6085147ed277d5ad047974"}
DONE_OUTCOMES = ("done_patience", "done_max_rounds")  # the stage's own stopping rule fired: recorded as done, never relaunched
COMPARE_SOURCE = {"run_id": "dual-preflight-attempt-2", "app_id": "ap-LqILjpAfO82GWHHAnutVti", "dir": "dual/preflight-attempt-2"}
RESULTS = "/results"
# Modal list prices read 2026-12-20: T4 $0.000150/s, CPU $0.0000131/core/s, memory $0.00000222/GiB/s; non-preemptible 3x.
CORE_H, GIB_H = 0.0000131 * 3600, 0.00000222 * 3600
RATE_GPU = 0.000150 * 3600 + 2 * CORE_H + 24 * GIB_H  # dual_gpu: T4, 2 cores, 24 GiB (both workers hold their training data)
RATE_CPU = 2 * CORE_H + 16 * GIB_H  # dual_cpu (16 GiB: a compare holds two T2P checkpoints of about 1 GB each)
RATE_DRIVER = 3 * (CORE_H + GIB_H)  # drive: 1 core, 1 GiB, non-preemptible
STARTUP_MARGIN_S = 180
DUAL_CEILINGS = {"gpu_hours": 22, "usd": 26, "wall_hours": 24}  # run_contracts.stages dual-learning
# Declared resume test (run_contracts.resume_test, k = 20 updates per model): 10 dual steps = 20 Adam updates per model;
# resumed after 5 steps in a new container. 960 training sentences make rounds of 96 = 3 steps, so step 5 is mid-round 2.
RESUME_TEST = {"train_subset": 960, "dev_limit": 64, "deterministic": True}
RESUME_STEPS, RESUME_SPLIT, PROBE_STEPS = 10, 5, 3


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def zscores(values):
    """Eq. 17-18: (x - mean) / sample std (N - 1); all zero when the std is 0 or there is one value (own rule)."""
    if len(values) < 2:
        return [0.0] * len(values)
    mean, std = statistics.mean(values), statistics.stdev(values)
    return [0.0] * len(values) if std == 0 else [(v - mean) / std for v in values]


class WorkerError(RuntimeError):
    pass


class Round0Mismatch(RuntimeError):
    pass


class Worker:
    """One model's process; requests and replies are JSON lines."""

    def __init__(self, name, python, script, cwd, env, log_path):
        self.name = name
        self.log = open(log_path, "a")
        self.proc = subprocess.Popen([python, script], cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log, text=True, bufsize=1)

    def call(self, cmd, **args):
        self.proc.stdin.write(json.dumps({"cmd": cmd, "args": args}) + "\n")
        line = self.proc.stdout.readline()
        if not line:
            raise WorkerError(f"{self.name} exited (code {self.proc.poll()}) during {cmd}")
        reply = json.loads(line)
        if not reply.pop("ok"):
            raise WorkerError(f"{self.name} {cmd}: {reply['error']}")
        return reply

    def close(self):
        try:
            self.call("quit")
        except (WorkerError, BrokenPipeError):
            pass
        self.proc.wait(timeout=120)
        self.log.close()


class Coordinator:
    """Algorithm 1 over rounds, with the state needed to resume mid-round from out/latest/."""

    def __init__(self, p2t, t2p, ids, out, patience=PATIENCE, max_rounds=MAX_ROUNDS):
        self.p2t, self.t2p, self.ids, self.out = p2t, t2p, sorted(ids), Path(out)
        self.patience, self.max_rounds = patience, max_rounds
        self.rng = random.Random(SEED)
        saved = self.out / "latest" / "coordinator.json"
        if saved.exists():
            self.state = json.loads(saved.read_text())
            version, internal, gauss = self.state["rng"]
            self.rng.setstate((version, tuple(internal), gauss))
            assert self.state["ids_sha256"] == self.ids_sha256(), "training ids differ from the saved run"
        else:
            self.state = {"step": 0, "round": 0, "position": 0, "round_ids": [], "rng": None, "ids_sha256": self.ids_sha256(),
                          "best": {"p2t_bleu4": None, "p2t_round": None, "t2p_dtw": None, "t2p_round": None},
                          "stale_rounds": 0, "history": [], "round0": None, "outcome": None}

    def ids_sha256(self):
        return hashlib.sha256("\n".join(self.ids).encode()).hexdigest()

    def log(self, name, entry):
        with open(self.out / name, "a") as handle:
            handle.write(json.dumps(entry) + "\n")

    def batches(self):
        ids = self.state["round_ids"]
        out = [ids[i:i + BATCH] for i in range(0, len(ids), BATCH)]
        assert all(len(b) >= 2 for b in out), "a mini-batch needs 2 samples for the triplet negative"
        return out

    def save_latest(self):
        new, old, latest = self.out / "latest-new", self.out / "latest-old", self.out / "latest"
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir(parents=True)
        files = {"p2t": self.p2t.call("save", path=str(new / "p2t.ckpt")), "t2p": self.t2p.call("save", path=str(new / "t2p.ckpt"))}
        version, internal, gauss = self.rng.getstate()
        self.state["rng"] = [version, list(internal), gauss]
        (new / "coordinator.json").write_text(json.dumps(self.state))
        if latest.exists():
            latest.rename(old)
        new.rename(latest)
        shutil.rmtree(old, ignore_errors=True)
        return files

    def evaluate(self):
        p, t = self.p2t.call("evaluate"), self.t2p.call("evaluate")
        return p, t

    def round0(self):
        """Dev values of the pretrained models (excluded from checkpoint selection; also the preflight's wrapper check)."""
        p, t = self.evaluate()
        (self.out / "round0-p2t-hypotheses.json").write_text(json.dumps(p["hypotheses"]))
        self.state["round0"] = {"p2t_bleu4": p["bleu4"], "p2t_bleu_scores": p["bleu_scores"], "t2p_dtw": t["dtw"],
                                "t2p_regression_loss": t["regression_loss"], "t2p_sentences": t["sentences"],
                                "seconds": {"p2t": p["seconds"], "t2p": t["seconds"]}}
        self.log("movement.jsonl", {"round": 0, **self.state["round0"]})

    def dual_step(self, ids):
        """Pass 1 then pass 2 on one mini-batch; returns the step log."""
        step, entry, started = self.state["step"] + 1, {}, time.time()
        # Pass 1: A = P2T, B = T2P.
        cands = self.p2t.call("candidates", ids=ids, beam_size=BEAM, check_against_slt=self.state["step"] == 0)
        rows = [(i, text) for i, texts in zip(ids, cands["candidates"]) for text in texts]
        owners, texts = [i for i, _ in rows], [t for _, t in rows]
        fw = self.p2t.call("losses_for_texts", ids=owners, texts=texts)["losses"]
        bw = self.t2p.call("losses_for_texts", ids=owners, texts=texts, seed=SEED * 1_000_003 + 2 * step)["losses"]
        rewards = []
        for i in ids:
            rows_i = [k for k, o in enumerate(owners) if o == i]
            za, zb = zscores([fw[k] for k in rows_i]), zscores([bw[k] for k in rows_i])
            rewards += [ALPHA * a + (1 - ALPHA) * b for a, b in zip(za, zb)]
        n = len(rows)
        if "first_candidate_equals_slt_beam" in cands:  # first step only: candidate 1 is slt's own beam output
            entry["first_candidate_equals_slt_beam"] = all(cands["first_candidate_equals_slt_beam"])
        entry["pass1"] = {"rows": n, "candidates_per_sample": [len(t) for t in cands["candidates"]],
                          "unfinished_candidates": sum(not f for fs in cands["finished"] for f in fs),
                          "fw": summary(fw), "bw": summary(bw), "reward": summary(rewards),
                          "p2t": self.p2t.call("step", weights=[REWARD_SIGN * r / n for r in rewards]),
                          "t2p": self.t2p.call("step", weights=[(1 - ALPHA) / n] * n), "seconds": round(time.time() - started, 2)}
        # Pass 2: A = T2P, B = P2T.
        mark = time.time()
        own = self.t2p.call("own", ids=ids, seed=SEED * 1_000_003 + 2 * step + 1, pose_dir="/tmp/dual-poses")
        bw2 = self.p2t.call("losses_from_poses", ids=ids, pose_files=own["pose_files"])["losses"]
        r2 = [ALPHA * a + (1 - ALPHA) * b for a, b in zip(zscores(own["losses"]), zscores(bw2))]
        n = len(ids)
        entry["pass2"] = {"rows": n, "frames": summary(own["frames"]), "fw": summary(own["losses"]), "bw": summary(bw2),
                          "reward": summary(r2), "t2p": self.t2p.call("step", weights=[REWARD_SIGN * r / n for r in r2]),
                          "p2t": self.p2t.call("step", weights=[(1 - ALPHA) / n] * n), "seconds": round(time.time() - mark, 2)}
        return entry

    def end_round(self):
        s = self.state
        p, t = self.evaluate()
        best = s["best"]
        better_p2t = best["p2t_bleu4"] is None or p["bleu4"] > best["p2t_bleu4"]  # slt's new-best test (higher BLEU)
        better_t2p = best["t2p_dtw"] is None or t["dtw"] < best["t2p_dtw"]  # PT's new-best test (lower DTW)
        if better_p2t:
            best.update(p2t_bleu4=p["bleu4"], p2t_round=s["round"])
            self.p2t.call("save", path=str(self.out / "best-p2t.ckpt"))
        if better_t2p:
            best.update(t2p_dtw=t["dtw"], t2p_round=s["round"])
            self.t2p.call("save", path=str(self.out / "best-t2p.ckpt"))
        s["stale_rounds"] = 0 if (better_p2t or better_t2p) else s["stale_rounds"] + 1
        round0_hyps = json.loads((self.out / "round0-p2t-hypotheses.json").read_text())
        record = {"round": s["round"], "step": s["step"], "p2t_bleu4": p["bleu4"], "p2t_bleu_scores": p["bleu_scores"],
                  "t2p_dtw": t["dtw"], "t2p_regression_loss": t["regression_loss"], "new_best_p2t": better_p2t,
                  "new_best_t2p": better_t2p, "stale_rounds": s["stale_rounds"],
                  "p2t_dev_hypotheses_changed_from_round0": sum(a != b for a, b in zip(p["hypotheses"], round0_hyps)),
                  "p2t_movement": self.p2t.call("movement"), "t2p_movement": self.t2p.call("movement")}
        for key in ("p2t_movement", "t2p_movement"):
            record[key].pop("seconds", None)
        s["history"].append(record)
        self.log("movement.jsonl", {**record, "eval_seconds": {"p2t": p["seconds"], "t2p": t["seconds"]}})
        if s["stale_rounds"] >= self.patience:
            s["outcome"] = "done_patience"
        elif s["round"] >= self.max_rounds:
            s["outcome"] = "done_max_rounds"
        s["round_ids"], s["position"] = [], 0

    def run(self, stop_after_steps=None, deadline=None):
        s = self.state
        if s["round0"] is None:
            self.round0()
        while s["outcome"] is None:
            if stop_after_steps is not None and s["step"] >= stop_after_steps:
                self.save_latest()
                return "stopped_after_steps"
            if deadline is not None and time.time() > deadline:
                self.save_latest()
                return "time_bound_reached"
            if not s["round_ids"]:
                s["round"] += 1
                s["round_ids"] = self.rng.sample(self.ids, round(ROUND_FRACTION * len(self.ids)))
            ids = self.batches()[s["position"]]
            try:
                entry = self.dual_step(ids)
            except WorkerError as error:
                if "non-finite" in str(error):
                    s["outcome"] = "failed_nonfinite"
                    self.log("steps.jsonl", {"step": s["step"] + 1, "error": str(error)[-2000:]})
                    break
                raise
            s["step"] += 1
            s["position"] += 1
            with open(self.out / "batches.tsv", "a") as handle:
                handle.write(f"{s['step']}\t{s['round']}\t{' '.join(ids)}\n")
            self.log("steps.jsonl", {"step": s["step"], "round": s["round"], "position": s["position"], **entry})
            if s["position"] == len(self.batches()):
                self.end_round()
                self.save_latest()
        return s["outcome"]  # latest/ was saved at the end of the last round (non-finite: the last round's state is kept)


def summary(values):
    return {"n": len(values), "mean": statistics.mean(values), "min": min(values), "max": max(values)} if values else {"n": 0}


# ---------------------------------------------------------------- Modal (the coordinator above needs none of it)
try:
    import modal
except ImportError:  # local selftest without Modal
    modal = None

if modal is not None:
    HF_ENV = {"HF_HOME": "/cache/huggingface", "HF_HUB_CACHE": "/cache/huggingface/hub"}
    dual_image = modal.Image.from_dockerfile(HERE / "dual.Dockerfile", context_dir=HERE, add_python="3.11").env(HF_ENV) \
        .add_local_file(__file__, "/opt/dual_learning.py")
    driver_image = modal.Image.debian_slim(python_version="3.11").env(HF_ENV)
    app = modal.App("chaudhary-2022-signnet-ii-dual")
    datasets = modal.Volume.from_name("datasets").with_mount_options(read_only=True)
    hf_cache = modal.Volume.from_name("huggingface-cache")
    results = modal.Volume.from_name("chaudhary-2022-signnet-ii-results")
    VOLUMES = {"/datasets": datasets, "/cache/huggingface": hf_cache, "/results": results}

    def sha256(path):
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()

    def worker_env(deterministic, code_dir):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        # Compatibility (as pt.Dockerfile): drop NGC PyTorch's library folders, which would shadow the venvs' torch libraries.
        libs = ":".join(x for x in os.environ.get("LD_LIBRARY_PATH", "").split(":") if "/python3.12/dist-packages/" not in x)
        env.update(HF_ENV, PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="0", LD_LIBRARY_PATH=libs,
                   PYTHONPATH=f"/opt:{code_dir}")  # a script's own folder replaces the working directory on sys.path
        if deterministic:
            env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        return env

    def provenance():
        git = lambda d, *a: subprocess.run(["git", "-C", d, *a], capture_output=True).stdout
        return {"slt_head": git("/slt", "rev-parse", "HEAD").decode().strip(), "pt_head": git("/pt", "rev-parse", "HEAD").decode().strip(),
                "slt_diff_sha256": hashlib.sha256(git("/slt", "diff")).hexdigest(),
                "pt_diff_sha256": hashlib.sha256(git("/pt", "diff")).hexdigest(),
                "slt_freeze_sha256": sha256("/slt-pip-freeze.txt"), "pt_freeze_sha256": sha256("/pt-pip-freeze.txt"),
                "opt_sha256": {f: sha256(f"/opt/{f}") for f in ("dual_common.py", "dual_slt_worker.py", "dual_pt_worker.py",
                                                                 "pt_triplet.py", "slt_tools.py", "dual_learning.py")},
                "image_id": os.environ.get("MODAL_IMAGE_ID")}

    REPORT = ("import json, sys, torch, torchtext\n"
              "info = {'python': sys.version.split()[0], 'torch': torch.__version__, 'torch_cuda': torch.version.cuda,\n"
              "        'torchtext': torchtext.__version__, 'cuda_available': torch.cuda.is_available()}\n"
              "if torch.cuda.is_available():\n"
              "    x = torch.randn(256, 256, device='cuda')\n"
              "    info.update(device=torch.cuda.get_device_name(0), matmul_finite=bool(torch.isfinite(x @ x).all()))\n"
              "print(json.dumps(info))\n")

    def env_report(deterministic=False):
        out = {}
        for name, python, cwd, check in (("slt", "/envs/slt/bin/python", "/slt", "import dual_slt_worker as w; w.n_best_beam_search()"),
                                         ("pt", "/envs/pt/bin/python", "/pt", "import pt_triplet; pt_triplet.selftest(); import dual_pt_worker")):
            r = subprocess.run([python, "-c", check + "\n" + REPORT], cwd=cwd, env=worker_env(deterministic, cwd),
                               capture_output=True, text=True, timeout=900)
            out[name] = {"returncode": r.returncode, "stdout_tail": r.stdout[-1500:], "stderr_tail": r.stderr[-1500:]}
        return out

    @app.function(image=dual_image, cpu=2, memory=16384, timeout=3600, volumes=VOLUMES)
    def dual_cpu(task, a=None, b=None, label=None):
        results.reload()
        started = time.time()
        if task == "data":  # every file the stage reads, against its recorded hash, before any GPU starts
            want = {**DATA_SHA256, **{spec[k]: spec[k + "_sha256"] for spec in (P2T, T2P) for k in ("config", "checkpoint")}}
            got = {path: sha256(path.replace("/results", RESULTS, 1)) for path in want}
            out = {"checked": len(want), "mismatches": {k: got[k] for k in want if got[k] != want[k]}}
            out["returncode"] = 0 if not out["mismatches"] else 1
        elif task == "check":
            out = {"report": env_report(), **provenance()}
            out["returncode"] = 0 if all(r["returncode"] == 0 for r in out["report"].values()) else 1
        else:  # compare, under the slt venv (torch 1.4 reads both models' checkpoints); inputs hashed first
            out = {"inputs": {}}
            for d in (a, b):
                for name in ("latest/p2t.ckpt", "latest/t2p.ckpt", "latest/coordinator.json", "batches.tsv"):
                    path = Path(d) / name
                    stat = path.stat()
                    out["inputs"][str(path)] = {"bytes": stat.st_size, "sha256": sha256(path), "mtime_utc":
                                                dt.datetime.fromtimestamp(stat.st_mtime, dt.timezone.utc).isoformat(timespec="seconds")}
            r = subprocess.run(["/envs/slt/bin/python", "/opt/dual_common.py", "compare", "--a", a, "--b", b, "--label", label],
                               cwd="/slt", env=worker_env(False, "/slt"), capture_output=True, text=True, timeout=3000)
            out.update(returncode=r.returncode, json=[json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")],
                       stderr_tail=r.stderr[-3000:])
        out["seconds"] = round(time.time() - started, 1)
        return out

    @app.function(image=dual_image, gpu="T4", cpu=2, memory=24576, timeout=86400, single_use_containers=True, volumes=VOLUMES)
    def dual_gpu(label, run_dir, options, max_seconds):
        results.reload()
        started = time.time()
        out_dir = Path(run_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for spec in (P2T, T2P):
            assert sha256(spec["config"]) == spec["config_sha256"], spec["config"]
        stop, peak = threading.Event(), {"mib": 0}

        def background():  # track GPU memory and commit the volume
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
        det = bool(options.get("deterministic"))
        latest = out_dir / "latest"
        resume = latest.exists()
        report = {"label": label, "resumed": resume, "env": env_report(det) if options.get("probe") else None}  # GPU view once
        p2t = Worker("p2t", "/envs/slt/bin/python", "/opt/dual_slt_worker.py", "/slt", worker_env(det, "/slt"), out_dir / "p2t-worker.log")
        t2p = Worker("t2p", "/envs/pt/bin/python", "/opt/dual_pt_worker.py", "/pt", worker_env(det, "/pt"), out_dir / "t2p-worker.log")
        try:
            info_p = p2t.call("init", config=P2T["config"], checkpoint=P2T["checkpoint"], checkpoint_sha256=P2T["checkpoint_sha256"],
                              lr=LR, seed=SEED, vocab_file=P2T["vocab_file"], dev_limit=options.get("dev_limit"),
                              resume=str(latest / "p2t.ckpt") if resume else None, deterministic=det)
            info_t = t2p.call("init", config=T2P["config"], checkpoint=T2P["checkpoint"], checkpoint_sha256=T2P["checkpoint_sha256"],
                              lr=LR, seed=SEED, margin=MARGIN, resume=str(latest / "t2p.ckpt") if resume else None,
                              deterministic=det)
            ids = sorted(set(info_p.pop("train_ids")) & set(info_t.pop("train_ids")))
            report.update(p2t_init=info_p, t2p_init=info_t, shared_train_ids=len(ids))
            if options.get("train_subset"):
                ids = ids[:options["train_subset"]]
            coordinator = Coordinator(p2t, t2p, ids, out_dir)
            if (options.get("probe") or options.get("check_round0")) and coordinator.state["round0"] is None:
                # round 0 must reproduce both pretraining dev values before any dual step (first start only; a resume has it)
                coordinator.round0()
                report["wrapper_check"] = wrapper_check(coordinator.state["round0"])
                if not all(v["equal"] for v in report["wrapper_check"].values()):
                    raise Round0Mismatch("round 0 does not reproduce the pretraining dev values; stopped before any dual step: "
                                         + json.dumps(report["wrapper_check"]))
            outcome = coordinator.run(stop_after_steps=options.get("stop_after_steps"),
                                      deadline=started + max_seconds - 600)  # leave time to save latest/
            report.update(outcome=outcome, state={k: v for k, v in coordinator.state.items() if k not in ("rng", "round_ids")})
            if outcome in DONE_OUTCOMES:  # written in the container, so a lost driver cannot cause a relaunch
                (out_dir / "stage_done.json").write_text(json.dumps({"outcome": outcome, "utc": utc_now(), "best": coordinator.state["best"],
                                                                     "round": coordinator.state["round"], "step": coordinator.state["step"]}))
            if options.get("probe"):  # measurement only: one more dev evaluation and the movement after the probe steps
                p, t = coordinator.evaluate()
                report["probe"] = {"eval_seconds": {"p2t": p["seconds"], "t2p": t["seconds"]},
                                   "p2t_bleu4": p["bleu4"], "t2p_dtw": t["dtw"],
                                   "p2t_movement": p2t.call("movement"), "t2p_movement": t2p.call("movement")}
            report["peak_worker_gpu_mib"] = {"p2t": p2t.call("peak_memory")["peak_gpu_mib"],
                                             "t2p": t2p.call("peak_memory")["peak_gpu_mib"]}
            report["returncode"] = 0
        except Round0Mismatch as error:  # never relaunched: nothing is adjusted to make round 0 match
            report.update(returncode=2, outcome="round0_mismatch", error=str(error)[-4000:])
        except WorkerError as error:
            report.update(returncode=1, error=str(error)[-4000:])
        finally:
            p2t.close()
            t2p.close()
            stop.set()
            thread.join()
        report.update(peak_gpu_mib=peak["mib"], peak_host_rss_mib=round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024),
                      seconds=round(time.time() - started, 1), finished_at_utc=utc_now(), **provenance(),
                      gpu=subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                         capture_output=True, text=True).stdout.strip())
        (out_dir / f"report-{label}.json").write_text(json.dumps(report, indent=1))
        results.commit()
        return report

    def wrapper_check(round0):
        """Each worker must give its own pretraining dev value for the loaded checkpoint, at the precision slt and PT log it."""
        return {"p2t_bleu4": {"dual": round0["p2t_bleu4"], "pretraining": P2T["pretraining_dev"]["bleu4"],
                              "precision": "2 decimals (slt validations.txt)",
                              "equal": round(round0["p2t_bleu4"], 2) == P2T["pretraining_dev"]["bleu4"]},
                "t2p_dtw": {"dual": round0["t2p_dtw"], "pretraining": T2P["pretraining_dev"]["dtw"],
                            "precision": "3 decimals (PT log format DTW: {:.3f})",
                            "equal": round(round0["t2p_dtw"], 3) == round(T2P["pretraining_dev"]["dtw"], 3)}}

    def projection(probe_steps, probe_eval, shared_ids):
        """GPU-hours for the dual stage on the full data from the probe's measured step and evaluation times."""
        step_s = statistics.median(s["pass1"]["seconds"] + s["pass2"]["seconds"] for s in probe_steps)
        steps_per_round = -(-round(ROUND_FRACTION * shared_ids) // BATCH)
        round_s = steps_per_round * step_s + probe_eval
        return {"seconds_per_step_median": step_s, "steps_per_round": steps_per_round, "seconds_per_round": round(round_s, 1),
                **{f"{r}_rounds_gpu_hours": round(r * round_s / 3600, 2) for r in (6, 25, 100)},
                "rounds_within_22_gpu_hours": int(DUAL_CEILINGS["gpu_hours"] * 3600 // round_s)}

    @app.function(image=driver_image, cpu=1, memory=1024, timeout=86400, nonpreemptible=True, volumes=VOLUMES)
    def drive(mode, attempt, ceilings):
        assert mode in ("preflight", "compare", "full"), mode
        start = time.time()
        run_dir = Path(RESULTS) / "dual" / f"preflight-attempt-{attempt}"
        if mode == "compare":  # outputs next to the compared runs
            run_dir = Path(RESULTS) / COMPARE_SOURCE["dir"] / f"compare-attempt-{attempt}"
        stage_dir = Path(RESULTS) / "dual" / "full" / "stage"  # model state shared by all attempts of the stage
        if mode == "full":
            run_dir = Path(RESULTS) / "dual" / "full" / f"attempt-{attempt}"
            assert not (stage_dir / "stage_done.json").exists(), "the dual stage is done; a finished stage is never relaunched"
        assert not run_dir.exists(), f"{run_dir} exists: each preflight attempt starts empty"
        (run_dir / "logs").mkdir(parents=True)
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        log_file, ledger_file, ledger = run_dir / "logs" / f"driver-{stamp}.log", run_dir / "ledger.jsonl", []

        def say(message):
            line = f"{utc_now()} {message}"
            print(line, flush=True)
            with open(log_file, "a") as handle:
                handle.write(line + "\n")
            results.commit()

        def spend(extra_gpu_s=0.0, extra_cpu_s=0.0):
            gpu_s = sum(r["seconds"] for r in ledger if r["kind"] == "gpu") + extra_gpu_s
            cpu_s = sum(r["seconds"] for r in ledger if r["kind"] == "cpu") + extra_cpu_s
            wall_s = time.time() - start
            return {"gpu_hours": gpu_s / 3600, "usd": gpu_s / 3600 * RATE_GPU + cpu_s / 3600 * RATE_CPU + wall_s / 3600 * RATE_DRIVER,
                    "wall_hours": wall_s / 3600}

        def remaining_gpu_seconds():
            now = spend()
            return min((ceilings["gpu_hours"] - now["gpu_hours"]) * 3600,
                       (ceilings["usd"] - now["usd"]) / (RATE_GPU + RATE_DRIVER) * 3600,
                       (ceilings["wall_hours"] - now["wall_hours"]) * 3600) - STARTUP_MARGIN_S

        def record(entry):
            ledger.append(entry)
            with open(ledger_file, "a") as handle:
                handle.write(json.dumps(entry) + "\n")
            say(f"{entry['kind']} {entry['label']}: {json.dumps(entry)[:400]} | spend {json.dumps({k: round(v, 3) for k, v in spend().items()})}")

        def cpu(label, *args):  # dual_cpu's arguments are positional: (task, a, b, label)
            started, started_utc = time.time(), utc_now()
            call = dual_cpu.spawn(*args)
            while True:
                try:
                    out = call.get(timeout=60)
                    break
                except TimeoutError:
                    now = spend(extra_cpu_s=time.time() - started)
                    if now["usd"] >= ceilings["usd"] or now["wall_hours"] >= ceilings["wall_hours"]:
                        call.cancel()
                        out = {"returncode": "cancelled_at_ceiling", "spend": now}
                        break
                except Exception as error:  # the call failed in its container: keep the evidence, the driver decides
                    out = {"returncode": f"call_failed: {type(error).__name__}: {error}"[:500]}
                    break
            record({"kind": "cpu", "label": label, "call_id": call.object_id, "seconds": round(time.time() - started, 1),
                    "started_utc": started_utc, **out})
            return out

        def gpu(label, out_dir, options, want_seconds, check=True):
            bound = min(want_seconds, remaining_gpu_seconds())
            if bound < 900:
                raise RuntimeError(f"ceiling: no budget left for {label}")
            started = time.time()
            call = dual_gpu.spawn(label, out_dir, options, int(bound))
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
                    "time_bound_s": int(bound), **{k: v for k, v in out.items() if k not in ("state", "env")}})
            if check:
                assert out.get("returncode") == 0, f"{label}: returncode {out.get('returncode')}: {str(out.get('error', ''))[:800]}"
            return out

        say(f"driver {modal.current_function_call_id()} mode {mode} attempt {attempt} ceilings {json.dumps(ceilings)} "
            f"rates/h gpu {RATE_GPU:.4f} cpu {RATE_CPU:.4f} driver {RATE_DRIVER:.4f}")
        summary = {"mode": mode, "attempt": attempt, "ceilings": ceilings, "driver_call_id": modal.current_function_call_id(),
                   "started_utc": utc_now(), "stop_reason": None,
                   "settings": {"alpha": ALPHA, "margin": MARGIN, "lr": LR, "batch": BATCH, "beam": BEAM,
                                "round_fraction": ROUND_FRACTION, "patience": PATIENCE, "max_rounds": MAX_ROUNDS,
                                "seed": SEED, "reward_sign": REWARD_SIGN}}
        try:
            if mode == "full":  # the dual stage: data check, then the coordinator until its own rule, a ceiling or a failure
                data = cpu("data-check", "data")
                summary["data_check"] = data
                assert data["returncode"] == 0, f"data check: {data.get('mismatches') or data['returncode']}"
                for call in (1, 2):  # a failed call is relaunched once from latest/ (Modal itself restarts a preempted one)
                    out = gpu(f"stage-{call}", str(stage_dir), {"check_round0": True}, 86400, check=False)
                    summary[f"stage_{call}"] = {k: v for k, v in out.items() if k not in ("env",)}
                    if out.get("returncode") in (0, 2, "cancelled_at_ceiling"):  # done, own stop, round-0 mismatch or ceiling
                        break
                summary["stage_outcome"] = out.get("outcome", out.get("returncode"))
                if summary["stage_outcome"] not in DONE_OUTCOMES:
                    raise RuntimeError(f"stage not done: {summary['stage_outcome']}: {str(out.get('error', ''))[:800]}")
            elif mode == "compare":  # the declared resume test's comparisons on the saved runs of COMPARE_SOURCE
                src = Path(RESULTS) / COMPARE_SOURCE["dir"]
                summary["source"] = COMPARE_SOURCE
                summary["noise_floor"] = cpu("compare-controls", "compare", str(src / "control-b"), str(src / "control-a"), "noise-floor")
                summary["resume"] = cpu("compare-resumed", "compare", str(src / "resumed"), str(src / "control-a"), "resume")
                for key in ("noise_floor", "resume"):
                    assert summary[key]["returncode"] == 0, f"{key}: returncode {summary[key]['returncode']}: {summary[key].get('stderr_tail', '')[-800:]}"
            else:
                check = cpu("check", "check")  # 1. both environments on the study image (CPU)
                summary["check"] = check
                assert check["returncode"] == 0, "environment check failed"
                # 2.-3. wrapper check and loop smoke on the full data; measurement only, never the stage
                probe = gpu("probe", str(run_dir / "probe"), {"stop_after_steps": PROBE_STEPS, "probe": True}, 1800)
                summary["probe"] = probe
                summary["wrapper_check"] = probe["wrapper_check"]
                results.reload()
                steps_file = run_dir / "probe" / "steps.jsonl"
                steps = [json.loads(l) for l in steps_file.read_text().splitlines()] if steps_file.exists() else []
                summary["probe_steps"] = steps
                # 3b. throughput and projection against the dual stage's ceilings (from the probe, before the resume test)
                if steps:
                    summary["projection"] = projection(steps, sum(probe["probe"]["eval_seconds"].values()), probe["shared_train_ids"])
                # 4. declared resume test
                runs = {}
                for name in ("control-a", "control-b"):
                    runs[name] = gpu(name, str(run_dir / name), {**RESUME_TEST, "stop_after_steps": RESUME_STEPS}, 1800)
                runs["resumed-part-1"] = gpu("resumed-part-1", str(run_dir / "resumed"), {**RESUME_TEST, "stop_after_steps": RESUME_SPLIT}, 1800)
                runs["resumed-part-2"] = gpu("resumed-part-2", str(run_dir / "resumed"), {**RESUME_TEST, "stop_after_steps": RESUME_STEPS}, 1800)
                summary["resume_calls"] = {k: {x: v.get(x) for x in ("seconds", "outcome", "resumed", "peak_gpu_mib", "peak_host_rss_mib")}
                                           for k, v in runs.items()}
                summary["noise_floor"] = cpu("compare-controls", "compare", str(run_dir / "control-b"), str(run_dir / "control-a"), "noise-floor")
                summary["resume"] = cpu("compare-resumed", "compare", str(run_dir / "resumed"), str(run_dir / "control-a"), "resume")
        except Exception as error:
            summary["stop_reason"] = f"{type(error).__name__}: {error}"[:1000]
            say(f"STOPPED: {summary['stop_reason']}")
        record({"kind": "driver", "label": "drive", "seconds": round(time.time() - start, 1),
                "call_id": modal.current_function_call_id()})
        summary.update({"finished_utc": utc_now(), "spend": spend()})
        (run_dir / "summaries").mkdir(exist_ok=True)
        (run_dir / "summaries" / f"summary-{stamp}.json").write_text(json.dumps(summary, indent=1))
        say(f"DONE summary-{stamp}.json stop_reason={summary['stop_reason']}")
        return summary

    @app.local_entrypoint()
    def main():
        call = drive.spawn(MODE, ATTEMPT, CEILINGS[MODE])
        print(json.dumps({"mode": MODE, "attempt": ATTEMPT, "ceilings": CEILINGS[MODE], "driver_call_id": call.object_id,
                          "app_id": app.app_id, "launched_utc": utc_now()}))


def selftest():
    """Local check of the coordinator with fake workers: rewards, weights, rounds, stop rule, mid-round resume."""
    import tempfile

    class Fake:
        def __init__(self, name):
            self.name, self.steps, self.weights, self.saved = name, 0, [], None

        def call(self, cmd, **a):
            if cmd == "candidates":
                return {"candidates": [[f"{i} a", f"{i} b"] if i != a["ids"][0] else [f"{i} a"] for i in a["ids"]],
                        "finished": [[True, False] for _ in a["ids"]]}
            if cmd == "losses_for_texts":
                return {"losses": [float(len(t)) + (0.5 if t.endswith("b") else 0.0) for t in a["texts"]]}
            if cmd == "own":
                return {"losses": [float(k) for k in range(len(a["ids"]))], "pose_files": [f"{i}.npy" for i in a["ids"]],
                        "frames": [10] * len(a["ids"])}
            if cmd == "losses_from_poses":
                return {"losses": [2.0] * len(a["ids"])}
            if cmd == "step":
                self.steps += 1
                self.weights.append(a["weights"])
                return {"objective": 0.0, "mean_abs_update": 0.0}
            if cmd == "evaluate":  # nothing ever improves after round 1, so the patience rule must fire
                return {"bleu4": 8.77, "bleu_scores": {"bleu4": 8.77}, "hypotheses": ["x"], "dtw": 23.4,
                        "regression_loss": 0.1, "sentences": 32, "seconds": 0.0}
            if cmd == "save":
                self.saved = self.steps
                Path(a["path"]).write_text(json.dumps({"steps": self.steps}))
                return {"path": a["path"]}
            if cmd == "movement":
                return {"l2_delta": 0.0, "seconds": 0.0}
            raise AssertionError(cmd)

    assert zscores([1.0, 3.0]) == [-0.7071067811865475, 0.7071067811865475] and zscores([2.0, 2.0]) == [0.0, 0.0]
    assert zscores([5.0]) == [0.0]
    ids = [f"train/s{k:03d}" for k in range(960)]
    with tempfile.TemporaryDirectory() as tmp:
        p, t = Fake("p2t"), Fake("t2p")
        c = Coordinator(p, t, ids, tmp)
        assert c.run(stop_after_steps=5) == "stopped_after_steps" and c.state["round"] == 2 and c.state["position"] == 2
        w = p.weights[0]  # pass 1 of step 1: first sample has 1 candidate (reward 0), the others +-0.707 mixes
        assert len(w) == 63 and w[0] == 0.0 and abs(w[1] + w[2]) < 1e-12 and abs(abs(w[1]) - 0.7071067811865475 / 63) < 1e-12
        assert t.weights[0] == [0.5 / 63] * 63 and p.weights[1] == [0.5 / 32] * 32
        # resume from latest/ with new fakes: must continue exactly where a run without interruption would be
        p2, t2 = Fake("p2t"), Fake("t2p")
        resumed = Coordinator(p2, t2, ids, tmp)
        assert resumed.run(stop_after_steps=10) == "stopped_after_steps"
        with tempfile.TemporaryDirectory() as tmp2:
            a, b = Fake("p2t"), Fake("t2p")
            control = Coordinator(a, b, ids, tmp2)
            control.run(stop_after_steps=10)
            assert control.state == resumed.state, "resumed coordinator state differs from the uninterrupted one"
            assert Path(tmp2, "batches.tsv").read_text() == Path(tmp, "batches.tsv").read_text()
            assert p.weights + p2.weights == a.weights and t.weights + t2.weights == b.weights
        # patience: round 1 sets the bests, rounds 2-6 do not improve, so the stop rule fires after round 6
        with tempfile.TemporaryDirectory() as tmp3:
            c3 = Coordinator(Fake("p2t"), Fake("t2p"), ids, tmp3)
            assert c3.run() == "done_patience" and c3.state["round"] == 6 and c3.state["step"] == 18
            assert [h["stale_rounds"] for h in c3.state["history"]] == [0, 1, 2, 3, 4, 5]
            assert c3.state["best"]["p2t_round"] == 1 and Path(tmp3, "latest", "coordinator.json").exists()
            c4 = Coordinator(Fake("p2t"), Fake("t2p"), ids, tmp3)
            assert c4.run() == "done_patience" and c4.state["step"] == 18, "a finished run must not continue"
    print("dual coordinator selftest ok")


if __name__ == "__main__":
    selftest()
