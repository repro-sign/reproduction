"""Training and evaluation steps, run inside the container by modal_app.py (cwd-independent; upstream runs in /opt/yolov5).

  run.py train     --out DIR --seed S [--epochs N]   train.py with the recorded recipe, then evaluate DIR/train/weights/best.pt
  run.py resume    --last DIR/train/weights/last.pt  train.py --resume (continues in the original DIR), then evaluate
  run.py evaluate  --out DIR --weights PT            val.py on test (primary) then valid (extra evidence), plus top-1
  run.py preflight --out DIR                         2 epochs, killed after epoch 1's checkpoints, resumed, evaluated

The only adaptation of the upstream recipe is DIR/data.yaml: the export's data.yaml with absolute split paths.
"""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

YOLOV5 = "/opt/yolov5"
DATASET = Path("/datasets/roboflow-mukes-isl-p4m49/v1")
WEIGHTS = "/opt/weights/yolov5x.pt"
SPLITS = {"test": "test", "val": "valid"}  # val.py --task -> dataset directory
ENV = {**os.environ, "TQDM_MININTERVAL": "60"}  # progress bars at most once a minute; display only


def data_yaml(out):
    path = out / "data.yaml"
    if not path.exists():
        src = yaml.safe_load((DATASET / "data.yaml").read_text())
        assert len(src["names"]) == src["nc"], "data.yaml names and nc disagree"
        path.write_text(yaml.safe_dump({"path": str(DATASET), "train": "train/images", "val": "valid/images",
                                        "test": "test/images", "nc": src["nc"], "names": src["names"]}, sort_keys=False))
    return str(path)


def train_cmd(out, seed, epochs):
    return [sys.executable, "train.py", "--weights", WEIGHTS, "--data", data_yaml(out),
            "--hyp", "data/hyps/hyp.scratch-low.yaml", "--epochs", str(epochs), "--batch-size", "16",
            "--imgsz", "640", "--optimizer", "SGD", "--seed", str(seed), "--project", str(out), "--name", "train"]


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=YOLOV5, env=ENV, check=True)


def hash_weights(weights_dir):
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(weights_dir.glob("*.pt"))]
    (weights_dir / "SHA256SUMS").write_text("".join(lines))
    print("".join(lines), end="", flush=True)


def gpu_monitor(out):
    query = "timestamp,name,driver_version,memory.used,memory.total,utilization.gpu"
    return subprocess.Popen(["nvidia-smi", f"--query-gpu={query}", "--format=csv", "-l", "15"],
                            stdout=(out / "gpu.csv").open("a"))


def evaluate(out, weights):
    for task, split in SPLITS.items():
        # val.py would write to <task>2/ if <task>/ existed, and top-1 must read only this call's predictions.
        assert not list(out.glob(f"{task}*")), f"stale {task} output in {out}; use a new run ID"
        run([sys.executable, "val.py", "--task", task, "--weights", weights, "--data", data_yaml(out),
             "--imgsz", "640", "--conf-thres", "0.001", "--iou-thres", "0.6",
             "--save-txt", "--save-conf", "--verbose", "--project", str(out), "--name", task])
        assert [p.name for p in out.glob(f"{task}*")] == [task], f"val.py wrote an unexpected folder in {out}"
        run([sys.executable, "/work/top1.py", "--images", str(DATASET / split / "images"),
             "--labels", str(DATASET / split / "labels"), "--preds", str(out / task / "labels"),
             "--out", str(out / f"top1-{task}.json")])


def preflight(out):
    weights = out / "train" / "weights"
    log = {"started": time.time()}
    proc = subprocess.Popen(train_cmd(out, seed=0, epochs=2), cwd=YOLOV5, env=ENV, start_new_session=True)
    while not (weights / "best.pt").exists():  # train.py saves last.pt, then best.pt, after each epoch
        assert proc.poll() is None, f"train.py exited {proc.returncode} before the first checkpoint"
        time.sleep(5)
    size = -1
    while size != (weights / "best.pt").stat().st_size:  # wait until the write has finished
        size = (weights / "best.pt").stat().st_size
        time.sleep(10)
    os.killpg(proc.pid, signal.SIGKILL)  # simulate a crash during epoch 2
    proc.wait()
    log["killed"] = time.time()
    sys.path.insert(0, YOLOV5)
    import torch

    log["last_pt_epoch_at_kill"] = torch.load(weights / "last.pt", map_location="cpu", weights_only=False)["epoch"]
    assert log["last_pt_epoch_at_kill"] == 0, log
    run([sys.executable, "train.py", "--resume", str(weights / "last.pt")])
    log["resumed_finished"] = time.time()
    log["results_csv_rows"] = len((out / "train" / "results.csv").read_text().splitlines()) - 1
    assert log["results_csv_rows"] == 2, log
    hash_weights(weights)
    evaluate(out, str(weights / "best.pt"))
    log["finished"] = time.time()
    (out / "preflight.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train", "resume", "evaluate", "preflight"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--last", type=Path)
    ap.add_argument("--weights")
    a = ap.parse_args()
    out = a.out or a.last.parents[2]  # resume: DIR from DIR/train/weights/last.pt
    monitor = gpu_monitor(out)
    try:
        if a.step == "train":
            run(train_cmd(out, a.seed, a.epochs))
            hash_weights(out / "train" / "weights")
            evaluate(out, str(out / "train" / "weights" / "best.pt"))
        elif a.step == "resume":
            run([sys.executable, "train.py", "--resume", str(a.last)])
            hash_weights(a.last.parent)
            evaluate(out, str(a.last.parent / "best.pt"))
        elif a.step == "evaluate":
            evaluate(out, a.weights)
        else:
            preflight(out)
    finally:
        monitor.terminate()
