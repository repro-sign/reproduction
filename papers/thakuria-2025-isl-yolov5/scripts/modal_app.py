"""Modal entry points for the thakuria-2025-isl-yolov5 reproduction (run only through modal_repro_sign.sh)."""

import datetime
import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
APP = modal.App("thakuria-2025-isl-yolov5")
DATA = modal.Volume.from_name("datasets", version=2)
CACHE = modal.Volume.from_name("huggingface-cache", version=2)
OUTPUT = modal.Volume.from_name("thakuria-2025-isl-yolov5-results", create_if_missing=True, version=2)
IMAGE = modal.Image.from_dockerfile(HERE.parent / "Dockerfile").add_local_dir(HERE, "/work")
DATASET = "/datasets/roboflow-mukes-isl-p4m49"

BUILD_CHECK = r"""
import hashlib, importlib.util, json, os, subprocess, sys
sys.path.insert(0, '/opt/yolov5')
import cv2, numpy, torch, torchvision, ultralytics
import train, val  # noqa: F401  (imports every module the recipe uses)
from ultralytics.utils.patches import torch_load
from utils.metrics import compute_ap
from ultralytics.utils import SETTINGS, USER_CONFIG_DIR
from ultralytics.utils.events import events
ap = compute_ap([0.0, 0.5, 1.0], [1.0, 1.0, 0.5])[0]  # exercises numpy's trapz path in the metric
ckpt = torch_load('/opt/weights/yolov5x.pt', map_location='cpu')
print(json.dumps({
    'python': sys.version, 'torch': torch.__version__, 'torch_cuda_build': torch.version.cuda,
    'torchvision': torchvision.__version__, 'numpy': numpy.__version__, 'opencv': cv2.__version__,
    'ultralytics': ultralytics.__version__,
    'yolov5_commit': subprocess.check_output(['git', '-C', '/opt/yolov5', 'rev-parse', 'HEAD'], text=True).strip(),
    'yolov5_worktree_clean': not subprocess.check_output(['git', '-C', '/opt/yolov5', 'status', '--porcelain'], text=True).strip(),
    'weights_sha256': hashlib.sha256(open('/opt/weights/yolov5x.pt', 'rb').read()).hexdigest(),
    'weights_depth_multiple': ckpt['model'].yaml.get('depth_multiple'), 'weights_nc': ckpt['model'].yaml.get('nc'),
    'compute_ap_smoke': float(ap),
    'autoinstall_env': {k: os.environ.get(k) for k in ('YOLO_AUTOINSTALL', 'YOLOv5_AUTOINSTALL')},
    'loggers_importable': {m: importlib.util.find_spec(m) is not None for m in ('wandb', 'comet_ml', 'clearml')},
    'ultralytics_sync_setting': SETTINGS['sync'],
    'ultralytics_events_enabled_flag': events.enabled,  # gate only; events() is called solely by ultralytics' own engine callbacks
    'sentry_sdk_importable': importlib.util.find_spec('sentry_sdk') is not None,
    'ultralytics_config_dir': str(USER_CONFIG_DIR),
}, indent=2))
"""


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def commit_until(done):
    """Commit the results volume every 10 minutes, so checkpoints survive a lost container and can be resumed."""
    while not done.wait(600):
        OUTPUT.commit()


def execute(run_id, command, timeout):
    """Run one command, keeping its console, environment and exit record under /outputs/<run_id>."""
    out = Path("/outputs") / run_id
    out.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    record = {"run_id": run_id, "command": command, "started_at_utc": utc(), "modal_app_id": APP.app_id,
              "modal_function_call_id": modal.current_function_call_id(), "modal_task_id": os.environ.get("MODAL_TASK_ID"),
              "hf_env": {k: os.environ.get(k) for k in ("HF_HOME", "HF_HUB_CACHE")},
              "sources_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path("/work").iterdir() if p.is_file()}}
    (out / "started.json").write_text(json.dumps(record, indent=2) + "\n")
    (out / "pip-freeze.txt").write_bytes(Path("/opt/pip-freeze.txt").read_bytes())
    OUTPUT.commit()
    clock, code, done = time.monotonic(), None, threading.Event()
    threading.Thread(target=commit_until, args=(done,), daemon=True).start()
    try:
        with (out / "console.log").open("w") as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, cwd="/opt/yolov5").returncode
    except subprocess.TimeoutExpired:
        code = 124
    finally:
        done.set()
        record.update(finished_at_utc=utc(), wall_seconds=round(time.monotonic() - clock, 1), exit_code=code)
        record["artifacts_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
        (out / "execution.json").write_text(json.dumps(record, indent=2) + "\n")
        OUTPUT.commit()
    print((out / "console.log").read_text()[-4000:])
    if code:
        raise RuntimeError(f"{run_id} exited {code}; see /outputs/{run_id}/console.log")
    return record


@APP.function(image=IMAGE, cpu=2, memory=8192, timeout=900, retries=0,
              volumes={"/cache/huggingface": CACHE, "/outputs": OUTPUT})
def build_check(run_id: str):
    return execute(run_id, ["python3", "-c", BUILD_CHECK], 600)


@APP.function(image=IMAGE, cpu=2, memory=4096, timeout=1800, retries=0,
              volumes={"/datasets": DATA, "/cache/huggingface": CACHE, "/outputs": OUTPUT})
def populate(run_id: str, archive_sha256: str):
    try:
        return execute(run_id, ["bash", "/work/data.sh", archive_sha256], 1500)
    finally:
        DATA.commit()  # the only writable use of Volume 'datasets'


@APP.function(image=IMAGE, cpu=8, memory=16384, timeout=3600, retries=0,
              volumes={"/datasets": DATA.read_only(), "/cache/huggingface": CACHE, "/outputs": OUTPUT})
def data_check(run_id: str):
    report = f"/outputs/{run_id}/data-check.json"
    return execute(run_id, ["python3", "/work/data_check.py", "--root", f"{DATASET}/v1", "--out", report], 3300)


GPU = dict(image=IMAGE, gpu="L40S", cpu=8, memory=32768, retries=0,
           volumes={"/datasets": DATA.read_only(), "/cache/huggingface": CACHE, "/outputs": OUTPUT})


@APP.function(timeout=3 * 3600, **GPU)
def preflight(run_id: str, wall_seconds: int):
    assert wall_seconds <= 3 * 3600 - 300
    return execute(run_id, ["python3", "/work/run.py", "preflight", "--out", f"/outputs/{run_id}"], wall_seconds)


@APP.function(timeout=24 * 3600, **GPU)
def train(run_id: str, seed: int, wall_seconds: int):
    assert wall_seconds <= 24 * 3600 - 300
    return execute(run_id, ["python3", "/work/run.py", "train", "--out", f"/outputs/{run_id}", "--seed", str(seed)], wall_seconds)


@APP.function(timeout=24 * 3600, **GPU)
def resume(run_id: str, last: str, wall_seconds: int):
    """Continue an interrupted training run; training files stay in the original run's directory."""
    assert wall_seconds <= 24 * 3600 - 300 and last.startswith("/outputs/") and last.endswith("/train/weights/last.pt")
    return execute(run_id, ["python3", "/work/run.py", "resume", "--last", last], wall_seconds)


@APP.function(timeout=2 * 3600, **GPU)
def evaluate(run_id: str, weights: str, wall_seconds: int):
    assert wall_seconds <= 2 * 3600 - 300
    return execute(run_id, ["python3", "/work/run.py", "evaluate", "--out", f"/outputs/{run_id}", "--weights", weights], wall_seconds)
