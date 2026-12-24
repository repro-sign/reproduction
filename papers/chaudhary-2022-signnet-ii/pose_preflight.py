"""Pose-extraction preflight (gate pose-extraction-preflight) for papers/chaudhary-2022-signnet-ii.

OpenPose v1.7.0 (BODY_25 + hands, default settings) on 20 official PHOENIX-2014-T v3 PNG videos, then the pinned
gopeith pipeline_demo_01_json2h5.py and 3DposeEstimator/demo.py, both run unmodified. Writes only to Volume
chaudhary-2022-signnet-ii-results under /pose-preflight/attempt-$ATTEMPT/. Run only through the study wrapper,
one stage per app, so that each image is built and checked on CPU before any GPU function runs:

  W=.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh; P=papers/chaudhary-2022-signnet-ii/pose_preflight.py
  STAGE=build-openpose OPENPOSE_BASE=study timeout 3600 $W run $P
  STAGE=build-lift timeout 1200 $W run $P
  STAGE=run ATTEMPT=3 OPENPOSE_BASE=study timeout 2400 $W run $P

Full extraction (gate full-pose-extraction-compute): all 8,257 official v3 videos under /pose-full/, same code and settings.
The local entrypoint only spawns the driver function on Modal and exits; with --detach the app keeps running without
this machine. Relaunching the same command resumes: finished chunks and hash-verified videos are skipped.

  STAGE=full SMOKE=1 ATTEMPT=2 MAX_CHUNKS=1 OPENPOSE_BASE=cuda118 $W run --detach $P   # smoke, launch 1 of 2 (/pose-full-smoke-2/)
  STAGE=full SMOKE=1 ATTEMPT=2 OPENPOSE_BASE=cuda118 $W run --detach $P                # smoke, launch 2: resumes
  STAGE=full OPENPOSE_BASE=cuda118 $W run --detach $P                        # full run (/pose-full/)
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import modal

# Read locally only; the attempt number is passed to the remote functions as an argument.
STAGE = os.environ.get("STAGE", "run")  # build-openpose, build-lift, run or full
ATTEMPT = os.environ.get("ATTEMPT", "1")
SMOKE = os.environ.get("SMOKE") == "1"  # full stage only: 4 test videos in 2 chunks under /pose-full-smoke/
MAX_CHUNKS = int(os.environ["MAX_CHUNKS"]) if os.environ.get("MAX_CHUNKS") else None  # full stage only: stop after N new chunks
# "study": pinned study base image (CUDA 12). "cuda118": fallback when OpenPose v1.7.0 does not build there.
OPENPOSE_BASE = os.environ.get("OPENPOSE_BASE", "study")

STUDY_IMAGE = "ghcr.io/sign-language-processing/reproduction@sha256:305b6165d306192996358ca312d9a751fa409f43063a76dc7758880a8f905291"
CUDA118_IMAGE = "nvidia/cuda:11.8.0-cudnn8-devel-ubuntu20.04@sha256:28cb396884380adc15a4bda23e9654610cbc4e20a3292d7e7679a717db5f90d2"
TF115_IMAGE = "tensorflow/tensorflow:1.15.5-py3@sha256:181ff142e73ed8efe350f49288c7b0f5681fde66534a76d8de4fc75d4e30d571"
OPENPOSE_COMMIT = "8ca5c1d95a42340b323e9273654d1db98bec779c"  # tag v1.7.0
GOPEITH_COMMIT = "a312367087b5ebf01a435ef513db3fe80d8438a2"
WEIGHTS_REPO = "dylanholmes/openpose-caffemodels"
WEIGHTS_REVISION = "27bd88aaab3f549f2e7fa999807f3e94da7dd928"
WEIGHTS = {  # mirror file: (path under OpenPose's model folder, expected SHA-256)
    "body25.caffemodel": ("pose/body_25/pose_iter_584000.caffemodel", "44e3d7ebd8c8b62d4366d67127f1b562611a9e8fd0f4f3cdeeb4bb4a6ed12be6"),
    "hand.caffemodel": ("hand/pose_iter_102000.caffemodel", "f313aa5ef031ac91606e1a0383daa14be241a6e1a91c1155283dd28503c79c2d"),
}
PHOENIX = "/datasets/rwth-phoenix-2014-t/raw/PHOENIX-2014-T-release-v3/PHOENIX-2014-T"
FRAMES = f"{PHOENIX}/features/fullFrame-210x260px"
SPLIT_SIZES = {"train": 7096, "dev": 519, "test": 642}
# USD per hour of each container shape, from billing rates read 2026-12-17 (L4 0.74, CPU 0.0473/core, memory 0.008/GiB).
RATE_GPU = 0.74 + 4 * 0.0473 + 16 * 0.008  # openpose_chunk: L4, 4 cores, 16 GiB
RATE_LIFT = 4 * 0.0473 + 8 * 0.008  # lift_chunk: 4 cores, 8 GiB
RATE_DRIVER = 3 * (1 * 0.0473 + 2 * 0.008)  # drive: 1 core, 2 GiB; nonpreemptible costs 3x
# Spend the /pose-full/ ledger never saw: the 2 OpenPose calls Modal cancelled when it preempted the driver on 2026-12-18
# (2,281 s and 1,840 s, from its call history) and the preempted driver's own 2.08 h at the preemptible rate.
UNLEDGERED_GPU_HOURS = (2281 + 1840) / 3600
UNLEDGERED_USD = UNLEDGERED_GPU_HOURS * RATE_GPU + 2.08 * RATE_DRIVER / 3
# Full-run ceilings (coordinator decision of 2026-12-19: 65 GPU-hours, 85 USD), less the unledgered spend; smoke-test caps.
CEILINGS = {"full": {"gpu_hours": 65.0 - UNLEDGERED_GPU_HOURS, "usd": 85.0 - UNLEDGERED_USD, "wall_hours": 30.0},
            "smoke": {"gpu_hours": 0.5, "usd": 2.0, "wall_hours": 1.0}}
HF_ENV = {"HF_HOME": "/cache/huggingface", "HF_HUB_CACHE": "/cache/huggingface/hub"}

# Seed-0 uniform sample from the official v3 CSVs (10 train, 5 dev, 5 test), recorded before launch.
VIDEOS = [("train", v) for v in (
    "30May_2011_Monday_heute-3681", "13October_2009_Tuesday_tagesschau-1662", "28April_2010_Wednesday_heute-5187",
    "15December_2010_Wednesday_heute-6012", "02February_2011_Wednesday_tagesschau-7443", "09December_2011_Friday_tagesschau-8443",
    "19January_2011_Wednesday_heute-2678", "18January_2010_Monday_tagesschau-4025", "14June_2010_Monday_heute-1596",
    "28October_2010_Thursday_tagesschau-5930")] + [("dev", v) for v in (
    "24October_2009_Saturday_tagesschau-4284", "26March_2011_Saturday_tagesschau-5731", "03July_2009_Friday_tagesschau-2003",
    "17May_2010_Monday_tagesschau-8473", "30May_2011_Monday_heute-3677")] + [("test", v) for v in (
    "20November_2009_Friday_tagesschau-6562", "22November_2010_Monday_heute-283", "03February_2010_Wednesday_heute-2361",
    "12October_2009_Monday_tagesschau-548", "25November_2009_Wednesday_tagesschau-7666")]

if OPENPOSE_BASE == "study":
    openpose_base = modal.Image.from_registry(STUDY_IMAGE)
elif OPENPOSE_BASE == "cuda118":
    openpose_base = modal.Image.from_registry(CUDA118_IMAGE, add_python="3.11")
else:
    raise ValueError(f"OPENPOSE_BASE must be study or cuda118, not {OPENPOSE_BASE!r}")

openpose_image = (
    openpose_base.env({"DEBIAN_FRONTEND": "noninteractive", "TZ": "Etc/UTC"})
    .apt_install("git", "cmake", "build-essential", "libprotobuf-dev", "protobuf-compiler", "libgoogle-glog-dev",
                 "libgflags-dev", "libboost-all-dev", "libhdf5-dev", "libatlas-base-dev", "libopencv-dev",
                 "libleveldb-dev", "libsnappy-dev", "liblmdb-dev")
    .run_commands(
        "git clone https://github.com/CMU-Perceptual-Computing-Lab/openpose /opt/openpose",
        f"cd /opt/openpose && git checkout {OPENPOSE_COMMIT} && git submodule update --init --recursive",
        # Model downloads are off (official hosts unreachable); the builder has no GPU, so the architecture is
        # set manually to the L4's sm_89.
        "mkdir -p /opt/openpose/build && cd /opt/openpose/build && cmake .. -DBUILD_PYTHON=OFF"
        " -DDOWNLOAD_BODY_25_MODEL=OFF -DDOWNLOAD_BODY_COCO_MODEL=OFF -DDOWNLOAD_BODY_MPI_MODEL=OFF"
        " -DDOWNLOAD_FACE_MODEL=OFF -DDOWNLOAD_HAND_MODEL=OFF -DCUDA_ARCH=Manual -DCUDA_ARCH_BIN=89 -DCUDA_ARCH_PTX="
        " && make -j$(nproc)",
    )
    .pip_install("huggingface_hub==0.27.1")
    .env(HF_ENV)
)

lift_image = (
    # from_dockerfile runs the Dockerfile before Modal adds Python (from_registry does it the other way round);
    # the Dockerfile removes the TF image's /usr/local/bin/python link, which broke attempts 1 and 2.
    # gopeith is always called as /usr/bin/python3, so the link is not needed.
    modal.Image.from_dockerfile(Path(__file__).with_name("pose_lift.Dockerfile"), add_python="3.11")
    .apt_install("git")
    .run_commands(
        f"git clone https://github.com/gopeith/SignLanguageProcessing /opt/gopeith && cd /opt/gopeith && git checkout {GOPEITH_COMMIT}",
        # gopeith runs under the image's own Python 3.6 with TensorFlow 1.15; fail the build early if that is missing.
        "/usr/bin/python3 -c 'import sys, tensorflow, h5py, numpy; print(sys.version, tensorflow.__version__, h5py.__version__, numpy.__version__)'",
    )
    .pip_install("numpy==1.26.4", "h5py==3.11.0")
    .env(HF_ENV)
)

app = modal.App("chaudhary-2022-signnet-ii-pose-preflight")
datasets = modal.Volume.from_name("datasets").with_mount_options(read_only=True)
hf_cache = modal.Volume.from_name("huggingface-cache")
results = modal.Volume.from_name("chaudhary-2022-signnet-ii-results")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def output_dir(attempt):
    return Path(f"/results/pose-preflight/attempt-{attempt}")


def registered(stage, **options):
    """app.function, applied locally only for the function's own stage (so only its image is built); always in containers."""
    return lambda f: app.function(**options)(f) if not modal.is_local() or STAGE == stage else f


def video_done(OUT, video):
    """True when this video's JSON output exists and matches its recorded hashes (resume check)."""
    marker = OUT / "json" / f"{video}.done.json"
    if not marker.exists():
        return False
    done = json.loads(marker.read_text())
    return all((OUT / "json" / video / name).exists() and sha256(OUT / "json" / video / name) == digest
               for name, digest in done["json_sha256"].items())


@registered("build-openpose", image=openpose_image, cpu=2, memory=4096, timeout=600, volumes={"/cache/huggingface": hf_cache})
def check_openpose_image():
    binary = "/opt/openpose/build/examples/openpose/openpose.bin"
    ldd = subprocess.run(["ldd", binary], capture_output=True, text=True).stdout
    return {"binary_exists": Path(binary).exists(), "missing_libraries": [l.strip() for l in ldd.splitlines() if "not found" in l],
            "nvcc": subprocess.run("nvcc --version | tail -1", shell=True, capture_output=True, text=True).stdout.strip(),
            "cudnn": subprocess.run("ls /usr/lib/x86_64-linux-gnu/libcudnn.so.* /usr/local/cuda/lib64/libcudnn.so.* 2>/dev/null",
                                    shell=True, capture_output=True, text=True).stdout.split(),
            "image_id": os.environ.get("MODAL_IMAGE_ID")}


@registered("build-lift", image=lift_image, cpu=2, memory=4096, timeout=600, volumes={"/cache/huggingface": hf_cache})
def check_lift_image():
    py36 = subprocess.run(["/usr/bin/python3", "-c", "import sys, tensorflow, h5py, numpy; "
                           "print(sys.version.split()[0], tensorflow.__version__, h5py.__version__, numpy.__version__)"],
                          capture_output=True, text=True)
    return {"python36_check_exit": py36.returncode, "python36_versions": py36.stdout.strip(), "stderr_tail": py36.stderr[-500:],
            "gopeith_files": sorted(p.name for p in Path("/opt/gopeith/3DposeEstimator").glob("*.py")),
            "image_id": os.environ.get("MODAL_IMAGE_ID")}


@registered("run", image=openpose_image, gpu="L4", cpu=4, memory=16384, timeout=900,
              volumes={"/datasets": datasets, "/cache/huggingface": hf_cache, "/results": results})
def openpose(videos, attempt):
    return run_openpose(videos, output_dir(attempt))


@registered("full", image=openpose_image, gpu="L4", cpu=4, memory=16384, timeout=3600, max_containers=2,
              volumes={"/datasets": datasets, "/cache/huggingface": hf_cache, "/results": results})
def openpose_chunk(videos, rel, chunk):
    started = time.time()
    stats = run_openpose(videos, Path("/results") / rel)
    stats.update({"chunk": chunk, "function_seconds": round(time.time() - started, 1), "finished_at_utc": utc_now()})
    write_and_commit(Path("/results") / rel / "calls" / f"openpose-chunk-{chunk:03d}-{int(started)}.json", stats)
    return stats


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_and_commit(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))
    results.commit()


def run_openpose(videos, OUT):
    from huggingface_hub import hf_hub_download

    results.reload()
    work = Path(tempfile.mkdtemp())  # per call: Modal may reuse a warm container for the next call (attempt 4)
    models = work / "models"
    for sub in ("pose/body_25", "hand"):
        (models / sub).mkdir(parents=True, exist_ok=True)
        os.symlink(f"/opt/openpose/models/{sub}/pose_deploy.prototxt", models / sub / "pose_deploy.prototxt")
    for name, (dest, expected) in WEIGHTS.items():
        path = hf_hub_download(WEIGHTS_REPO, name, revision=WEIGHTS_REVISION)
        if sha256(path) != expected:
            raise RuntimeError(f"{name}: SHA-256 differs from the pinned mirror value")
        os.symlink(path, models / dest)

    todo = [(split, video) for split, video in videos if not video_done(OUT, video)]
    stats = {"requested": len(videos), "skipped_verified": len(videos) - len(todo), "processed": len(todo)}
    if not todo:
        return stats

    # OpenPose reads one folder; name the links video_NNNNNN.png so the JSON names match gopeith's json2h5 pattern.
    inputs, output = work / "in", work / "json"
    inputs.mkdir()
    png_counts = {}
    for split, video in todo:
        manifest = []
        pngs = sorted(Path(FRAMES, split, video).glob("images*.png"))
        for png in pngs:
            number = int(re.fullmatch(r"images(\d+)\.png", png.name).group(1))
            os.symlink(png, inputs / f"{video}_{number:06d}.png")
            manifest.append(f"{split}/{video}/{png.name} {sha256(png)}")
        png_counts[video] = len(pngs)
        (OUT / "png-manifests").mkdir(parents=True, exist_ok=True)
        (OUT / "png-manifests" / f"{video}.txt").write_text("\n".join(manifest) + "\n")

    peak = {"mib": 0}
    stop = threading.Event()

    def poll_gpu_memory():
        while not stop.is_set():
            used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.strip()
            if used:
                peak["mib"] = max(peak["mib"], int(used.splitlines()[0]))
            time.sleep(0.5)

    poller = threading.Thread(target=poll_gpu_memory, daemon=True)
    poller.start()
    started = time.time()
    run = subprocess.run(
        ["/opt/openpose/build/examples/openpose/openpose.bin", "--image_dir", str(inputs), "--write_json", str(output),
         "--display", "0", "--render_pose", "0", "--hand", "--model_folder", f"{models}/", "--num_gpu", "1"],
        capture_output=True, text=True)
    finished = time.time()
    stop.set()
    poller.join()
    if run.returncode != 0:
        raise RuntimeError(f"openpose.bin exited {run.returncode}: {run.stderr[-2000:]}")

    jsons = sorted(output.glob("*_keypoints.json"))
    frames = sum(png_counts.values())
    if len(jsons) != frames:
        raise RuntimeError(f"{len(jsons)} JSON files for {frames} frames")
    mtimes = sorted(p.stat().st_mtime for p in jsons)
    for split, video in todo:
        target = OUT / "json" / video
        target.mkdir(parents=True, exist_ok=True)
        digests = {}
        for path in output.glob(f"{video}_[0-9]*_keypoints.json"):
            shutil.copy2(path, target / path.name)
            digests[path.name] = sha256(target / path.name)
        (OUT / "json" / f"{video}.done.json").write_text(json.dumps(
            {"split": split, "png_count": png_counts[video], "json_sha256": digests}, indent=1))
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    results.commit()
    stats.update({
        "frames": frames,
        "wall_seconds": round(finished - started, 2),
        "startup_seconds": round(mtimes[0] - started, 2),
        "fps_overall": round(frames / (finished - started), 2),
        "fps_steady": round((frames - 1) / (mtimes[-1] - mtimes[0]), 2),
        "peak_gpu_memory_mib": peak["mib"],
        "gpu": gpu,
        "image_id": os.environ.get("MODAL_IMAGE_ID"),
        "openpose_stdout_tail": run.stdout[-1500:],
    })
    return stats


@registered("run", image=lift_image, cpu=4, memory=8192, timeout=1800,
              volumes={"/cache/huggingface": hf_cache, "/results": results})
def lift(videos, attempt):
    return run_lift(videos, output_dir(attempt))


@registered("full", image=lift_image, cpu=4, memory=8192, timeout=3600, max_containers=8,
              volumes={"/cache/huggingface": hf_cache, "/results": results})
def lift_chunk(videos, rel, chunk):
    started = time.time()
    out = run_lift(videos, Path("/results") / rel)
    out.update({"chunk": chunk, "function_seconds": round(time.time() - started, 1), "finished_at_utc": utc_now()})
    write_and_commit(Path("/results") / rel / "calls" / f"lift-chunk-{chunk:03d}-{int(started)}.json", out)
    return out


def run_lift(videos, OUT):
    import h5py
    import numpy

    results.reload()
    per_video = {}
    for split, video in videos:
        marker = OUT / "lifted" / f"{video}.done.json"  # resume: reuse a video whose skeleton still matches its hash
        if marker.exists():
            stats = json.loads(marker.read_text())
            if (OUT / "lifted" / video / "skeleton-3d.txt").exists() and sha256(OUT / "lifted" / video / "skeleton-3d.txt") == stats["skeleton_sha256"]:
                per_video[video] = {**stats, "resumed": True}
                continue
        done = json.loads((OUT / "json" / f"{video}.done.json").read_text())
        work = Path(tempfile.mkdtemp())
        # Unmodified gopeith step 1: packs data/demo/keypoints/json/<video>/*.json into keypoints-01-raw.h5.
        wacv = work / "wacv2020"
        shutil.copytree("/opt/gopeith/wacv2020", wacv)
        shutil.copytree(OUT / "json" / video, wacv / "data/demo/keypoints/json" / video)
        started = time.time()
        subprocess.run(["/usr/bin/python3", "pipeline_demo_01_json2h5.py"], cwd=wacv, check=True, capture_output=True)
        with h5py.File(wacv / "data/demo/keypoints/keypoints-01-raw.h5", "r") as handle:
            raw = numpy.asarray(handle[video])
        # Unmodified 3DposeEstimator demo: it reads data/demo-sequence.h5 under key "20161025_pocasi".
        lifter = work / "3DposeEstimator"
        shutil.copytree("/opt/gopeith/3DposeEstimator", lifter)
        with h5py.File(lifter / "data/demo-sequence.h5", "w") as handle:
            handle.create_dataset("20161025_pocasi", data=raw, dtype="float32")
        log = subprocess.run(["/usr/bin/python3", "demo.py"], cwd=lifter, check=True, capture_output=True, text=True)
        seconds = time.time() - started
        pruned = numpy.loadtxt(lifter / "data/demo2.txt", ndmin=2)  # x, y, w per point after prune
        lifted = numpy.loadtxt(lifter / "data/demo5.txt", ndmin=2)  # x, y, z per point, 150 values per frame
        conf = raw[:, 2::3]
        target = OUT / "lifted" / video
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(lifter / "data/demo-sequence.h5", target / "keypoints-2d.h5")
        shutil.copy2(lifter / "data/demo5.txt", target / "skeleton-3d.txt")
        per_video[video] = {
            "split": split,
            "png_frames": done["png_count"],
            "kept_by_json2h5": int(raw.shape[0]),
            "dropped_by_json2h5": done["png_count"] - int(raw.shape[0]),
            "zeroed_by_prune": int((pruned[:, 2::3].sum(axis=1) == 0).sum()),
            "left_hand_missing": int((conf[:, 8:29].sum(axis=1) == 0).sum()),
            "right_hand_missing": int((conf[:, 29:50].sum(axis=1) == 0).sum()),
            "both_hands_missing": int(((conf[:, 8:29].sum(axis=1) == 0) & (conf[:, 29:50].sum(axis=1) == 0)).sum()),
            "lifted_shape": list(lifted.shape),
            "lifted_finite": bool(numpy.isfinite(lifted).all()),
            "seconds": round(seconds, 2),
            "final_loss_line": log.stdout.strip().splitlines()[-1] if log.stdout.strip() else "",
            "skeleton_sha256": sha256(target / "skeleton-3d.txt"),
        }
        marker.write_text(json.dumps(per_video[video], indent=1))
    freeze = subprocess.run(["/usr/bin/python3", "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    if not (OUT / "lift-python36-freeze.txt").exists():  # identical in every lift container
        (OUT / "lift-python36-freeze.txt").write_text(freeze)
    results.commit()
    return {"per_video": per_video, "image_id": os.environ.get("MODAL_IMAGE_ID"),
            "python36_freeze_sha256": hashlib.sha256(freeze.encode()).hexdigest()}


def spend(ledger):
    """GPU-hours and USD so far: every call's driver-measured duration (cold start and failed calls included) at its container rate."""
    secs = {kind: sum(r["seconds"] for r in ledger if r["kind"] == kind) for kind in ("openpose", "lift", "driver")}
    gpu_hours = secs["openpose"] / 3600
    usd = gpu_hours * RATE_GPU + secs["lift"] / 3600 * RATE_LIFT + secs["driver"] / 3600 * RATE_DRIVER
    return gpu_hours, usd


LIMIT_REASON = "less than 2 h left in this driver call (24 h Modal limit); continuing in a new call"


def budget_stop(ledger, in_flight, ceilings, wall_hours, frames_done, frames_total, chunks_done, next_frames):
    """Reason to stop dispatching OpenPose chunks, or None. Pure, so it is tested locally (see self_test)."""
    gpu_hours, usd = spend(ledger)
    # Seconds per frame: the slowest measured chunk, else 5.0 frames/s (attempt 5 measured 5.7); plus 0.1 h startup.
    rates = [r["seconds"] / r["frames"] for r in ledger if r["kind"] == "openpose" and r.get("frames")]
    next_chunk = (max(rates) if rates else 1 / 5.0) * next_frames / 3600 + 0.1
    lift_per_gpu_hour = 0.3  # lifting USD per OpenPose GPU-hour, from attempt 5 (8.4 USD / 46.1 h, rounded up)
    if gpu_hours + (in_flight + 1) * next_chunk > ceilings["gpu_hours"]:
        return f"next chunk could exceed {ceilings['gpu_hours']} GPU-hours ({gpu_hours:.2f} used, {in_flight} in flight)"
    if usd + (in_flight + 1) * next_chunk * (RATE_GPU + lift_per_gpu_hour) > ceilings["usd"]:
        return f"next chunk could exceed {ceilings['usd']} USD ({usd:.2f} used)"
    if wall_hours + next_chunk > ceilings["wall_hours"]:
        return f"next chunk could exceed {ceilings['wall_hours']} h wall time ({wall_hours:.2f} h elapsed)"
    if chunks_done >= 10 and frames_done:
        projected_gpu = gpu_hours / frames_done * frames_total
        projected_usd = projected_gpu * (RATE_GPU + lift_per_gpu_hour)
        if projected_gpu > ceilings["gpu_hours"] or projected_usd > ceilings["usd"]:
            return f"projection after {chunks_done} chunks: {projected_gpu:.1f} GPU-hours, {projected_usd:.1f} USD exceeds the ceilings"
    return None


def self_test():
    c, s = CEILINGS["full"], CEILINGS["smoke"]
    assert budget_stop([], 0, c, 0, 0, 947756, 0, 5740) is None
    assert budget_stop([], 1, s, 0, 0, 202, 0, 101) is None  # smoke: two ~100-frame chunks fit in 0.5 GPU-h (launch 1 bug)
    assert "GPU-hours" in budget_stop([{"kind": "openpose", "seconds": 63.5 * 3600, "frames": 5740}], 0, c, 1, 5740, 947756, 1, 5740)
    many = [{"kind": "openpose", "seconds": 1020, "frames": 5740}] * 218  # 61.8 GPU-h: allowed under 65, refused under the old 55
    assert budget_stop(many, 1, c, 20, 218 * 5740, 947756, 218, 5740) is None
    assert "wall time" in budget_stop([{"kind": "openpose", "seconds": 1800, "frames": 5740}], 0, c, 29.8, 5740, 947756, 1, 5740)
    slow = [{"kind": "openpose", "seconds": 1800, "frames": 5000}] * 10  # 5 GPU-h for 50,000 frames projects to about 95 GPU-h
    assert "projection" in budget_stop(slow, 0, c, 5, 50000, 947756, 10, 5740)
    fast = [{"kind": "openpose", "seconds": 1020, "frames": 5740}] * 10  # about 17 min per 5,740-frame chunk, as measured
    assert budget_stop(fast, 1, c, 3, 57400, 947756, 10, 5740) is None


# nonpreemptible: a preempted driver is restarted, but Modal cancels its in-flight chunk calls (2026-12-18, ~1.1 GPU-h lost).
# timeout is Modal's 24 h maximum; the driver stops dispatching 2 h before it and continues itself in a new call.
@registered("full", image=lift_image, cpu=1, memory=2048, timeout=86400, nonpreemptible=True,
              volumes={"/datasets": datasets, "/results": results})
def drive(rel, smoke, max_chunks, ceilings, launch_note):
    """Runs on Modal: dispatches chunks, enforces the ceilings, and keeps every log and result on the results volume."""
    started = time.time()
    out = Path("/results") / rel
    results.reload()
    launch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = out / "logs" / f"driver-{launch}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(message):
        line = f"{utc_now()} {message}"
        print(line, flush=True)
        with open(log_path, "a") as handle:
            handle.write(line + "\n")

    def ledger_add(record):
        with open(out / "ledger.jsonl", "a") as handle:
            handle.write(json.dumps(record) + "\n")

    def checkpoint():
        results.commit()

    videos = []
    for split in ("train", "dev", "test"):
        rows = (Path(PHOENIX) / "annotations/manual" / f"PHOENIX-2014-T.{split}.corpus.csv").read_text().splitlines()[1:]
        names = sorted(row.split("|")[0] for row in rows if row.strip())
        assert len(names) == SPLIT_SIZES[split], (split, len(names))
        videos += [(split, name) for name in names]
    if smoke:
        videos = [v for v in videos if v[0] == "test"][:4]
    size = 2 if smoke else 50
    chunks = [videos[i:i + size] for i in range(0, len(videos), size)]
    frame_counts = {video: len(os.listdir(Path(FRAMES) / split / video)) for split, video in videos}
    frames_total = sum(frame_counts.values())

    state_path = out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "first_launch_utc": utc_now(), "first_launch_epoch": started, "ceilings": ceilings, "videos": len(videos),
        "chunks": len(chunks), "frames_total": frames_total, "launches": []}
    state["launches"].append({"launch": launch, "started_utc": utc_now(), "note": launch_note})
    state_path.write_text(json.dumps(state, indent=1))
    ledger = [json.loads(l) for l in (out / "ledger.jsonl").read_text().splitlines()] if (out / "ledger.jsonl").exists() else []
    log(f"launch {launch}: {len(videos)} videos, {len(chunks)} chunks, {frames_total} frames, ceilings {ceilings}, "
        f"{len(ledger)} earlier ledger records, max_chunks {max_chunks}")
    checkpoint()

    chunk_file = lambda i: out / "chunks" / f"chunk-{i:03d}.json"
    queue = [i for i in range(len(chunks)) if not chunk_file(i).exists()]
    log(f"{len(chunks) - len(queue)} chunks already finished; {len(queue)} to do")
    if max_chunks is not None:
        queue = queue[:max_chunks]

    def timed(kind, fn, i):
        t0 = time.time()
        try:
            return {"kind": kind, "chunk": i, "ok": True, "result": fn.remote(chunks[i], rel, i), "start": t0, "seconds": time.time() - t0}
        except Exception as error:  # recorded in the ledger; the chunk is retried once in this launch
            return {"kind": kind, "chunk": i, "ok": False, "error": repr(error)[:2000], "start": t0, "seconds": time.time() - t0}

    gpu_pool, lift_pool = ThreadPoolExecutor(2), ThreadPoolExecutor(8)
    pending, failures, stop_reason, opened = {}, {}, None, {}
    while True:
        frames_done = sum(r.get("frames", 0) for r in ledger if r["kind"] == "openpose" and r["ok"])
        chunks_done = len([r for r in ledger if r["kind"] == "openpose" and r["ok"]])
        gpu_in_flight = sum(1 for kind in pending.values() if kind[0] == "openpose")
        driver_record = {"kind": "driver", "seconds": time.time() - started}
        while queue and stop_reason is None and gpu_in_flight < 2:
            wall_hours = (time.time() - ceilings.get("clock_epoch", state["first_launch_epoch"])) / 3600
            next_frames = sum(frame_counts[video] for _, video in chunks[queue[0]])
            stop_reason = budget_stop(ledger + [driver_record], gpu_in_flight, ceilings, wall_hours, frames_done, frames_total, chunks_done, next_frames)
            if stop_reason is None and time.time() - started > 86400 - 2 * 3600:
                stop_reason = LIMIT_REASON
            if stop_reason:
                log(f"STOP dispatching: {stop_reason}")
                break
            i = queue.pop(0)
            pending[gpu_pool.submit(timed, "openpose", openpose_chunk, i)] = ("openpose", i)
            opened[i] = time.time()
            gpu_in_flight += 1
            log(f"chunk {i}: OpenPose dispatched ({len(chunks[i])} videos)")
        if not pending:
            break
        finished, _ = wait(list(pending), return_when=FIRST_COMPLETED)
        for future in finished:
            kind, i = pending.pop(future)
            record = future.result()
            result = record.pop("result", None)
            if kind == "openpose" and record["ok"]:
                record.update({"frames": result.get("frames", 0), "skipped_verified": result["skipped_verified"]})
            ledger.append(record)
            ledger_add(record)
            if not record["ok"]:
                failures[(kind, i)] = failures.get((kind, i), 0) + 1
                log(f"chunk {i}: {kind} FAILED after {record['seconds']:.0f} s (failure {failures[(kind, i)]}): {record['error'][:300]}")
                if failures[(kind, i)] == 1:  # one retry per step and chunk in this launch
                    if kind == "openpose" and stop_reason is None:
                        queue.append(i)
                    elif kind == "lift":  # cheap and finishes the chunk, so retried even after a stop
                        pending[lift_pool.submit(timed, "lift", lift_chunk, i)] = ("lift", i)
            elif kind == "openpose":
                log(f"chunk {i}: OpenPose done in {record['seconds']:.0f} s, {record['frames']} frames; lifting dispatched")
                pending[lift_pool.submit(timed, "lift", lift_chunk, i)] = ("lift", i)
            else:
                chunk_file(i).parent.mkdir(parents=True, exist_ok=True)
                chunk_file(i).write_text(json.dumps({"chunk": i, "videos": chunks[i], "lift": result,
                                                     "lift_seconds": record["seconds"], "finished_utc": utc_now()}, indent=1))
                gpu_hours, usd = spend(ledger + [{"kind": "driver", "seconds": time.time() - started}])
                log(f"chunk {i}: lifting done in {record['seconds']:.0f} s; spend so far {gpu_hours:.2f} GPU-hours, {usd:.2f} USD")
        checkpoint()

    ledger_add({"kind": "driver", "launch": launch, "ok": True, "start": started, "seconds": time.time() - started})
    ledger.append({"kind": "driver", "seconds": time.time() - started})
    gpu_hours, usd = spend(ledger)
    remaining = [i for i in range(len(chunks)) if not chunk_file(i).exists()]
    summary = {"launch": launch, "finished_utc": utc_now(), "stop_reason": stop_reason, "chunks_total": len(chunks),
               "chunks_finished": len(chunks) - len(remaining), "chunks_remaining": remaining[:50], "failed_twice": [f"{kind} {i}" for (kind, i), n in failures.items() if n >= 2],
               "gpu_hours_upper_bound": round(gpu_hours, 3), "usd_estimate": round(usd, 2), "wall_hours_since_first_launch": round((time.time() - state["first_launch_epoch"]) / 3600, 2),
               "wall_hours_since_clock_start": round((time.time() - ceilings.get("clock_epoch", state["first_launch_epoch"])) / 3600, 2)}
    (out / "summaries").mkdir(parents=True, exist_ok=True)
    (out / "summaries" / f"summary-{launch}.json").write_text(json.dumps(summary, indent=1))
    log("SUMMARY " + json.dumps(summary))
    if stop_reason == LIMIT_REASON and remaining:  # all in-flight work has finished, so the next call cannot overlap this one
        log(f"CONTINUING in function call {drive.spawn(rel, smoke, max_chunks, ceilings, 'continuation after the 24 h limit').object_id}")
    checkpoint()
    return summary


@app.local_entrypoint()
def main():
    if STAGE == "build-openpose":
        print("BUILD_CHECK " + json.dumps({"openpose_base": OPENPOSE_BASE, **check_openpose_image.remote()}))
    elif STAGE == "build-lift":
        print("BUILD_CHECK " + json.dumps(check_lift_image.remote()))
    elif STAGE == "run":
        first = openpose.remote(VIDEOS[:10], ATTEMPT)
        print("OPENPOSE_FIRST10 " + json.dumps(first), flush=True)  # print each result at once, so a later failure keeps it
        second = openpose.remote(VIDEOS, ATTEMPT)  # resume check: the first 10 must be skipped after hash verification
        print("OPENPOSE_ALL20 " + json.dumps(second), flush=True)
        lifted = lift.remote(VIDEOS, ATTEMPT)
        summary = {"attempt": ATTEMPT, "openpose_base": OPENPOSE_BASE, "openpose_first10": first,
                   "openpose_all20_resume": second, "lift": lifted}
        print("PREFLIGHT_SUMMARY " + json.dumps(summary))
    elif STAGE == "full":
        self_test()
        rel = f"pose-full-smoke-{ATTEMPT}" if SMOKE else "pose-full"  # each smoke attempt starts from an empty folder
        # The wall-time clock starts at this launch; Modal's restarts and the driver's continuations reuse these arguments.
        ceilings = {**CEILINGS["smoke" if SMOKE else "full"], "clock_epoch": time.time()}
        call = drive.spawn(rel, SMOKE, MAX_CHUNKS, ceilings, f"max_chunks={MAX_CHUNKS}")
        # With `modal run --detach` the app keeps running after this returns; logs and results are on the volume.
        print(f"SPAWNED drive function call {call.object_id} for /{rel}/ at {utc_now()}", flush=True)
    else:
        raise ValueError(f"STAGE must be build-openpose, build-lift, run or full, not {STAGE!r}")
