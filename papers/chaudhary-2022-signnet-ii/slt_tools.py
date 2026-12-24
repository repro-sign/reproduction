"""Container-side helpers for the P2T stages, run with the slt image's Python 3.7 (torch 1.4).

  prep     builds neccam/slt dataset files from the lifted 3D skeletons of the full pose extraction
  config   writes the pinned configs/sign.yaml with the recorded overrides (each existing key must exist)
  compare  compares two resume-test runs against the tolerances declared in reproduction.json
           (experiments[0].run_contracts.resume_test); --scope params compares only the sample IDs per update,
           the update count, model parameters and Adam moments (patched control against unpatched slt)
"""
import argparse
import csv
import glob
import gzip
import hashlib
import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import torch
import yaml

SPLITS = {"train": 7096, "dev": 519, "test": 642}
SKELETON_MANIFEST_SHA256 = "51c59e442b1b6ad9fb128a749aa7b74664e90f7fb326a433ff25c6488c00785e"  # artifact pose-full-extraction-outputs
MAX_ABS, MAX_REL_L2 = 1e-5, 1e-6  # declared 2026-12-20 before any run; never loosened after a result


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_skeleton(job):
    name, path, expected = job
    actual = sha256(path)
    assert actual == expected, (name, actual, expected)
    array = np.loadtxt(path, dtype=np.float32, ndmin=2)
    assert array.shape[1] == 150 and np.isfinite(array).all(), (name, array.shape)
    return name, array


def prep(args):
    manifest_path = os.path.join(args.out, "manifest.json")
    if os.path.isfile(manifest_path):  # idempotent: keep existing files when every hash still matches
        done = json.load(open(manifest_path))
        if all(os.path.isfile(os.path.join(args.out, m["file"])) and sha256(os.path.join(args.out, m["file"])) == m["sha256"]
               for m in done["splits"].values()) and len(done["splits"]) == len(SPLITS):
            print(json.dumps({"reused": done}), flush=True)
            return
    expected = {}
    for path in glob.glob(os.path.join(args.chunks, "chunk-*.json")):
        for video, row in json.load(open(path))["lift"]["per_video"].items():
            expected[video] = row["skeleton_sha256"]
    assert len(expected) == sum(SPLITS.values()), len(expected)
    os.makedirs(args.out, exist_ok=True)
    skeleton_manifest = hashlib.sha256("".join("{} {}\n".format(v, expected[v]) for v in sorted(expected)).encode()).hexdigest()
    assert skeleton_manifest == SKELETON_MANIFEST_SHA256, skeleton_manifest
    manifest = {"inputs": {"skeleton_manifest_sha256": skeleton_manifest}, "splits": {}}
    for split, count in SPLITS.items():
        csv_path = os.path.join(args.csv, "PHOENIX-2014-T.{}.corpus.csv".format(split))
        rows = sorted(csv.DictReader(open(csv_path, encoding="utf-8"), delimiter="|"), key=lambda r: r["name"])
        assert len(rows) == count, (split, len(rows))
        jobs = [(r["name"], os.path.join(args.lifted, r["name"], "skeleton-3d.txt"), expected[r["name"]]) for r in rows]
        with Pool(args.workers) as pool:
            arrays = dict(pool.map(load_skeleton, jobs, chunksize=16))
        samples = [{"name": "{}/{}".format(split, r["name"]), "signer": r["speaker"], "gloss": r["orth"],
                    "text": r["translation"], "sign": torch.from_numpy(arrays[r["name"]])} for r in rows]
        out = os.path.join(args.out, "phoenix14t.pose.{}".format(split))
        with gzip.open(out + ".tmp", "wb") as handle:
            pickle.dump(samples, handle)
        os.replace(out + ".tmp", out)
        manifest["splits"][split] = {"file": os.path.basename(out), "sha256": sha256(out), "bytes": os.path.getsize(out),
                                     "sentences": len(samples), "frames": int(sum(a.shape[0] for a in arrays.values())),
                                     "csv_sha256": sha256(csv_path)}
        print(json.dumps({split: manifest["splits"][split]}), flush=True)
    with open(manifest_path, "w") as handle:
        json.dump(manifest, handle, indent=1)


NEW_KEYS = {"training.latest_ckpt_every", "training.stop_after_steps", "training.batch_log_file"}  # added by patches/01-slt-resume-state.patch


def config(args):
    cfg = yaml.safe_load(open(args.base))
    for dotted, value in json.loads(args.overrides).items():
        *parents, key = dotted.split(".")
        node = cfg
        for part in parents:
            node = node[part]
        assert key in node or dotted in NEW_KEYS, dotted
        node[key] = value
    with open(args.out, "w") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
    print(json.dumps({"config": args.out, "sha256": sha256(args.out)}), flush=True)


def close(a, b):
    """(passes, max_abs, rel_l2) for two tensors under the declared tolerances."""
    a, b = a.double(), b.double()
    max_abs = float((a - b).abs().max()) if a.numel() else 0.0
    norm = float(b.norm())
    rel = float((a - b).norm()) / norm if norm else (0.0 if max_abs == 0 else float("inf"))
    return max_abs <= MAX_ABS and rel <= MAX_REL_L2, max_abs, rel


def compare(args):
    a = torch.load(os.path.join(args.a, "latest.ckpt"), map_location="cpu")
    b = torch.load(os.path.join(args.b, "latest.ckpt"), map_location="cpu")
    # "exact" holds the declared criteria; "info" is reported but does not decide the result
    report = {"label": args.label, "tolerances": {"max_abs": MAX_ABS, "max_rel_l2": MAX_REL_L2}, "exact": {}, "info": {}, "float": {}}
    report["exact"]["steps"] = a["steps"] == b["steps"]
    if args.scope == "full":
        report["exact"]["epoch_no"] = a["epoch_no"] == b["epoch_no"]
        for key in ("total_txt_tokens", "best_ckpt_iteration", "best_ckpt_score", "last_best_lr", "stop"):
            report["info"][key] = a[key] == b[key]
    if args.scope == "full":
        # not "iterations": torchtext 0.5 resets it in init_epoch and slt never reads it
        report["exact"]["iterator_state"] = (
            a["iterator_state"]["iterations_this_epoch"] == b["iterator_state"]["iterations_this_epoch"]
            and a["iterator_state"]["random_state_this_epoch"] == b["iterator_state"]["random_state_this_epoch"])
        report["exact"]["scheduler_state"] = a["scheduler_state"] == b["scheduler_state"]
    # PyTorch 1.4 keys Adam state by id(param), which differs between processes: pair tensors by parameter order
    groups = [[{k: v for k, v in g.items() if k != "params"} for g in x["optimizer_state"]["param_groups"]] for x in (a, b)]
    report["info"]["optimizer_param_groups"] = groups[0] == groups[1]
    order = [[p for g in x["optimizer_state"]["param_groups"] for p in g["params"]] for x in (a, b)]
    report["exact"]["optimizer_state_layout"] = len(order[0]) == len(order[1]) and all(
        (pa in a["optimizer_state"]["state"]) == (pb in b["optimizer_state"]["state"]) for pa, pb in zip(*order))
    logs = [open(os.path.join(d, "batches.tsv")).read() for d in (args.a, args.b)]
    report["exact"]["batch_sample_ids"] = logs[0] == logs[1] and len(logs[0].splitlines()) == a["steps"]
    pairs = [("model/" + k, a["model_state"][k], b["model_state"][k]) for k in a["model_state"]]
    for index, (pa, pb) in enumerate(zip(*order)):
        if pa not in a["optimizer_state"]["state"] or pb not in b["optimizer_state"]["state"]:
            continue  # no gradient, so no Adam state (presence is checked in optimizer_state_layout)
        state, other = a["optimizer_state"]["state"][pa], b["optimizer_state"]["state"][pb]
        report["info"]["optimizer_step_{}".format(index)] = state["step"] == other["step"]
        pairs += [("adam/{}/{}".format(index, k), state[k], other[k]) for k in ("exp_avg", "exp_avg_sq")]
    worst = sorted((close(x, y) + (name,) for name, x, y in pairs), key=lambda r: -r[2])
    report["float"] = {"tensors": len(pairs), "failing": [r[3] for r in worst if not r[0]],
                       "worst_rel_l2": {"tensor": worst[0][3], "max_abs": worst[0][1], "rel_l2": worst[0][2]},
                       "max_abs_overall": max(r[1] for r in worst)}
    report["passed"] = all(report["exact"].values()) and not report["float"]["failing"]
    print(json.dumps(report), flush=True)
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    p = sub.add_parser("prep")
    for flag in ("--csv", "--lifted", "--chunks", "--out"):
        p.add_argument(flag, required=True)
    p.add_argument("--workers", type=int, default=4)
    g = sub.add_parser("config")
    for flag in ("--base", "--overrides", "--out"):
        g.add_argument(flag, required=True)
    c = sub.add_parser("compare")
    for flag in ("--a", "--b", "--label"):
        c.add_argument(flag, required=True)
    c.add_argument("--scope", choices=("full", "params"), default="full")
    arguments = parser.parse_args()
    {"prep": prep, "config": config, "compare": compare}[arguments.command](arguments)
