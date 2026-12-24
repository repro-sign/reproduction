"""Progressive Transformers data files from the lifted 3D skeletons (container-side, next to slt_tools.py).

  prep  writes /<out>/{train,dev,test}.{skels,text,files} in PT's format (README and Data/tmp at ff8b28c): one sequence
        per line; per frame the 150 joint values divided by 3 ("%.5f") followed by the counter k/n ("%.4f") for frame
        k of n; text = the CSV translation as is; files = "<split>/<name>". Inputs are checked as in slt_tools.prep.
  subset   writes the first N sequences (file order) of at most --max-frames frames, for the resume test
  compare  slt_tools.compare --scope params (sample IDs per update, steps, parameters, Adam moments) plus, for
           --scope full, PT's own resume state: epoch, data-order position, scheduler state (patches/02)
"""
import argparse
import contextlib
import csv
import glob
import hashlib
import io
import json
import os
import sys
from multiprocessing import Pool

import slt_tools
from slt_tools import SKELETON_MANIFEST_SHA256, SPLITS, load_skeleton, sha256


def skels_line(array):
    n = array.shape[0]
    return " ".join(" ".join("%.5f" % (v / 3.0) for v in frame) + " %.4f" % (k / n) for k, frame in enumerate(array))


def prep(args):
    manifest_path = os.path.join(args.out, "manifest.json")
    if os.path.isfile(manifest_path):  # idempotent: keep existing files when every hash still matches
        done = json.load(open(manifest_path))
        if len(done["files"]) == 3 * len(SPLITS) and all(
                os.path.isfile(os.path.join(args.out, f)) and sha256(os.path.join(args.out, f)) == h for f, h in done["files"].items()):
            print(json.dumps({"reused": done}), flush=True)
            return
    expected = {}
    for path in glob.glob(os.path.join(args.chunks, "chunk-*.json")):
        for video, row in json.load(open(path))["lift"]["per_video"].items():
            expected[video] = row["skeleton_sha256"]
    listing = "".join("{} {}\n".format(v, expected[v]) for v in sorted(expected)).encode()
    assert hashlib.sha256(listing).hexdigest() == SKELETON_MANIFEST_SHA256
    os.makedirs(args.out, exist_ok=True)
    manifest = {"inputs": {"skeleton_manifest_sha256": SKELETON_MANIFEST_SHA256}, "files": {}, "splits": {}}
    for split, count in SPLITS.items():
        csv_path = os.path.join(args.csv, "PHOENIX-2014-T.{}.corpus.csv".format(split))
        rows = list(csv.DictReader(open(csv_path, encoding="utf-8"), delimiter="|"))  # CSV order
        assert len(rows) == count, (split, len(rows))
        jobs = [(r["name"], os.path.join(args.lifted, r["name"], "skeleton-3d.txt"), expected[r["name"]]) for r in rows]
        with Pool(args.workers) as pool:
            arrays = dict(pool.map(load_skeleton, jobs, chunksize=16))
        lines = {"skels": [skels_line(arrays[r["name"]]) for r in rows], "text": [r["translation"].strip() for r in rows],
                 "files": ["{}/{}".format(split, r["name"]) for r in rows]}
        for ext, content in lines.items():
            out = os.path.join(args.out, "{}.{}".format(split, ext))
            with open(out + ".tmp", "w", encoding="utf-8") as handle:
                handle.write("\n".join(content) + "\n")
            os.replace(out + ".tmp", out)
            manifest["files"][os.path.basename(out)] = sha256(out)
        manifest["splits"][split] = {"sentences": len(rows), "frames": int(sum(a.shape[0] for a in arrays.values())),
                                     "csv_sha256": sha256(csv_path)}
        print(json.dumps({split: manifest["splits"][split]}), flush=True)
    with open(manifest_path, "w") as handle:
        json.dump(manifest, handle, indent=1)


def subset(args):
    out = {}
    with open(args.src + ".skels") as skels, open(args.src + ".text") as text, open(args.src + ".files") as files:
        rows = [r for r in zip(skels, text, files) if len(r[0].split()) // 151 <= args.max_frames][:args.n]
    assert len(rows) == args.n, len(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for index, ext in enumerate(("skels", "text", "files")):
        with open(args.out + "." + ext, "w") as handle:
            handle.writelines(r[index] for r in rows)
        out[os.path.basename(args.out) + "." + ext] = sha256(args.out + "." + ext)
    print(json.dumps({"subset": args.out, "n": args.n, "names": [r[2].strip() for r in rows], "sha256": out}), flush=True)


def plain(value):
    """json.dumps fallback: NumPy and torch scalars (bool_, float32, int64, 0-d tensors) as plain Python values."""
    if hasattr(value, "item"):
        return value.item()
    raise TypeError("not JSON serializable: {}".format(type(value).__name__))


def compare(args):
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        try:
            slt_tools.compare(argparse.Namespace(a=args.a, b=args.b, label=args.label, scope="params"))
        except SystemExit:
            pass
    report = json.loads(captured.getvalue())
    if args.scope == "full":
        import torch
        a, b = (torch.load(os.path.join(d, "latest.ckpt"), map_location="cpu") for d in (args.a, args.b))
        report["exact"]["epoch_no"] = bool(a["epoch_no"] == b["epoch_no"])
        report["exact"]["iterator_state"] = bool(all(a["iterator_state"][k] == b["iterator_state"][k]
                                                for k in ("iterations_this_epoch", "random_state_this_epoch")))
        report["exact"]["scheduler_state"] = bool(a["scheduler_state"] == b["scheduler_state"])
        for key in ("total_tokens", "best_ckpt_iteration", "best_ckpt_score", "stop"):
            report["info"][key] = bool(a[key] == b[key])  # PT keeps best_ckpt_score as a numpy float
    report["scope"] = args.scope
    report["passed"] = bool(all(report["exact"].values()) and not report["float"]["failing"])
    print(json.dumps(report, default=plain), flush=True)
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    p = sub.add_parser("prep")
    for flag in ("--csv", "--lifted", "--chunks", "--out"):
        p.add_argument(flag, required=True)
    p.add_argument("--workers", type=int, default=4)
    u = sub.add_parser("subset")
    for flag in ("--src", "--out"):
        u.add_argument(flag, required=True)
    u.add_argument("--n", type=int, required=True)
    u.add_argument("--max-frames", type=int, default=300)  # PT's max_sent_length filter
    c = sub.add_parser("compare")
    for flag in ("--a", "--b", "--label"):
        c.add_argument(flag, required=True)
    c.add_argument("--scope", choices=("full", "params"), default="full")
    arguments = parser.parse_args()
    {"prep": prep, "subset": subset, "compare": compare}[arguments.command](arguments)
