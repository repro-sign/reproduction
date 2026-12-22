"""Per-image top-1 accuracy from YOLOv5 val.py --save-txt --save-conf output (extra evidence only, not a target metric).

An image is correct when the class of its highest-confidence detection after val.py's NMS equals its single labelled
class. val.py writes no prediction file for an image whose NMS output is empty; such an image counts as wrong.
Ties keep the first line, which is val.py's NMS order.

Usage: top1.py --images DIR --labels DIR --preds DIR --out FILE.json    (or: top1.py --self-test)
"""

import argparse
import json
import tempfile
from pathlib import Path

IMG_FORMATS = {"bmp", "dng", "jpeg", "jpg", "mpo", "png", "tif", "tiff", "webp", "pfm"}  # yolov5 utils/dataloaders.py


def top1(images, labels, preds):
    pairs = []
    for image in sorted(p for p in Path(images).iterdir() if p.suffix[1:].lower() in IMG_FORMATS):
        truth = {line.split()[0] for line in (Path(labels) / f"{image.stem}.txt").read_text().splitlines() if line.strip()}
        assert len(truth) == 1, f"{image.name}: expected one labelled class, found {sorted(truth)}"
        pred_file = Path(preds) / f"{image.stem}.txt"
        dets = [line.split() for line in pred_file.read_text().splitlines() if line.strip()] if pred_file.exists() else []
        best = max(dets, key=lambda d: float(d[5])) if dets else None  # line: cls x y w h conf
        pairs.append((int(truth.pop()), int(float(best[0])) if best else None))
    correct = sum(t == p for t, p in pairs)
    return {"images": len(pairs), "correct": correct, "no_detection": sum(p is None for _, p in pairs),
            "accuracy": correct / len(pairs)}


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for d in ("images", "labels", "preds"):
            (root / d).mkdir()
        for name, label, pred in [("a", "3", "3 .5 .5 .1 .1 0.9\n7 .5 .5 .1 .1 0.2\n"),  # right
                                  ("b", "4", "4 .5 .5 .1 .1 0.3\n9 .5 .5 .1 .1 0.8\n"),  # wrong: top conf is class 9
                                  ("c", "5", None)]:  # no detection
            (root / "images" / f"{name}.jpg").touch()
            (root / "labels" / f"{name}.txt").write_text(f"{label} .5 .5 .2 .2\n")
            if pred:
                (root / "preds" / f"{name}.txt").write_text(pred)
        r = top1(root / "images", root / "labels", root / "preds")
        assert r == {"images": 3, "correct": 1, "no_detection": 1, "accuracy": 1 / 3}, r
    print("top1 self-test passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images")
    ap.add_argument("--labels")
    ap.add_argument("--preds")
    ap.add_argument("--out")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    else:
        result = top1(a.images, a.labels, a.preds)
        Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
