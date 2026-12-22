"""Pre-training data check for the Roboflow mukes/isl-p4m49 v1 YOLOv5 export (read-only).

Reports per split: files found, YOLOv5's own keep/drop verdicts, labels per class, test-class coverage,
full-decode failures and exact-hash duplicates across splits. Writes one JSON report; prints a summary.
"""

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

import yaml
from PIL import Image

sys.path.insert(0, "/opt/yolov5")
from utils.dataloaders import IMG_FORMATS, LoadImagesAndLabels, img2label_paths, verify_image_label  # noqa: E402

SPLITS = ("train", "valid", "test")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root

    # Every extracted file against the manifest data.sh wrote.
    manifest = {}
    for line in (root / "MANIFEST.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        manifest[name.removeprefix("./")] = digest
    mismatched = [name for name, digest in manifest.items() if sha256(root / name) != digest]
    on_disk = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} - {"MANIFEST.sha256", "provenance.json"}

    data_yaml = yaml.safe_load((root / "data.yaml").read_text())
    names = data_yaml["names"]
    names = list(names.values()) if isinstance(names, dict) else list(names)
    nc = int(data_yaml["nc"])

    report = {
        "root": str(root),
        "manifest": {
            "entries": len(manifest),
            "mismatched": mismatched,
            "missing_from_manifest": sorted(on_disk - set(manifest)),
            "missing_from_disk": sorted(set(manifest) - on_disk),
        },
        "data_yaml": {"nc": nc, "names_count": len(names), "names": names,
                      "paths": {k: data_yaml.get(k) for k in ("train", "val", "test")}},
        "splits": {},
    }

    image_hashes = collections.defaultdict(set)
    for split in SPLITS:
        images = sorted(p for p in (root / split / "images").iterdir() if p.suffix[1:].lower() in IMG_FORMATS)
        label_files = img2label_paths([str(p) for p in images])

        # YOLOv5's own per-image verdict (the function its loader uses to build the label cache).
        verdicts = [verify_image_label((str(im), lb, f"{split}: ")) for im, lb in zip(images, label_files)]
        kept = [v for v in verdicts if v[0]]
        totals = dict(zip(("missing_labels", "found_labels", "empty_labels", "corrupt"),
                          (sum(v[i] for v in verdicts) for i in range(4, 8))))
        class_counts = collections.Counter(int(row[0]) for v in kept for row in v[1])
        instances = sum(len(v[1]) for v in kept)
        assert instances == sum(class_counts.values())

        # Independent full decode: verify_image_label only checks headers and JPEG end markers.
        decode_failures = []
        for im in images:
            try:
                with Image.open(im) as handle:
                    handle.load()
            except Exception as error:  # report every failure, keep going
                decode_failures.append({"file": im.name, "error": repr(error)})

        # Size of the dataset object train.py/val.py build, which drops what verify_image_label rejects.
        loader = LoadImagesAndLabels(str(root / split / "images"), img_size=640, batch_size=16,
                                     augment=False, rect=False, stride=32, prefix=f"{split}: ")

        for im in images:
            image_hashes[manifest[str(im.relative_to(root))]].add(f"{split}/{im.name}")

        report["splits"][split] = {
            "image_files": len(images),
            "label_files": sum(Path(lb).is_file() for lb in label_files),
            "yolov5_verify": {**totals, "kept": len(kept), "dropped": len(images) - len(kept),
                              "messages": [v[8] for v in verdicts if v[8]]},
            "yolov5_loader_images": len(loader.im_files),
            "instances": instances,
            "images_with_multiple_instances": sum(len(v[1]) > 1 for v in kept),
            "images_without_instances": sum(len(v[1]) == 0 for v in kept),
            "classes_present": len(class_counts),
            "class_counts": {names[c] if c < len(names) else str(c): n for c, n in sorted(class_counts.items())},
            "class_ids_out_of_range": sorted(c for c in class_counts if c >= nc),
            "decode_failures": decode_failures,
        }

    test = set(report["splits"]["test"]["class_counts"])
    train = set(report["splits"]["train"]["class_counts"])
    report["test_coverage"] = {
        "classes_in_test": len(test),
        "classes_not_in_test": sorted(set(names) - test),
        "test_classes_not_in_train": sorted(test - train),
        "names_without_any_label": sorted(set(names) - test - train - set(report["splits"]["valid"]["class_counts"])),
    }
    duplicates = [sorted(files) for files in image_hashes.values() if len(files) > 1]
    report["exact_duplicates"] = {
        "groups": len(duplicates),
        "cross_split_groups": [g for g in duplicates if len({f.split("/")[0] for f in g}) > 1],
        "within_split_groups": len([g for g in duplicates if len({f.split("/")[0] for f in g}) == 1]),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    summary = {s: {k: v for k, v in r.items() if k in ("image_files", "yolov5_loader_images", "instances", "classes_present")}
               | {"dropped": r["yolov5_verify"]["dropped"], "decode_failures": len(r["decode_failures"])}
               for s, r in report["splits"].items()}
    print(json.dumps({"nc": nc, "names": len(names), "manifest_mismatched": len(mismatched), "splits": summary,
                      "cross_split_duplicate_groups": len(report["exact_duplicates"]["cross_split_groups"]),
                      "test_coverage": {k: (v if isinstance(v, int) else len(v)) for k, v in report["test_coverage"].items()}},
                     indent=2))


if __name__ == "__main__":
    main()
