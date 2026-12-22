#!/usr/bin/env bash
# Populate /datasets/roboflow-mukes-isl-p4m49/v1 from the uploaded Roboflow Universe export
# (mukes/isl-p4m49, version 1, "YOLOv5 PyTorch" format). Idempotent: a second run only re-verifies.
# Usage (inside the Modal populate function, Volume 'datasets' writable at /datasets): data.sh ARCHIVE_SHA256
set -euo pipefail

expected="${1:-}"
[[ "${expected}" =~ ^[0-9a-f]{64}$ ]] || { echo "usage: data.sh ARCHIVE_SHA256" >&2; exit 2; }

root="${DATASET_ROOT:-/datasets/roboflow-mukes-isl-p4m49}"  # override only for local tests
archive="${root}/archive/isl-p4m49-v1-yolov5pytorch.zip"
dest="${root}/v1"
tmp="${root}/.v1.partial"

actual="$(sha256sum "${archive}" | cut -d' ' -f1)"
[[ "${actual}" == "${expected}" ]] || { echo "archive sha256 ${actual} != expected ${expected}" >&2; exit 1; }

if [[ -e "${dest}" ]]; then
  grep -q "\"archive_sha256\": \"${expected}\"" "${dest}/provenance.json" \
    || { echo "${dest} exists but was not built from this archive; refusing to overwrite" >&2; exit 1; }
  (cd "${dest}" && sha256sum --quiet --strict -c MANIFEST.sha256)
  echo "already populated and verified: ${dest}"
  exit 0
fi

rm -rf "${tmp}"
mkdir -p "${tmp}"
# zipfile drops absolute paths and '..' components while extracting.
python3 -I -m zipfile -e "${archive}" "${tmp}"
(cd "${tmp}" && find . -type f ! -name MANIFEST.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > MANIFEST.sha256)
cat > "${tmp}/provenance.json" <<EOF
{
  "source": "https://universe.roboflow.com/mukes/isl-p4m49",
  "version": 1,
  "version_generated": "2024-08-29",
  "export_format": "YOLOv5 PyTorch",
  "license": "CC BY 4.0",
  "archive_path": "archive/isl-p4m49-v1-yolov5pytorch.zip",
  "archive_sha256": "${expected}",
  "manifest_sha256": "$(sha256sum "${tmp}/MANIFEST.sha256" | cut -d' ' -f1)",
  "file_count": $(wc -l < "${tmp}/MANIFEST.sha256"),
  "populated_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
mv "${tmp}" "${dest}"
echo "populated ${dest}"
