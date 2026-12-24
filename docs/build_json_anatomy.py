#!/usr/bin/env python3
"""Build docs/repro-sign-json-anatomy.html, the interactive guide to the reproduction.json layout.

Run from the repository root:

    python3 docs/build_json_anatomy.py

Inputs:
- docs/sections.json: hand-written descriptions of each top-level section
  (fields, rules, ID references). Edit it when the contract changes.
- docs/repro-sign-json-anatomy.template.html: the page; its __DATA__ placeholder receives the data.
- papers/*/reproduction.json: merged records, for usage counts and examples.

The snapshot commit and date are those of the last commit that touched the
contract or the records, so rebuilding without such a change gives the same page.
"""

from __future__ import annotations

import collections
import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
INPUT_PATHS = ["papers", ".agents", "AGENTS.md"]
# Records whose sections make the clearest examples; others follow alphabetically.
PREFERRED_EXAMPLES = [
    "camgoz-2018-nslt",
    "huang-chouvatut-2024-resnet-lstm",
    "chen-2026-gloss-pretrained",
    "pu-2024-siformer",
]


def snapshot() -> tuple[str, str]:
    """Short hash and date of the last commit that touched an input."""
    out = subprocess.run(
        ["git", "log", "-1", "--format=%h %cs", "--", *INPUT_PATHS],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    return out[0], out[1]


def trim(value: Any) -> Any:
    """Shorten an example so it stays readable in the side panel."""
    if isinstance(value, str):
        return value if len(value) <= 110 else value[:107] + "…"
    if isinstance(value, list):
        items = [trim(v) for v in value[:2]]
        if len(value) > 2:
            items.append(f"… {len(value) - 2} more")
        return items
    if isinstance(value, dict):
        entries = list(value.items())
        out = {k: trim(v) for k, v in entries[:14]}
        if len(entries) > 14:
            out["…"] = f"{len(entries) - 14} more keys"
        return out
    return value


def field_roots(section: dict[str, Any]) -> set[str]:
    """Top-level field names a section declares, e.g. 'result' for 'result.status'."""
    return {
        f["name"].split(".")[0].split("[")[0].split(" ")[0]
        for f in section["fields"]
    }


def add_usage(section: dict[str, Any], records: dict[str, dict[str, Any]]) -> None:
    sid = section["id"]
    present = [slug for slug, record in records.items() if sid in record]
    section["records_with"] = len(present)
    section["records_total"] = len(records)
    values = [records[slug][sid] for slug in present]
    if section["kind"] == "array":
        lists = [v for v in values if isinstance(v, list)]
        section["entries"] = sum(len(v) for v in lists)
        declared = field_roots(section)
        extra: collections.Counter[str] = collections.Counter()
        for entries in lists:
            for entry in entries:
                if isinstance(entry, dict):
                    extra.update(k for k in entry if k not in declared)
        section["extra_keys"] = extra.most_common(8)
    order = [s for s in PREFERRED_EXAMPLES if s in records]
    order += [s for s in records if s not in PREFERRED_EXAMPLES]
    section["example"] = None
    for slug in order:
        value = records[slug].get(sid)
        if value in (None, [], {}):
            continue
        if sid == "assignment":
            # Keep provenance only; the preserved queue record is long.
            value = {k: v for k, v in value.items() if k in ("kind", "source")}
        if sid == "runs":
            value = value[-1:]
        elif isinstance(value, list):
            value = value[:1]
        section["example"] = {"paper": slug, "value": trim(value)}
        break


def main() -> None:
    spec = json.loads((DOCS / "sections.json").read_text(encoding="utf-8"))
    records = {
        path.parent.name: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(ROOT.glob("papers/*/reproduction.json"))
    }
    sections = {}
    for section in spec["sections"]:
        add_usage(section, records)
        sections[section["id"]] = section
    if "author_contact_decision" in sections:
        codes = collections.Counter(
            str((r.get("author_contact_decision") or {}).get("reason_code"))
            for r in records.values()
        )
        sections["author_contact_decision"]["usage_codes"] = codes.most_common()
    extras: collections.Counter[str] = collections.Counter()
    for record in records.values():
        extras.update(k for k in record if k not in sections)
    sha, date = snapshot()
    data = {
        "sections": sections,
        "groups": spec["groups"],
        "extras": extras.most_common(),
        "n": len(records),
        "sha": sha,
        "date": date,
    }
    template = (DOCS / "repro-sign-json-anatomy.template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = template.replace("__DATA__", payload)
    (DOCS / "repro-sign-json-anatomy.html").write_text(page, encoding="utf-8")
    print(f"wrote docs/repro-sign-json-anatomy.html: {len(sections)} sections, {len(records)} records, {sha}")


if __name__ == "__main__":
    main()
