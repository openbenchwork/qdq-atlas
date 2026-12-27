#!/usr/bin/env python3
"""Regenerate the checked-in QDQ Atlas disagreement maps and reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from qdq_atlas.atlas import run_atlas
from qdq_atlas.cli import _select_configs
from qdq_atlas.engines import runtimes_installed
from qdq_atlas.reporting import export_reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument(
        "--family",
        action="append",
        choices=("single", "broadcast", "int8", "chain", "per_axis"),
    )
    parser.add_argument("--config", action="append", dest="configs")
    parser.add_argument("--no-maps", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    selected = _select_configs(args.family, args.configs)
    if selected is None:
        return 2
    if not selected:
        print("error: no configurations selected", file=sys.stderr)
        return 2
    if not runtimes_installed():
        print(
            "error: install runtimes first (uv sync --extra runtimes)",
            file=sys.stderr,
        )
        return 2
    progress = None if args.quiet else (lambda line: print(line, flush=True))
    payload, maps = run_atlas(selected, progress=progress)
    output_dir = Path(args.output_dir)
    export_reports(payload, maps, output_dir, write_maps=not args.no_maps)
    print(json.dumps(payload["criteria"], indent=2, ensure_ascii=False))
    print(
        f"wrote {output_dir}/config-maps.json, summary.csv, summary.md"
        + ("" if args.no_maps else ", maps.npz")
    )
    return 0 if payload["criteria"]["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
