"""Command-line interface for QDQ Atlas."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from . import __version__
from .configs import Config, generate_configs
from .engines import runtimes_installed
from .reporting import export_reports


def _select_configs(
    families: Sequence[str] | None, ids: Sequence[str] | None
) -> list[Config] | None:
    all_configs = generate_configs()
    selected = all_configs
    if families:
        wanted = set(families)
        selected = [cfg for cfg in selected if cfg.family in wanted]
    if ids:
        by_id = {cfg.id: cfg for cfg in all_configs}
        missing = [item for item in ids if item not in by_id]
        if missing:
            print(f"error: unknown config id(s): {', '.join(missing)}", file=sys.stderr)
            return None
        wanted_ids = set(ids)
        selected = [cfg for cfg in selected if cfg.id in wanted_ids]
    return selected


def _list_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qdq-atlas",
        description="Exact CPU quantization disagreement maps for QDQ Add/Mul graphs.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    list_parser = sub.add_parser("list", help="List the built-in graph configurations.")
    list_parser.add_argument(
        "--family",
        action="append",
        choices=("single", "broadcast", "int8", "chain", "per_axis"),
    )
    list_parser.add_argument("--json", action="store_true", dest="as_json")
    list_parser.add_argument("--manifest", help="Write the configuration manifest JSON.")

    map_parser = sub.add_parser(
        "map", help="Run one configuration over all 65,536 input pairs."
    )
    map_parser.add_argument("--config", required=True, help="Configuration id")
    map_parser.add_argument("--json-out", help="Write the single-config result JSON.")
    map_parser.add_argument("--npz-out", help="Write the maps for this config to an .npz file.")

    run_parser = sub.add_parser("run", help="Run configurations and export the atlas reports.")
    run_parser.add_argument("--family", action="append", choices=("single", "broadcast", "int8", "chain", "per_axis"))
    run_parser.add_argument("--config", action="append", dest="configs")
    run_parser.add_argument("--output-dir", default="reports")
    run_parser.add_argument("--no-maps", action="store_true", help="Skip writing maps.npz")
    run_parser.add_argument("--quiet", action="store_true")
    return parser


def _cmd_list(args: argparse.Namespace) -> int:
    selected = _select_configs(args.family, None)
    if selected is None:
        return 2
    manifest = [cfg.to_dict() for cfg in selected]
    if args.manifest:
        target = Path(args.manifest)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.as_json:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    else:
        for cfg in selected:
            print(
                f"{cfg.id:44} {cfg.family:10} {cfg.pattern:8} {cfg.dtype:7} "
                f"opset={cfg.opset:<2} pair_cells={cfg.pair_count()}"
            )
        print(f"\n{len(selected)} configuration(s)")
    return 0


def _cmd_map(args: argparse.Namespace) -> int:
    from .atlas import run_config

    selected = _select_configs(None, [args.config])
    if selected is None or not selected:
        print(f"error: unknown config id: {args.config}", file=sys.stderr)
        return 2
    if not runtimes_installed():
        print(
            "error: onnxruntime and openvino are required for 'map' (uv sync --extra runtimes)",
            file=sys.stderr,
        )
        return 2
    config = selected[0]
    result, maps = run_config(config)
    if args.json_out:
        target = Path(args.json_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.npz_out:
        target = Path(args.npz_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **{key: maps[key] for key in sorted(maps)})
    print(
        json.dumps(
            {
                "config": result["config"]["id"],
                "classification": result["classification"],
                "prior_art": result["prior_art"],
                "witness": result["witness"],
                "runtimes": {
                    name: {
                        "diff_count": entry["diff_count"],
                        "classification": entry["classification"],
                        "matched_hypotheses": entry["matched_hypotheses"],
                        "error": entry["error"],
                    }
                    for name, entry in result["runtimes"].items()
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if result["error_count"] == 0 and result["classification"] != "unexplained" else 1


def _cmd_run(args: argparse.Namespace) -> int:
    from .atlas import run_atlas

    selected = _select_configs(args.family, args.configs)
    if selected is None:
        return 2
    if not selected:
        print("error: no configurations selected", file=sys.stderr)
        return 2
    if not runtimes_installed():
        print(
            "error: onnxruntime and openvino are required for 'run' (uv sync --extra runtimes)",
            file=sys.stderr,
        )
        return 2
    progress = None if args.quiet else (lambda line: print(line, flush=True))
    payload, maps = run_atlas(selected, progress=progress)
    output_dir = Path(args.output_dir)
    export_reports(payload, maps, output_dir, write_maps=not args.no_maps)
    if not args.quiet:
        print(json.dumps(payload["criteria"], indent=2, ensure_ascii=False))
        print(f"wrote {output_dir}/config-maps.json, summary.csv, summary.md" + ("" if args.no_maps else ", maps.npz"))
    return 0 if payload["criteria"]["success"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = _list_parser()
    args = parser.parse_args(argv)
    if args.command == "list":
        return _cmd_list(args)
    if args.command == "map":
        return _cmd_map(args)
    if args.command == "run":
        return _cmd_run(args)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
