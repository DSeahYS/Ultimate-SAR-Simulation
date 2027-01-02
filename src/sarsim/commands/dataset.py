from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from sarsim.dataset.exporters import export_coco_json, export_webdataset_tar
from sarsim.dataset.generator import generate_atr_dataset, load_sweep_config


def cmd_generate_dataset(args: argparse.Namespace) -> int:
    try:
        t0 = time.perf_counter()
        cfg = load_sweep_config(Path(args.config))
        out_dir = Path(args.out)
        records = generate_atr_dataset(cfg, out_dir, resume=not bool(args.no_resume))
        elapsed_s = time.perf_counter() - t0

        coco_path: str | None = None
        if args.coco_out is not None:
            coco_path = str(export_coco_json(records, Path(args.coco_out)))

        wds_path: str | None = None
        if args.wds_out is not None:
            wds_path = str(
                export_webdataset_tar(
                    records,
                    Path(args.wds_out),
                    shard_prefix=str(args.shard_prefix),
                )
            )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    splits: dict[str, int] = {}
    for rec in records:
        splits[rec.split] = splits.get(rec.split, 0) + 1
    peak_hits = sum(1 for rec in records if rec.peak_inside_bbox)
    payload: dict[str, Any] = {
        "name": cfg.name,
        "out_dir": str(out_dir),
        "manifest_jsonl": str(out_dir / "manifest.jsonl"),
        "sample_count": len(records),
        "peak_inside_bbox_count": peak_hits,
        "peak_inside_bbox_fraction": round(peak_hits / max(len(records), 1), 4),
        "splits": splits,
        "resume": not bool(args.no_resume),
        "coco_json": coco_path,
        "webdataset_tar": wds_path,
        "elapsed_s": round(elapsed_s, 4),
    }
    print(json.dumps(payload, indent=2))
    return 0


def register_dataset_parsers(sub: argparse._SubParsersAction[Any]) -> None:
    p_ds = sub.add_parser(
        "generate-dataset",
        help="Generate a resumable ATR parameter-sweep dataset shard",
    )
    p_ds.add_argument("--config", required=True, help="Sweep config YAML/JSON path")
    p_ds.add_argument("--out", required=True, help="Output directory for dataset shard")
    p_ds.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore any existing manifest.jsonl and regenerate all samples",
    )
    p_ds.add_argument(
        "--coco-out",
        default=None,
        help="Optional output path for COCO annotations JSON",
    )
    p_ds.add_argument(
        "--wds-out",
        default=None,
        help="Optional output .tar path (or directory) for WebDataset shard",
    )
    p_ds.add_argument(
        "--shard-prefix",
        default="sarsim",
        help="WebDataset shard filename prefix when --wds-out is a directory",
    )
