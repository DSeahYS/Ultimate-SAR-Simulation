from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

from sarsim.commands import (
    OPTIONAL_BACKENDS,
    cmd_autofocus,
    cmd_benchmark_rcs,
    cmd_doctor,
    cmd_form_image,
    cmd_generate_dataset,
    cmd_generate_trajectory,
    cmd_prepare_scene,
    cmd_process_stack,
    cmd_quality,
    cmd_roundtrip_bus,
    cmd_run,
    cmd_synthesize_cphd,
    cmd_trace,
    cmd_validate_scenario,
    register_bus_parsers,
    register_dataset_parsers,
    register_doctor_parser,
    register_imaging_parsers,
    register_physics_parsers,
    register_rf_parsers,
    register_scene_parsers,
)
from sarsim.commands.doctor import (
    _probe_drjit_cuda,
    _probe_fastsar_cuda,
    _probe_gpu,
    _probe_jax_cuda,
    _probe_module,
    _probe_optix,
)
from sarsim.commands.imaging import cmd_exploit

_DISPATCH: dict[str, Callable[[argparse.Namespace], int]] = {
    "doctor": cmd_doctor,
    "validate-scenario": cmd_validate_scenario,
    "roundtrip-bus": cmd_roundtrip_bus,
    "generate-trajectory": cmd_generate_trajectory,
    "prepare-scene": cmd_prepare_scene,
    "trace": cmd_trace,
    "benchmark-rcs": cmd_benchmark_rcs,
    "synthesize-cphd": cmd_synthesize_cphd,
    "form-image": cmd_form_image,
    "process-stack": cmd_process_stack,
    "autofocus": cmd_autofocus,
    "quality": cmd_quality,
    "exploit": cmd_exploit,
    "run": cmd_run,
    "generate-dataset": cmd_generate_dataset,
}

__all__ = [
    "OPTIONAL_BACKENDS",
    "_probe_drjit_cuda",
    "_probe_fastsar_cuda",
    "_probe_gpu",
    "_probe_jax_cuda",
    "_probe_module",
    "_probe_optix",
    "build_parser",
    "main",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sarsim", description="Ultimate SAR Simulator CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    register_doctor_parser(sub)
    register_bus_parsers(sub)
    register_scene_parsers(sub)
    register_physics_parsers(sub)
    register_rf_parsers(sub)
    register_imaging_parsers(sub)
    register_dataset_parsers(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = _DISPATCH.get(args.command)
    if handler is None:
        parser.error(f"Unknown command: {args.command}")
        return 2
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
