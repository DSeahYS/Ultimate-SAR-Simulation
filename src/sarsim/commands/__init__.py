"""CLI subcommand handlers for ``sarsim``."""

from sarsim.commands.bus import cmd_roundtrip_bus, cmd_validate_scenario, register_bus_parsers
from sarsim.commands.dataset import cmd_generate_dataset, register_dataset_parsers
from sarsim.commands.doctor import OPTIONAL_BACKENDS, cmd_doctor, register_doctor_parser
from sarsim.commands.imaging import (
    cmd_autofocus,
    cmd_form_image,
    cmd_process_stack,
    cmd_quality,
    cmd_run,
    register_imaging_parsers,
)
from sarsim.commands.physics import cmd_benchmark_rcs, cmd_trace, register_physics_parsers
from sarsim.commands.rf import cmd_synthesize_cphd, register_rf_parsers
from sarsim.commands.scene import (
    cmd_generate_trajectory,
    cmd_prepare_scene,
    register_scene_parsers,
)

__all__ = [
    "OPTIONAL_BACKENDS",
    "cmd_autofocus",
    "cmd_benchmark_rcs",
    "cmd_doctor",
    "cmd_form_image",
    "cmd_generate_dataset",
    "cmd_generate_trajectory",
    "cmd_prepare_scene",
    "cmd_process_stack",
    "cmd_quality",
    "cmd_roundtrip_bus",
    "cmd_run",
    "cmd_synthesize_cphd",
    "cmd_trace",
    "cmd_validate_scenario",
    "register_bus_parsers",
    "register_dataset_parsers",
    "register_doctor_parser",
    "register_imaging_parsers",
    "register_physics_parsers",
    "register_rf_parsers",
    "register_scene_parsers",
]
