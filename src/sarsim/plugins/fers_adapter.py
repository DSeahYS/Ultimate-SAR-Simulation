from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from sarsim.schema.scenario import ScenarioSpec, load_scenario

FERS_INSTALL_GUIDANCE = (
    "External 'fers' binary (stpaine/FERS, GPL-2.0) was not found on PATH. "
    "sarsim does not bundle or import GPL code; to use this optional adapter, "
    "build and install FERS separately from https://github.com/stpaine/FERS "
    "and ensure the 'fers' executable is on PATH."
)


def check_fers_available(binary: str = "fers") -> tuple[bool, str]:
    """Check whether an external user-installed ``fers`` binary is available on ``PATH``."""
    exe = shutil.which(binary)
    if exe is None:
        return False, FERS_INSTALL_GUIDANCE
    return True, exe


def build_fers_scenario_xml(scenario: ScenarioSpec, *, output_prefix: str = "sarsim_fers") -> str:
    """Serialize minimal FERS simulation XML from ``scenario`` (subprocess input only)."""
    sim = ET.Element("simulation", name=scenario.name)
    params = ET.SubElement(sim, "parameters")
    duration = float(scenario.trajectory.pulse_count) / float(scenario.trajectory.prf_hz)
    ET.SubElement(params, "starttime").text = "0"
    ET.SubElement(params, "endtime").text = f"{duration:.9f}"
    ET.SubElement(params, "rate").text = f"{scenario.waveform.sample_rate_hz:.3f}"
    ET.SubElement(params, "export", xml="false", csv="false", binary="false", hdf5="true")

    pulse = ET.SubElement(sim, "pulse", name="sarsim_tx", type="file", filename=f"{output_prefix}")
    ET.SubElement(pulse, "power").text = "1000"
    ET.SubElement(pulse, "carrier").text = f"{scenario.waveform.center_freq_hz:.3f}"

    timing = ET.SubElement(sim, "timing", name="clock")
    ET.SubElement(timing, "frequency").text = f"{scenario.waveform.sample_rate_hz:.3f}"

    ant = ET.SubElement(sim, "antenna", name="iso_tx", pattern="isotropic")
    ET.SubElement(ant, "efficiency").text = "1"

    plat = ET.SubElement(sim, "platform", name="radar")
    mp = ET.SubElement(plat, "motionpath", interpolation="static")
    pos = ET.SubElement(mp, "positionwaypoint")
    ET.SubElement(pos, "x").text = "0"
    ET.SubElement(pos, "y").text = "0"
    ET.SubElement(pos, "altitude").text = "1000"
    mon = ET.SubElement(
        plat,
        "monostatic",
        name="radar_mono",
        antenna="iso_tx",
        pulse="sarsim_tx",
        timing="clock",
    )
    ET.SubElement(mon, "window_skip").text = "0"
    ET.SubElement(mon, "window_length").text = f"{scenario.waveform.pulse_duration_s:.9e}"
    ET.SubElement(mon, "prf").text = f"{scenario.waveform.prf_hz:.3f}"

    ET.indent(sim, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(sim, encoding="unicode") + "\n"


def run_fers_subprocess(
    scenario: ScenarioSpec,
    out_dir: Path,
    *,
    binary: str = "fers",
    timeout_s: float = 300.0,
) -> Path:
    """Invoke external user-installed ``fers`` binary via scenario XML and return HDF5 output."""
    available, info = check_fers_available(binary)
    if not available:
        raise FileNotFoundError(info)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    xml_path = out_path / f"{scenario.name}.fersxml"
    xml_path.write_text(build_fers_scenario_xml(scenario), encoding="utf-8")

    proc = subprocess.run(
        [info, str(xml_path)],
        cwd=out_path,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"fers exited with code {proc.returncode}: {detail}")

    hdf5_files = sorted(out_path.glob("*.h5")) + sorted(out_path.glob("*.hdf5"))
    if not hdf5_files:
        raise RuntimeError(f"fers completed without producing an HDF5 output in {out_path}")
    return hdf5_files[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Optional external FERS subprocess adapter")
    parser.add_argument("--scenario", required=True, help="Path to scenario YAML/JSON file")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--binary", default="fers", help="Name or path of external fers binary")
    args = parser.parse_args(argv)

    try:
        spec = load_scenario(Path(args.scenario), check_paths=False)
        h5_path = run_fers_subprocess(spec, Path(args.out), binary=args.binary)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(str(h5_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
