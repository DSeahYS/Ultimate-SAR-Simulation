from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import lxml.etree as etree
import numpy as np
import sarkit.cphd as skc
import sarkit.wgs84 as wgs84
from numpy.typing import NDArray
from sarkit.verification import CphdConsistency

from sarsim.contracts.types import ComplexPulseMatrix

CPHD_NS = "http://api.nsgreg.nga.mil/schema/cphd/1.1.0"
C0_MPS = 299_792_458.0

# (name, size_in_8byte_words, format_string) matching the 17 required CPHD 1.1.0 PVP fields.
_PVP_FIELDS: tuple[tuple[str, int, str], ...] = (
    ("TxTime", 1, "F8"),
    ("TxPos", 3, "X=F8;Y=F8;Z=F8;"),
    ("TxVel", 3, "X=F8;Y=F8;Z=F8;"),
    ("RcvTime", 1, "F8"),
    ("RcvPos", 3, "X=F8;Y=F8;Z=F8;"),
    ("RcvVel", 3, "X=F8;Y=F8;Z=F8;"),
    ("SRPPos", 3, "X=F8;Y=F8;Z=F8;"),
    ("aFDOP", 1, "F8"),
    ("aFRR1", 1, "F8"),
    ("aFRR2", 1, "F8"),
    ("FX1", 1, "F8"),
    ("FX2", 1, "F8"),
    ("TOA1", 1, "F8"),
    ("TOA2", 1, "F8"),
    ("TDTropoSRP", 1, "F8"),
    ("SC0", 1, "F8"),
    ("SCSS", 1, "F8"),
)


def _broadcast_1d(val: float | NDArray[np.float64], n: int) -> NDArray[np.float64]:
    arr = np.broadcast_to(np.asarray(val, dtype=np.float64), (n,)).copy()
    return arr


def _broadcast_srp(srp: NDArray[np.float64], n: int) -> NDArray[np.float64]:
    if srp.shape == (3,):
        return np.broadcast_to(srp[np.newaxis, :], (n, 3)).copy()
    return np.asarray(srp, dtype=np.float64)


def _set_path(xh: Any, root: etree._Element, path: str, val: Any) -> etree._Element:
    elem = root
    for part in path.split("/"):
        child = elem.find(f"{{{CPHD_NS}}}{part}")
        if child is None:
            child = etree.SubElement(elem, f"{{{CPHD_NS}}}{part}")
        elem = child
    xh.set_elem(elem, val)
    return elem


def _build_cphd_xml(
    pulses: ComplexPulseMatrix,
    *,
    collection_id: str,
    channel_id: str,
    tx_pol: str,
    rx_pol: str,
    fx1_arr: NDArray[np.float64],
    fx2_arr: NDArray[np.float64],
    toa1: float,
    toa2: float,
    tx_time: NDArray[np.float64],
    srp_arr: NDArray[np.float64],
    pvps: NDArray[Any],
    pvp_itemsize: int,
    collection_start: datetime,
    collect_type: str,
    mode_type: str,
) -> etree._ElementTree:
    n_pulses, n_samples = pulses.data.shape
    ref_idx = n_pulses // 2
    iarp_ecf = srp_arr[ref_idx]
    iarp_llh = wgs84.cartesian_to_geodetic(iarp_ecf)
    u_iax = wgs84.east(iarp_llh)
    u_iay = wgs84.north(iarp_llh)

    half_extent_m = max(100.0, float(0.25 * C0_MPS * (toa2 - toa1)))
    corner_iac = np.array(
        [
            [-half_extent_m, half_extent_m, 0.0],
            [half_extent_m, half_extent_m, 0.0],
            [half_extent_m, -half_extent_m, 0.0],
            [-half_extent_m, -half_extent_m, 0.0],
        ],
        dtype=np.float64,
    )

    root = etree.Element(f"{{{CPHD_NS}}}CPHD", nsmap={None: CPHD_NS})
    tree = etree.ElementTree(root)
    xh = skc.XmlHelper(tree)

    _set_path(xh, root, "CollectionID/CollectorName", collection_id)
    _set_path(xh, root, "CollectionID/CoreName", collection_id)
    _set_path(xh, root, "CollectionID/CollectType", collect_type)
    _set_path(xh, root, "CollectionID/RadarMode/ModeType", mode_type)
    _set_path(xh, root, "CollectionID/Classification", "UNCLASSIFIED")
    _set_path(xh, root, "CollectionID/ReleaseInfo", "UNCLASSIFIED")

    _set_path(xh, root, "Global/DomainType", "FX")
    _set_path(xh, root, "Global/SGN", -1)
    _set_path(xh, root, "Global/Timeline/CollectionStart", collection_start.astimezone(UTC))
    _set_path(xh, root, "Global/Timeline/TxTime1", float(tx_time[0]))
    _set_path(xh, root, "Global/Timeline/TxTime2", float(tx_time[-1]))
    fx_min = float(np.min(fx1_arr))
    fx_max = float(np.max(fx2_arr))
    _set_path(xh, root, "Global/FxBand/FxMin", fx_min)
    _set_path(xh, root, "Global/FxBand/FxMax", fx_max)
    _set_path(xh, root, "Global/TOASwath/TOAMin", float(toa1))
    _set_path(xh, root, "Global/TOASwath/TOAMax", float(toa2))

    _set_path(xh, root, "SceneCoordinates/EarthModel", "WGS_84")
    _set_path(xh, root, "SceneCoordinates/IARP/ECF", iarp_ecf)
    _set_path(xh, root, "SceneCoordinates/IARP/LLH", iarp_llh)
    _set_path(xh, root, "SceneCoordinates/ReferenceSurface/Planar/uIAX", u_iax)
    _set_path(xh, root, "SceneCoordinates/ReferenceSurface/Planar/uIAY", u_iay)
    _set_path(
        xh,
        root,
        "SceneCoordinates/ImageArea/X1Y1",
        np.array([-half_extent_m, -half_extent_m]),
    )
    _set_path(
        xh,
        root,
        "SceneCoordinates/ImageArea/X2Y2",
        np.array([half_extent_m, half_extent_m]),
    )

    corner_llh = skc.iac_to_llh(tree, corner_iac)
    sc_elem = root.find(f"{{{CPHD_NS}}}SceneCoordinates")
    assert sc_elem is not None
    iacp_parent = etree.SubElement(sc_elem, f"{{{CPHD_NS}}}ImageAreaCornerPoints")
    for idx, llh in enumerate(corner_llh, start=1):
        iacp = etree.SubElement(iacp_parent, f"{{{CPHD_NS}}}IACP", index=str(idx))
        lat_el = etree.SubElement(iacp, f"{{{CPHD_NS}}}Lat")
        lat_el.text = f"{float(llh[0]):.10f}"
        lon_el = etree.SubElement(iacp, f"{{{CPHD_NS}}}Lon")
        lon_el.text = f"{float(llh[1]):.10f}"

    _set_path(xh, root, "Data/SignalArrayFormat", "CF8")
    _set_path(xh, root, "Data/NumBytesPVP", pvp_itemsize)
    _set_path(xh, root, "Data/NumCPHDChannels", 1)
    _set_path(xh, root, "Data/Channel/Identifier", channel_id)
    _set_path(xh, root, "Data/Channel/NumVectors", n_pulses)
    _set_path(xh, root, "Data/Channel/NumSamples", n_samples)
    _set_path(xh, root, "Data/Channel/SignalArrayByteOffset", 0)
    _set_path(xh, root, "Data/Channel/PVPArrayByteOffset", 0)
    _set_path(xh, root, "Data/NumSupportArrays", 0)

    fx_fixed = bool(np.allclose(fx1_arr, fx1_arr[0]) and np.allclose(fx2_arr, fx2_arr[0]))
    srp_fixed = bool(np.allclose(srp_arr, srp_arr[0]))
    fx_c = 0.5 * (fx_min + fx_max)
    fx_bw = fx_max - fx_min
    toa_saved = float(toa2 - toa1)

    _set_path(xh, root, "Channel/RefChId", channel_id)
    _set_path(xh, root, "Channel/FXFixedCPHD", fx_fixed)
    _set_path(xh, root, "Channel/TOAFixedCPHD", True)
    _set_path(xh, root, "Channel/SRPFixedCPHD", srp_fixed)
    chan_p = "Channel/Parameters"
    _set_path(xh, root, f"{chan_p}/Identifier", channel_id)
    _set_path(xh, root, f"{chan_p}/RefVectorIndex", ref_idx)
    _set_path(xh, root, f"{chan_p}/FXFixed", fx_fixed)
    _set_path(xh, root, f"{chan_p}/TOAFixed", True)
    _set_path(xh, root, f"{chan_p}/SRPFixed", srp_fixed)
    _set_path(xh, root, f"{chan_p}/Polarization/TxPol", tx_pol)
    _set_path(xh, root, f"{chan_p}/Polarization/RcvPol", rx_pol)
    _set_path(xh, root, f"{chan_p}/FxC", fx_c)
    _set_path(xh, root, f"{chan_p}/FxBW", fx_bw)
    _set_path(xh, root, f"{chan_p}/TOASaved", toa_saved)
    _set_path(xh, root, f"{chan_p}/DwellTimes/CODId", "COD_1")
    _set_path(xh, root, f"{chan_p}/DwellTimes/DwellId", "DWELL_1")

    offset = 0
    for name, size, fmt in _PVP_FIELDS:
        _set_path(xh, root, f"PVP/{name}/Offset", offset)
        _set_path(xh, root, f"PVP/{name}/Size", size)
        _set_path(xh, root, f"PVP/{name}/Format", fmt)
        offset += size

    mid_time = float(0.5 * (tx_time[0] + tx_time[-1]))
    dwell_dur = float(max(tx_time[-1] - tx_time[0], 1e-6))
    _set_path(xh, root, "Dwell/NumCODTimes", 1)
    _set_path(xh, root, "Dwell/CODTime/Identifier", "COD_1")
    _set_path(xh, root, "Dwell/CODTime/CODTimePoly", np.array([[mid_time]], dtype=np.float64))
    _set_path(xh, root, "Dwell/NumDwellTimes", 1)
    _set_path(xh, root, "Dwell/DwellTime/Identifier", "DWELL_1")
    _set_path(xh, root, "Dwell/DwellTime/DwellTimePoly", np.array([[dwell_dur]], dtype=np.float64))

    ref_geom = skc.compute_reference_geometry(tree, pvps)
    root.append(ref_geom)
    return tree


def _build_pvp_dtype() -> np.dtype[np.void]:
    fields: list[tuple[str, str] | tuple[str, str, tuple[int, ...]]] = []
    for name, size, _fmt in _PVP_FIELDS:
        if size == 1:
            fields.append((name, "<f8"))
        else:
            fields.append((name, "<f8", (size,)))
    return np.dtype(fields)


def write_cphd(
    path: Path,
    pulses: ComplexPulseMatrix,
    *,
    collection_id: str = "SARSIM",
    tx_pol: str = "H",
    rx_pol: str = "H",
    collect_start: datetime | None = None,
    mode_type: str | None = None,
    collect_type: str | None = None,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_pulses, n_samples = pulses.data.shape
    if n_pulses < 1 or n_samples < 1:
        raise ValueError(f"CPHD signal array must be non-empty, got {pulses.data.shape}")

    fx0_arr = _broadcast_1d(pulses.fx0_hz, n_pulses)
    fx_step_arr = _broadcast_1d(pulses.fx_step_hz, n_pulses)
    if np.any(fx_step_arr <= 0):
        raise ValueError("fx_step_hz must be strictly positive")
    fx1_arr = fx0_arr
    fx2_arr = fx0_arr + max(n_samples - 1, 0) * fx_step_arr

    srp_arr = _broadcast_srp(pulses.srp_ecef, n_pulses)
    tx_time = np.asarray(pulses.timestamps_s, dtype=np.float64)
    resolved_collect_type = collect_type or pulses.collect_type
    resolved_mode_type = mode_type or pulses.mode_type
    is_bistatic = pulses.rx_pos_ecef is not None or resolved_collect_type == "BISTATIC"
    if is_bistatic:
        resolved_collect_type = "BISTATIC"
        rcv_pos = (
            np.asarray(pulses.rx_pos_ecef, dtype=np.float64)
            if pulses.rx_pos_ecef is not None
            else np.asarray(pulses.arp_pos_ecef, dtype=np.float64)
        )
        rcv_vel = (
            np.asarray(pulses.rx_vel_ecef, dtype=np.float64)
            if pulses.rx_vel_ecef is not None
            else (
                np.asarray(pulses.arp_vel_ecef, dtype=np.float64)
                if pulses.rx_pos_ecef is None
                else np.zeros_like(rcv_pos)
            )
        )
        r_tx = np.linalg.norm(pulses.arp_pos_ecef - srp_arr, axis=1)
        r_rx = np.linalg.norm(rcv_pos - srp_arr, axis=1)
        rcv_time = tx_time + (r_tx + r_rx) / C0_MPS
    else:
        rcv_pos = np.asarray(pulses.arp_pos_ecef, dtype=np.float64)
        rcv_vel = np.asarray(pulses.arp_vel_ecef, dtype=np.float64)
        r_tx = np.linalg.norm(pulses.arp_pos_ecef - srp_arr, axis=1)
        rcv_time = tx_time + 2.0 * r_tx / C0_MPS

    toa_half = float(0.4 / np.max(fx_step_arr))
    toa1 = -toa_half
    toa2 = toa_half

    pvp_dtype = _build_pvp_dtype()
    pvps = np.zeros(n_pulses, dtype=pvp_dtype)
    pvps["TxTime"] = tx_time
    pvps["TxPos"] = pulses.arp_pos_ecef
    pvps["TxVel"] = pulses.arp_vel_ecef
    pvps["RcvTime"] = rcv_time
    pvps["RcvPos"] = rcv_pos
    pvps["RcvVel"] = rcv_vel
    pvps["SRPPos"] = srp_arr
    pvps["aFDOP"] = 0.0
    pvps["aFRR1"] = 0.0
    pvps["aFRR2"] = 0.0
    pvps["FX1"] = fx1_arr
    pvps["FX2"] = fx2_arr
    pvps["TOA1"] = toa1
    pvps["TOA2"] = toa2
    pvps["TDTropoSRP"] = 0.0
    pvps["SC0"] = fx0_arr
    pvps["SCSS"] = fx_step_arr

    channel_id = f"CH_{tx_pol}{rx_pol}"
    collection_start = (
        collect_start or pulses.collect_start or datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
    )
    xmltree = _build_cphd_xml(
        pulses,
        collection_id=collection_id,
        channel_id=channel_id,
        tx_pol=tx_pol,
        rx_pol=rx_pol,
        fx1_arr=fx1_arr,
        fx2_arr=fx2_arr,
        toa1=toa1,
        toa2=toa2,
        tx_time=tx_time,
        srp_arr=srp_arr,
        pvps=pvps,
        pvp_itemsize=pvp_dtype.itemsize,
        collection_start=collection_start,
        collect_type=resolved_collect_type,
        mode_type=resolved_mode_type,
    )

    schema_path = skc.VERSION_INFO[CPHD_NS]["schema"]
    schema = etree.XMLSchema(etree.parse(str(schema_path)))
    schema.assertValid(xmltree)

    meta = skc.Metadata(xmltree=xmltree)
    with out_path.open("wb") as fh:
        writer = skc.Writer(fh, meta)
        writer.write_pvp(channel_id, pvps)
        writer.write_signal(channel_id, np.ascontiguousarray(pulses.data, dtype=np.complex64))
        writer.done()
    return out_path


def read_cphd(
    path: Path,
    channel_id: str | None = None,
) -> tuple[ComplexPulseMatrix, dict[str, Any]]:
    in_path = Path(path)
    with in_path.open("rb") as fh:
        reader = skc.Reader(fh)
        xmltree = reader.metadata.xmltree
        if channel_id is None:
            found_id = xmltree.findtext("./{*}Channel/{*}RefChId")
            if found_id is None:
                found_id = xmltree.findtext("./{*}Data/{*}Channel/{*}Identifier")
            if found_id is None:
                raise ValueError(f"No CPHD channel found in {in_path}")
            channel_id = found_id

        signal, pvps = reader.read_channel(channel_id)
        reader.done()

    signal_c64 = np.asarray(signal, dtype=np.complex64)
    chan_node = None
    for node in xmltree.findall("./{*}Channel/{*}Parameters"):
        if node.findtext("./{*}Identifier") == channel_id:
            chan_node = node
            break
    tx_pol = chan_node.findtext("./{*}Polarization/{*}TxPol") if chan_node is not None else "H"
    rx_pol = chan_node.findtext("./{*}Polarization/{*}RcvPol") if chan_node is not None else "H"
    tx_pol_s = tx_pol or "H"
    rx_pol_s = rx_pol or "H"

    sc0 = np.asarray(pvps["SC0"], dtype=np.float64)
    scss = np.asarray(pvps["SCSS"], dtype=np.float64)
    fx0: float | NDArray[np.float64] = float(sc0[0]) if np.allclose(sc0, sc0[0]) else sc0
    fx_step: float | NDArray[np.float64] = float(scss[0]) if np.allclose(scss, scss[0]) else scss
    srp_all = np.asarray(pvps["SRPPos"], dtype=np.float64)
    srp: NDArray[np.float64] = srp_all[0] if np.allclose(srp_all, srp_all[0]) else srp_all

    collect_type_str = xmltree.findtext("./{*}CollectionID/{*}CollectType") or "MONOSTATIC"
    collect_type_val: Literal["MONOSTATIC", "BISTATIC"] = (
        "BISTATIC" if collect_type_str == "BISTATIC" else "MONOSTATIC"
    )
    mode_type_str = xmltree.findtext("./{*}CollectionID/{*}RadarMode/{*}ModeType") or "SPOTLIGHT"
    collect_start_str = xmltree.findtext("./{*}Global/{*}Timeline/{*}CollectionStart")
    collect_start_val = (
        datetime.fromisoformat(collect_start_str.replace("Z", "+00:00"))
        if collect_start_str
        else None
    )
    rx_pos_out = (
        np.asarray(pvps["RcvPos"], dtype=np.float64) if collect_type_val == "BISTATIC" else None
    )
    rx_vel_out = (
        np.asarray(pvps["RcvVel"], dtype=np.float64) if collect_type_val == "BISTATIC" else None
    )

    pulses = ComplexPulseMatrix(
        data=signal_c64,
        timestamps_s=np.asarray(pvps["TxTime"], dtype=np.float64),
        srp_ecef=srp,
        fx0_hz=fx0,
        fx_step_hz=fx_step,
        arp_pos_ecef=np.asarray(pvps["TxPos"], dtype=np.float64),
        arp_vel_ecef=np.asarray(pvps["TxVel"], dtype=np.float64),
        polarization=f"{tx_pol_s}{rx_pol_s}",
        rx_pos_ecef=rx_pos_out,
        rx_vel_ecef=rx_vel_out,
        collect_type=collect_type_val,
        mode_type=mode_type_str,
        collect_start=collect_start_val,
    )

    root_ns = etree.QName(xmltree.getroot()).namespace
    meta: dict[str, Any] = {
        "collection_id": xmltree.findtext("./{*}CollectionID/{*}CoreName") or "",
        "collector_name": xmltree.findtext("./{*}CollectionID/{*}CollectorName") or "",
        "collect_type": collect_type_val,
        "mode_type": mode_type_str,
        "collect_start": collect_start_str or "",
        "channel_id": channel_id,
        "schema_ns": root_ns,
        "tx_pol": tx_pol_s,
        "rx_pol": rx_pol_s,
        "num_vectors": int(signal_c64.shape[0]),
        "num_samples": int(signal_c64.shape[1]),
        "signal_format": xmltree.findtext("./{*}Data/{*}SignalArrayFormat") or "",
    }
    return pulses, meta


def validate_cphd(path: Path) -> list[str]:
    in_path = Path(path)
    errors: list[str] = []
    try:
        with in_path.open("rb") as fh:
            reader = skc.Reader(fh)
            xmltree = reader.metadata.xmltree
            reader.done()
        root_ns = etree.QName(xmltree.getroot()).namespace
        info = skc.VERSION_INFO.get(root_ns)
        if info is None:
            return [f"Unsupported CPHD namespace: {root_ns}"]
        schema = etree.XMLSchema(etree.parse(str(info["schema"])))
        if not schema.validate(xmltree):
            errors.extend(f"XSD: {err.message}" for err in schema.error_log)
    except Exception as exc:
        return [f"Failed to parse CPHD file: {exc}"]

    if errors:
        return errors

    with in_path.open("rb") as fh:
        consistency = CphdConsistency.from_file(fh)
        consistency.check("check_against_schema")
    if consistency.failures():
        for name, msgs in consistency.failures().items():
            for msg in msgs:
                errors.append(f"{name}: {msg}")
    return errors
