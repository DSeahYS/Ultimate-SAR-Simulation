from __future__ import annotations

import math
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lxml.etree as etree
import numpy as np
import sarkit.sicd as sks
import sarkit.wgs84 as wgs84
from numpy.typing import NDArray
from sarkit.verification import SicdConsistency

SICD_NS = "urn:SICD:1.3.0"
C0_MPS = 299_792_458.0


def _default_geometry() -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    scp_llh = np.array([37.0, -122.0, 0.0], dtype=np.float64)
    scp_ecf = np.asarray(wgs84.geodetic_to_cartesian(scp_llh), dtype=np.float64)
    east = np.asarray(wgs84.east(scp_llh), dtype=np.float64)
    north = np.asarray(wgs84.north(scp_llh), dtype=np.float64)
    up = np.asarray(wgs84.up(scp_llh), dtype=np.float64)
    slant_range_m = 10_000.0
    graze_rad = np.deg2rad(45.0)
    # Place ARP north of SCP, moving east (right-looking) so u_row x u_col points away from Earth.
    arp_pos = scp_ecf + slant_range_m * (np.cos(graze_rad) * north + np.sin(graze_rad) * up)
    arp_vel = 100.0 * east
    return scp_ecf, arp_pos, arp_vel


def _unit(vec: NDArray[np.float64]) -> NDArray[np.float64]:
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0:
        raise ValueError("Cannot normalize zero vector")
    return vec / norm


def _set_path(xh: Any, root: etree._Element, path: str, val: Any) -> etree._Element:
    elem = root
    for part in path.split("/"):
        child = elem.find(f"{{{SICD_NS}}}{part}")
        if child is None:
            child = etree.SubElement(elem, f"{{{SICD_NS}}}{part}")
        elem = child
    xh.set_elem(elem, val)
    return elem


def _build_sicd_xml(
    shape: tuple[int, int],
    meta: dict[str, Any],
) -> etree._ElementTree:
    n_rows, n_cols = shape
    default_scp, default_arp, default_vel = _default_geometry()

    collector_name = str(meta.get("collector_name", "SARSIM"))
    core_name = str(meta.get("core_name", "SARSIM_DEMO"))
    classification = str(meta.get("classification", "UNCLASSIFIED"))
    collect_start = meta.get("collect_start", datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC))
    if isinstance(collect_start, str):
        collect_start = datetime.fromisoformat(collect_start)

    arp_hist_raw = meta.get("arp_pos_history_ecf")
    tx_time_raw = meta.get("tx_time_s")
    arp_hist = np.asarray(arp_hist_raw, dtype=np.float64) if arp_hist_raw is not None else None
    tx_time = np.asarray(tx_time_raw, dtype=np.float64) if tx_time_raw is not None else None
    use_curved_poly = (
        arp_hist is not None
        and tx_time is not None
        and arp_hist.ndim == 2
        and arp_hist.shape[1] == 3
        and tx_time.ndim == 1
        and arp_hist.shape[0] == tx_time.shape[0]
        and arp_hist.shape[0] >= 4
    )

    scp_ecf = np.asarray(meta.get("scp_ecf", default_scp), dtype=np.float64)
    scp_llh = np.asarray(wgs84.cartesian_to_geodetic(scp_ecf), dtype=np.float64)
    if use_curved_poly:
        assert arp_hist is not None and tx_time is not None
        t_rel = tx_time - tx_time[0]
        collect_duration = float(meta.get("collect_duration_s", max(float(t_rel[-1]), 1e-6)))
        mid_idx = arp_hist.shape[0] // 2
        scp_time = float(t_rel[mid_idx])
        deg = min(5, int(arp_hist.shape[0]) - 1)
        arp_poly = np.column_stack(
            [
                np.polynomial.Polynomial.fit(t_rel, arp_hist[:, axis], deg).convert().coef
                for axis in range(3)
            ]
        )
        arp_pos = (
            np.asarray(meta["arp_pos_ecf"], dtype=np.float64)
            if meta.get("arp_pos_ecf") is not None
            else arp_hist[mid_idx]
        )
        if meta.get("arp_vel_ecf") is not None:
            arp_vel = np.asarray(meta["arp_vel_ecf"], dtype=np.float64)
        else:
            arp_vel = np.asarray(
                np.polynomial.polynomial.polyval(
                    scp_time, np.polynomial.polynomial.polyder(arp_poly, m=1)
                ),
                dtype=np.float64,
            ).reshape(3)
    else:
        collect_duration = float(meta.get("collect_duration_s", 1.0))
        scp_time = 0.5 * collect_duration
        arp_pos = np.asarray(meta.get("arp_pos_ecf", default_arp), dtype=np.float64)
        arp_vel = np.asarray(meta.get("arp_vel_ecf", default_vel), dtype=np.float64)
        arp_origin = arp_pos - scp_time * arp_vel
        arp_poly = np.vstack([arp_origin, arp_vel])

    up = np.asarray(wgs84.up(scp_llh), dtype=np.float64)
    los_from_arp = scp_ecf - arp_pos
    if meta.get("u_row_ecf") is not None:
        u_row = _unit(np.asarray(meta["u_row_ecf"], dtype=np.float64))
    else:
        row_proj = los_from_arp - np.dot(los_from_arp, up) * up
        if float(np.linalg.norm(row_proj)) <= 1e-3:
            raise ValueError("Nadir geometry: horizontal LOS projection norm must be > 1e-3 m")
        u_row = _unit(row_proj)

    if meta.get("u_col_ecf") is not None:
        u_col = _unit(np.asarray(meta["u_col_ecf"], dtype=np.float64))
    else:
        u_col = _unit(np.cross(up, u_row))
        if float(np.dot(u_col, arp_vel)) < 0.0:
            u_col = -u_col

    row_ss = float(meta.get("row_ss_m", 1.0))
    col_ss = float(meta.get("col_ss_m", 1.0))
    center_freq_hz = float(meta.get("center_freq_hz", 9.6e9))
    bandwidth_hz = float(meta.get("bandwidth_hz", 150.0e6))
    tx_pol = str(meta.get("tx_pol", "H"))
    rx_pol = str(meta.get("rx_pol", "H"))
    tx_rcv_pol = f"{tx_pol}:{rx_pol}"
    mode_type = str(meta.get("mode_type", "SPOTLIGHT"))
    image_form_algo = str(meta.get("image_form_algo", "OTHER"))

    scp_row = n_rows // 2
    scp_col = n_cols // 2
    cos_graze = max(abs(float(np.dot(_unit(los_from_arp), u_row))), 1e-6)
    row_kctr = (2.0 * center_freq_hz / C0_MPS) * cos_graze
    if meta.get("row_imp_resp_bw") is not None:
        row_bw = float(meta["row_imp_resp_bw"])
        if row_bw <= 0.0:
            raise ValueError(f"row_imp_resp_bw must be > 0, got {row_bw}")
    elif "bandwidth_hz" in meta and bandwidth_hz > 0.0:
        row_bw = min((2.0 * bandwidth_hz / C0_MPS) * cos_graze, 1.0 / row_ss)
    else:
        row_bw = 0.8 / row_ss

    if meta.get("col_imp_resp_bw") is not None:
        col_bw = float(meta["col_imp_resp_bw"])
        if col_bw <= 0.0:
            raise ValueError(f"col_imp_resp_bw must be > 0, got {col_bw}")
    elif "aperture_angle_rad" in meta and float(meta["aperture_angle_rad"]) > 0.0:
        ap_rad = float(meta["aperture_angle_rad"])
        col_bw = min((2.0 * center_freq_hz / C0_MPS) * 2.0 * math.sin(0.5 * ap_rad), 1.0 / col_ss)
    else:
        col_bw = 0.8 / col_ss

    wid_factor = (1.18 if meta.get("window") else 1.0) * 0.886
    row_wid = wid_factor / row_bw
    col_wid = wid_factor / col_bw

    root = etree.Element(f"{{{SICD_NS}}}SICD", nsmap={None: SICD_NS})
    tree = etree.ElementTree(root)
    xh = sks.XmlHelper(tree)

    _set_path(xh, root, "CollectionInfo/CollectorName", collector_name)
    _set_path(xh, root, "CollectionInfo/CoreName", core_name)
    _set_path(xh, root, "CollectionInfo/RadarMode/ModeType", mode_type)
    _set_path(xh, root, "CollectionInfo/Classification", classification)

    _set_path(xh, root, "ImageData/PixelType", "RE32F_IM32F")
    _set_path(xh, root, "ImageData/NumRows", n_rows)
    _set_path(xh, root, "ImageData/NumCols", n_cols)
    _set_path(xh, root, "ImageData/FirstRow", 0)
    _set_path(xh, root, "ImageData/FirstCol", 0)
    _set_path(xh, root, "ImageData/FullImage/NumRows", n_rows)
    _set_path(xh, root, "ImageData/FullImage/NumCols", n_cols)
    _set_path(xh, root, "ImageData/SCPPixel", np.array([scp_row, scp_col], dtype=np.int64))

    _set_path(xh, root, "GeoData/EarthModel", "WGS_84")
    _set_path(xh, root, "GeoData/SCP/ECF", scp_ecf)
    _set_path(xh, root, "GeoData/SCP/LLH", scp_llh)

    corners_rc = [
        (0, 0),
        (0, n_cols - 1),
        (n_rows - 1, n_cols - 1),
        (n_rows - 1, 0),
    ]
    gd_elem = root.find(f"{{{SICD_NS}}}GeoData")
    assert gd_elem is not None
    ic_parent = etree.SubElement(gd_elem, f"{{{SICD_NS}}}ImageCorners")
    corner_names = ("1:FRFC", "2:FRLC", "3:LRLC", "4:LRFC")
    for name, (r_idx, c_idx) in zip(corner_names, corners_rc, strict=True):
        pt_ecf = scp_ecf + (r_idx - scp_row) * row_ss * u_row + (c_idx - scp_col) * col_ss * u_col
        pt_llh = wgs84.cartesian_to_geodetic(pt_ecf)
        icp = etree.SubElement(ic_parent, f"{{{SICD_NS}}}ICP", index=name)
        lat_el = etree.SubElement(icp, f"{{{SICD_NS}}}Lat")
        lat_el.text = f"{float(pt_llh[0]):.10f}"
        lon_el = etree.SubElement(icp, f"{{{SICD_NS}}}Lon")
        lon_el.text = f"{float(pt_llh[1]):.10f}"

    _set_path(xh, root, "Grid/ImagePlane", "GROUND")
    _set_path(xh, root, "Grid/Type", "RGAZIM")
    _set_path(xh, root, "Grid/TimeCOAPoly", np.array([[scp_time]], dtype=np.float64))

    _set_path(xh, root, "Grid/Row/UVectECF", u_row)
    _set_path(xh, root, "Grid/Row/SS", row_ss)
    _set_path(xh, root, "Grid/Row/ImpRespWid", row_wid)
    _set_path(xh, root, "Grid/Row/Sgn", -1)
    _set_path(xh, root, "Grid/Row/ImpRespBW", row_bw)
    _set_path(xh, root, "Grid/Row/KCtr", row_kctr)
    _set_path(xh, root, "Grid/Row/DeltaK1", -0.5 * row_bw)
    _set_path(xh, root, "Grid/Row/DeltaK2", 0.5 * row_bw)

    _set_path(xh, root, "Grid/Col/UVectECF", u_col)
    _set_path(xh, root, "Grid/Col/SS", col_ss)
    _set_path(xh, root, "Grid/Col/ImpRespWid", col_wid)
    _set_path(xh, root, "Grid/Col/Sgn", -1)
    _set_path(xh, root, "Grid/Col/ImpRespBW", col_bw)
    _set_path(xh, root, "Grid/Col/KCtr", 0.0)
    _set_path(xh, root, "Grid/Col/DeltaK1", -0.5 * col_bw)
    _set_path(xh, root, "Grid/Col/DeltaK2", 0.5 * col_bw)

    _set_path(xh, root, "Timeline/CollectStart", collect_start.astimezone(UTC))
    _set_path(xh, root, "Timeline/CollectDuration", collect_duration)

    _set_path(xh, root, "Position/ARPPoly", arp_poly)

    tx_fmin = center_freq_hz - 0.5 * bandwidth_hz
    tx_fmax = center_freq_hz + 0.5 * bandwidth_hz
    _set_path(xh, root, "RadarCollection/TxFrequency/Min", tx_fmin)
    _set_path(xh, root, "RadarCollection/TxFrequency/Max", tx_fmax)
    _set_path(xh, root, "RadarCollection/TxPolarization", tx_pol)
    chan_el = _set_path(
        xh,
        root,
        "RadarCollection/RcvChannels/ChanParameters/TxRcvPolarization",
        tx_rcv_pol,
    ).getparent()
    assert chan_el is not None
    chan_el.set("index", "1")
    rcv_el = chan_el.getparent()
    assert rcv_el is not None
    rcv_el.set("size", "1")

    t_start_proc = float(meta.get("t_start_proc", 0.0))
    az_autofocus = str(meta.get("az_autofocus", "NO"))
    rg_autofocus = str(meta.get("rg_autofocus", "NO"))
    _set_path(xh, root, "ImageFormation/RcvChanProc/NumChanProc", 1)
    _set_path(xh, root, "ImageFormation/RcvChanProc/ChanIndex", 1)
    _set_path(xh, root, "ImageFormation/TxRcvPolarizationProc", tx_rcv_pol)
    _set_path(xh, root, "ImageFormation/TStartProc", t_start_proc)
    _set_path(xh, root, "ImageFormation/TEndProc", collect_duration)
    _set_path(xh, root, "ImageFormation/TxFrequencyProc/MinProc", tx_fmin)
    _set_path(xh, root, "ImageFormation/TxFrequencyProc/MaxProc", tx_fmax)
    _set_path(xh, root, "ImageFormation/ImageFormAlgo", image_form_algo)
    _set_path(xh, root, "ImageFormation/STBeamComp", "NO")
    _set_path(xh, root, "ImageFormation/ImageBeamComp", "NO")
    _set_path(xh, root, "ImageFormation/AzAutofocus", az_autofocus)
    _set_path(xh, root, "ImageFormation/RgAutofocus", rg_autofocus)

    scpcoa_el = sks.compute_scp_coa(tree)
    root.append(scpcoa_el)

    noise_level_db = meta.get("noise_level_db")
    if noise_level_db is not None:
        noise_val = float(noise_level_db)
        if math.isfinite(noise_val):
            _set_path(xh, root, "Radiometric/NoiseLevel/NoiseLevelType", "ABSOLUTE")
            _set_path(
                xh,
                root,
                "Radiometric/NoiseLevel/NoisePoly",
                np.array([[noise_val]], dtype=np.float64),
            )
    return tree


def write_sicd(
    path: Path,
    image: NDArray[Any],
    *,
    meta: dict[str, Any] | None = None,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = np.ascontiguousarray(image, dtype=np.complex64)
    if img.ndim != 2 or img.shape[0] < 1 or img.shape[1] < 1:
        raise ValueError(f"SICD image must be non-empty 2D array, got {img.shape}")

    meta_dict = dict(meta) if meta is not None else {}
    xmltree = _build_sicd_xml(img.shape, meta_dict)

    schema_path = sks.VERSION_INFO[SICD_NS]["schema"]
    schema = etree.XMLSchema(etree.parse(str(schema_path)))
    schema.assertValid(xmltree)

    collector_name = str(meta_dict.get("collector_name", "SARSIM"))
    core_name = str(meta_dict.get("core_name", "SARSIM_DEMO"))
    sec = sks.NitfSecurityFields(clas="U")
    nitf_meta = sks.NitfMetadata(
        xmltree=xmltree,
        file_header_part=sks.NitfFileHeaderPart(
            ostaid="SARSIM",
            ftitle=core_name[:80],
            security=sec,
        ),
        im_subheader_part=sks.NitfImSubheaderPart(
            isorce=collector_name[:42],
            security=sec,
        ),
        de_subheader_part=sks.NitfDeSubheaderPart(security=sec),
    )

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=out_path.parent,
            suffix=".sicd.tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            writer = sks.NitfWriter(fh, nitf_meta)
            writer.write_image(img)
            writer.close()
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def read_sicd(path: Path) -> tuple[NDArray[np.complex64], dict[str, Any]]:
    in_path = Path(path)
    with in_path.open("rb") as fh:
        reader = sks.NitfReader(fh)
        img = np.asarray(reader.read_image(), dtype=np.complex64)
        xmltree = reader.metadata.xmltree
        reader.done()

    root_ns = etree.QName(xmltree.getroot()).namespace
    scp_ecf = np.array(
        [
            float(xmltree.findtext("./{*}GeoData/{*}SCP/{*}ECF/{*}X") or 0.0),
            float(xmltree.findtext("./{*}GeoData/{*}SCP/{*}ECF/{*}Y") or 0.0),
            float(xmltree.findtext("./{*}GeoData/{*}SCP/{*}ECF/{*}Z") or 0.0),
        ],
        dtype=np.float64,
    )
    meta: dict[str, Any] = {
        "collector_name": xmltree.findtext("./{*}CollectionInfo/{*}CollectorName") or "",
        "core_name": xmltree.findtext("./{*}CollectionInfo/{*}CoreName") or "",
        "pixel_type": xmltree.findtext("./{*}ImageData/{*}PixelType") or "",
        "num_rows": int(img.shape[0]),
        "num_cols": int(img.shape[1]),
        "scp_ecf": scp_ecf,
        "row_ss_m": float(xmltree.findtext("./{*}Grid/{*}Row/{*}SS") or 0.0),
        "col_ss_m": float(xmltree.findtext("./{*}Grid/{*}Col/{*}SS") or 0.0),
        "collect_start": xmltree.findtext("./{*}Timeline/{*}CollectStart") or "",
        "tx_pol": xmltree.findtext("./{*}RadarCollection/{*}TxPolarization") or "",
        "tx_rcv_pol": xmltree.findtext("./{*}ImageFormation/{*}TxRcvPolarizationProc") or "",
        "schema_ns": root_ns,
    }
    return img, meta


def validate_sicd(path: Path) -> list[str]:
    in_path = Path(path)
    errors: list[str] = []
    try:
        with in_path.open("rb") as fh:
            reader = sks.NitfReader(fh)
            xmltree = reader.metadata.xmltree
            reader.done()
        root_ns = etree.QName(xmltree.getroot()).namespace
        info = sks.VERSION_INFO.get(root_ns)
        if info is None:
            return [f"Unsupported SICD namespace: {root_ns}"]
        schema = etree.XMLSchema(etree.parse(str(info["schema"])))
        if not schema.validate(xmltree):
            errors.extend(f"XSD: {err.message}" for err in schema.error_log)
    except Exception as exc:
        return [f"Failed to parse SICD file: {exc}"]

    if errors:
        return errors

    with in_path.open("rb") as fh:
        consistency = SicdConsistency.from_file(fh)
        consistency.check("check_against_schema")
    if consistency.failures():
        for name, msgs in consistency.failures().items():
            for msg in msgs:
                errors.append(f"{name}: {msg}")
    return errors
