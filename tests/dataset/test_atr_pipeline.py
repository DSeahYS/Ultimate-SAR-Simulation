from __future__ import annotations

import io
import json
import math
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sarsim.cli import main
from sarsim.dataset import (
    DatasetSampleRecord,
    DatasetSweepConfig,
    DatasetTargetSpec,
    GridMetadata,
    assign_split,
    coco_rle_to_mask,
    export_coco_json,
    export_webdataset_tar,
    generate_atr_dataset,
    grid_meta_from_fastsar_meta,
    load_sweep_config,
    mask_to_coco_polygon,
    mask_to_coco_rle,
    project_bbox_xywh,
    project_vertices_to_pixels,
    rasterize_mesh_mask,
)
from sarsim.dataset.generator import RenderedSample
from sarsim.trajectory._frames import enu_basis, geodetic_to_ecef

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures"
BENCH_DIR = FIXTURES_DIR / "benchmarks"
SCENARIO_DIR = FIXTURES_DIR / "scenarios"


def _synthetic_renderer(
    cfg: DatasetSweepConfig,
    target: DatasetTargetSpec,
    az_deg: float,
    dep_deg: float,
    pol: str,
    snr_db: float | None,
    seed: int,
    sicd_path: Path,
) -> RenderedSample:
    del pol, snr_db, seed
    n_rows, n_cols = cfg.grid_size
    row_ss, col_ss = cfg.pixel_spacing_m
    sicd_path.parent.mkdir(parents=True, exist_ok=True)
    sicd_path.write_bytes(b"SYNTHETIC_SICD")

    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1]], dtype=np.int64)
    az = math.radians(az_deg)
    dep = math.radians(dep_deg)
    e2 = np.array([-math.cos(az), -math.sin(az), 0.0], dtype=np.float64)
    e1 = np.array([math.sin(az), -math.cos(az), 0.0], dtype=np.float64)
    los = np.array(
        [math.cos(dep) * math.cos(az), math.cos(dep) * math.sin(az), math.sin(dep)],
        dtype=np.float64,
    )
    grid_meta = GridMetadata(
        shape=(n_rows, n_cols),
        row_ss_m=row_ss,
        col_ss_m=col_ss,
        e1=e1,
        e2=e2,
        center=np.zeros(3, dtype=np.float64),
        los_vec=los,
        plane="ground",
    )
    img = np.zeros((n_rows, n_cols), dtype=np.complex64)
    img[n_rows // 2, n_cols // 2] = 10.0 + 3.0j
    if target.category_id == 2:
        img[n_rows // 2, n_cols // 2] = 8.0 - 4.0j
    return RenderedSample(
        image_complex=img,
        grid_meta=grid_meta,
        vertices_enu=verts,
        faces=faces,
        freq_hz=cfg.center_freq_hz,
        bandwidth_hz=cfg.bandwidth_hz,
        row_ss_m=row_ss,
        col_ss_m=col_ss,
        algorithm=cfg.algorithm,
    )


def test_project_vertices_ground_layover_and_slc() -> None:
    # Radar located south of origin at 45 deg grazing angle; e2 points north (away from radar).
    g = 45.0
    los = np.array([0.0, -math.cos(math.radians(g)), math.sin(math.radians(g))], dtype=np.float64)
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    meta_ortho = GridMetadata(
        shape=(64, 64),
        row_ss_m=0.5,
        col_ss_m=0.5,
        e1=np.array([1.0, 0.0, 0.0]),
        e2=np.array([0.0, 1.0, 0.0]),
    )
    px_ortho = project_vertices_to_pixels(verts, meta_ortho)
    assert px_ortho.shape == (3, 2)
    assert np.allclose(px_ortho[0], [32.0, 32.0])
    assert np.allclose(px_ortho[1], [30.0, 36.0])
    assert np.allclose(px_ortho[2], [32.0, 32.0])

    # Ground-plane projection with LOS shifts (0, 0, +1 m) toward radar by -tan(45 deg) = -1 m.
    meta_layover = GridMetadata(
        shape=(64, 64),
        row_ss_m=0.5,
        col_ss_m=0.5,
        e1=np.array([1.0, 0.0, 0.0]),
        e2=np.array([0.0, 1.0, 0.0]),
        los_vec=los,
        plane="ground",
    )
    px_layover = project_vertices_to_pixels(verts, meta_layover)
    assert np.allclose(px_layover[0], [32.0, 32.0])
    assert np.allclose(px_layover[2], [30.0, 32.0], atol=1.0e-6)

    # grazing_angle_deg without explicit los_vec produces identical layover shift.
    meta_graze = GridMetadata(
        shape=(64, 64),
        row_ss_m=0.5,
        col_ss_m=0.5,
        e1=np.array([1.0, 0.0, 0.0]),
        e2=np.array([0.0, 1.0, 0.0]),
        grazing_angle_deg=g,
        plane="ground",
    )
    assert np.allclose(project_vertices_to_pixels(verts, meta_graze), px_layover, atol=1.0e-6)

    # Slant-range (SLC) projection foreshortens height by -sin(45 deg) = -0.7071 m (-1.4142 px).
    meta_slc = GridMetadata(
        shape=(64, 64),
        row_ss_m=0.5,
        col_ss_m=0.5,
        e1=np.array([1.0, 0.0, 0.0]),
        e2=np.array([0.0, 1.0, 0.0]),
        los_vec=los,
        plane="slc",
    )
    px_slc = project_vertices_to_pixels(verts, meta_slc)
    assert np.allclose(px_slc[2], [32.0 - math.sin(math.radians(g)) / 0.5, 32.0], atol=1.0e-6)


def test_grid_meta_from_fastsar_ecf_conversion() -> None:
    lat0, lon0, alt0 = 37.0, -122.0, 0.0
    scp_ecf = geodetic_to_ecef(lat0, lon0, alt0)
    rot_enu = enu_basis(lat0, lon0)
    u_col_ecf = rot_enu @ np.array([0.0, 1.0, 0.0])  # north
    u_row_ecf = rot_enu @ np.array([1.0, 0.0, 0.0])  # east

    fs_meta = {
        "sicd_shape": [128, 128],
        "row_ss_m": 0.25,
        "col_ss_m": 0.5,
        "scp_ecf": scp_ecf.tolist(),
        "u_row_ecf": u_row_ecf.tolist(),
        "u_col_ecf": u_col_ecf.tolist(),
    }
    gm = grid_meta_from_fastsar_meta(fs_meta)
    px = project_vertices_to_pixels(np.array([[1.0, 2.0, 0.0]]), gm)
    assert np.allclose(px[0], [64.0 + 4.0, 64.0 + 4.0], atol=1.0e-6)


def test_bbox_clamping_rasterize_and_coco_rle_roundtrip() -> None:
    meta = GridMetadata(
        shape=(32, 40),
        row_ss_m=0.5,
        col_ss_m=0.5,
        e1=np.array([1.0, 0.0, 0.0]),
        e2=np.array([0.0, 1.0, 0.0]),
    )
    # Vertex extends beyond grid borders -> bbox must clamp to [0, W] x [0, H].
    verts_edge = np.array([[-12.0, -10.0, 0.0], [15.0, 12.0, 0.0]], dtype=np.float64)
    x, y, w, h = project_bbox_xywh(verts_edge, meta, pad_px=4.0)
    assert x == 0.0 and y == 0.0
    assert x + w == 40.0 and y + h == 32.0

    tri_verts = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]], dtype=np.float64)
    tri_faces = np.array([[0, 1, 2]], dtype=np.int64)
    mask = rasterize_mesh_mask(tri_verts, tri_faces, meta)
    assert mask.shape == (32, 40)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 1})
    assert int(mask.sum()) >= 36

    rle = mask_to_coco_rle(mask)
    assert rle["size"] == [32, 40]
    assert sum(rle["counts"]) == 32 * 40
    decoded = coco_rle_to_mask(rle)
    assert np.array_equal(decoded, mask)

    # Also test mask starting with 1 (triggers leading 0 count in COCO RLE).
    full_mask = np.ones((4, 5), dtype=np.uint8)
    full_rle = mask_to_coco_rle(full_mask)
    assert full_rle["counts"] == [0, 20]
    assert np.array_equal(coco_rle_to_mask(full_rle), full_mask)

    polys = mask_to_coco_polygon(mask)
    assert len(polys) == 1
    assert len(polys[0]) >= 6 and len(polys[0]) % 2 == 0

    # Degenerate edge-on triangle still produces a non-empty crisp line mask.
    edge_verts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 1.0]], dtype=np.float64)
    edge_mask = rasterize_mesh_mask(edge_verts, tri_faces, meta)
    assert int(edge_mask.sum()) >= 3


def test_sweep_config_validation_and_demo_fixture() -> None:
    cfg = load_sweep_config(SCENARIO_DIR / "atr_sweep_demo.yaml")
    assert cfg.name == "atr_sweep_demo"
    assert len(cfg.targets) == 2
    assert all(t.mesh_path.is_file() for t in cfg.targets)

    # Deterministic split assignment is stable across repeated calls.
    s1 = assign_split("trihedral_1m_az035p0_dep020p0_HH_snrclean", seed=42)
    s2 = assign_split("trihedral_1m_az035p0_dep020p0_HH_snrclean", seed=42)
    assert s1 == s2 and s1 in {"train", "val", "test"}

    with pytest.raises(ValueError, match="Either 'targets' or 'base_scenario_path'"):
        DatasetSweepConfig(name="empty", azimuths_deg=[45.0], depressions_deg=[30.0])


def test_generator_resume_coco_and_webdataset_roundtrip(tmp_path: Path) -> None:
    cfg = DatasetSweepConfig(
        name="synthetic_atr",
        targets=[
            DatasetTargetSpec(
                label="trihedral_1m",
                category_id=1,
                mesh_path=BENCH_DIR / "trihedral_1m.obj",
            ),
            DatasetTargetSpec(
                label="dihedral_1m",
                category_id=2,
                mesh_path=BENCH_DIR / "dihedral_1m.obj",
            ),
        ],
        azimuths_deg=[35.0, 55.0],
        depressions_deg=[20.0, 35.0],
        polarizations=["HH"],
        snr_db_levels=[None],
        seed=7,
        grid_size=(64, 64),
        pixel_spacing_m=(0.15, 0.15),
    )

    calls = 0

    def counting_renderer(
        c: DatasetSweepConfig,
        t: DatasetTargetSpec,
        az: float,
        dep: float,
        pol: str,
        snr: float | None,
        seed: int,
        sicd_path: Path,
    ) -> RenderedSample:
        nonlocal calls
        calls += 1
        return _synthetic_renderer(c, t, az, dep, pol, snr, seed, sicd_path)

    out_dir = tmp_path / "shard"
    records = generate_atr_dataset(cfg, out_dir, resume=True, sample_renderer=counting_renderer)
    assert calls == 8
    assert len(records) == 8
    assert all(rec.peak_inside_bbox for rec in records)

    manifest_lines = (out_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(manifest_lines) == 8

    # Resume must skip all 8 completed samples without invoking renderer.
    records_resumed = generate_atr_dataset(
        cfg, out_dir, resume=True, sample_renderer=counting_renderer
    )
    assert calls == 8
    assert [r.sample_id for r in records_resumed] == [r.sample_id for r in records]
    assert DatasetSampleRecord.from_dict(json.loads(manifest_lines[0])).sample_id == (
        records[0].sample_id
    )

    # COCO JSON export schema & RLE validation (both RLE and polygon modes).
    coco_rle_path = export_coco_json(records, tmp_path / "annotations_coco.json")
    coco = json.loads(coco_rle_path.read_text(encoding="utf-8"))
    for key in ("info", "licenses", "images", "annotations", "categories"):
        assert key in coco
    assert len(coco["images"]) == 8
    assert len(coco["annotations"]) == 8
    assert len(coco["categories"]) == 2
    for img_entry, ann_entry, rec in zip(
        coco["images"], coco["annotations"], records, strict=True
    ):
        assert img_entry["width"] == 64 and img_entry["height"] == 64
        assert img_entry["sar_metadata"]["azimuth_deg"] == rec.azimuth_deg
        assert ann_entry["bbox"] == [round(v, 3) for v in rec.bbox_xywh]
        assert ann_entry["iscrowd"] == 1
        assert ann_entry["area"] > 0
        decoded = coco_rle_to_mask(ann_entry["segmentation"])
        assert decoded.shape == (64, 64)
        assert int(decoded.sum()) == int(rec.mask_area_px)

    coco_poly_path = export_coco_json(
        records, tmp_path / "annotations_poly.json", segmentation_format="polygon"
    )
    coco_poly = json.loads(coco_poly_path.read_text(encoding="utf-8"))
    assert coco_poly["annotations"][0]["iscrowd"] == 0
    assert isinstance(coco_poly["annotations"][0]["segmentation"], list)

    # WebDataset .tar export roundtrip via pure stdlib tarfile.
    tar_path = export_webdataset_tar(records, tmp_path / "wds", shard_prefix="sarsim")
    assert tar_path.name == "sarsim-000000.tar"
    with tarfile.open(tar_path, mode="r") as tf:
        names = tf.getnames()
        assert len(names) == 8 * 4
        sample0 = records[0].sample_id
        for ext in (".npy", ".png", ".mask.png", ".json"):
            assert f"{sample0}{ext}" in names

        npy_member = tf.extractfile(f"{sample0}.npy")
        assert npy_member is not None
        arr = np.load(io.BytesIO(npy_member.read()), allow_pickle=False)
        assert arr.dtype == np.complex64 and arr.shape == (64, 64)
        assert np.isclose(arr[32, 32], 10.0 + 3.0j)

        png_member = tf.extractfile(f"{sample0}.png")
        assert png_member is not None
        with Image.open(io.BytesIO(png_member.read())) as im:
            assert im.size == (64, 64)

        mask_member = tf.extractfile(f"{sample0}.mask.png")
        assert mask_member is not None
        with Image.open(io.BytesIO(mask_member.read())) as mim:
            assert mim.size == (64, 64)

        json_member = tf.extractfile(f"{sample0}.json")
        assert json_member is not None
        meta = json.loads(json_member.read().decode("utf-8"))
        assert meta["sample_id"] == sample0
        assert meta["peak_inside_bbox"] is True

    # CLI parser smoke check on already-completed shard (no GPU required on resume hit).
    rc = main(
        [
            "generate-dataset",
            "--config",
            str(_write_tmp_cfg(tmp_path / "cfg.yaml", cfg)),
            "--out",
            str(out_dir),
            "--coco-out",
            str(tmp_path / "cli_coco.json"),
            "--wds-out",
            str(tmp_path / "cli_sarsim.tar"),
        ]
    )
    assert rc == 0
    assert (tmp_path / "cli_coco.json").is_file()
    assert (tmp_path / "cli_sarsim.tar").is_file()


def _write_tmp_cfg(path: Path, cfg: DatasetSweepConfig) -> Path:
    import yaml

    data = cfg.model_dump(mode="json")
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.mark.gpu
def test_gpu_atr_shard_peak_inside_bbox(tmp_path: Path) -> None:
    cfg = DatasetSweepConfig(
        name="gpu_atr_smoke",
        targets=[
            DatasetTargetSpec(
                label="trihedral_1m",
                category_id=1,
                mesh_path=BENCH_DIR / "trihedral_1m.obj",
            ),
            DatasetTargetSpec(
                label="dihedral_1m",
                category_id=2,
                mesh_path=BENCH_DIR / "dihedral_1m.obj",
            ),
        ],
        azimuths_deg=[45.0],
        depressions_deg=[25.0],
        polarizations=["HH"],
        snr_db_levels=[None],
        seed=123,
        grid_size=(64, 64),
        pixel_spacing_m=(0.15, 0.15),
        algorithm="bp",
        pulse_count=32,
        num_samples=64,
        prf_hz=32.0,
        rays_per_lambda=3.0,
        bandwidth_hz=300.0e6,
        aperture_deg=3.0,
        enable_thermal_noise=False,
    )
    records = generate_atr_dataset(cfg, tmp_path / "gpu_shard", resume=False)
    assert len(records) == 2
    for rec in records:
        assert rec.peak_inside_bbox is True, (
            f"{rec.sample_id}: peak {rec.peak_rc} outside bbox {rec.bbox_xywh}"
        )
        assert Path(rec.sicd_path).is_file()
        assert Path(rec.png_path).is_file()
        assert Path(rec.complex_npy_path).is_file()
        assert Path(rec.mask_path).is_file()
