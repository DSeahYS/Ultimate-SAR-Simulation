"""ATR synthetic dataset generation, 3D-to-pixel projection, and ML exporters."""

from sarsim.dataset.exporters import export_coco_json, export_webdataset_tar
from sarsim.dataset.generator import (
    DatasetSampleRecord,
    DatasetSweepConfig,
    DatasetTargetSpec,
    assign_split,
    generate_atr_dataset,
    load_sweep_config,
)
from sarsim.dataset.projector import (
    GridMetadata,
    coco_rle_to_mask,
    grid_meta_from_fastsar_meta,
    mask_to_coco_polygon,
    mask_to_coco_rle,
    project_bbox_xywh,
    project_vertices_to_pixels,
    rasterize_mesh_mask,
)

__all__ = [
    "DatasetSampleRecord",
    "DatasetSweepConfig",
    "DatasetTargetSpec",
    "GridMetadata",
    "assign_split",
    "coco_rle_to_mask",
    "export_coco_json",
    "export_webdataset_tar",
    "generate_atr_dataset",
    "grid_meta_from_fastsar_meta",
    "load_sweep_config",
    "mask_to_coco_polygon",
    "mask_to_coco_rle",
    "project_bbox_xywh",
    "project_vertices_to_pixels",
    "rasterize_mesh_mask",
]
