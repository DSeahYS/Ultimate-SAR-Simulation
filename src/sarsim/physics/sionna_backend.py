from __future__ import annotations

import weakref

import numpy as np

from sarsim.contracts.types import BounceEventTable, PlatformStateTable
from sarsim.physics.bvh_transport import (
    _intersect_any,
    _intersect_closest,
    has_functional_optix,
)
from sarsim.physics.polarimetry import _po_bounce_jones, _pol_basis, coherent_jones_sum
from sarsim.physics.pulse_loop import _make_ray_grid, _trace_single_pulse, trace_local_scene_pulses
from sarsim.physics.scene_compile import (
    _BVH_SENTINEL,
    BackendMode,
    FloatArray,
    SceneTriangleSet,
    _build_threaded_bvh,
    _ensure_variant,
    _GpuSceneBuffers,
    _upload_scene,
    build_scene_triangles,
    build_triangle_set_from_mesh,
)
from sarsim.schema.scenario import ScenarioSpec
from sarsim.trajectory._frames import ecef_to_enu, ecef_to_geodetic

__all__ = [
    "BackendMode",
    "FloatArray",
    "SceneTriangleSet",
    "SionnaRTBackend",
    "_BVH_SENTINEL",
    "_GpuSceneBuffers",
    "_build_threaded_bvh",
    "_ensure_variant",
    "_intersect_any",
    "_intersect_closest",
    "_po_bounce_jones",
    "_pol_basis",
    "_upload_scene",
    "build_scene_triangles",
    "build_triangle_set_from_mesh",
    "coherent_jones_sum",
    "has_functional_optix",
]


class SionnaRTBackend:
    """GPU PO-SBR full-polarimetric ray-tube integrator on Dr.Jit/Mitsuba 3.

    Automatically uses Mitsuba OptiX ``scene.ray_intersect`` when a functional
    OptiX runtime (exporting ``optixQueryFunctionTable``) is available, and
    otherwise executes a pure Dr.Jit CUDA ray tracer (direct Moller-Trumbore
    for small scenes, stackless threaded BVH for larger meshes) on ``sm_120``.
    Fresnel dielectric reflection coefficients reuse ``sionna.rt.utils``.
    """

    def __init__(
        self,
        max_bounces: int = 5,
        rays_per_lambda: float = 4.0,
        max_rays: int = 250_000,
        range_bin_m: float = 0.05,
        backend_mode: BackendMode = "auto",
        allow_cpu: bool = False,
        min_cos_ti: float = 0.1,
    ) -> None:
        if max_bounces < 1:
            raise ValueError("max_bounces must be >= 1")
        if rays_per_lambda <= 0.0:
            raise ValueError("rays_per_lambda must be > 0")
        if max_rays < 1:
            raise ValueError("max_rays must be >= 1")
        if range_bin_m <= 0.0:
            raise ValueError("range_bin_m must be > 0")

        self.max_bounces = int(max_bounces)
        self.rays_per_lambda = float(rays_per_lambda)
        self.max_rays = int(max_rays)
        self.range_bin_m = float(range_bin_m)
        self.backend_mode: BackendMode = backend_mode
        self.allow_cpu = bool(allow_cpu)
        self.min_cos_ti = float(min_cos_ti)

        self.variant = _ensure_variant(allow_cpu=self.allow_cpu)
        self.optix_available, self.optix_detail = has_functional_optix()
        if backend_mode == "mitsuba_optix":
            if not self.optix_available:
                raise RuntimeError(
                    f"backend_mode='mitsuba_optix' requested, but OptiX unavailable: "
                    f"{self.optix_detail}"
                )
            self.backend_used = "mitsuba_optix"
        elif backend_mode == "drjit_cuda_bvh":
            self.backend_used = "drjit_cuda_bvh"
        else:
            self.backend_used = "mitsuba_optix" if self.optix_available else "drjit_cuda_bvh"

        self._scene_cache_ref: weakref.ReferenceType[SceneTriangleSet] | None = None
        self._gpu_scene: _GpuSceneBuffers | None = None

    def _get_gpu_scene(self, scene: SceneTriangleSet) -> _GpuSceneBuffers:
        cached_scene = self._scene_cache_ref() if self._scene_cache_ref is not None else None
        if cached_scene is None:
            self._scene_cache_ref = None
            self._gpu_scene = None
        if self._gpu_scene is None or cached_scene is not scene:
            self._gpu_scene = _upload_scene(scene, use_optix=(self.backend_used == "mitsuba_optix"))
            self._scene_cache_ref = weakref.ref(scene)
        return self._gpu_scene

    def _make_ray_grid(
        self,
        scene: SceneTriangleSet,
        scene_center: FloatArray,
        u_hat: FloatArray,
        h_hat: FloatArray,
        v_hat: FloatArray,
        wavelength_m: float,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, float, float]:
        return _make_ray_grid(
            scene,
            scene_center,
            u_hat,
            h_hat,
            v_hat,
            wavelength_m,
            self.rays_per_lambda,
            self.max_rays,
        )

    def _trace_single_pulse(
        self,
        bufs: _GpuSceneBuffers,
        scene: SceneTriangleSet,
        pulse_idx: int,
        arp_enu: FloatArray,
        scene_center: FloatArray,
        freq_hz: float,
    ) -> tuple[
        list[int],
        list[int],
        list[float],
        list[float],
        list[np.ndarray],
        list[str],
        list[np.ndarray],
    ]:
        return _trace_single_pulse(
            bufs,
            scene,
            pulse_idx,
            arp_enu,
            scene_center,
            freq_hz,
            max_bounces=self.max_bounces,
            rays_per_lambda=self.rays_per_lambda,
            max_rays=self.max_rays,
            range_bin_m=self.range_bin_m,
            min_cos_ti=self.min_cos_ti,
        )

    def trace_local_scene(
        self,
        scene: SceneTriangleSet,
        arp_enu: FloatArray,
        freq_hz: float,
        scene_center: FloatArray | None = None,
    ) -> BounceEventTable:
        """Trace a local ENU scene for platform positions ``arp_enu`` of shape ``(N, 3)``."""
        bufs = self._get_gpu_scene(scene)
        return trace_local_scene_pulses(
            bufs,
            scene,
            arp_enu,
            freq_hz,
            scene_center=scene_center,
            max_bounces=self.max_bounces,
            rays_per_lambda=self.rays_per_lambda,
            max_rays=self.max_rays,
            range_bin_m=self.range_bin_m,
            min_cos_ti=self.min_cos_ti,
        )

    def trace(
        self,
        scenario: ScenarioSpec,
        platform: PlatformStateTable,
    ) -> BounceEventTable:
        """Trace ``scenario`` along ``platform`` (conforms to ``RayTracerBackend``)."""
        scene = build_scene_triangles(scenario)
        if platform.aim_point_ecef.ndim == 1:
            ref_ecef = platform.aim_point_ecef
        else:
            ref_ecef = platform.aim_point_ecef[platform.aim_point_ecef.shape[0] // 2]
        lat0, lon0, alt0 = ecef_to_geodetic(ref_ecef)
        arp_enu = ecef_to_enu(
            platform.arp_pos_ecef,
            float(lat0),
            float(lon0),
            float(alt0),
        )
        return self.trace_local_scene(
            scene=scene,
            arp_enu=arp_enu,
            freq_hz=float(scenario.waveform.center_freq_hz),
            scene_center=np.zeros(3, dtype=np.float64),
        )
