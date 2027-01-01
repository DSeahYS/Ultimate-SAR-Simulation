import { useCallback, useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { SceneMeshData, TrajectoryPreview } from "../types";

interface SceneViewportProps {
  mesh: SceneMeshData | null;
  trajectory: TrajectoryPreview | null;
  scenarioName: string;
  squintDeg: number;
  slantRangeM: number;
}

function enuToThree(p: [number, number, number]): THREE.Vector3 {
  return new THREE.Vector3(p[0], p[2], -p[1]);
}

function disposeObjectTree(root: THREE.Object3D): void {
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh || obj instanceof THREE.Line || obj instanceof THREE.LineSegments) {
      obj.geometry.dispose();
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const mat of mats) {
        mat.dispose();
      }
    }
  });
}

function computeCameraSpherical(camera: THREE.Camera, target: THREE.Vector3): { azDeg: number; elDeg: number } {
  const offset = camera.position.clone().sub(target);
  const horiz = Math.hypot(offset.x, offset.z);
  const elDeg = THREE.MathUtils.radToDeg(Math.atan2(offset.y, Math.max(horiz, 1e-6)));
  const azDeg = THREE.MathUtils.radToDeg(Math.atan2(offset.x, offset.z));
  return { azDeg: Math.round(azDeg), elDeg: Math.round(elDeg) };
}

export function SceneViewport({
  mesh,
  trajectory,
  scenarioName,
  squintDeg,
  slantRangeM,
}: SceneViewportProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const meshGroupRef = useRef<THREE.Group | null>(null);
  const trajGroupRef = useRef<THREE.Group | null>(null);
  const targetRef = useRef<THREE.Vector3>(new THREE.Vector3(0, 0.3, 0));

  const [webglError, setWebglError] = useState<string | null>(null);
  const [camAngles, setCamAngles] = useState<{ azDeg: number; elDeg: number }>({
    azDeg: 38,
    elDeg: 28,
  });
  const [fps, setFps] = useState<number>(0);

  const resetCamera = useCallback(() => {
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!camera || !controls) return;
    camera.position.set(10.2, 6.2, 6.0);
    controls.target.copy(targetRef.current);
    controls.update();
    setCamAngles(computeCameraSpherical(camera, controls.target));
  }, []);

  const setTopCamera = useCallback(() => {
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!camera || !controls) return;
    camera.position.set(0.01, 10.5, 0.01);
    controls.target.copy(targetRef.current);
    controls.update();
    setCamAngles(computeCameraSpherical(camera, controls.target));
  }, []);

  const orbitBy90 = useCallback(() => {
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!camera || !controls) return;
    const offset = camera.position.clone().sub(controls.target);
    offset.applyAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI / 2);
    camera.position.copy(controls.target).add(offset);
    controls.update();
    setCamAngles(computeCameraSpherical(camera, controls.target));
  }, []);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false,
        preserveDrawingBuffer: true,
        powerPreference: "high-performance",
      });
    } catch (err) {
      setWebglError(err instanceof Error ? err.message : "WebGL initialization failed");
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x04070d, 1);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x04070d, 0.022);

    const width = Math.max(host.clientWidth, 1);
    const height = Math.max(host.clientHeight, 1);
    renderer.setSize(width, height);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.05, 200);
    camera.position.set(10.2, 6.2, 6.0);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 1.2;
    controls.maxDistance = 42;
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.target.copy(targetRef.current);
    controls.update();
    controlsRef.current = controls;

    // Ground plane and tactical polar/cartesian grids.
    const groundGeo = new THREE.PlaneGeometry(60, 60);
    const groundMat = new THREE.MeshStandardMaterial({
      color: 0x060c16,
      roughness: 0.92,
      metalness: 0.15,
    });
    const ground = new THREE.Mesh(groundGeo, groundMat);
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.015;
    scene.add(ground);

    const grid = new THREE.GridHelper(24, 24, 0x164e63, 0x0f1f33);
    grid.position.y = -0.01;
    scene.add(grid);

    const ringGeo = new THREE.RingGeometry(4.46, 4.52, 96);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.16,
      side: THREE.DoubleSide,
    });
    const rangeRing = new THREE.Mesh(ringGeo, ringMat);
    rangeRing.rotation.x = -Math.PI / 2;
    rangeRing.position.y = -0.005;
    scene.add(rangeRing);

    // ENU reference axes mapped to Three.js (East=+X, Up=+Y, North=-Z).
    const axesLen = 1.8;
    const makeAxis = (dir: THREE.Vector3, color: number) => {
      const geo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0, 0),
        dir.clone().multiplyScalar(axesLen),
      ]);
      return new THREE.Line(
        geo,
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.72 }),
      );
    };
    scene.add(makeAxis(new THREE.Vector3(1, 0, 0), 0xf43f5e)); // East
    scene.add(makeAxis(new THREE.Vector3(0, 1, 0), 0x10b981)); // Up
    scene.add(makeAxis(new THREE.Vector3(0, 0, -1), 0x38bdf8)); // North

    // Scene reticle at origin.
    const reticleGeo = new THREE.RingGeometry(0.14, 0.18, 32);
    const reticleMat = new THREE.MeshBasicMaterial({
      color: 0xf59e0b,
      transparent: true,
      opacity: 0.85,
      side: THREE.DoubleSide,
    });
    const reticle = new THREE.Mesh(reticleGeo, reticleMat);
    reticle.rotation.x = -Math.PI / 2;
    reticle.position.y = 0.003;
    scene.add(reticle);

    // Studio aerospace lighting.
    scene.add(new THREE.AmbientLight(0x94a3b8, 0.45));
    scene.add(new THREE.HemisphereLight(0x38bdf8, 0x0f172a, 0.95));

    const keyLight = new THREE.DirectionalLight(0xe0f2fe, 2.1);
    keyLight.position.set(8, 12, 9);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x22d3ee, 1.35);
    rimLight.position.set(-9, 6, -8);
    scene.add(rimLight);

    const fillLight = new THREE.DirectionalLight(0xfbbf24, 0.55);
    fillLight.position.set(4, 2, -10);
    scene.add(fillLight);

    const meshGroup = new THREE.Group();
    const trajGroup = new THREE.Group();
    scene.add(meshGroup);
    scene.add(trajGroup);
    meshGroupRef.current = meshGroup;
    trajGroupRef.current = trajGroup;

    const resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const w = Math.max(Math.floor(entry.contentRect.width), 1);
      const h = Math.max(Math.floor(entry.contentRect.height), 1);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(host);

    let lastAngleUpdate = 0;
    const onControlChange = () => {
      const now = performance.now();
      if (now - lastAngleUpdate > 80) {
        lastAngleUpdate = now;
        setCamAngles(computeCameraSpherical(camera, controls.target));
      }
    };
    controls.addEventListener("change", onControlChange);

    let rafId = 0;
    let frameCount = 0;
    let fpsWindowStart = performance.now();
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);

      frameCount += 1;
      const now = performance.now();
      const dt = now - fpsWindowStart;
      if (dt >= 500) {
        setFps(Math.round((frameCount * 1000) / dt));
        frameCount = 0;
        fpsWindowStart = now;
      }
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      controls.removeEventListener("change", onControlChange);
      resizeObserver.disconnect();
      controls.dispose();
      disposeObjectTree(meshGroup);
      disposeObjectTree(trajGroup);
      groundGeo.dispose();
      groundMat.dispose();
      ringGeo.dispose();
      ringMat.dispose();
      reticleGeo.dispose();
      reticleMat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === host) {
        host.removeChild(renderer.domElement);
      }
      cameraRef.current = null;
      controlsRef.current = null;
      meshGroupRef.current = null;
      trajGroupRef.current = null;
    };
  }, []);

  useEffect(() => {
    const group = meshGroupRef.current;
    if (!group) return;
    while (group.children.length > 0) {
      const child = group.children[0];
      if (!child) break;
      group.remove(child);
      disposeObjectTree(child);
    }
    if (!mesh || mesh.vertices.length === 0 || mesh.faces.length === 0) return;

    const positions = new Float32Array(mesh.vertices.length * 3);
    for (let i = 0; i < mesh.vertices.length; i += 1) {
      const v = mesh.vertices[i];
      if (!v) continue;
      const p = enuToThree(v);
      positions[i * 3] = p.x;
      positions[i * 3 + 1] = p.y;
      positions[i * 3 + 2] = p.z;
    }

    const indices = new Uint32Array(mesh.faces.length * 3);
    for (let i = 0; i < mesh.faces.length; i += 1) {
      const f = mesh.faces[i];
      if (!f) continue;
      indices[i * 3] = f[0];
      indices[i * 3 + 1] = f[1];
      indices[i * 3 + 2] = f[2];
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geo.setIndex(new THREE.BufferAttribute(indices, 1));
    geo.computeVertexNormals();
    geo.computeBoundingBox();

    const mat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      emissive: 0x0c4a6e,
      emissiveIntensity: 0.48,
      metalness: 0.65,
      roughness: 0.3,
      side: THREE.DoubleSide,
    });
    const solid = new THREE.Mesh(geo, mat);
    group.add(solid);

    const wireGeo = new THREE.EdgesGeometry(geo, 1);
    const wireMat = new THREE.LineBasicMaterial({
      color: 0x67e8f9,
      transparent: true,
      opacity: 0.92,
    });
    group.add(new THREE.LineSegments(wireGeo, wireMat));

    const centerThree = enuToThree(mesh.center);
    targetRef.current.set(centerThree.x * 0.2, Math.max(centerThree.y, 0.9), centerThree.z * 0.6);

    const controls = controlsRef.current;
    if (controls) {
      controls.target.copy(targetRef.current);
      controls.update();
    }
  }, [mesh]);

  useEffect(() => {
    const group = trajGroupRef.current;
    if (!group) return;
    while (group.children.length > 0) {
      const child = group.children[0];
      if (!child) break;
      group.remove(child);
      disposeObjectTree(child);
    }
    if (!trajectory || trajectory.points_enu.length < 2) return;

    const pts = trajectory.points_enu.map(enuToThree);
    const curve = new THREE.CatmullRomCurve3(pts);

    const coreGeo = new THREE.TubeGeometry(curve, 64, 0.045, 10, false);
    const coreMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee });
    group.add(new THREE.Mesh(coreGeo, coreMat));

    const haloGeo = new THREE.TubeGeometry(curve, 64, 0.11, 10, false);
    const haloMat = new THREE.MeshBasicMaterial({
      color: 0x06b6d4,
      transparent: true,
      opacity: 0.24,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    group.add(new THREE.Mesh(haloGeo, haloMat));

    const midPt = curve.getPoint(0.5);
    const midTan = curve.getTangent(0.5).normalize();
    const craftGeo = new THREE.OctahedronGeometry(0.16, 1);
    const craftMat = new THREE.MeshStandardMaterial({
      color: 0xecfeff,
      emissive: 0x22d3ee,
      emissiveIntensity: 1.1,
      roughness: 0.2,
      metalness: 0.4,
    });
    const craft = new THREE.Mesh(craftGeo, craftMat);
    craft.position.copy(midPt);
    group.add(craft);

    const arrow = new THREE.ArrowHelper(midTan, midPt, 0.9, 0x67e8f9, 0.28, 0.16);
    group.add(arrow);

    const startGeo = new THREE.SphereGeometry(0.08, 12, 12);
    const startMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
    const startDot = new THREE.Mesh(startGeo, startMat);
    startDot.position.copy(pts[0]!);
    group.add(startDot);

    const endDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.08, 12, 12),
      new THREE.MeshBasicMaterial({ color: 0x10b981 }),
    );
    endDot.position.copy(pts[pts.length - 1]!);
    group.add(endDot);

    const lookVertices: number[] = [];
    for (let i = 0; i < trajectory.look_vectors_enu.length; i += 1) {
      const lv = trajectory.look_vectors_enu[i];
      if (!lv) continue;
      const from = enuToThree(lv.from);
      const to = enuToThree(lv.to);
      lookVertices.push(from.x, from.y, from.z, to.x, to.y, to.z);
    }
    if (lookVertices.length > 0) {
      const lookGeo = new THREE.BufferGeometry();
      lookGeo.setAttribute("position", new THREE.Float32BufferAttribute(lookVertices, 3));
      const lookMat = new THREE.LineBasicMaterial({
        color: 0xf59e0b,
        transparent: true,
        opacity: 0.78,
      });
      group.add(new THREE.LineSegments(lookGeo, lookMat));
    }
  }, [trajectory]);

  return (
    <section className="panel">
      <div className="panel-header">
        <span className="panel-title">3D Scene &amp; Aperture Geometry</span>
        <span className="panel-tag">{mesh ? `${mesh.stem} · ${mesh.face_count} tris` : "loading"}</span>
      </div>
      <div className="viewport-container" data-testid="viewport-3d">
        <div ref={hostRef} className="viewport-canvas-host" />
        {webglError && (
          <div className="banner banner-invalid" style={{ position: "absolute", top: 52, left: 12, right: 12 }}>
            <div className="banner-title">WebGL Error</div>
            <div>{webglError}</div>
          </div>
        )}

        <div className="viewport-hud-tl">
          <div className="hud-pill">
            <span>SCENARIO</span>
            <strong style={{ color: "#f8fafc" }}>{scenarioName || "—"}</strong>
          </div>
          <div className="hud-pill">
            <span>SQUINT</span>
            <strong style={{ color: "#22d3ee" }}>{squintDeg.toFixed(2)}°</strong>
            <span style={{ color: "#64748b" }}>|</span>
            <span>RANGE</span>
            <strong style={{ color: "#f59e0b" }}>{slantRangeM > 0 ? `${(slantRangeM / 1000).toFixed(2)} km` : "—"}</strong>
          </div>
        </div>

        <div className="viewport-hud-tr">
          <button type="button" className="hud-btn" onClick={orbitBy90} data-testid="orbit-90-btn">
            Orbit +90°
          </button>
          <button type="button" className="hud-btn" onClick={setTopCamera} data-testid="top-cam-btn">
            Top
          </button>
          <button type="button" className="hud-btn" onClick={resetCamera} data-testid="reset-cam-btn">
            Reset
          </button>
        </div>

        <div className="viewport-hud-bl">
          <div className="hud-pill" data-testid="camera-readout">
            AZ {camAngles.azDeg}° · EL {camAngles.elDeg}° · {fps} FPS
          </div>
        </div>

        <div className="viewport-hud-br">
          <div className="hud-pill">
            <span style={{ color: "#f43f5e" }}>E</span>
            <span style={{ color: "#10b981" }}>U</span>
            <span style={{ color: "#38bdf8" }}>N</span>
            <span style={{ color: "#64748b" }}>|</span>
            <span style={{ color: "#22d3ee" }}>━ Flight</span>
            <span style={{ color: "#f59e0b" }}>━ LOS</span>
          </div>
        </div>
      </div>
    </section>
  );
}
