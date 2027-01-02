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
  grazingDeg?: number;
  meshError?: string | null;
}

const SLANT_RING_RADIUS = 4.5;
const CARDINALS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"] as const;
const METALLIC_MAT_RE = /pec|metal|alu|steel|copper|conduct/i;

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

function computeCameraSpherical(
  camera: THREE.Camera,
  target: THREE.Vector3,
): { azDeg: number; elDeg: number; cardinal: string } {
  const offset = camera.position.clone().sub(target);
  const horiz = Math.hypot(offset.x, offset.z);
  const elDeg = THREE.MathUtils.radToDeg(Math.atan2(offset.y, Math.max(horiz, 1e-6)));
  let azDeg = Math.round(THREE.MathUtils.radToDeg(Math.atan2(offset.x, -offset.z)));
  if (azDeg < 0) azDeg += 360;
  if (azDeg === 360) azDeg = 0;
  const cardinal = CARDINALS[Math.round(azDeg / 45) % 8] ?? "N";
  return { azDeg, elDeg: Math.round(elDeg), cardinal };
}

function buildRingLoop(radius: number, y: number, segments: number, material: THREE.Material): THREE.LineLoop {
  const pts: THREE.Vector3[] = [];
  for (let i = 0; i < segments; i += 1) {
    const theta = (i / segments) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.cos(theta) * radius, y, Math.sin(theta) * radius));
  }
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const loop = new THREE.LineLoop(geo, material);
  loop.computeLineDistances();
  return loop;
}

export function SceneViewport({
  mesh,
  trajectory,
  scenarioName,
  squintDeg,
  slantRangeM,
  grazingDeg = 0,
  meshError = null,
}: SceneViewportProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const meshGroupRef = useRef<THREE.Group | null>(null);
  const trajGroupRef = useRef<THREE.Group | null>(null);
  const targetRef = useRef<THREE.Vector3>(new THREE.Vector3(0, 0.25, 0));
  const meshRadiusRef = useRef<number>(2.0);

  const [webglError, setWebglError] = useState<string | null>(null);
  const [camAngles, setCamAngles] = useState<{ azDeg: number; elDeg: number; cardinal: string }>({
    azDeg: 120,
    elDeg: 28,
    cardinal: "SE",
  });
  const [fps, setFps] = useState<number>(0);

  const resetCamera = useCallback(() => {
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!camera || !controls) return;
    const dist = Math.max(meshRadiusRef.current * 2.4, 5.2);
    const dir = new THREE.Vector3(0.76, 0.46, 0.45).normalize();
    camera.position.copy(targetRef.current).addScaledVector(dir, dist);
    controls.target.copy(targetRef.current);
    controls.update();
    setCamAngles(computeCameraSpherical(camera, controls.target));
  }, []);

  const setTopCamera = useCallback(() => {
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!camera || !controls) return;
    const dist = Math.max(meshRadiusRef.current * 2.8, 9.5);
    camera.position.set(
      targetRef.current.x + 0.01,
      targetRef.current.y + dist,
      targetRef.current.z + 0.01,
    );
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
    renderer.setClearColor(0x05070b, 1);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x05070b, 0.018);

    const width = Math.max(host.clientWidth, 1);
    const height = Math.max(host.clientHeight, 1);
    renderer.setSize(width, height);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.05, 250);
    camera.position.set(10.2, 6.2, 6.0);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 1.2;
    controls.maxDistance = 60;
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.target.copy(targetRef.current);
    controls.update();
    controlsRef.current = controls;
    setCamAngles(computeCameraSpherical(camera, controls.target));

    const groundGeo = new THREE.PlaneGeometry(80, 80);
    const groundMat = new THREE.MeshBasicMaterial({ color: 0x05070b });
    const ground = new THREE.Mesh(groundGeo, groundMat);
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.015;
    scene.add(ground);

    const grid = new THREE.GridHelper(24, 24, 0x164e63, 0x111827);
    grid.position.y = -0.01;
    scene.add(grid);

    const ringGeo = new THREE.RingGeometry(SLANT_RING_RADIUS - 0.03, SLANT_RING_RADIUS + 0.03, 96);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.2,
      side: THREE.DoubleSide,
    });
    const rangeRing = new THREE.Mesh(ringGeo, ringMat);
    rangeRing.rotation.x = -Math.PI / 2;
    rangeRing.position.y = -0.005;
    scene.add(rangeRing);

    const axesLen = 1.8;
    const makeAxis = (dir: THREE.Vector3, color: number) => {
      const geo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0, 0),
        dir.clone().multiplyScalar(axesLen),
      ]);
      return new THREE.Line(
        geo,
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.78 }),
      );
    };
    const eastAxis = makeAxis(new THREE.Vector3(1, 0, 0), 0xf43f5e);
    const upAxis = makeAxis(new THREE.Vector3(0, 1, 0), 0x10b981);
    const northAxis = makeAxis(new THREE.Vector3(0, 0, -1), 0x38bdf8);
    scene.add(eastAxis, upAxis, northAxis);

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

    scene.add(new THREE.AmbientLight(0x94a3b8, 0.45));
    scene.add(new THREE.HemisphereLight(0x38bdf8, 0x05070b, 0.95));

    const keyLight = new THREE.DirectionalLight(0xe0f2fe, 2.1);
    keyLight.position.set(8, 12, 9);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x22d3ee, 1.3);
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
      disposeObjectTree(grid);
      disposeObjectTree(eastAxis);
      disposeObjectTree(upAxis);
      disposeObjectTree(northAxis);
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

    const hasMaterials =
      Array.isArray(mesh.material_idx) &&
      Array.isArray(mesh.material_names) &&
      mesh.material_idx.length === mesh.faces.length;

    const targetIndices: number[] = [];
    const secondaryIndices: number[] = [];

    for (let i = 0; i < mesh.faces.length; i += 1) {
      const f = mesh.faces[i];
      if (!f) continue;
      if (hasMaterials) {
        const matIdx = mesh.material_idx?.[i];
        const matName = matIdx !== undefined ? (mesh.material_names?.[matIdx] ?? "") : "";
        if (METALLIC_MAT_RE.test(matName)) {
          targetIndices.push(f[0], f[1], f[2]);
        } else {
          secondaryIndices.push(f[0], f[1], f[2]);
        }
      } else {
        targetIndices.push(f[0], f[1], f[2]);
      }
    }

    if (secondaryIndices.length > 0) {
      const secGeo = new THREE.BufferGeometry();
      secGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      secGeo.setIndex(new THREE.BufferAttribute(new Uint32Array(secondaryIndices), 1));
      secGeo.computeVertexNormals();
      const secMat = new THREE.MeshStandardMaterial({
        color: 0x1e293b,
        emissive: 0x070a10,
        emissiveIntensity: 0.22,
        metalness: 0.15,
        roughness: 0.85,
        flatShading: true,
        side: THREE.DoubleSide,
      });
      group.add(new THREE.Mesh(secGeo, secMat));

      const secWireGeo = new THREE.EdgesGeometry(secGeo, 28);
      const secWireMat = new THREE.LineBasicMaterial({
        color: 0x475569,
        transparent: true,
        opacity: 0.28,
      });
      group.add(new THREE.LineSegments(secWireGeo, secWireMat));
    }

    if (targetIndices.length > 0) {
      const tgtGeo = new THREE.BufferGeometry();
      tgtGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      tgtGeo.setIndex(new THREE.BufferAttribute(new Uint32Array(targetIndices), 1));
      tgtGeo.computeVertexNormals();
      const tgtMat = new THREE.MeshStandardMaterial({
        color: 0x38bdf8,
        emissive: 0x0c4a6e,
        emissiveIntensity: 0.42,
        metalness: 0.7,
        roughness: 0.25,
        flatShading: true,
        side: THREE.DoubleSide,
      });
      group.add(new THREE.Mesh(tgtGeo, tgtMat));

      const tgtWireGeo = new THREE.EdgesGeometry(tgtGeo, 12);
      const tgtWireMat = new THREE.LineBasicMaterial({
        color: 0x67e8f9,
        transparent: true,
        opacity: 0.9,
      });
      group.add(new THREE.LineSegments(tgtWireGeo, tgtWireMat));
    }

    const centerThree = enuToThree(mesh.center);
    targetRef.current.set(centerThree.x, Math.max(centerThree.y, 0.25), centerThree.z);
    meshRadiusRef.current = Math.max(mesh.radius, 0.5);

    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (controls) {
      controls.target.copy(targetRef.current);
      if (camera && mesh.radius > 4.0) {
        const dist = Math.max(mesh.radius * 2.4, 5.2);
        const dir = new THREE.Vector3(0.76, 0.46, 0.45).normalize();
        camera.position.copy(targetRef.current).addScaledVector(dir, dist);
      }
      controls.update();
      if (camera) {
        setCamAngles(computeCameraSpherical(camera, controls.target));
      }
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

    const effectiveGrazingDeg =
      grazingDeg > 0 ? grazingDeg : (trajectory.grazing_deg ?? 0);
    if (effectiveGrazingDeg > 0 && effectiveGrazingDeg < 89) {
      const groundRadius = SLANT_RING_RADIUS * Math.cos((effectiveGrazingDeg * Math.PI) / 180);
      const groundRingMat = new THREE.LineDashedMaterial({
        color: 0x38bdf8,
        dashSize: 0.22,
        gapSize: 0.16,
        transparent: true,
        opacity: 0.48,
      });
      group.add(buildRingLoop(groundRadius, 0.004, 96, groundRingMat));
    }

    const pts = trajectory.points_enu.map(enuToThree);
    const curve = new THREE.CatmullRomCurve3(pts);

    const coreGeo = new THREE.TubeGeometry(curve, 64, 0.042, 10, false);
    const coreMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee });
    group.add(new THREE.Mesh(coreGeo, coreMat));

    const haloGeo = new THREE.TubeGeometry(curve, 64, 0.1, 10, false);
    const haloMat = new THREE.MeshBasicMaterial({
      color: 0x06b6d4,
      transparent: true,
      opacity: 0.22,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    group.add(new THREE.Mesh(haloGeo, haloMat));

    const midPt = curve.getPoint(0.5);
    const midTan = curve.getTangent(0.5).normalize();
    const midLook = trajectory.look_vectors_enu[Math.floor(trajectory.look_vectors_enu.length / 2)];
    const scp = midLook ? enuToThree(midLook.to) : new THREE.Vector3(0, 0, 0);

    const craftGroup = new THREE.Group();
    craftGroup.position.copy(midPt);
    const toTarget = scp.clone().sub(midPt);
    const normal = toTarget.sub(midTan.clone().multiplyScalar(toTarget.dot(midTan)));
    if (normal.lengthSq() > 1e-6) {
      normal.normalize();
      const up = midTan.clone().cross(normal).normalize();
      const basis = new THREE.Matrix4().makeBasis(normal, up, midTan);
      craftGroup.quaternion.setFromRotationMatrix(basis);
    }

    const craftGeo = new THREE.OctahedronGeometry(0.14, 0);
    const craftMat = new THREE.MeshStandardMaterial({
      color: 0xecfeff,
      emissive: 0x22d3ee,
      emissiveIntensity: 1.0,
      roughness: 0.22,
      metalness: 0.5,
      flatShading: true,
    });
    craftGroup.add(new THREE.Mesh(craftGeo, craftMat));

    const panelGeo = new THREE.BoxGeometry(0.03, 0.18, 0.42);
    const panelMat = new THREE.MeshStandardMaterial({
      color: 0xfbbf24,
      emissive: 0x92400e,
      emissiveIntensity: 0.55,
      roughness: 0.35,
      metalness: 0.65,
    });
    const panel = new THREE.Mesh(panelGeo, panelMat);
    panel.position.set(0.12, 0, 0);
    craftGroup.add(panel);
    group.add(craftGroup);

    const arrow = new THREE.ArrowHelper(midTan, midPt, 0.9, 0x67e8f9, 0.28, 0.16);
    group.add(arrow);

    const startDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.085, 12, 12),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8 }),
    );
    startDot.position.copy(pts[0]!);
    group.add(startDot);

    const endDot = new THREE.Mesh(
      new THREE.SphereGeometry(0.085, 12, 12),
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

    if (Math.abs(squintDeg) > 0.5) {
      const losHoriz = new THREE.Vector3(midPt.x - scp.x, 0, midPt.z - scp.z);
      const flightHoriz = new THREE.Vector3(midTan.x, 0, midTan.z);
      if (losHoriz.lengthSq() > 1e-6 && flightHoriz.lengthSq() > 1e-6) {
        flightHoriz.normalize();
        const b1 = new THREE.Vector3(-flightHoriz.z, 0, flightHoriz.x);
        const b2 = b1.clone().negate();
        const broadside = b1.dot(losHoriz) >= b2.dot(losHoriz) ? b1 : b2;
        const losDir = losHoriz.clone().normalize();
        const radius = Math.min(losHoriz.length() * 0.72, 3.4);
        const wedgeY = 0.025;
        const steps = 20;

        const angBroad = Math.atan2(broadside.z, broadside.x);
        let delta = Math.atan2(losDir.z, losDir.x) - angBroad;
        while (delta > Math.PI) delta -= Math.PI * 2;
        while (delta < -Math.PI) delta += Math.PI * 2;

        const wedgeVerts: number[] = [];
        const arcPts: THREE.Vector3[] = [];
        for (let i = 0; i <= steps; i += 1) {
          const ang = angBroad + (delta * i) / steps;
          arcPts.push(new THREE.Vector3(scp.x + Math.cos(ang) * radius, wedgeY, scp.z + Math.sin(ang) * radius));
        }
        for (let i = 0; i < steps; i += 1) {
          const a = arcPts[i]!;
          const b = arcPts[i + 1]!;
          wedgeVerts.push(scp.x, wedgeY, scp.z, a.x, a.y, a.z, b.x, b.y, b.z);
        }
        const wedgeGeo = new THREE.BufferGeometry();
        wedgeGeo.setAttribute("position", new THREE.Float32BufferAttribute(wedgeVerts, 3));
        const wedgeMat = new THREE.MeshBasicMaterial({
          color: 0xf59e0b,
          transparent: true,
          opacity: 0.18,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        group.add(new THREE.Mesh(wedgeGeo, wedgeMat));

        const arcGeo = new THREE.BufferGeometry().setFromPoints(arcPts);
        const arcMat = new THREE.LineBasicMaterial({
          color: 0xf59e0b,
          transparent: true,
          opacity: 0.85,
        });
        group.add(new THREE.Line(arcGeo, arcMat));

        const broadGeo = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(scp.x, wedgeY, scp.z),
          new THREE.Vector3(scp.x + broadside.x * radius, wedgeY, scp.z + broadside.z * radius),
        ]);
        const broadMat = new THREE.LineDashedMaterial({
          color: 0xfbbf24,
          dashSize: 0.18,
          gapSize: 0.12,
          transparent: true,
          opacity: 0.65,
        });
        const broadLine = new THREE.Line(broadGeo, broadMat);
        broadLine.computeLineDistances();
        group.add(broadLine);
      }
    }
  }, [trajectory, squintDeg, grazingDeg]);

  return (
    <section className="panel">
      <div className="panel-header">
        <span className="panel-title">3D Scene &amp; Aperture Geometry</span>
        <span className="panel-tag">
          {mesh ? `${mesh.stem || mesh.name} · ${mesh.face_count} tris` : meshError ? "mesh error" : "loading"}
        </span>
      </div>
      <div className="viewport-container" data-testid="viewport-3d">
        <div
          ref={hostRef}
          className="viewport-canvas-host"
          role="img"
          aria-label="Interactive 3D SAR scene and aperture geometry viewport"
          tabIndex={0}
        />
        {webglError && (
          <div
            className="banner banner-invalid"
            role="alert"
            style={{ position: "absolute", top: 58, left: 12, right: 12, zIndex: 6 }}
          >
            <div className="banner-title">WebGL Error</div>
            <div>{webglError}</div>
          </div>
        )}

        <div className="viewport-hud-tl">
          <div className="hud-pill">
            <span>SCENARIO</span>
            <strong style={{ color: "#f1f5f9" }}>{scenarioName || "—"}</strong>
          </div>
          <div className="hud-pill">
            <span>SQUINT</span>
            <strong style={{ color: "#22d3ee" }}>{squintDeg.toFixed(2)}°</strong>
            <span style={{ color: "#8f9bb3" }}>|</span>
            <span>RANGE</span>
            <strong style={{ color: "#f59e0b" }}>
              {slantRangeM > 0 ? `${(slantRangeM / 1000).toFixed(2)} km` : "—"}
            </strong>
          </div>
          {meshError && (
            <div className="hud-pill hud-pill-warn" role="status">
              {meshError}
            </div>
          )}
        </div>

        <div className="viewport-hud-tr">
          <button
            type="button"
            className="hud-btn"
            onClick={orbitBy90}
            aria-label="Orbit camera azimuth by 90 degrees"
            title="Orbit camera +90°"
            data-testid="orbit-90-btn"
          >
            Orbit +90°
          </button>
          <button
            type="button"
            className="hud-btn"
            onClick={setTopCamera}
            aria-label="Switch camera to top-down view"
            title="Top-down view"
            data-testid="top-cam-btn"
          >
            Top
          </button>
          <button
            type="button"
            className="hud-btn"
            onClick={resetCamera}
            aria-label="Reset camera framing to scene center"
            title="Reset camera view"
            data-testid="reset-cam-btn"
          >
            Reset
          </button>
        </div>

        <div className="viewport-hud-bottom">
          <div className="hud-pill" data-testid="camera-readout">
            AZ {camAngles.azDeg}° {camAngles.cardinal} · EL {camAngles.elDeg}° · {fps} FPS
          </div>
          <div className="hud-pill">
            <span style={{ color: "#f43f5e" }}>E</span>
            <span style={{ color: "#10b981" }}>U</span>
            <span style={{ color: "#38bdf8" }}>N</span>
            <span style={{ color: "#8f9bb3" }}>|</span>
            <span style={{ color: "#38bdf8" }}>●Start</span>
            <span style={{ color: "#10b981" }}>●End</span>
            <span style={{ color: "#22d3ee" }}>━ Flight</span>
            <span style={{ color: "#f59e0b" }}>━ LOS</span>
            <span style={{ color: "#8f9bb3" }}>|</span>
            <span style={{ color: "#cbd5e1" }}>NORMALIZED ORBIT</span>
          </div>
        </div>
      </div>
    </section>
  );
}
