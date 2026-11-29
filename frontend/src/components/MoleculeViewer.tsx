import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RectAreaLightUniformsLib } from 'three/examples/jsm/lights/RectAreaLightUniformsLib.js';
import { Expand, Minus, Pause, Play, Plus, Rotate3D, RotateCcw } from 'lucide-react';
import type { CompoundDetails, Structure } from '../services/api';

type ViewerApi = { reset: () => void; zoom: (n: number) => void; replay: () => void; pause: () => void; rotate: () => boolean };
type ParticleSeed = { base: THREE.Vector3; phase: number; speed: number; drift: number; direction: THREE.Vector3 };

const atomColors: Record<string, number> = {
  C: 0x365149, H: 0xf5f5eb, O: 0xb65d52, N: 0x547ca3, S: 0xc2aa58,
  P: 0xd99055, F: 0x76a783, Cl: 0x76a783, Br: 0x8b4d3f, I: 0x6c568f,
};
const stages = [
  '01 / Intact capsule',
  '02 / Opening capsule',
  '03 / Clearing the view',
  '04 / Particle dispersion',
  '05 / Following one particle',
  '06 / Molecular revelation',
  '07 / Interactive molecule',
];
const ease = (value: number, start: number, end: number) => THREE.MathUtils.smoothstep(value, start, end);

function seededRandom(seed: number) {
  let value = seed;
  return () => {
    value = (value * 1664525 + 1013904223) >>> 0;
    return value / 4294967296;
  };
}

function capsulePoint(random: () => number) {
  const y = random() * 3.55 - 1.775;
  const cap = Math.max(0, Math.abs(y) - 1.12);
  const radiusAtY = 0.66 * Math.sqrt(Math.max(0.08, 1 - (cap / 0.67) ** 2));
  const radius = Math.sqrt(random()) * radiusAtY;
  const angle = random() * Math.PI * 2;
  return new THREE.Vector3(Math.cos(angle) * radius, y, Math.sin(angle) * radius);
}

function shellGeometry(upper: boolean) {
  const points: THREE.Vector2[] = [new THREE.Vector2(0.79, 0)];
  const straight = 1.13;
  points.push(new THREE.Vector2(0.79, upper ? straight : -straight));
  for (let i = 1; i <= 18; i++) {
    const angle = i / 18 * Math.PI / 2;
    points.push(new THREE.Vector2(
      0.79 * Math.cos(angle),
      (upper ? 1 : -1) * (straight + 0.67 * Math.sin(angle)),
    ));
  }
  return new THREE.LatheGeometry(points, 72);
}

export default function MoleculeViewer({ data, space, details }: { data: Structure | null; space: boolean; details: CompoundDetails | null }) {
  const host = useRef<HTMLDivElement>(null);
  const wrapper = useRef<HTMLDivElement>(null);
  const api = useRef<ViewerApi | null>(null);
  const [stage, setStage] = useState(0);
  const [paused, setPaused] = useState(false);
  const [rotating, setRotating] = useState(false);
  const [zoom, setZoom] = useState(100);
  const [error, setError] = useState('');
  const [full, setFull] = useState(false);
  const label = details?.name || 'Molecular compound';

  useEffect(() => {
    const changed = () => setFull(document.fullscreenElement === wrapper.current);
    document.addEventListener('fullscreenchange', changed);
    return () => document.removeEventListener('fullscreenchange', changed);
  }, []);

  useEffect(() => {
    const el = host.current!;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
      setError('');
    } catch {
      setError('WebGL is unavailable. Molecular input and analytics are still available.');
      return;
    }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.8));
    renderer.setClearColor(0x000000, 0);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    el.appendChild(renderer.domElement);
    renderer.domElement.setAttribute('aria-label', 'Molecular viewer. Drag to rotate; scroll to zoom; right-drag to pan. Arrow keys rotate; plus and minus zoom; Home resets.');
    renderer.domElement.tabIndex = 0;
    renderer.domElement.style.touchAction = 'none';

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(34, 1, 0.05, 100);
    const home = new THREE.Vector3(0, 0.05, 11.8);
    camera.position.copy(home);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.065;
    controls.minDistance = 0.8;
    controls.maxDistance = 26;
    controls.autoRotateSpeed = 0.55;
    controls.mouseButtons = { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
    controls.touches = { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN };

    scene.add(new THREE.HemisphereLight(0xf6fffc, 0x9cbbae, 2.4));
    const key = new THREE.DirectionalLight(0xffffff, 4.2);
    key.position.set(-4, 6, 8);
    scene.add(key);
    const mintRim = new THREE.DirectionalLight(0x7de8d7, 2.6);
    mintRim.position.set(4, -1, 4);
    scene.add(mintRim);
    const innerLight = new THREE.PointLight(0x45e2ce, 5.5, 8);
    innerLight.position.set(0, -0.1, 0.7);
    scene.add(innerLight);
    RectAreaLightUniformsLib.init();
    const reflection = new THREE.RectAreaLight(0xffffff, 8, 0.75, 7);
    reflection.position.set(-1.25, 1, 4);
    reflection.lookAt(0, 0, 0);
    scene.add(reflection);

    const atmosphere = new THREE.Mesh(
      new THREE.CircleGeometry(3.45, 96),
      new THREE.MeshBasicMaterial({ color: 0xe2ebe7, transparent: true, opacity: 0.5, depthWrite: false }),
    );
    atmosphere.position.z = -2.3;
    scene.add(atmosphere);

    const capsule = new THREE.Group();
    capsule.rotation.set(0.025, -0.08, -0.025);
    capsule.position.y = 0.08;
    scene.add(capsule);

    const glass = new THREE.MeshPhysicalMaterial({
      color: 0xd8fff8,
      roughness: 0.08,
      metalness: 0,
      transmission: 0.9,
      transparent: true,
      opacity: 0.34,
      thickness: 0.18,
      ior: 1.34,
      clearcoat: 1,
      clearcoatRoughness: 0.06,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const upperHalf = new THREE.Group();
    const lowerHalf = new THREE.Group();
    const shellMeshes = [new THREE.Mesh(shellGeometry(true), glass), new THREE.Mesh(shellGeometry(false), glass)];
    upperHalf.add(shellMeshes[0]);
    lowerHalf.add(shellMeshes[1]);

    const seamMaterial = new THREE.MeshPhysicalMaterial({
      color: 0x9adbd2, roughness: 0.12, transmission: 0.72, transparent: true, opacity: 0.62, depthWrite: false,
    });
    const upperSeam = new THREE.Mesh(new THREE.TorusGeometry(0.79, 0.024, 10, 72), seamMaterial);
    const lowerSeam = upperSeam.clone();
    upperSeam.rotation.x = lowerSeam.rotation.x = Math.PI / 2;
    upperSeam.position.y = 0.025;
    lowerSeam.position.y = -0.025;
    upperHalf.add(upperSeam);
    lowerHalf.add(lowerSeam);

    const highlightMaterial = new THREE.MeshBasicMaterial({
      color: 0xffffff, transparent: true, opacity: 0.33, side: THREE.DoubleSide, depthWrite: false,
    });
    const addHighlight = (half: THREE.Group, y: number) => {
      const highlight = new THREE.Mesh(new THREE.CylinderGeometry(0.796, 0.796, 1.45, 36, 1, true, 2.72, 0.18), highlightMaterial);
      highlight.position.y = y;
      half.add(highlight);
    };
    addHighlight(upperHalf, 0.7);
    addHighlight(lowerHalf, -0.7);
    capsule.add(upperHalf, lowerHalf);

    const activity = new THREE.Group();
    capsule.add(activity);
    const random = seededRandom(42719);
    const pointCount = 520;
    const pointPositions = new Float32Array(pointCount * 3);
    const pointColors = new Float32Array(pointCount * 3);
    const pointSizes = new Float32Array(pointCount);
    const pointSeeds: ParticleSeed[] = [];
    for (let i = 0; i < pointCount; i++) {
      const base = capsulePoint(random);
      pointSeeds.push({
        base,
        phase: random() * Math.PI * 2,
        speed: 0.28 + random() * 0.48,
        drift: 0.018 + random() * 0.045,
        direction: base.clone().normalize().multiplyScalar(0.9 + random() * 2.8).add(new THREE.Vector3((random() - 0.5) * 1.6, (random() - 0.5) * 1.1, (random() - 0.5) * 1.8)),
      });
      base.toArray(pointPositions, i * 3);
      new THREE.Color(i % 7 === 0 ? 0xc5fff2 : i % 3 === 0 ? 0x55dac8 : 0x17bcae).toArray(pointColors, i * 3);
      pointSizes[i] = 0.55 + random() * 1.8;
    }
    const particleGeometry = new THREE.BufferGeometry();
    particleGeometry.setAttribute('position', new THREE.BufferAttribute(pointPositions, 3));
    particleGeometry.setAttribute('color', new THREE.BufferAttribute(pointColors, 3));
    particleGeometry.setAttribute('particleSize', new THREE.BufferAttribute(pointSizes, 1));
    const particleMaterial = new THREE.PointsMaterial({
      size: 0.043, vertexColors: true, transparent: true, opacity: 0.82, depthWrite: false, blending: THREE.AdditiveBlending,
    });
    particleMaterial.onBeforeCompile = shader => {
      shader.vertexShader = `attribute float particleSize;\n${shader.vertexShader}`.replace('gl_PointSize = size;', 'gl_PointSize = size * particleSize;');
    };
    const particles = new THREE.Points(particleGeometry, particleMaterial);
    activity.add(particles);

    const largeSeeds: ParticleSeed[] = [];
    const largeParticles: THREE.Mesh[] = [];
    for (let i = 0; i < 30; i++) {
      const base = capsulePoint(random);
      const radius = i === 0 ? 0.18 : 0.055 + random() * 0.105;
      const material = new THREE.MeshPhysicalMaterial({
        color: i % 4 === 0 ? 0x9cf6df : 0x20c9b5,
        emissive: i % 4 === 0 ? 0x2fc8b5 : 0x087e78,
        emissiveIntensity: i === 0 ? 1.5 : 0.7,
        roughness: 0.14,
        clearcoat: 1,
        transparent: true,
        opacity: 0.92,
      });
      const particle = new THREE.Mesh(new THREE.SphereGeometry(radius, 20, 16), material);
      particle.position.copy(base);
      activity.add(particle);
      largeParticles.push(particle);
      largeSeeds.push({
        base,
        phase: random() * Math.PI * 2,
        speed: 0.18 + random() * 0.35,
        drift: 0.025 + random() * 0.04,
        direction: base.clone().normalize().multiplyScalar(1.8 + random() * 2.5).add(new THREE.Vector3((random() - 0.5) * 2.2, (random() - 0.5) * 1.4, (random() - 0.5) * 2.2)),
      });
    }
    const selected = largeParticles[0];

    const bondMaterial = new THREE.LineBasicMaterial({ color: 0x80e4d4, transparent: true, opacity: 0.28, depthWrite: false });
    const molecularLines: THREE.Line[] = [];
    for (let i = 1; i < 22; i++) {
      const from = largeParticles[i];
      let nearest = largeParticles[0];
      let distance = Infinity;
      for (let j = 0; j < i; j++) {
        const candidate = largeParticles[j];
        const nextDistance = from.position.distanceTo(candidate.position);
        if (nextDistance < distance) {
          nearest = candidate;
          distance = nextDistance;
        }
      }
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([from.position, nearest.position]), bondMaterial);
      line.userData.ends = [from, nearest];
      activity.add(line);
      molecularLines.push(line);
    }

    const orbits = new THREE.Group();
    scene.add(orbits);
    const orbitBeads: { mesh: THREE.Mesh; radiusX: number; radiusY: number; phase: number; speed: number; tilt: number }[] = [];
    for (let i = 0; i < 5; i++) {
      const radiusX = 2.25 + i * 0.28;
      const radiusY = 0.72 + i * 0.18;
      const tilt = -0.18 + i * 0.09;
      const curvePoints = Array.from({ length: 145 }, (_, j) => {
        const angle = j / 144 * Math.PI * 2;
        return new THREE.Vector3(Math.cos(angle) * radiusX, Math.sin(angle) * radiusY, Math.sin(angle) * tilt);
      });
      const orbit = new THREE.LineLoop(
        new THREE.BufferGeometry().setFromPoints(curvePoints),
        new THREE.LineBasicMaterial({ color: i % 2 ? 0x7bd4ca : 0xffffff, transparent: true, opacity: i % 2 ? 0.24 : 0.3 }),
      );
      orbit.rotation.set(0.1 + i * 0.12, i * 0.18, -0.14 + i * 0.07);
      orbits.add(orbit);
      if (i < 3) {
        const bead = new THREE.Mesh(
          new THREE.SphereGeometry(0.045 + i * 0.012, 14, 10),
          new THREE.MeshBasicMaterial({ color: 0x2bd5c5, transparent: true, opacity: 0.9 }),
        );
        orbit.add(bead);
        orbitBeads.push({ mesh: bead, radiusX, radiusY, phase: i * 2.1, speed: 0.22 + i * 0.05, tilt });
      }
    }

    const shadow = new THREE.Mesh(
      new THREE.CircleGeometry(1, 64),
      new THREE.MeshBasicMaterial({ color: 0x2a8d82, transparent: true, opacity: 0.12, depthWrite: false }),
    );
    shadow.scale.set(1.3, 0.2, 1);
    shadow.position.set(0, -2.3, -1.8);
    scene.add(shadow);

    const molecule = new THREE.Group();
    scene.add(molecule);
    const moleculePieces: THREE.Mesh[] = [];
    if (data?.atoms.length) {
      const bounds = new THREE.Box3();
      data.atoms.forEach(atom => bounds.expandByPoint(new THREE.Vector3(...atom.position)));
      const center = bounds.getCenter(new THREE.Vector3());
      const size = bounds.getSize(new THREE.Vector3());
      const factor = 5.1 / Math.max(size.x, size.y, size.z, 2);
      const atomPositions = data.atoms.map(atom => new THREE.Vector3(...atom.position).sub(center).multiplyScalar(factor));
      data.atoms.forEach((atom, index) => {
        const ball = new THREE.Mesh(
          new THREE.SphereGeometry((atom.element === 'H' ? 0.17 : 0.29) * (space ? 2 : 1), 32, 24),
          new THREE.MeshPhysicalMaterial({ color: atomColors[atom.element] ?? 0x88a183, roughness: 0.22, clearcoat: 1, transparent: true, opacity: 0 }),
        );
        ball.position.copy(atomPositions[index]);
        molecule.add(ball);
        moleculePieces.push(ball);
      });
      if (!space) {
        data.bonds.forEach(bond => {
          const from = atomPositions[bond.from];
          const to = atomPositions[bond.to];
          if (!from || !to) return;
          for (let i = 0; i < Math.min(bond.order, 3); i++) {
            const stick = new THREE.Mesh(
              new THREE.CylinderGeometry(0.065, 0.065, from.distanceTo(to), 12),
              new THREE.MeshStandardMaterial({ color: 0x839b89, roughness: 0.3, transparent: true, opacity: 0 }),
            );
            stick.position.copy(from).add(to).multiplyScalar(0.5);
            stick.position.z += (i - (Math.min(bond.order, 3) - 1) / 2) * 0.16;
            stick.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), to.clone().sub(from).normalize());
            molecule.add(stick);
            moleculePieces.push(stick);
          }
        });
      }
    }
    molecule.visible = false;

    let progress = 0;
    let elapsed = 0;
    let stopped = false;
    let frame = 0;
    let last = performance.now();
    let previousStage = -1;
    let tick = 0;
    const pointer = new THREE.Vector2();
    const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const reset = () => {
      controls.autoRotate = false;
      setRotating(false);
      controls.target.set(0, 0, 0);
      camera.position.copy(home);
      controls.update();
    };
    api.current = {
      reset,
      zoom: amount => camera.position.sub(controls.target).multiplyScalar(amount).add(controls.target),
      replay: () => { progress = 0; stopped = false; setPaused(false); reset(); },
      pause: () => { stopped = !stopped; },
      rotate: () => { controls.autoRotate = !controls.autoRotate; return controls.autoRotate; },
    };

    const onPointerMove = (event: PointerEvent) => {
      const bounds = renderer.domElement.getBoundingClientRect();
      pointer.set(
        THREE.MathUtils.clamp((event.clientX - bounds.left) / bounds.width * 2 - 1, -1, 1),
        THREE.MathUtils.clamp(-((event.clientY - bounds.top) / bounds.height * 2 - 1), -1, 1),
      );
    };
    const onPointerLeave = () => pointer.set(0, 0);
    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerleave', onPointerLeave);

    const onKey = (event: KeyboardEvent) => {
      if (['+', '=', '-', 'Home', 'ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) event.preventDefault();
      if (event.key === '+' || event.key === '=') api.current?.zoom(0.9);
      if (event.key === '-') api.current?.zoom(1.1);
      if (event.key === 'Home') reset();
      if (event.key.startsWith('Arrow') && controls.enabled) {
        const spherical = new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target));
        if (event.key === 'ArrowLeft') spherical.theta -= 0.12;
        if (event.key === 'ArrowRight') spherical.theta += 0.12;
        if (event.key === 'ArrowUp') spherical.phi = Math.max(0.05, spherical.phi - 0.12);
        if (event.key === 'ArrowDown') spherical.phi = Math.min(Math.PI - 0.05, spherical.phi + 0.12);
        camera.position.setFromSpherical(spherical).add(controls.target);
      }
    };
    renderer.domElement.addEventListener('keydown', onKey);

    const observer = new ResizeObserver(() => {
      if (!el.clientWidth || !el.clientHeight) return;
      camera.aspect = el.clientWidth / el.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(el.clientWidth, el.clientHeight);
    });
    observer.observe(el);

    const selectedWorld = new THREE.Vector3();
    const cameraStart = home.clone();
    const animate = (now: number) => {
      const dt = Math.min((now - last) / 1000, 0.05);
      last = now;
      if (!stopped) {
        elapsed += dt;
        if (data) progress = reduced ? 11 : Math.min(11, progress + dt);
      }
      const currentStage = !data || progress < 1
        ? 0 : progress < 2.8
          ? 1 : progress < 3.7
            ? 2 : progress < 5.5
              ? 3 : progress < 7.5
                ? 4 : progress < 10.2
                  ? 5 : 6;
      if (currentStage !== previousStage) {
        setStage(currentStage);
        previousStage = currentStage;
      }
      const cinematic = !!data && progress < 10.2;
      controls.enabled = !cinematic;
      if (cinematic) controls.autoRotate = false;

      const pointerStrength = cinematic ? 0.028 : 0.055;
      capsule.rotation.x = THREE.MathUtils.lerp(capsule.rotation.x, 0.025 + pointer.y * pointerStrength, 0.035);
      capsule.rotation.y = THREE.MathUtils.lerp(capsule.rotation.y, -0.08 + pointer.x * pointerStrength * 1.6, 0.035);

      const open = ease(progress, 1, 3.45);
      const shellFade = 1 - ease(progress, 4.15, 6.15);
      upperHalf.position.y = open * 1.48;
      lowerHalf.position.y = -open * 1.48;
      upperHalf.position.x = -open * 0.12;
      lowerHalf.position.x = open * 0.12;
      upperHalf.rotation.z = -open * 0.035;
      lowerHalf.rotation.z = open * 0.035;
      upperHalf.visible = lowerHalf.visible = shellFade > 0.01;
      glass.opacity = 0.34 * shellFade;
      seamMaterial.opacity = 0.62 * shellFade;
      highlightMaterial.opacity = 0.33 * shellFade;
      (shadow.material as THREE.MeshBasicMaterial).opacity = 0.12 * shellFade;
      orbits.visible = progress < 6 || progress >= 10.2;
      orbits.children.forEach(child => {
        if (child instanceof THREE.Line) (child.material as THREE.LineBasicMaterial).opacity *= 0.9995;
      });

      const burst = ease(progress, 3.65, 6.35);
      const particleFade = 1 - ease(progress, 6.35, 8.1);
      for (let i = 0; i < pointCount; i++) {
        const seed = pointSeeds[i];
        const orbit = elapsed * seed.speed + seed.phase;
        const float = new THREE.Vector3(
          Math.cos(orbit) * seed.drift,
          Math.sin(orbit * 0.73) * seed.drift * 1.7,
          Math.sin(orbit) * seed.drift,
        );
        seed.base.clone().add(float).addScaledVector(seed.direction, burst * burst).toArray(pointPositions, i * 3);
      }
      particleGeometry.attributes.position.needsUpdate = true;
      particleMaterial.opacity = 0.82 * particleFade;

      largeParticles.forEach((particle, index) => {
        const seed = largeSeeds[index];
        const orbit = elapsed * seed.speed + seed.phase;
        const float = new THREE.Vector3(
          Math.cos(orbit) * seed.drift,
          Math.sin(orbit * 0.8) * seed.drift * 1.6,
          Math.sin(orbit) * seed.drift,
        );
        particle.position.copy(seed.base).add(float).addScaledVector(seed.direction, burst * burst);
        const material = particle.material as THREE.MeshPhysicalMaterial;
        material.opacity = index === 0 ? 0.96 * (1 - ease(progress, 8.1, 9.5)) : 0.92 * particleFade;
      });
      molecularLines.forEach(line => {
        const [from, to] = line.userData.ends as THREE.Mesh[];
        line.geometry.setFromPoints([from.position, to.position]);
        (line.material as THREE.LineBasicMaterial).opacity = 0.28 * particleFade;
      });
      selected.scale.setScalar(1 + ease(progress, 6.7, 8.65) * 6.2);
      activity.updateMatrixWorld(true);
      selected.getWorldPosition(selectedWorld);

      orbitBeads.forEach(bead => {
        const angle = elapsed * bead.speed + bead.phase;
        bead.mesh.position.set(Math.cos(angle) * bead.radiusX, Math.sin(angle) * bead.radiusY, Math.sin(angle) * bead.tilt);
      });
      orbits.rotation.y = elapsed * 0.025;

      if (cinematic) {
        const follow = ease(progress, 5.35, 7.35);
        const revealTravel = ease(progress, 7.35, 10.15);
        const macroPosition = selectedWorld.clone().add(new THREE.Vector3(0.12, 0.08, 1.25));
        camera.position.copy(cameraStart).lerp(macroPosition, follow).lerp(home, revealTravel);
        controls.target.copy(selectedWorld).multiplyScalar(follow * (1 - revealTravel));
        camera.lookAt(controls.target);
      }

      const reveal = ease(progress, 7.3, 10.2);
      molecule.visible = reveal > 0.001;
      molecule.position.copy(selectedWorld).multiplyScalar(1 - reveal);
      molecule.scale.setScalar(Math.max(0.001, reveal));
      molecule.rotation.y = (1 - reveal) * capsule.rotation.y;
      moleculePieces.forEach((piece, index) => {
        const sequence = index / Math.max(1, moleculePieces.length);
        (piece.material as THREE.Material).opacity = ease(reveal, sequence * 0.38, 0.48 + sequence * 0.42);
      });

      if (!cinematic) controls.update();
      if (++tick % 12 === 0) setZoom(Math.round(home.length() / camera.position.distanceTo(controls.target) * 100));
      renderer.render(scene, camera);
      frame = requestAnimationFrame(animate);
    };
    frame = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      controls.dispose();
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerleave', onPointerLeave);
      renderer.domElement.removeEventListener('keydown', onKey);
      scene.traverse(object => {
        if (object instanceof THREE.Mesh || object instanceof THREE.Points || object instanceof THREE.Line) {
          object.geometry.dispose();
          const materials = Array.isArray(object.material) ? object.material : [object.material];
          materials.forEach(material => material.dispose());
        }
      });
      renderer.dispose();
      renderer.domElement.remove();
      api.current = null;
    };
  }, [data, space]);

  const control = 'flex min-h-11 min-w-11 items-center justify-center rounded-xl transition hover:bg-white focus-visible:ring-2 focus-visible:ring-teal-700 disabled:cursor-not-allowed';
  const transitioning = !!data && stage < 6;
  const floating = 'pointer-events-none absolute z-10 rounded-2xl border border-white/90 bg-[#f8faf6]/88 p-4 shadow-[0_10px_32px_#244b3d10] backdrop-blur-md transition-all duration-700 ease-out';
  const cardsLeaving = stage === 2;
  const cardsHidden = stage > 2;

  return <div ref={wrapper} className={`relative overflow-hidden rounded-3xl bg-[radial-gradient(circle_at_52%_45%,#edf5f1_0%,#dfe9e2_46%,#cedbce_100%)] ${full ? 'h-screen' : 'h-[620px] md:h-[650px]'}`}>
    <div className="pointer-events-none absolute inset-x-6 top-6 z-10 flex items-center gap-2 text-xs uppercase tracking-[0.15em]"><span className="h-1.5 w-1.5 rounded-full bg-emerald-700" />Molecular visualization</div>
    <div ref={host} className="absolute inset-0" />
    {!error && !cardsHidden && <>
      <div className={`${floating} left-4 top-[20%] max-w-[78%] md:left-6 md:top-[23%] ${cardsLeaving ? '-translate-x-10 -translate-y-8 opacity-0' : 'translate-x-0 translate-y-0 opacity-100'}`}>
        <p className="text-sm text-slate-600">Active compound</p>
        <h2 className="mt-2 max-w-64 text-lg leading-7 tracking-tight text-[#00684e] md:text-xl">{details?.name || 'Awaiting valid molecule'}</h2>
        <p className="mt-1 text-sm text-slate-600">{details ? `${details.formula} · ${details.chemicalName}` : 'Enter SMILES to identify the compound'}</p>
      </div>
      <div className={`${floating} bottom-[112px] right-4 max-w-[80%] md:right-6 ${cardsLeaving ? 'translate-x-10 translate-y-8 opacity-0' : 'translate-x-0 translate-y-0 opacity-100'}`}>
        <p className="text-sm text-slate-600">Molecular structure</p>
        <p className="mt-2 text-2xl font-normal tracking-tight text-[#00684e]">{details?.descriptors.MolWt != null ? details.descriptors.MolWt.toFixed(2) : '—'}<span className="ml-2 text-sm tracking-normal text-slate-600">g/mol</span></p>
      </div>
    </>}
    {error && <p role="alert" className="absolute inset-x-6 top-1/3 rounded-xl bg-white/95 p-5 text-sm">{error}</p>}
    <div className="absolute bottom-11 left-1/2 z-20 flex max-w-[calc(100%-20px)] -translate-x-1/2 items-center rounded-2xl border border-white/90 bg-[#f8faf5]/95 p-1.5 shadow-sm backdrop-blur">
      <button disabled={transitioning} className={control} aria-label="Zoom out" onClick={() => api.current?.zoom(1.15)}><Minus size={18} /></button>
      <span className="min-w-11 text-center text-sm tabular-nums">{zoom}%</span>
      <button disabled={transitioning} className={control} aria-label="Zoom in" onClick={() => api.current?.zoom(0.85)}><Plus size={18} /></button>
      <span className="mx-0.5 h-6 border-l border-[#cad6c8]" />
      <button disabled={transitioning} className={control} aria-label="Reset camera" onClick={() => api.current?.reset()}><RotateCcw size={18} /></button>
      <button disabled={transitioning} className={control} aria-label="Toggle rotation" aria-pressed={rotating} onClick={() => setRotating(api.current?.rotate() ?? false)}><Rotate3D size={18} /></button>
      <button className={control} aria-label="Toggle fullscreen" onClick={async () => {
        try {
          if (document.fullscreenElement) await document.exitFullscreen();
          else await wrapper.current?.requestFullscreen();
        } catch {
          setError('Fullscreen is not permitted in this browser.');
        }
      }}><Expand size={18} /></button>
    </div>
    <div className="absolute inset-x-4 bottom-1 flex min-h-10 items-center justify-center gap-2 text-xs text-slate-600">
      {data ? <>
        <span aria-live="polite">{stages[stage]}</span>
        <button className="flex min-h-11 min-w-11 items-center justify-center rounded-lg focus-visible:ring-2 focus-visible:ring-emerald-800" aria-label={stage === 6 ? 'Replay cinematic transformation' : paused ? 'Resume animation' : 'Pause animation'} aria-pressed={paused} onClick={() => {
          if (stage === 6) {
            api.current?.replay();
            setPaused(false);
          } else {
            api.current?.pause();
            setPaused(!paused);
          }
        }}>{stage === 6 || paused ? <Play size={13} /> : <Pause size={13} />}</button>
      </> : <span>Drag to rotate · Scroll to zoom · Right-drag to pan</span>}
    </div>
  </div>;
}
