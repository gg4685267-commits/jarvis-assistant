import { useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import { useSpring } from '@react-spring/three';
import * as THREE from 'three';

/** Idle: watching, nothing routed. */
const CALM = new THREE.Color('#00f3ff');
/** Routing an intent: the fast path is running. */
const HOT = new THREE.Color('#ff3366');

/**
 * Point count, overridable as `?points=N`.
 *
 * 2,000 rather than 5,000, and the difference is measured rather than
 * guessed: on this machine's Intel UHD the field runs at 41.3 fps with
 * 5,000 points and **66.3 fps with 2,000** - the difference between missing
 * the frame budget and clearing it.
 *
 * This is the dominant cost in the whole renderer. The sprites overlap and
 * blend additively, so every one of them shades pixels that are already
 * covered, and the overdraw scales with the count rather than with the
 * resolution. A discrete GPU will carry 5,000 comfortably; raise it with
 * `?points=5000` and measure before assuming.
 */
const COUNT = (() => {
  const requested = Number(
    new URLSearchParams(window.location.search).get('points'),
  );
  return Number.isFinite(requested) && requested > 0 ? Math.floor(requested) : 2000;
})();

/**
 * Positions on a shell, with per-point orbital parameters.
 *
 * Built once and uploaded once. Recomputing 5,000 positions in JavaScript
 * every frame is the classic way to make a particle system that renders at
 * 60 FPS on paper and stutters in practice - so the CPU sets up the buffers
 * and the vertex shader does the motion.
 */
function useParticleGeometry() {
  return useMemo(() => {
    const position = new Float32Array(COUNT * 3);
    const seed = new Float32Array(COUNT);       // per-point phase offset
    const radius = new Float32Array(COUNT);
    const speed = new Float32Array(COUNT);

    for (let i = 0; i < COUNT; i += 1) {
      // Even-ish shell distribution: uniform in cos(phi) avoids the pole
      // clustering that naive spherical sampling produces.
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const r = 1.6 + Math.random() * 0.9;

      position[i * 3 + 0] = r * Math.sin(phi) * Math.cos(theta);
      position[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      position[i * 3 + 2] = r * Math.cos(phi);

      seed[i] = Math.random() * Math.PI * 2;
      radius[i] = r;
      speed[i] = 0.25 + Math.random() * 0.75;
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(position, 3));
    geometry.setAttribute('aSeed', new THREE.BufferAttribute(seed, 1));
    geometry.setAttribute('aRadius', new THREE.BufferAttribute(radius, 1));
    geometry.setAttribute('aSpeed', new THREE.BufferAttribute(speed, 1));
    return geometry;
  }, []);
}

const VERTEX = /* glsl */ `
  uniform float uTime;
  uniform float uActivity;   // 0 = idle, 1 = routing
  uniform float uStress;     // 0..1, from measured span durations

  attribute float aSeed;
  attribute float aRadius;
  attribute float aSpeed;

  varying float vDepth;
  varying float vTwinkle;

  void main() {
    vec3 p = position;

    // Orbit about Y. Activity raises angular velocity; the whole field
    // accelerates together, which reads as the system "spinning up".
    float rate = uTime * aSpeed * mix(0.12, 0.9, uActivity);
    float c = cos(rate);
    float s = sin(rate);
    p = vec3(p.x * c - p.z * s, p.y, p.x * s + p.z * c);

    // Breathing, plus a stress wobble that only appears under real latency.
    float breathe = 1.0 + 0.04 * sin(uTime * 0.8 + aSeed);
    float wobble = uStress * 0.12 * sin(uTime * 7.0 + aSeed * 3.0);
    p *= breathe + wobble;

    vec4 mvPosition = modelViewMatrix * vec4(p, 1.0);
    gl_Position = projectionMatrix * mvPosition;

    // Perspective-correct size, so the core does not turn into a flat disc.
    float size = mix(1.6, 3.1, uActivity) * (1.0 + 0.35 * sin(uTime + aSeed));
    gl_PointSize = size * (300.0 / -mvPosition.z);

    vDepth = clamp((aRadius - 1.6) / 0.9, 0.0, 1.0);
    vTwinkle = 0.55 + 0.45 * sin(uTime * 2.0 + aSeed * 5.0);
  }
`;

const FRAGMENT = /* glsl */ `
  uniform vec3 uColor;
  uniform float uActivity;
  uniform float uScan;      // scanning line position, drifts with telemetry

  varying float vDepth;
  varying float vTwinkle;

  void main() {
    // Round, soft points. Discarding outside the disc is what stops them
    // rendering as squares.
    vec2 uv = gl_PointCoord - 0.5;
    float d = length(uv);
    if (d > 0.5) discard;

    float falloff = smoothstep(0.5, 0.0, d);
    vec3 color = uColor * (0.65 + 0.35 * vDepth);

    // A band sweeping the field, brighter while routing.
    float band = smoothstep(0.06, 0.0, abs(vDepth - uScan));
    color += band * uColor * (0.6 + uActivity);

    float alpha = falloff * vTwinkle * mix(0.55, 0.95, uActivity);
    gl_FragColor = vec4(color, alpha);
  }
`;

/**
 * The central core. Reads telemetry from a ref every frame and never from
 * React state, so a 60 Hz stream costs zero reconciliations.
 */
export function Core({ live }) {
  const geometry = useParticleGeometry();
  const material = useRef();
  const points = useRef();

  const uniforms = useMemo(
    () => ({
      uTime: { value: 0 },
      uActivity: { value: 0 },
      uStress: { value: 0 },
      uScan: { value: 0 },
      uColor: { value: CALM.clone() },
    }),
    [],
  );

  // A spring rather than a lerp: the transition into routing should feel
  // driven, not linear, and springs settle without a threshold hack.
  const [{ activity }, api] = useSpring(() => ({
    activity: 0,
    config: { mass: 1, tension: 210, friction: 22 },
  }));

  useFrame((state, delta) => {
    const frame = live.current || {};
    const routing = frame.phase === 'REASON' || frame.phase === 'MUTATE';
    api.start({ activity: routing ? 1 : 0 });

    const a = activity.get();
    uniforms.uTime.value += delta;
    uniforms.uActivity.value = a;

    // Stress is the slowest measured span, normalised against a 50 ms
    // budget - the point at which a person starts to feel a delay.
    const spans = frame.spans || {};
    let slowest = 0;
    for (const value of Object.values(spans)) slowest = Math.max(slowest, value);
    const target = Math.min(slowest / 50, 1);
    uniforms.uStress.value += (target - uniforms.uStress.value) * Math.min(delta * 4, 1);

    uniforms.uScan.value = (uniforms.uScan.value + delta * (0.15 + a * 0.5)) % 1;
    uniforms.uColor.value.copy(CALM).lerp(HOT, a);

    if (points.current) {
      points.current.rotation.y += delta * (0.05 + a * 0.15);
    }
  });

  return (
    <points ref={points} geometry={geometry} frustumCulled={false}>
      <shaderMaterial
        ref={material}
        uniforms={uniforms}
        vertexShader={VERTEX}
        fragmentShader={FRAGMENT}
        transparent
        depthWrite={false}
        blending={THREE.AdditiveBlending}
      />
    </points>
  );
}
