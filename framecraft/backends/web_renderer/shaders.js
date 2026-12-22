// Pure functions of (seed, frame) and GLSL sources. No clock, no Math.random, no three.js import,
// so the same file drives scene_engine.html and the Remotion template.

/** mulberry32: 32-bit seeded generator. framecraft/backends/threejs_fx.py has the same algorithm; spec.rng_probe checks they agree. */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Frame to time mapping. u reaches exactly 1 on the last frame. */
export function timeline(frame, total, fps) {
  if (!Number.isInteger(frame) || frame < 0 || frame >= total) throw new RangeError(`frame ${frame} outside 0..${total - 1}`);
  const u = total > 1 ? frame / (total - 1) : 0;
  return { seconds: frame / fps, u, eased: u * u * (3 - 2 * u) };
}

/** Per-particle attributes: position in a unit column, phase, size. */
export function particleAttributes(seed, count) {
  const rnd = mulberry32(seed);
  const position = new Float32Array(count * 3);
  const traits = new Float32Array(count * 2);
  for (let i = 0; i < count; i++) {
    const r = Math.sqrt(rnd()) * 2.6;
    const a = rnd() * Math.PI * 2;
    position.set([Math.cos(a) * r, rnd(), Math.sin(a) * r], i * 3);
    traits.set([rnd(), 0.35 + rnd() * 0.65], i * 2);
  }
  return { position, traits };
}

const NOISE = /* glsl */ `
float hash21(vec2 p) {
  vec3 q = fract(vec3(p.xyx) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}
float vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2(1, 0)), f.x), mix(hash21(i + vec2(0, 1)), hash21(i + vec2(1, 1)), f.x), f.y);
}`;

// Light focused by a rippling surface: bright where the ray map folds, i.e. where its Jacobian is near zero.
export const causticsVertex = /* glsl */ `
varying vec2 vPos;
void main() {
  vPos = (modelMatrix * vec4(position, 1.0)).xz;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;
export const causticsFragment = /* glsl */ `
uniform float uTime, uStrength;
uniform vec3 uColor;
varying vec2 vPos;
vec2 slope(vec2 p) {
  vec2 g = vec2(0.0);
  g += vec2(0.80, 0.60) * cos(dot(p, vec2(0.80, 0.60)) * 3.1 + uTime * 0.90);
  g += vec2(-0.35, 0.94) * cos(dot(p, vec2(-0.35, 0.94)) * 4.3 - uTime * 0.75);
  g += vec2(-0.98, 0.20) * cos(dot(p, vec2(-0.98, 0.20)) * 5.7 + uTime * 1.10);
  g += vec2(0.28, -0.96) * cos(dot(p, vec2(0.28, -0.96)) * 7.9 + uTime * 0.60);
  return g;
}
void main() {
  const float e = 0.02, depth = 0.16;
  vec2 s = slope(vPos);
  vec2 dx = (slope(vPos + vec2(e, 0.0)) - s) / e, dy = (slope(vPos + vec2(0.0, e)) - s) / e;
  float jacobian = (1.0 + depth * dx.x) * (1.0 + depth * dy.y) - depth * depth * dx.y * dy.x;
  float light = min(0.12 / (abs(jacobian) + 0.05), 2.0) - 0.09;
  float pool = smoothstep(3.0, 0.4, length(vPos));
  gl_FragColor = vec4(uColor * max(light, 0.0) * pool * uStrength, 1.0);
}`;

// Light shaft on an open cone: soft at grazing angles and towards the floor, broken up by drifting haze.
export const shaftVertex = /* glsl */ `
varying vec2 vUv;
varying vec3 vNormalV, vViewV;
void main() {
  vUv = uv;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vNormalV = normalize(normalMatrix * normal);
  vViewV = normalize(-mv.xyz);
  gl_Position = projectionMatrix * mv;
}`;
export const shaftFragment = /* glsl */ `
uniform float uTime, uStrength;
uniform vec3 uColor;
varying vec2 vUv;
varying vec3 vNormalV, vViewV;
${NOISE}
void main() {
  float facing = pow(abs(dot(normalize(vNormalV), normalize(vViewV))), 2.2);
  vec2 around = vec2(cos(vUv.x * 6.2831853), sin(vUv.x * 6.2831853)); // noise on the circle leaves no seam at u = 0
  float haze = 0.55 * vnoise(around * 2.4 + vec2(vUv.y * 2.0, -uTime * 0.12)) + 0.45 * vnoise(around * 6.0 + vec2(uTime * 0.08, vUv.y * 4.0));
  float fall = smoothstep(0.0, 0.55, vUv.y) * smoothstep(1.0, 0.9, vUv.y);
  // half-bit dither hides banding in the dark gradient; seeded by pixel, not by time
  float dither = (hash21(gl_FragCoord.xy) - 0.5) / 255.0;
  gl_FragColor = vec4(uColor * facing * fall * (0.45 + 0.9 * haze) * uStrength + dither, 1.0);
}`;

export const particleVertex = /* glsl */ `
attribute vec2 traits;
uniform float uTime, uScale;
varying float vGlow;
void main() {
  float phase = traits.x * 6.2831853;
  vec3 p = position;
  p.y = fract(p.y + uTime * 0.035 * (0.5 + traits.y));
  vGlow = smoothstep(0.0, 0.12, p.y) * smoothstep(1.0, 0.8, p.y) * (0.6 + 0.4 * sin(uTime * 1.7 + phase));
  p.y = p.y * 4.2 - 0.9;
  p.x += 0.12 * sin(uTime * 0.6 + phase);
  p.z += 0.12 * cos(uTime * 0.5 + phase);
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_PointSize = uScale * traits.y / -mv.z;
  gl_Position = projectionMatrix * mv;
}`;
export const particleFragment = /* glsl */ `
uniform vec3 uColor;
uniform float uGlow;
varying float vGlow;
void main() {
  float r = length(gl_PointCoord - 0.5) * 2.0;
  if (r > 1.0) discard;
  float core = exp(-r * r * 26.0), halo = exp(-r * r * 4.5) * (1.0 - r);
  gl_FragColor = vec4(uColor * (core + uGlow * 0.35 * halo) * vGlow, 1.0);
}`;
