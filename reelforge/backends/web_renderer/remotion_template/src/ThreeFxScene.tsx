import { useThree } from "@react-three/fiber";
import { ThreeCanvas } from "@remotion/three";
import React, { useMemo } from "react";
import { useCurrentFrame, useVideoConfig } from "remotion";
import * as THREE from "three";
import type { ThreeFxProps } from "./Composition";
// Same GLSL and seeded generator as scene_engine.html. Copy shaders.js along if you move this folder.
import {
  causticsFragment,
  causticsVertex,
  particleAttributes,
  particleFragment,
  particleVertex,
  shaftFragment,
  shaftVertex,
  timeline,
} from "../../shaders.js";

// Everything below is a function of the frame number: no useFrame(), no clock, no Math.random().
export const ThreeFxScene: React.FC<ThreeFxProps> = (p) => {
  const frame = useCurrentFrame();
  const { width, height, fps, durationInFrames } = useVideoConfig();
  const t = timeline(frame, durationInFrames, fps);
  const orbit = THREE.MathUtils.degToRad(36) * (t.eased - 0.5);
  const distance = 8.2 * (width < height ? 1 : 0.72) * (1 - 0.12 * t.eased);
  const color = (c: string) => new THREE.Color(c);
  const points = useMemo(() => particleAttributes(p.seed, p.particles), [p.seed, p.particles]);
  const shared = { transparent: true, depthWrite: false, blending: THREE.AdditiveBlending };

  return (
    <ThreeCanvas width={width} height={height} shadows camera={{ fov: 32, near: 0.1, far: 60 }}>
      <color attach="background" args={[p.background]} />
      <fog attach="fog" args={[p.background, 7, 16]} />
      <Camera position={[Math.sin(orbit) * distance, 0.9, Math.cos(orbit) * distance]} />
      <hemisphereLight args={["#ffffff", p.background, 1.2]} />
      <spotLight position={[-3.2, 5, 3.6]} angle={0.5} penumbra={0.7} intensity={190} color={p.keyColor} castShadow shadow-mapSize={[2048, 2048]} shadow-bias={-0.0004} />
      <spotLight position={[3.6, 2.6, -3.2]} angle={0.5} penumbra={0.7} intensity={90} color={p.accentColor} />

      <mesh castShadow receiveShadow position={[0, -0.15, 0]} rotation={[0, THREE.MathUtils.degToRad(40) * t.eased, 0]}>
        <sphereGeometry args={[0.85, 128, 64]} />
        <meshPhysicalMaterial color={p.subjectColor} roughness={0.28} metalness={0.1} clearcoat={0.8} clearcoatRoughness={0.08} />
      </mesh>
      <mesh receiveShadow rotation={[-Math.PI / 2, 0, 0]} position={[0, -1, 0]}>
        <planeGeometry args={[40, 40]} />
        <meshStandardMaterial color={p.background} roughness={0.5} metalness={0.1} />
      </mesh>

      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.995, 0]}>
        <planeGeometry args={[7, 7]} />
        <shaderMaterial {...shared} vertexShader={causticsVertex} fragmentShader={causticsFragment}
          uniforms={useUniforms({ uTime: 0, uStrength: 0.8, uColor: color(p.keyColor) }, t.seconds)} />
      </mesh>
      <mesh position={[-0.9, 2, -3]} rotation={[0, 0, -0.28]}>
        <coneGeometry args={[1.9, 6.5, 96, 1, true]} />
        <shaderMaterial {...shared} side={THREE.DoubleSide} vertexShader={shaftVertex} fragmentShader={shaftFragment}
          uniforms={useUniforms({ uTime: 0, uStrength: 0.35, uColor: color(p.keyColor) }, t.seconds)} />
      </mesh>
      <points frustumCulled={false}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[points.position, 3]} />
          <bufferAttribute attach="attributes-traits" args={[points.traits, 2]} />
        </bufferGeometry>
        <shaderMaterial {...shared} vertexShader={particleVertex} fragmentShader={particleFragment}
          uniforms={useUniforms({ uTime: 0, uScale: height * 0.11, uGlow: 1, uColor: color(p.accentColor) }, t.seconds)} />
      </points>
    </ThreeCanvas>
  );
};

/** Three.js keeps a reference to the uniforms object, so it is created once and only uTime changes. */
const useUniforms = (init: Record<string, unknown>, seconds: number) => {
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const u = useMemo(() => Object.fromEntries(Object.entries(init).map(([k, value]) => [k, { value }])), []);
  u.uTime.value = seconds;
  return u;
};

const Camera: React.FC<{ position: [number, number, number] }> = ({ position }) => {
  const camera = useThree((s) => s.camera);
  React.useLayoutEffect(() => {
    camera.position.set(...position);
    camera.lookAt(0, 0, 0);
  });
  return null;
};
