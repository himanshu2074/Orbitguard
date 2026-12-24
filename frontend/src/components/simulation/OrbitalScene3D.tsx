import React, { useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Html, Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import { SimulationResult } from "../../types/system";

const KM_TO_SCENE = 1 / 1000;
const EARTH_RADIUS_SCENE = 6.378137;

export type SelectableObjectId = "SC-TARGET" | "DEB-PRIMARY" | string;

export function eciToThree(posKm: number[]): [number, number, number] {
  const [x, y, z] = posKm;
  return [x * KM_TO_SCENE, z * KM_TO_SCENE, -y * KM_TO_SCENE];
}

function createProceduralEarthTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 1024;
  canvas.height = 512;
  const ctx = canvas.getContext("2d")!;

  // Deep ocean gradient
  const grad = ctx.createLinearGradient(0, 0, 0, canvas.height);
  grad.addColorStop(0, "#0b223f");
  grad.addColorStop(0.5, "#081c38");
  grad.addColorStop(1, "#0b223f");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Stylized deterministic continental landmasses
  const landmasses: Array<[number, number, number, number, number]> = [
    [220, 155, 85, 55, 0.2],
    [290, 295, 52, 82, -0.15],
    [515, 145, 78, 45, 0.1],
    [535, 255, 62, 85, 0.08],
    [680, 155, 130, 62, -0.05],
    [795, 335, 56, 40, 0.25],
    [130, 130, 48, 35, -0.2],
  ];

  for (const [cx, cy, rx, ry, rot] of landmasses) {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(rot);
    ctx.fillStyle = "#163547";
    ctx.beginPath();
    ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = "rgba(56, 189, 248, 0.25)";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.restore();
  }

  // Polar ice caps & subtle graticule
  ctx.fillStyle = "rgba(186, 230, 253, 0.35)";
  ctx.fillRect(0, 0, canvas.width, 20);
  ctx.fillRect(0, canvas.height - 20, canvas.width, 20);

  ctx.strokeStyle = "rgba(56, 189, 248, 0.09)";
  ctx.lineWidth = 1;
  for (let lat = 64; lat < canvas.height; lat += 64) {
    ctx.beginPath();
    ctx.moveTo(0, lat);
    ctx.lineTo(canvas.width, lat);
    ctx.stroke();
  }
  for (let lon = 64; lon < canvas.width; lon += 64) {
    ctx.beginPath();
    ctx.moveTo(lon, 0);
    ctx.lineTo(lon, canvas.height);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

const EarthMesh: React.FC<{ elapsedSeconds: number }> = ({ elapsedSeconds }) => {
  const earthTex = useMemo(() => createProceduralEarthTexture(), []);
  const atmosMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        uniforms: {
          glowColor: { value: new THREE.Color("#38bdf8") },
        },
        vertexShader: `
          varying vec3 vNormal;
          varying vec3 vPositionNormal;
          void main() {
            vNormal = normalize(normalMatrix * normal);
            vPositionNormal = normalize((modelViewMatrix * vec4(position, 1.0)).xyz);
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          }
        `,
        fragmentShader: `
          uniform vec3 glowColor;
          varying vec3 vNormal;
          varying vec3 vPositionNormal;
          void main() {
            float intensity = pow(0.66 - dot(vNormal, vec3(0.0, 0.0, 1.0)), 3.2);
            gl_FragColor = vec4(glowColor, clamp(intensity * 0.85, 0.0, 0.85));
          }
        `,
        side: THREE.BackSide,
        blending: THREE.AdditiveBlending,
        transparent: true,
        depthWrite: false,
      }),
    []
  );

  useEffect(() => {
    return () => {
      earthTex.dispose();
      atmosMat.dispose();
    };
  }, [earthTex, atmosMat]);

  const earthRotY = elapsedSeconds * 7.292115e-5;

  return (
    <group>
      <mesh rotation={[0, earthRotY, 0]}>
        <sphereGeometry args={[EARTH_RADIUS_SCENE, 64, 64]} />
        <meshStandardMaterial map={earthTex} roughness={0.78} metalness={0.12} />
      </mesh>
      <mesh material={atmosMat}>
        <sphereGeometry args={[EARTH_RADIUS_SCENE * 1.045, 64, 64]} />
      </mesh>
    </group>
  );
};

const Starfield: React.FC = () => {
  const geom = useMemo(() => {
    const count = 900;
    const positions = new Float32Array(count * 3);
    // Deterministic LCG star positions
    let s = 1337;
    const nextRand = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
    for (let i = 0; i < count; i++) {
      const r = 95 + nextRand() * 60;
      const theta = nextRand() * Math.PI * 2;
      const phi = Math.acos(2 * nextRand() - 1);
      positions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      positions[i * 3 + 1] = r * Math.cos(phi);
      positions[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    return g;
  }, []);

  useEffect(() => () => geom.dispose(), [geom]);

  return (
    <points geometry={geom}>
      <pointsMaterial color="#cbd5e1" size={0.18} sizeAttenuation transparent opacity={0.75} />
    </points>
  );
};

const SpacecraftModel: React.FC<{
  position: [number, number, number];
  velocityKmS: number[];
  selected: boolean;
  showLabel: boolean;
  label: string;
  onSelect: () => void;
}> = ({ position, velocityKmS, selected, showLabel, label, onSelect }) => {
  const groupRef = useRef<THREE.Group>(null);

  useEffect(() => {
    if (!groupRef.current) return;
    const vScene = new THREE.Vector3(
      velocityKmS[0],
      velocityKmS[2],
      -velocityKmS[1]
    ).normalize();
    if (vScene.lengthSq() > 0.1) {
      const target = new THREE.Vector3(...position).add(vScene);
      groupRef.current.lookAt(target);
    }
  }, [position, velocityKmS]);

  return (
    <group
      ref={groupRef}
      position={position}
      onClick={(e) => {
        e.stopPropagation();
        onSelect();
      }}
    >
      {/* Bus body (gold/titanium MLI) */}
      <mesh>
        <boxGeometry args={[0.24, 0.2, 0.34]} />
        <meshStandardMaterial color="#cbd5e1" metalness={0.75} roughness={0.28} />
      </mesh>
      {/* Thermal foil core */}
      <mesh position={[0, 0, -0.02]}>
        <boxGeometry args={[0.26, 0.16, 0.18]} />
        <meshStandardMaterial color="#d97706" metalness={0.8} roughness={0.32} />
      </mesh>
      {/* Twin Solar Array Wings */}
      <mesh position={[0.48, 0, 0]}>
        <boxGeometry args={[0.62, 0.02, 0.22]} />
        <meshStandardMaterial color="#0ea5e9" emissive="#0284c7" emissiveIntensity={0.35} metalness={0.5} roughness={0.25} />
      </mesh>
      <mesh position={[-0.48, 0, 0]}>
        <boxGeometry args={[0.62, 0.02, 0.22]} />
        <meshStandardMaterial color="#0ea5e9" emissive="#0284c7" emissiveIntensity={0.35} metalness={0.5} roughness={0.25} />
      </mesh>
      {/* Forward Sensor Aperture */}
      <mesh position={[0, 0, 0.21]} rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[0.06, 0.08, 0.09, 16]} />
        <meshStandardMaterial color="#22d3ee" emissive="#06b6d4" emissiveIntensity={0.6} />
      </mesh>
      {/* Selection Ring */}
      {selected && (
        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.65, 0.72, 32]} />
          <meshBasicMaterial color="#22d3ee" side={THREE.DoubleSide} transparent opacity={0.9} />
        </mesh>
      )}
      {showLabel && (
        <Html distanceFactor={16} position={[0, 0.45, 0]}>
          <div className="px-1.5 py-0.5 text-[10px] font-mono whitespace-nowrap rounded-sm bg-[#04070d]/90 border border-cyan-400/50 text-cyan-200 pointer-events-none">
            {label}
          </div>
        </Html>
      )}
    </group>
  );
};

const DebrisModel: React.FC<{
  position: [number, number, number];
  isPrimary: boolean;
  selected: boolean;
  showLabel: boolean;
  label: string;
  onSelect: () => void;
}> = ({ position, isPrimary, selected, showLabel, label, onSelect }) => {
  const meshRef = useRef<THREE.Mesh>(null);
  useFrame((_, delta) => {
    if (meshRef.current) {
      meshRef.current.rotation.x += delta * 0.5;
      meshRef.current.rotation.y += delta * 0.7;
    }
  });

  return (
    <group
      position={position}
      onClick={(e) => {
        e.stopPropagation();
        onSelect();
      }}
    >
      <mesh ref={meshRef}>
        <dodecahedronGeometry args={[isPrimary ? 0.16 : 0.1, 0]} />
        <meshStandardMaterial
          color={isPrimary ? "#f59e0b" : "#94a3b8"}
          emissive={isPrimary ? "#d97706" : "#334155"}
          emissiveIntensity={isPrimary ? 0.45 : 0.15}
          metalness={0.6}
          roughness={0.45}
        />
      </mesh>
      {selected && (
        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.32, 0.38, 24]} />
          <meshBasicMaterial color="#fbbf24" side={THREE.DoubleSide} />
        </mesh>
      )}
      {showLabel && (isPrimary || selected) && (
        <Html distanceFactor={16} position={[0, 0.3, 0]}>
          <div className="px-1.5 py-0.5 text-[10px] font-mono whitespace-nowrap rounded-sm bg-[#04070d]/90 border border-amber-400/50 text-amber-200 pointer-events-none">
            {label}
          </div>
        </Html>
      )}
    </group>
  );
};

const CameraController: React.FC<{
  followTarget: [number, number, number] | null;
  resetSignal: number;
}> = ({ followTarget, resetSignal }) => {
  const controlsRef = useRef<OrbitControlsImpl>(null);
  const { camera } = useThree();

  useEffect(() => {
    if (resetSignal > 0 && controlsRef.current) {
      camera.position.set(14, 9, 14);
      controlsRef.current.target.set(0, 0, 0);
      controlsRef.current.update();
    }
  }, [resetSignal, camera]);

  useFrame(() => {
    if (followTarget && controlsRef.current) {
      controlsRef.current.target.lerp(new THREE.Vector3(...followTarget), 0.12);
      controlsRef.current.update();
    }
  });

  return <OrbitControls ref={controlsRef} enableDamping dampingFactor={0.08} minDistance={8} maxDistance={48} />;
};

export interface OrbitalScene3DProps {
  simulation: SimulationResult;
  stepIndex: number;
  optimizedPositionsKm?: number[][] | null;
  burnPositionKm?: number[] | null;
  selectedObjectId: SelectableObjectId;
  onSelectObject: (id: SelectableObjectId) => void;
  showOrbits: boolean;
  showDebris: boolean;
  showLabels: boolean;
  followSpacecraft: boolean;
  cameraResetSignal: number;
}

export const OrbitalScene3D: React.FC<OrbitalScene3DProps> = ({
  simulation,
  stepIndex,
  optimizedPositionsKm,
  burnPositionKm,
  selectedObjectId,
  onSelectObject,
  showOrbits,
  showDebris,
  showLabels,
  followSpacecraft,
  cameraResetSignal,
}) => {
  const clampedIdx = Math.max(0, Math.min(stepIndex, simulation.time_seconds.length - 1));

  const scPoints = useMemo(
    () => simulation.spacecraft.positions_km.map(eciToThree),
    [simulation]
  );
  const debPoints = useMemo(
    () => simulation.primary_debris.positions_km.map(eciToThree),
    [simulation]
  );
  const optPoints = useMemo(
    () => (optimizedPositionsKm ? optimizedPositionsKm.map(eciToThree) : null),
    [optimizedPositionsKm]
  );

  // Active spacecraft position uses optimized trajectory when loaded, else baseline
  const scActivePos = optPoints ? optPoints[clampedIdx] : scPoints[clampedIdx];
  const scActiveVel = simulation.spacecraft.velocities_km_s[clampedIdx];
  const debActivePos = debPoints[clampedIdx];
  const tcaMarkerPos = useMemo(
    () => eciToThree(simulation.closest_approach.target_position_tca_km),
    [simulation]
  );
  const burnScenePos = useMemo(
    () => (burnPositionKm ? eciToThree(burnPositionKm) : null),
    [burnPositionKm]
  );

  return (
    <div className="w-full h-full relative bg-[#03060c] rounded-sm overflow-hidden">
      <Canvas camera={{ position: [14, 9, 14], fov: 45, near: 0.1, far: 300 }}>
        <color attach="background" args={["#03060c"]} />
        <ambientLight intensity={0.42} />
        <directionalLight position={[25, 14, 20]} intensity={1.7} color="#f8fafc" />
        <pointLight position={[-18, -10, -14]} intensity={0.45} color="#38bdf8" />

        <Starfield />
        <EarthMesh elapsedSeconds={simulation.time_seconds[clampedIdx] ?? 0} />

        {/* Orbital Paths: Original Red, Debris Amber, Optimized Green */}
        {showOrbits && (
          <>
            <Line points={scPoints} color="#ef4444" lineWidth={1.6} transparent opacity={optPoints ? 0.55 : 0.88} />
            {showDebris && (
              <Line points={debPoints} color="#f59e0b" lineWidth={1.5} transparent opacity={0.8} />
            )}
            {optPoints && (
              <Line points={optPoints} color="#10b981" lineWidth={2.2} transparent opacity={0.95} />
            )}
          </>
        )}

        {/* Predicted Closest-Approach Marker */}
        <group position={tcaMarkerPos}>
          <mesh>
            <sphereGeometry args={[0.14, 16, 16]} />
            <meshBasicMaterial color="#ef4444" transparent opacity={0.75} />
          </mesh>
          {showLabels && (
            <Html distanceFactor={16} position={[0, -0.32, 0]}>
              <div className="px-1.5 py-0.5 text-[9px] font-mono whitespace-nowrap rounded-sm bg-red-950/90 border border-red-500/60 text-red-200 pointer-events-none">
                TCA {simulation.closest_approach.miss_distance_km.toFixed(2)} km
              </div>
            </Html>
          )}
        </group>

        {/* Manoeuvre Burn Location Marker */}
        {burnScenePos && (
          <group position={burnScenePos}>
            <mesh>
              <octahedronGeometry args={[0.16, 0]} />
              <meshBasicMaterial color="#10b981" />
            </mesh>
            {showLabels && (
              <Html distanceFactor={16} position={[0, 0.34, 0]}>
                <div className="px-1.5 py-0.5 text-[9px] font-mono whitespace-nowrap rounded-sm bg-emerald-950/90 border border-emerald-400/60 text-emerald-200 pointer-events-none">
                  Δv Burn Node
                </div>
              </Html>
            )}
          </group>
        )}

        {/* Primary Spacecraft */}
        <SpacecraftModel
          position={scActivePos}
          velocityKmS={scActiveVel}
          selected={selectedObjectId === "SC-TARGET"}
          showLabel={showLabels}
          label={simulation.spacecraft.name}
          onSelect={() => onSelectObject("SC-TARGET")}
        />

        {/* Primary & Background Debris */}
        {showDebris && (
          <>
            <DebrisModel
              position={debActivePos}
              isPrimary
              selected={selectedObjectId === "DEB-PRIMARY"}
              showLabel={showLabels}
              label={simulation.primary_debris.name}
              onSelect={() => onSelectObject("DEB-PRIMARY")}
            />
            {simulation.background_debris.map((bg) => {
              const pos = eciToThree(bg.positions_km[clampedIdx] ?? bg.positions_km[0]);
              return (
                <DebrisModel
                  key={bg.id}
                  position={pos}
                  isPrimary={false}
                  selected={selectedObjectId === bg.id}
                  showLabel={showLabels}
                  label={bg.id}
                  onSelect={() => onSelectObject(bg.id)}
                />
              );
            })}
          </>
        )}

        <CameraController
          followTarget={followSpacecraft ? scActivePos : null}
          resetSignal={cameraResetSignal}
        />
      </Canvas>
    </div>
  );
};
