import * as THREE from "three";

/** Where to stand to see all of a box from any side: far enough for the sphere round it to fit the narrower field of view. */
export function fitSphere(box, fov, aspect) {
  const center = box.getCenter(new THREE.Vector3());
  const radius = Math.max(0.5, box.getSize(new THREE.Vector3()).length() / 2);
  const half = THREE.MathUtils.degToRad(fov) / 2;
  const distance = (radius * 1.05) / Math.sin(Math.min(half, Math.atan(Math.tan(half) * (aspect || 1))));
  return { center, distance, far: Math.max(1000, 12 * radius * 2) };
}
