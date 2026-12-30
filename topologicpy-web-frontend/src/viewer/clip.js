/**
 * What the storey cut clips (ViewerManager.setSectionHeight): the first model,
 * every linked one and the overlays named. The linked models were left out, so
 * a second model stayed whole over a cut plan, and one linked during a cut
 * kept that cut for good.
 */
export function clippedObjects({ main = null, linked = null, overlays = null, names = [] }) {
  return [
    ...(main ? [main] : []),
    ...[...(linked?.values() || [])].map((entry) => entry.object).filter(Boolean),
    ...[...names].map((name) => overlays?.get(name)).filter(Boolean),
  ];
}

/** Give every material of an object the cutting plane, or none. */
export function applyClip(object, plane) {
  const planes = plane ? [plane] : [];
  object.traverse((child) => {
    const materials = Array.isArray(child.material) ? child.material : [child.material];
    for (const material of materials) {
      if (!material) continue;
      material.clippingPlanes = planes;
      material.needsUpdate = true;
    }
  });
}
