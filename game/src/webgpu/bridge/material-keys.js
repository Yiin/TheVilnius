// Build-time material keys (ARCH1 3.3). Tyaicoon keeps its shared materials in a private Map keyed by
// strings such as 'geo:water' or 'street|near|asphalt' (tile-build.js createSharedResources). This Vite
// transform tags each material with material.userData.vtKey = key where that Map stores it, so the engine
// can classify materials. Stub from P2-02: P2-08 replaces this file with the full SLOT_BY_KEY table.

// The line in the linked tile-build.js the transform rewrites. webgpu-bridge.test.js fails when a
// Tyaicoon bump changes it.
export const MATERIAL_KEY_ANCHOR = 'if (!materials.has(key)) materials.set(key, create(key, params));';
const TAGGED = 'if (!materials.has(key)) materials.set(key, __vtTagMaterial(create(key, params), key));';
// create() returns a material, an array of materials (landmarks) or null.
const TAGGER = `
function __vtTagMaterial(value, key) {
  for (const material of Array.isArray(value) ? value : [value]) if (material?.userData) material.userData.vtKey = key;
  return value;
}
`;

// Material key -> engine slot. P2-08 fills it from the census.
export const SLOT_BY_KEY = Object.freeze({});

// Returns the patched source, or null when the anchor is missing (the caller warns; the build still works).
export function tagMaterialKeys(code) {
  if (!code.includes(MATERIAL_KEY_ANCHOR)) return null;
  return code.replace(MATERIAL_KEY_ANCHOR, TAGGED) + TAGGER;
}

// One entry of vite-plugin.js's transform list.
export const materialKeys = {name: 'material-keys', test: /[\\/]src[\\/]tile-build\.js$/, transform: tagMaterialKeys};
