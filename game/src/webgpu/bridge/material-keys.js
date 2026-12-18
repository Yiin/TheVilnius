// Build-time material keys (ARCH1 3.3). Tyaicoon names its tile materials only by key: shared ones sit in a
// private Map keyed by strings such as 'geo:water' or 'street|main|asphalt' (tile-build.js
// createSharedResources), per-tile ones ('tile:landcover', 'tile:plaza:<n>') come from tileMaterialFor. This
// Vite transform tags every such material with material.userData.vtKey = key where tile-build.js stores it,
// so engine/classify.js maps it to a material slot. The unnamed river-bank mesh of hydrography.js gets the key
// 'water bank'. three's Material.copy keeps userData, so the clones that fades, street lights and night
// lighting swap in keep the key too.

// Lines in the linked Tyaicoon sources the transform rewrites, each exactly once. webgpu-classify.test.js and
// webgpu-bridge.test.js fail when a Tyaicoon bump changes them.
export const MATERIAL_KEY_ANCHOR = 'if (!materials.has(key)) materials.set(key, create(key, params));';
export const TILE_MATERIAL_ANCHOR = 'const made = tileMaterialFor(key, computed, tile, shared, info);';
// hydrography.js installWater: the river-bank walls are one unnamed mesh with a plain material.
export const WATER_BANK_ANCHOR = "new THREE.MeshStandardMaterial({color:'#726c54',side:THREE.DoubleSide})";
const FILES = {
  'tile-build.js': [
    [MATERIAL_KEY_ANCHOR, 'if (!materials.has(key)) materials.set(key, __vtTagMaterial(create(key, params), key));'],
    [TILE_MATERIAL_ANCHOR, 'const made = __vtTagMaterial(tileMaterialFor(key, computed, tile, shared, info), key);'],
  ],
  'hydrography.js': [[WATER_BANK_ANCHOR, `__vtTagMaterial(${WATER_BANK_ANCHOR}, 'water bank')`]],
};
// {file: [anchor, ...]} for the guard tests.
export const MATERIAL_KEY_FILES = Object.fromEntries(Object.entries(FILES).map(([f, r]) => [f, r.map(([a]) => a)]));
export const MATERIAL_KEY_ANCHORS = MATERIAL_KEY_FILES['tile-build.js'];

// create() returns a material, an array of materials (landmarks) or null (vegetation, bare 'fabric').
const TAGGER = `
function __vtTagMaterial(value, key) {
  for (const material of Array.isArray(value) ? value : [value]) if (material?.userData) material.userData.vtKey = key;
  return value;
}
`;

// Returns the patched source, or null when an anchor is missing or repeated (the caller warns; the build
// still works and classification falls back to object names). The file is the one whose anchors the code holds.
export function tagMaterialKeys(code) {
  const rewrites = Object.values(FILES).find(list => list.some(([anchor]) => code.includes(anchor)));
  if (!rewrites) return null;
  for (const [anchor] of rewrites) if (code.split(anchor).length !== 2) return null;
  for (const [anchor, tagged] of rewrites) code = code.replace(anchor, tagged);
  return code + TAGGER;
}

// One entry of vite-plugin.js's transform list.
export const materialKeys = {name: 'material-keys', test: /[\\/]src[\\/](tile-build|hydrography)\.js$/, transform: tagMaterialKeys};
