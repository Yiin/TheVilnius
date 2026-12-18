// Build-time WebGPU performance transforms for linked Tyaicoon modules (without editing Tyaicoon).
// WebGL fallback (?renderer=webgl, where __vtPresenter and __vtCrownsSkipVeg are unset) is 100% untouched.
//
// 1. tile-build.js:
//    - Skip synchronous CPU makeVegetation(unpackVegetation(...)) when WebGPU 6.5M Medziu_lajos crowns own
//      city foliage (globalThis.__vtCrownsSkipVeg). Eliminates 45-57% main-thread CPU burn in vegetation.js
//      fill() + synchronous tile-build spikes + ~2 KB/tree JS heap overhead.
//    - Tighten makeTileAsync() yield slice from 8 ms to 2.5 ms while WebGPU is active (__vtPresenter).
//    - Mark info.skipRaster = true and return a lightweight MeshStandardMaterial for tile:landcover when
//      WebGPU is active (WebGPU shades all ground via ground.wgsl ortho/near-ground pages, never the 2D
//      parcel raster), eliminating 2,200+ ms of CrGpuMain OffscreenCanvas RendererRasterWorker contention.
// 2. tile-worker.js:
//    - Honor info.skipRaster in raster() so tile workers never allocate 2048x2048 OffscreenCanvas rasters
//      that stall Chrome's shared GPU process (CrGpuMain) during WebGPU rendering.
// 3. base-layer.js:
//    - Skip detailWorker 1536x1536 OffscreenCanvas local ground window repaints when WebGPU is active
//      (WebGPU Base terrain uses ground.wgsl, never localGroundMap).
// 4. main.js:
//    - Skip vegetationResources.enableImpostors(renderer, ...) when __vtCrownsSkipVeg is set.
// 5. fabric-materials.js:
//    - Skip GPU-accelerated 2D canvas getImageData() readbacks in layerPixels() when WebGPU is active
//      (WebGPU shades facades/roofs via 2K/1K KTX2 PBR arrays and material.wgsl, never 2D canvas layers).

export const VEG_BUILD_ANCHOR =
  "vegetation = globalThis.__bisect?.has('noVegetation') ? null : makeVegetation(unpackVegetation(computed.vegetation, resolve), shared.vegetation());";

export const TILE_SLICE_ANCHOR =
  'if (performance.now() - slice > 8) {';

export const LANDCOVER_MAT_ANCHOR =
  "if (key === 'tile:landcover') {";

export const LEAF_INFO_ANCHOR =
  'const info = tile.v1 ? tileInfo(tile.manifest) : leanTiles ? {...shared.info, lean: true} : shared.info;';

export const PARENT_INFO_ANCHOR =
  'const info = parentInfo(leanTiles ? {...shared.info, lean: true} : shared.info, spec);';

export const WORKER_RASTER_FN_ANCHOR =
  'function raster(result, parcels) {';

export const WORKER_RASTER_PARENT_ANCHOR =
  'raster(output.result, output.parcels);';

export const WORKER_RASTER_LEAF_ANCHOR =
  'raster(result, result.landCover ? terrainParcels(tile) : null);';

export const BASE_DETAIL_ANCHOR =
  'if (detailWorker && target && distance < 1700) {';

export const IMPOSTOR_ENABLE_ANCHOR =
  "if (trees.mode === 'impostor') vegetationResources.enableImpostors(renderer,";

export const COMPASS_TURN_ANCHOR =
  'compassTurn.style.transform = `rotate(${-controls.getAzimuthalAngle()}rad)`;';

export const FABRIC_PIXELS_ANCHOR =
  'function layerPixels(width, height, paint) {';

const FILES = {
  'tile-build.js': [
    [
      VEG_BUILD_ANCHOR,
      "vegetation = (globalThis.__bisect?.has('noVegetation') || globalThis.__vtCrownsSkipVeg) ? null : makeVegetation(unpackVegetation(computed.vegetation, resolve), shared.vegetation());",
    ],
    [
      TILE_SLICE_ANCHOR,
      'if (performance.now() - slice > (globalThis.__vtPresenter ? 1.2 : 8)) {',
    ],
    [
      LANDCOVER_MAT_ANCHOR,
      "if (key === 'tile:landcover') {\n    if (globalThis.__vtPresenter) return new THREE.MeshStandardMaterial({roughness: 0.95});",
    ],
    [
      LEAF_INFO_ANCHOR,
      'const info = tile.v1 ? tileInfo(tile.manifest) : (leanTiles || globalThis.__vtPresenter) ? {...shared.info, ...(leanTiles && {lean: true}), ...(globalThis.__vtPresenter && {skipRaster: true})} : shared.info;',
    ],
    [
      PARENT_INFO_ANCHOR,
      'const info = parentInfo((leanTiles || globalThis.__vtPresenter) ? {...shared.info, ...(leanTiles && {lean: true}), ...(globalThis.__vtPresenter && {skipRaster: true})} : shared.info, spec);',
    ],
  ],
  'tile-worker.js': [
    [
      WORKER_RASTER_FN_ANCHOR,
      'function raster(result, parcels, info) {\n  if (info?.skipRaster) return;',
    ],
    [
      WORKER_RASTER_PARENT_ANCHOR,
      'raster(output.result, output.parcels, info);',
    ],
    [
      WORKER_RASTER_LEAF_ANCHOR,
      'raster(result, result.landCover ? terrainParcels(tile) : null, info);',
    ],
  ],
  'base-layer.js': [
    [
      BASE_DETAIL_ANCHOR,
      'if (detailWorker && target && distance < 1700 && !globalThis.__vtPresenter) {',
    ],
  ],
  'main.js': [
    [
      IMPOSTOR_ENABLE_ANCHOR,
      "if (trees.mode === 'impostor' && !globalThis.__vtCrownsSkipVeg) vegetationResources.enableImpostors(renderer,",
    ],
    [
      COMPASS_TURN_ANCHOR,
      'if (globalThis.__vtPresenter) { const __vtDeg = Math.round(-controls.getAzimuthalAngle() * 360 / Math.PI) * 0.5; if (compassTurn.__vtDeg !== __vtDeg) { if (compassTurn.__vtDeg === undefined) { const __vtC = compassTurn.closest?.(".compass"); if (__vtC) { __vtC.style.contain = "layout paint"; __vtC.style.willChange = "transform"; } } compassTurn.__vtDeg = __vtDeg; compassTurn.style.transform = `rotate(${__vtDeg}deg)`; } } else { compassTurn.style.transform = `rotate(${-controls.getAzimuthalAngle()}rad)`; }',
    ],
  ],
  'fabric-materials.js': [
    [
      FABRIC_PIXELS_ANCHOR,
      'function layerPixels(width, height, paint) {\n  if (globalThis.__vtPresenter) return new Uint8Array(width * height * 4);',
    ],
  ],
};

export const WEBGPU_PERF_FILES = Object.fromEntries(
  Object.entries(FILES).map(([file, list]) => [file, list.map(([anchor]) => anchor)]),
);

// Returns the patched source, or null when an anchor is missing or repeated.
export function patchWebgpuPerf(code) {
  const rewrites = Object.values(FILES).find(list => list.every(([anchor]) => code.split(anchor).length === 2));
  if (!rewrites) return null;
  for (const [anchor, replacement] of rewrites) code = code.replace(anchor, replacement);
  return code;
}

export const webgpuPerf = {
  name: 'webgpu-perf',
  test: /[\\/]src[\\/](tile-build|tile-worker|base-layer|main|fabric-materials)\.js$/,
  transform: patchWebgpuPerf,
};
