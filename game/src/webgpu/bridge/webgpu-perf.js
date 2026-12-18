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

export const PAUSE_FRAME_ANCHOR =
  'export const pauseFrame = () => globalThis.scheduler?.yield ? globalThis.scheduler.yield() : new Promise(resolve => setTimeout(resolve, 0));';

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

export const WORKER_PARENT_POST_ANCHOR =
  'self.postMessage({id, result: output.result, slim: output.slim, timings}, [...transferables(output.result)]);';

export const WORKER_RASTER_LEAF_ANCHOR =
  'raster(result, result.landCover ? terrainParcels(tile) : null);';

export const WORKER_LEAF_FETCH_ANCHOR =
  'let tile = data.tile, fetchMs = 0;\n    if (data.url) {';

export const WORKER_LEAF_POST_ANCHOR =
  'self.postMessage({id, result, timings: {fetch: fetchMs, compute: t2 - t1, raster: t3 - t2}}, [...transferables(result)]);';

export const ROAD_TRAFFIC_ASYNC_ANCHOR =
  'if(!repeatable && simulation?.net?.limits?.mobileLanes && paths.length){';

export const ROAD_TRAFFIC_ADVANCE_ANCHOR =
  'if(!building)advanceRoads();';

export const ROAD_TRAFFIC_DONE_ANCHOR =
  'paths=result.value;\n        lastTime=undefined;';

export const ROAD_TRAFFIC_WARMUP_ANCHOR =
  "for(const spec of profile.models??[])for(const older of spec.shape?[false]:[false,true])\n    registerWarmup('road traffic '+spec.id,()=>instances(spec,older).group);";

export const ROAD_TRAFFIC_NEAR_ANCHOR =
  '    let near=0;\n    if(drawnLog)drawnLog.length=0;';

export const ROAD_TRAFFIC_FULL_ANCHOR =
  "      const speck=pixels<speckPixels*(was==='speck'?1:.9), full=near<nearCapacity && pixels>=32*(was==='model'?.9:1);\n      look.layer=full?'model':speck?'speck':'box';";

export const TRANSIT_ASSETS_ANCHOR =
  'const assets=new Map(), focus=new Vector3();';

export const TRANSIT_NEAR_ANCHOR =
  '    far.begin();\n    let near=0;';

export const TRANSIT_FULL_ANCHOR =
  "      const full=near<nearCapacity && pixels>=fullModelPixels*(was==='model'?.9:1);\n      const speck=!full && pixels<12*(was==='speck'?1:.9);\n      formOf.set(id,full?'model':speck?'speck':'box');\n      let asset=assets.get(id);";

export const TRANSIT_DISPOSE_ANCHOR =
  '    for (const [id,a] of assets) if (!keep.has(id) && !drawnIds.has(id)) {scene.remove(a.root);a.dispose();assets.delete(id);}';

export const MAIN_ROAD_LOOP_ANCHOR =
  'let lastRoadFrame=-Infinity, lastTransitBodies=null;';

export const MAIN_ROAD_TICK_ANCHOR =
  '    if(!yard && time-lastRoadFrame>=40){\n      lastRoadFrame=time;\n      const t0=roadCost?performance.now():0;\n      moved=Boolean(scheduled?.tick(time));\n      const t1=roadCost?performance.now():0;\n      const drew=traffic?.(time,moved);\n      if(roadCost){roadCost.transitMs+=t1-t0;roadCost.trafficMs+=performance.now()-t1;roadCost.ticks++;}\n      if(drew || moved)render();\n    }';

export const BASE_DETAIL_ANCHOR =
  'if (detailWorker && target && distance < 1700) {';

export const IMPOSTOR_ENABLE_ANCHOR =
  "if (trees.mode === 'impostor') vegetationResources.enableImpostors(renderer,";

export const COMPASS_TURN_ANCHOR =
  'compassTurn.style.transform = `rotate(${-controls.getAzimuthalAngle()}rad)`;';

export const SURFACE_HEIGHT_RAY_ANCHOR =
  'const hit = downRay.intersectObjects(model.buildings.filter(mesh => mesh.visible), false)[0];';

export const EDGE_SKIRT_ANCHOR =
  'const edgeFor = record => {';

export const FABRIC_PIXELS_ANCHOR =
  'function layerPixels(width, height, paint) {';

export const WALL_WINDOW_ANCHOR =
  "if (item.material === 'fabric:wall') {";

export const MAKE_PARENT_BUILDINGS_ANCHOR =
  'buildings: stubs(slim.ids.buildings) ?? [], geography: stubs(slim.ids.geography) ?? [],';

export const LIGHTING_TICK_ANCHOR =
  'function tick(now = performance.now()) {';

export const LIGHTING_PREPARE_ANCHOR =
  'function prepare(record) {';

export const LIGHTING_COARSE_ANCHOR =
  'const coarse = result.lightField;';

export const LIGHTING_OFFER_ANCHOR =
  'if (!state.fixed) {';

export const WARMUP_REGISTER_ANCHOR =
  'export function registerWarmup(label, make) {';

export const WARMUP_INSTALL_ANCHOR =
  'export function installWarmup({renderer, scene, camera, alternates = () => null}) {';

export const FLEET_ARTWORK_TEX_ANCHOR =
  'function texture(w,h,draw){';

export const VEHICLE_LETTERING_ANCHOR =
  'function lettering(text,ink,background,door) {';

export const VEHICLE_SURFACE_TEX_ANCHOR =
  'function surfaceTexture(windows) {';

export const TILE_PUMP_POST_ANCHOR =
  'slot.worker.postMessage(job.parent ? {id: job.id, parent: job.parent, info: job.info}\n        : job.url ? {id: job.id, url: job.url, info: job.info} : {id: job.id, tile: job.tile, info: job.info});';

export const TILE_FINISH_MAKE_ANCHOR =
  'const made = Promise.resolve(job.before?.()).then(() => data.slim\n        ? makeParent(data.result, data.slim, shared, job.info, timings, makeTileAsync)\n        : makeTileAsync(data.result, job.tile, shared, {info: job.info, timings}));';

export const TILES_FETCH_LEAF_ANCHOR =
  'function fetchLeaf(url, signal) {';

export const TILES_LOAD_LEAF_ANCHOR =
  'const render = record.entry.parent ? null : record.entry.render ?? await fetchLeaf(resolve(record.entry.file), controller.signal);';

export const TILES_INDEX_RENDER_ANCHOR =
  'if (!record.entry.parent) indexIds(record, render);\n      else record.ids = [];\n      record.render = render ?? result.render;';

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
      PAUSE_FRAME_ANCHOR,
      'export const pauseFrame = () => globalThis.__vtPresenter && typeof requestAnimationFrame === \'function\' ? new Promise(resolve => requestAnimationFrame(() => resolve())) : (globalThis.scheduler?.yield ? globalThis.scheduler.yield() : new Promise(resolve => setTimeout(resolve, 0)));',
    ],
    [
      LANDCOVER_MAT_ANCHOR,
      "if (key === 'tile:landcover') {\n    if (globalThis.__vtPresenter) return new THREE.MeshStandardMaterial({roughness: 0.95});",
    ],
    [
      LEAF_INFO_ANCHOR,
      'const info = tile.v1 ? tileInfo(tile.manifest) : (leanTiles || globalThis.__vtPresenter) ? {...shared.info, ...(leanTiles && {lean: true}), ...(globalThis.__vtPresenter && {skipRaster: true, skipVeg: Boolean(globalThis.__vtCrownsSkipVeg)})} : shared.info;',
    ],
    [
      PARENT_INFO_ANCHOR,
      'const info = parentInfo((leanTiles || globalThis.__vtPresenter) ? {...shared.info, ...(leanTiles && {lean: true}), ...(globalThis.__vtPresenter && {skipRaster: true, skipVeg: Boolean(globalThis.__vtCrownsSkipVeg)})} : shared.info, spec);',
    ],
    [
      WALL_WINDOW_ANCHOR,
      "if (item.material === 'fabric:wall' && !globalThis.__vtPresenter) {",
    ],
    [
      MAKE_PARENT_BUILDINGS_ANCHOR,
      "buildings: slim.ids.bStr != null ? (slim.ids.bStr ? slim.ids.bStr.split('\\n').map(id => ({id, properties: {}})) : []) : (stubs(slim.ids.buildings) ?? []), geography: stubs(slim.ids.geography) ?? [],",
    ],
    [
      TILE_PUMP_POST_ANCHOR,
      'slot.worker.postMessage(job.parent ? {id: job.id, parent: job.parent, info: job.info}\n        : job.tile?.__vtLeafUrl ? {id: job.id, leafUrl: job.tile.__vtLeafUrl, info: job.info}\n        : job.url ? {id: job.id, url: job.url, info: job.info} : {id: job.id, tile: job.tile, info: job.info});\n      if (globalThis.__vtPresenter && !job.parent && !job.url && !job.tile?.__vtLeafUrl && queue.length) { setTimeout(pump, 0); return; }',
    ],
    [
      TILE_FINISH_MAKE_ANCHOR,
      'const made = Promise.resolve(job.before?.()).then(() => data.slim\n        ? makeParent(data.result, data.slim, shared, job.info, timings, makeTileAsync)\n        : makeTileAsync(data.result, data.leafTile ?? job.tile, shared, {info: job.info, timings}).then(r => { if (data.leafTile) r.__vtRender = data.leafTile; return r; }));',
    ],
  ],
  'tile-worker.js': [
    [
      WORKER_RASTER_FN_ANCHOR,
      "function raster(result, parcels, info, slim) {\n  if (info?.skipRaster) {\n    if (result) { result.lightField = null; result.landCover = null; if (info.skipVeg) result.vegetation = null; }\n    if (slim) {\n      slim.street_lighting = []; slim.street_lighting_context = []; slim.deckOutlines = [];\n      if (slim.ids) {\n        slim.ids.vegetation = null; slim.ids.context = null; slim.ids.geography = null;\n        if (Array.isArray(slim.ids.buildings)) { slim.ids.bStr = slim.ids.buildings.map((b) => b?.[0] ?? '').join('\\n'); slim.ids.buildings = null; }\n      }\n      if (Array.isArray(slim.terrainMosaic)) {\n        for (let i = 0; i < slim.terrainMosaic.length; i++) {\n          const t = slim.terrainMosaic[i]?.terrain;\n          if (t && Array.isArray(t.elevations)) t.elevations = Float32Array.from(t.elevations);\n        }\n      }\n    }\n    return;\n  }",
    ],
    [
      WORKER_RASTER_PARENT_ANCHOR,
      'raster(output.result, output.parcels, info, output.slim);',
    ],
    [
      WORKER_PARENT_POST_ANCHOR,
      'self.postMessage({id, result: output.result, slim: output.slim, timings}, info?.skipRaster ? [...transferables(output.slim, transferables(output.result))] : [...transferables(output.result)]);',
    ],
    [
      WORKER_LEAF_FETCH_ANCHOR,
      'let tile = data.tile, fetchMs = 0;\n    if (data.leafUrl) {\n      tile = await fetchJson(data.leafUrl);\n      fetchMs = performance.now() - t0;\n    } else if (data.url) {',
    ],
    [
      WORKER_RASTER_LEAF_ANCHOR,
      'raster(result, result.landCover ? terrainParcels(tile) : null, info);',
    ],
    [
      WORKER_LEAF_POST_ANCHOR,
      "if (data.leafUrl) {\n      const stripG = (list) => Array.isArray(list) ? list.map(f => { const p = f?.properties; return (p?.kind === 'bridge' || p?.kind === 'signal' || p?.kind === 'road' || p?.kind === 'platform' || p?.structure === 'deck-outline' || p?.motorDirections?.some(Boolean)) ? f : {id: f?.id, context: f?.context, geometry: {type: '', coordinates: []}, properties: p ?? {}}; }) : list;\n      const leafTile = {\n        version: tile.version, column: tile.column, row: tile.row, bbox: tile.bbox,\n        buildings: Array.isArray(tile.buildings) ? tile.buildings.map(b => ({id: b?.id, context: b?.context, geometry: {type: '', coordinates: []}, properties: b?.properties ?? {}})) : [],\n        geography: stripG(tile.geography),\n        context: stripG(tile.context),\n        architecture: tile.architecture,\n        land_cover: [], street_lighting: [], street_lighting_context: [],\n        vegetation: info?.skipVeg ? null : tile.vegetation,\n        terrain: tile.terrain ? {...tile.terrain, elevations: Array.isArray(tile.terrain.elevations) ? Float32Array.from(tile.terrain.elevations) : tile.terrain.elevations} : null,\n        terrain_detail_height: tile.terrain_detail_height ?? null,\n      };\n      self.postMessage({id, result, leafTile, timings: {fetch: fetchMs, compute: t2 - t1, raster: t3 - t2}}, [...transferables(leafTile, transferables(result))]);\n      return;\n    }\n    self.postMessage({id, result, timings: {fetch: fetchMs, compute: t2 - t1, raster: t3 - t2}}, [...transferables(result)]);",
    ],
  ],
  'road-traffic.js': [
    [
      ROAD_TRAFFIC_ASYNC_ANCHOR,
      'if(!repeatable && ((simulation?.net?.limits?.mobileLanes && paths.length) || globalThis.__vtPresenter)){',
    ],
    [
      ROAD_TRAFFIC_ADVANCE_ANCHOR,
      'if(!building){if(globalThis.__vtPresenter)setTimeout(advanceRoads,0);else advanceRoads();}',
    ],
    [
      ROAD_TRAFFIC_DONE_ANCHOR,
      'paths=result.value;\n        if(globalThis.__vtPresenter && simulation && !simulation.inBubble)for(const path of paths)path.insideLanes=path.parts.every(part=>laneBoxes.some(b=>[part.x,part.x+part.dx*part.len].every(x=>x>=b[0] && x<=b[2]) && [part.z,part.z+part.dz*part.len].every(z=>z>=b[1] && z<=b[3])));\n        lastTime=undefined;',
    ],
    [
      ROAD_TRAFFIC_WARMUP_ANCHOR,
      "const __vtCarQ=[];\n  for(const spec of profile.models??[])for(const older of spec.shape?[false]:[false,true]){\n    registerWarmup('road traffic '+spec.id,()=>instances(spec,older).group);\n    if(globalThis.__vtPresenter && !repeatable)__vtCarQ.push([spec,older]);\n  }\n  if(__vtCarQ.length){\n    const __vtWarmCar=()=>{if(disposed||!__vtCarQ.length)return;const [s,o]=__vtCarQ.shift();const k=s.id+(o?'/older':'');if(!groups.has(k)){const b=batch(s,o,false);b.group.visible=false;}if(__vtCarQ.length)setTimeout(__vtWarmCar,80);};\n    setTimeout(__vtWarmCar,200);\n  }",
    ],
    [
      ROAD_TRAFFIC_NEAR_ANCHOR,
      '    let near=0, __vtBuilt=0;\n    if(drawnLog)drawnLog.length=0;',
    ],
    [
      ROAD_TRAFFIC_FULL_ANCHOR,
      "      const speck=pixels<speckPixels*(was==='speck'?1:.9);\n      let full=near<nearCapacity && pixels>=32*(was==='model'?.9:1);\n      if(full && globalThis.__vtPresenter && !repeatable){const __vtK=look.spec.id+(!look.spec.shape && look.older?'/older':'');if(!groups.has(__vtK)){if(__vtBuilt>=1)full=false;else __vtBuilt++;}}\n      look.layer=full?'model':speck?'speck':'box';",
    ],
  ],
  'transit-street.js': [
    [
      TRANSIT_ASSETS_ANCHOR,
      "const assets=new Map(), focus=new Vector3();\n  if(globalThis.__vtPresenter && !repeatable){\n    const __vtTQ=[...(data.liveTransit.models??[])];\n    const __vtWarmT=()=>{if(!__vtTQ.length)return;const s=__vtTQ.shift(),pk=s.id??s,m=assets.__vtPool??=(new Map());let p=m.get(pk);if(!p){p=[];m.set(pk,p);}if(p.length<2){const a=vehicleTemplate(s,{display:'0  Warm-up'});a.spec=s;a.root.traverse(o=>{if(o.name==='paint'&&s.paint)o.material.color.set(s.paint);});p.push(a);}if(__vtTQ.length)setTimeout(__vtWarmT,100);};\n    setTimeout(__vtWarmT,350);\n  }",
    ],
    [
      TRANSIT_NEAR_ANCHOR,
      '    far.begin();\n    let near=0, __vtBuilt=0;',
    ],
    [
      TRANSIT_FULL_ANCHOR,
      "      let full=near<nearCapacity && pixels>=fullModelPixels*(was==='model'?.9:1);\n      let asset=assets.get(id);\n      if(full && !asset && globalThis.__vtPresenter && !repeatable){const __vtPk=spec.id??spec,__vtP=assets.__vtPool?.get(__vtPk);if(__vtP?.length){asset=__vtP.pop();asset.spec=spec;asset.axles=null;asset.root.name='Scheduled '+id;asset.root.userData.inspectMoving=()=>({read:()=>readTrip(id)});assets.set(id,asset);scene.add(asset.root);}else if(__vtBuilt>=1){full=false;}else{__vtBuilt++;}}\n      const speck=!full && pixels<12*(was==='speck'?1:.9);\n      formOf.set(id,full?'model':speck?'speck':'box');",
    ],
    [
      TRANSIT_DISPOSE_ANCHOR,
      '    for (const [id,a] of assets) if (!keep.has(id) && !drawnIds.has(id)) {scene.remove(a.root);if(globalThis.__vtPresenter){const __vtPk=a.spec?.id??a.spec,__vtM=assets.__vtPool??=(new Map());let __vtP=__vtM.get(__vtPk);if(!__vtP){__vtP=[];__vtM.set(__vtPk,__vtP);}if(__vtP.length<8)__vtP.push(a);else a.dispose();}else a.dispose();assets.delete(id);}',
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
    [
      SURFACE_HEIGHT_RAY_ANCHOR,
      'const hit = downRay.intersectObjects(model.buildings.filter(mesh => mesh.visible && (!globalThis.__vtPresenter || mesh.geometry?.boundsTree)), false)[0];',
    ],
    [
      EDGE_SKIRT_ANCHOR,
      'const edgeFor = record => {\n      if (globalThis.__vtPresenter) return;',
    ],
    [
      MAIN_ROAD_LOOP_ANCHOR,
      'let lastRoadFrame=-Infinity, lastTransitBodies=null, __vtTrafficDue=false, __vtTrafficMoved=false;',
    ],
    [
      MAIN_ROAD_TICK_ANCHOR,
      '    if(!yard && __vtTrafficDue){\n      __vtTrafficDue=false;\n      const t1=roadCost?performance.now():0;\n      const drew=traffic?.(time,__vtTrafficMoved);\n      if(roadCost){roadCost.trafficMs+=performance.now()-t1;roadCost.ticks++;}\n      if(drew)render();\n    }else if(!yard && time-lastRoadFrame>=40){\n      lastRoadFrame=time;\n      const t0=roadCost?performance.now():0;\n      moved=Boolean(scheduled?.tick(time));\n      const t1=roadCost?performance.now():0;\n      if(globalThis.__vtPresenter && traffic){\n        if(roadCost)roadCost.transitMs+=t1-t0;\n        __vtTrafficDue=true;__vtTrafficMoved=moved;\n        if(moved)render();\n      }else{\n        const drew=traffic?.(time,moved);\n        if(roadCost){roadCost.transitMs+=t1-t0;roadCost.trafficMs+=performance.now()-t1;roadCost.ticks++;}\n        if(drew || moved)render();\n      }\n    }',
    ],
  ],
  'fabric-materials.js': [
    [
      FABRIC_PIXELS_ANCHOR,
      'function layerPixels(width, height, paint) {\n  if (globalThis.__vtPresenter) return new Uint8Array(width * height * 4);',
    ],
  ],
  'tile-lighting.js': [
    [
      LIGHTING_TICK_ANCHOR,
      'function tick(now = performance.now()) {\n    if (globalThis.__vtPresenter) return false;',
    ],
    [
      LIGHTING_PREPARE_ANCHOR,
      'function prepare(record) {\n    if (globalThis.__vtPresenter) return [];',
    ],
    [
      LIGHTING_COARSE_ANCHOR,
      'const coarse = globalThis.__vtPresenter ? null : result.lightField;',
    ],
    [
      LIGHTING_OFFER_ANCHOR,
      'if (globalThis.__vtPresenter) return;\n    if (!state.fixed) {',
    ],
  ],
  'warmup.js': [
    [
      WARMUP_REGISTER_ANCHOR,
      'export function registerWarmup(label, make) {\n  if (globalThis.__vtPresenter) return;',
    ],
    [
      WARMUP_INSTALL_ANCHOR,
      'export function installWarmup({renderer, scene, camera, alternates = () => null}) {\n  if (globalThis.__vtPresenter) return;',
    ],
  ],
  'fleet-artwork.js': [
    [
      FLEET_ARTWORK_TEX_ANCHOR,
      'function texture(w,h,draw){\n  if (globalThis.__vtPresenter) return new T.DataTexture(new Uint8Array([255,255,255,255]),1,1);',
    ],
  ],
  'vehicle-fleet.js': [
    [
      VEHICLE_LETTERING_ANCHOR,
      'function lettering(text,ink,background,door) {\n  if (globalThis.__vtPresenter) return new T.DataTexture(new Uint8Array([255,255,255,255]),1,1);',
    ],
    [
      VEHICLE_SURFACE_TEX_ANCHOR,
      'function surfaceTexture(windows) {\n  if (globalThis.__vtPresenter) return new T.DataTexture(new Uint8Array([255,255,255,255]),1,1);',
    ],
  ],
  'tiles.js': [
    [
      TILES_FETCH_LEAF_ANCHOR,
      'function fetchLeaf(url, signal) {\n    if (globalThis.__vtLivePacing) {\n      const prev = globalThis.__vtLeafQ ?? Promise.resolve();\n      const run = prev.catch(() => {}).then(() => new Promise(r => typeof requestAnimationFrame === \'function\' ? requestAnimationFrame(() => r()) : setTimeout(r, 0))).then(() => {\n        if (signal?.aborted) throw abortError();\n        return fetchLeafNow(url, signal);\n      });\n      globalThis.__vtLeafQ = run.then(() => {}, () => {});\n      return run;\n    }\n    return fetchLeafNow(url, signal);\n  }\n  function fetchLeafNow(url, signal) {',
    ],
    [
      TILES_LOAD_LEAF_ANCHOR,
      'const render = record.entry.parent ? null : record.entry.render ?? (globalThis.__vtPresenter && !manifest.wrapped && record.entry.file ? {__vtLeafUrl: resolve(record.entry.file), column: record.column, row: record.row, bbox: record.entry.bbox} : await fetchLeaf(resolve(record.entry.file), controller.signal));',
    ],
    [
      TILES_INDEX_RENDER_ANCHOR,
      'const __vtActualRender = render?.__vtLeafUrl ? result.__vtRender : render;\n      if (!record.entry.parent) indexIds(record, __vtActualRender);\n      else record.ids = [];\n      record.render = __vtActualRender ?? result.render;',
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
  test: /[\\/]src[\\/](tile-build|tile-worker|tile-lighting|tiles|road-traffic|transit-street|base-layer|main|fabric-materials|warmup|fleet-artwork|vehicle-fleet)\.js$/,
  transform: patchWebgpuPerf,
};
