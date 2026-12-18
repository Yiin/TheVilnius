// The Tyaicoon -> WebGPU bridge (ARCH1 2.2-2.6): the guard over Tyaicoon's renderer callsites, backend
// choice and fallback, the renderer class, and the facade's pre-upload, render-hook and GL-write routing.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync, readdirSync, statSync} from 'node:fs';
import {join, relative} from 'node:path';
import * as THREE from 'three';
import {FACADE_MEMBERS, SETTLE_FRAMES, createPresenter, isPreUploadScene} from '../src/webgpu/bridge/facade.js';
import {TextureToken} from '../src/webgpu/bridge/gl-wrapper.js';
import {DEFAULT_BACKEND, FALLBACK_KEY, fallBack, fallbackUrl, pickBackend, recordBackend} from '../src/webgpu/bridge/fallback.js';
import {rendererClass} from '../src/webgpu/bridge/renderer-factory.js';
import {MATERIAL_KEY_ANCHOR, tagMaterialKeys} from '../src/webgpu/bridge/material-keys.js';
import {
  BASE_DETAIL_ANCHOR, COMPASS_TURN_ANCHOR, EDGE_SKIRT_ANCHOR, FABRIC_PIXELS_ANCHOR, FLEET_ARTWORK_TEX_ANCHOR,
  IMPOSTOR_ENABLE_ANCHOR, LANDCOVER_MAT_ANCHOR, LEAF_INFO_ANCHOR, LIGHTING_COARSE_ANCHOR, LIGHTING_OFFER_ANCHOR,
  LIGHTING_PREPARE_ANCHOR, LIGHTING_TICK_ANCHOR, MAIN_ROAD_LOOP_ANCHOR, MAIN_ROAD_TICK_ANCHOR,
  MAKE_PARENT_BUILDINGS_ANCHOR, PARENT_INFO_ANCHOR, PAUSE_FRAME_ANCHOR, ROAD_TRAFFIC_ADVANCE_ANCHOR,
  ROAD_TRAFFIC_ASYNC_ANCHOR, ROAD_TRAFFIC_DONE_ANCHOR, ROAD_TRAFFIC_FULL_ANCHOR, ROAD_TRAFFIC_NEAR_ANCHOR,
  ROAD_TRAFFIC_WARMUP_ANCHOR, SURFACE_HEIGHT_RAY_ANCHOR, TILE_FINISH_MAKE_ANCHOR, TILE_PUMP_POST_ANCHOR,
  TILE_SLICE_ANCHOR, TILES_FETCH_LEAF_ANCHOR, TILES_INDEX_RENDER_ANCHOR, TILES_LOAD_LEAF_ANCHOR,
  TRANSIT_ASSETS_ANCHOR, TRANSIT_DISPOSE_ANCHOR, TRANSIT_FULL_ANCHOR, TRANSIT_NEAR_ANCHOR, VEG_BUILD_ANCHOR,
  VEHICLE_LETTERING_ANCHOR, VEHICLE_SURFACE_TEX_ANCHOR, WALL_WINDOW_ANCHOR, WARMUP_INSTALL_ANCHOR,
  WARMUP_REGISTER_ANCHOR, WORKER_LEAF_FETCH_ANCHOR, WORKER_LEAF_POST_ANCHOR, WORKER_PARENT_POST_ANCHOR,
  WORKER_RASTER_FN_ANCHOR, WORKER_RASTER_LEAF_ANCHOR, WORKER_RASTER_PARENT_ANCHOR,
  patchWebgpuPerf,
} from '../src/webgpu/bridge/webgpu-perf.js';

const SRC = new URL('../src/', import.meta.url).pathname;

// Linked Tyaicoon sources (scripts/tyaicoon.py) plus city files; the bridge's own files are left out.
function sources(dir = SRC) {
  const out = [];
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) { if (name !== 'webgpu') out.push(...sources(path)); }
    else if (name.endsWith('.js')) out.push(path);
  }
  return out;
}
// Comment lines name members that no code calls (tree-impostors.js mentions copyTextureToTexture).
const code = text => text.split('\n').filter(line => !/^\s*(\/\/|\*|\/\*)/.test(line)).join('\n');

test('guard: every renderer member Tyaicoon uses is in the facade table', () => {
  const files = sources();
  assert.ok(files.some(f => f.endsWith('/main.js')), 'game/src/main.js missing: run scripts/tyaicoon.py first');
  const missing = new Map();
  for (const file of files) {
    for (const [, member] of code(readFileSync(file, 'utf8')).matchAll(/\brenderer\.([A-Za-z_$][\w$]*)/g)) {
      if (!FACADE_MEMBERS.includes(member)) missing.set(member, relative(SRC, file));
    }
  }
  assert.deepEqual([...missing], [], 'renderer members missing from bridge/facade.js FACADE_MEMBERS');
});

test('guard: main.js builds exactly one WebGLRenderer and nothing tests instanceof WebGLRenderer', () => {
  const main = readFileSync(join(SRC, 'main.js'), 'utf8');
  assert.equal(main.split('new THREE.WebGLRenderer(').length - 1, 1);
  const offenders = sources().filter(file => /instanceof\s+[\w$.]*WebGLRenderer\b/.test(code(readFileSync(file, 'utf8'))));
  assert.deepEqual(offenders.map(f => relative(SRC, f)), []);
});

test('guard: the material-key anchor still matches the linked tile-build.js', () => {
  const source = readFileSync(join(SRC, 'tile-build.js'), 'utf8');
  assert.equal(source.split(MATERIAL_KEY_ANCHOR).length - 1, 1, 'tile-build.js changed: update material-keys.js');
  const patched = tagMaterialKeys(source);
  assert.ok(patched.includes('__vtTagMaterial(create(key, params), key)'));
  const tag = new Function(`${patched.slice(patched.lastIndexOf('function __vtTagMaterial'))}; return __vtTagMaterial;`)();
  const one = {userData: {}}, pair = [{userData: {}}, {userData: {}}];
  assert.equal(tag(one, 'geo:water'), one);
  assert.equal(one.userData.vtKey, 'geo:water');
  tag(pair, 'landmark');
  assert.deepEqual(pair.map(m => m.userData.vtKey), ['landmark', 'landmark']);
  assert.equal(tag(null, 'veg'), null);
  assert.equal(tagMaterialKeys('no anchor here'), null);
});

test('backend: auto is the default (P5-01) and ?renderer= picks', () => {
  assert.equal(DEFAULT_BACKEND, 'auto');
  const gpu = {};
  assert.equal(pickBackend('', DEFAULT_BACKEND, gpu), 'webgpu');
  assert.equal(pickBackend('', DEFAULT_BACKEND, undefined), 'webgl');
  assert.equal(pickBackend('?renderer=webgpu', DEFAULT_BACKEND, undefined), 'webgpu');
  assert.equal(pickBackend('?renderer=webgl', DEFAULT_BACKEND, gpu), 'webgl');
  assert.equal(pickBackend('?renderer=auto', 'webgl', gpu), 'webgpu');
  assert.equal(pickBackend('?renderer=auto', 'webgl', undefined), 'webgl');
  assert.equal(pickBackend('?renderer=vulkan', DEFAULT_BACKEND, gpu), 'webgpu');
  assert.equal(pickBackend('?renderer=vulkan', DEFAULT_BACKEND, undefined), 'webgl');
});

function fakeStorage() {
  const map = new Map();
  return {getItem: k => map.get(k) ?? null, setItem: (k, v) => map.set(k, String(v)), removeItem: k => map.delete(k)};
}

test('fallback: reloads once with renderer=webgl and keeps the view parameters', () => {
  const href = 'https://vilnius.example/?renderer=webgpu&cam=1,2,3&time=14:30&season=summer';
  assert.equal(new URL(fallbackUrl(href)).search, '?renderer=webgl&cam=1%2C2%2C3&time=14%3A30&season=summer');
  const replaced = [];
  const location = {href, replace: url => replaced.push(url)};
  const storage = fakeStorage(), win = {};
  const warn = console.warn; console.warn = () => {};
  try {
    assert.equal(fallBack(new Error('device lost'), {location, storage, win}), true);
    assert.equal(fallBack('again', {location, storage, win}), false, 'a second failure must not reload again');
  } finally { console.warn = warn; }
  assert.deepEqual(replaced, [fallbackUrl(href)]);
  assert.equal(storage.getItem(FALLBACK_KEY), 'device lost');
  // The WebGL boot after the reload reports why and consumes the flag.
  assert.deepEqual(recordBackend('webgl', {storage, win}), {backend: 'webgl', reason: 'device lost'});
  assert.equal(win.__vtBackend.reason, 'device lost');
  assert.equal(storage.getItem(FALLBACK_KEY), null);
  assert.deepEqual(recordBackend('webgpu', {storage, win}), {backend: 'webgpu', reason: null});
});

test('renderer class: the real renderer without a presenter, the facade with one', () => {
  class Real { constructor(params) { this.params = params; } static tag = 'real'; }
  const Renderer = rendererClass(Real);
  assert.equal(Renderer.tag, 'real');
  const plain = new Renderer({antialias: true});
  assert.ok(plain instanceof Real);
  assert.deepEqual(plain.params, {antialias: true});
  const facade = {facade: true};
  globalThis.__vtPresenter = {facade: () => facade};
  try { assert.equal(new Renderer({}), facade); } finally { delete globalThis.__vtPresenter; }
  // Workers bundle renderer-factory.js; it must not touch the DOM.
  const text = readFileSync(join(SRC, 'webgpu/bridge/renderer-factory.js'), 'utf8');
  assert.doesNotMatch(code(text), /\b(document|window|navigator)\b/);
});

// A facade over a recording engine and helper, with a manual frame clock.
function rig({engineOverrides = {}} = {}) {
  const calls = [];
  const engine = {
    frame: (scene, camera, {draws}) => { calls.push(['frame', draws.map(o => o.name)]); return {calls: draws.length, triangles: 0}; },
    present: () => calls.push(['present']),
    upload: geometry => calls.push(['upload', geometry.name, geometry.attributes.position.array.length]),
    texWrite: (texture, write) => calls.push(['texWrite', texture.name, write.level, write.y, write.height, write.unpack]),
    shadow: light => calls.push(['shadow', light.name]),
    ...engineOverrides,
  };
  let helpers = 0;
  const helperGl = {bindTexture: () => calls.push(['helperBind']), getExtension: () => null};
  const helper = () => {
    helpers++;
    return {getContext: () => helperGl, magic: 42, hello() { return this.magic; }, shadowMap: {}, setClearColor() {},
      setRenderTarget() {}, render: () => calls.push(['helperRender']), clear() {}, dispose() {}};
  };
  const frames = [];
  const failures = [];
  const canvas = {width: 300, height: 150, style: {}};
  const presenter = createPresenter({canvas, engine, helper, limits: {maxTextureDimension2D: 16384},
    onFail: reason => failures.push(reason), raf: fn => frames.push(fn), caf: () => {}});
  const facade = presenter.facade({});
  const tick = time => frames.shift()(time);
  return {calls, facade, presenter, helpers: () => helpers, tick, frames, failures, canvas};
}

function camera() {
  const cam = new THREE.PerspectiveCamera(60, 1, 0.1, 1000);
  cam.position.set(0, 0, 10);
  cam.updateMatrixWorld();
  return cam;
}

test('facade: every table member exists and unknown members go to the helper once logged', () => {
  const {facade, presenter, helpers} = rig();
  for (const name of FACADE_MEMBERS) assert.ok(name in facade, name);
  assert.equal(helpers(), 0, 'reading table members must not build the helper');
  assert.equal(presenter.facade({}), null, 'a second renderer gets the real class');
  assert.equal(facade.then, undefined, 'a facade must not look like a promise');
  const warn = console.warn; console.warn = () => {};
  try {
    assert.equal(facade.hello(), 42);
    assert.equal(facade.magic, 42);
  } finally { console.warn = warn; }
  assert.deepEqual([...presenter.unknownMembers], [['hello', 1], ['magic', 1]]);
  assert.equal(helpers(), 1);
  // shader-compile.js replaces compileAsync on the renderer.
  const mine = async () => 'mine';
  facade.compileAsync = mine;
  assert.equal(facade.compileAsync, mine);
  assert.ok(facade.compile() instanceof Set);
  assert.equal(facade.capabilities.maxTextureSize, 16384);
  assert.equal(facade.getContext().isContextLost(), false);
});

test('facade: size, pixel ratio and clear colour are stored like three', () => {
  const {facade, canvas} = rig();
  facade.setPixelRatio(2);
  facade.setSize(640, 360, false);
  assert.deepEqual([canvas.width, canvas.height], [1280, 720]);
  assert.deepEqual(canvas.style, {});
  assert.deepEqual(facade.getSize(new THREE.Vector2()).toArray(), [640, 360]);
  assert.deepEqual(facade.getDrawingBufferSize(new THREE.Vector2()).toArray(), [1280, 720]);
  facade.setClearColor('#ff0000', 0.5);
  assert.equal(facade.getClearColor(new THREE.Color()).getHexString(), 'ff0000');
  assert.equal(facade.getClearAlpha(), 0.5);
});

// gpu-upload.js: proxies with drawRange.count 0 under an override material, rendered into a scratch target.
test('facade: a pre-upload render converts geometry before onUploadCallback frees it', () => {
  const {calls, facade, helpers} = rig();
  const geometry = new THREE.BoxGeometry();
  geometry.name = 'tile';
  const freed = [];
  for (const attribute of Object.values(geometry.attributes)) {
    attribute.onUpload(function () { freed.push(this.array.length); this.array = new Float32Array(0); });
  }
  const proxyScene = new THREE.Scene();
  proxyScene.overrideMaterial = new THREE.MeshBasicMaterial();
  proxyScene.add(new THREE.Mesh(geometry, proxyScene.overrideMaterial));
  geometry.drawRange.count = 0;
  assert.ok(isPreUploadScene(proxyScene));
  facade.setRenderTarget({isRenderTarget: true});
  facade.render(proxyScene, camera());
  facade.setRenderTarget(null);
  assert.deepEqual(calls, [['upload', 'tile', 72]], 'engine saw the full position array');
  assert.equal(freed.length, Object.keys(geometry.attributes).length, 'every attribute callback ran');
  assert.equal(helpers(), 0, 'pre-upload renders never reach the helper');
  facade.setRenderTarget({isRenderTarget: true});
  facade.render(proxyScene, camera());
  assert.equal(calls.length, 1, 'an uploaded attribute is not converted again');
  // Any other scene with a render target set goes to the helper (impostor bakes).
  facade.render(new THREE.Scene(), camera());
  assert.deepEqual(calls.at(-1), ['helperRender']);
});

test('facade: a view render runs three render hooks, layers, culling and shadow flags', () => {
  const {calls, facade, presenter} = rig();
  const order = [];
  const scene = new THREE.Scene();
  scene.onBeforeRender = () => order.push('scene:before');
  scene.onAfterRender = () => order.push('scene:after');
  const mesh = name => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshBasicMaterial());
    m.name = m.geometry.name = name;
    m.onBeforeRender = () => order.push(name + ':before');
    m.onAfterRender = () => order.push(name + ':after');
    scene.add(m);
    return m;
  };
  mesh('shown');
  mesh('cascadeOnly').layers.set(5);       // a cascade-only copy: camera layers exclude it
  mesh('behind').position.set(0, 0, 50);   // outside the frustum
  mesh('hidden').visible = false;
  const sun = new THREE.DirectionalLight();
  sun.name = 'sun';
  sun.castShadow = true;
  sun.shadow.autoUpdate = false;
  sun.shadow.needsUpdate = true;
  scene.add(sun);
  facade.shadowMap.enabled = true;
  facade.shadowMap.autoUpdate = false;
  // cascades.js wraps shadowMap.render to run its beforeCascade hooks.
  const original = facade.shadowMap.render;
  facade.shadowMap.render = function (lights, ...rest) {
    order.push('cascades:' + lights.map(l => l.name).join());
    return original.call(this, lights, ...rest);
  };
  facade.render(scene, camera());
  assert.deepEqual(order, ['scene:before', 'cascades:sun', 'shown:before', 'shown:after', 'scene:after']);
  assert.deepEqual(calls, [['upload', 'shown', 72], ['frame', ['shown']]]);
  assert.equal(sun.shadow.needsUpdate, false, 'the facade clears what only three shadow render clears');
  assert.equal(facade.info.render.calls, 1);
  assert.equal(facade.info.render.frame, 1);
  assert.equal(presenter.presented, true);
  // needsUpdate without the renderer-level flag: no shadow refresh, but the flag still clears.
  sun.shadow.needsUpdate = true;
  facade.render(scene, camera());
  assert.equal(sun.shadow.needsUpdate, false);
  assert.equal(calls.filter(c => c[0] === 'shadow').length, 0);
  facade.shadowMap.needsUpdate = true;
  sun.shadow.needsUpdate = true;
  facade.render(scene, camera());
  assert.deepEqual(calls.filter(c => c[0] === 'shadow'), [['shadow', 'sun']]);
});

test('facade: failure before the first frame falls back; after it, it throws', () => {
  let boom = true;
  const {facade, presenter, failures} = rig({engineOverrides: {frame: () => { if (boom) throw new Error('pipeline'); }}});
  facade.render(new THREE.Scene(), camera());
  assert.equal(failures.length, 1);
  assert.equal(presenter.failed.message, 'pipeline');
  facade.render(new THREE.Scene(), camera());
  assert.equal(failures.length, 1, 'one fallback only');

  const late = rig({engineOverrides: {frame: () => { if (boom) throw new Error('late'); }}});
  boom = false;
  late.facade.render(new THREE.Scene(), camera());
  boom = true;
  assert.throws(() => late.facade.render(new THREE.Scene(), camera()), /late/);
  assert.equal(late.failures.length, 0);
  late.presenter.fail('device lost');
  assert.deepEqual(late.failures, ['device lost']);
});

test('facade: setAnimationLoop calls the loop, then re-presents until TAA settles', () => {
  const {calls, facade, tick, frames} = rig();
  let renders = 0;
  facade.setAnimationLoop(() => { if (renders-- > 0) facade.render(new THREE.Scene(), camera()); });
  renders = 1;
  tick(0);
  for (let i = 0; i < SETTLE_FRAMES + 5; i++) tick(i);
  assert.equal(calls.filter(c => c[0] === 'frame').length, 1);
  assert.equal(calls.filter(c => c[0] === 'present').length, SETTLE_FRAMES);
  facade.setAnimationLoop(null);
  const pending = frames.length;
  tick(99);
  assert.equal(frames.length, pending - 1, 'a tick queued before the stop schedules nothing');
});

test('facade: texture writes through getContext reach the engine texture bound by token', () => {
  const {calls, facade} = rig();
  const atlas = new THREE.DataTexture(new Uint8Array(16), 2, 2);
  atlas.name = 'atlas';
  const handle = facade.properties.get(atlas).__webglTexture;
  assert.ok(handle instanceof TextureToken);
  assert.equal(facade.properties.get(atlas).__webglTexture, handle, 'stable record');
  assert.equal(facade.properties.get(atlas).__version, undefined);
  facade.initTexture(atlas);
  const gl = facade.getContext();
  facade.state.bindTexture(0x0de1, handle);
  gl.pixelStorei(0x0cf5, 4);
  gl.texSubImage2D(0x0de1, 1, 0, 8, 2, 4, 0x1908, 0x1401, new Uint8Array(32));
  assert.deepEqual(calls.at(-1), ['texWrite', 'atlas', 1, 8, 4, {[0x0cf5]: 4}]);
  // A real WebGL texture goes to the helper context.
  gl.bindTexture(0x0de1, {});
  assert.deepEqual(calls.at(-1), ['helperBind']);
  // tree-impostors.js / shader-compile.js set properties on the context.
  gl.completionStalled = true;
  assert.equal(gl.completionStalled, true);
});

test('guard: webgpu-perf anchors match linked Tyaicoon sources', () => {
  const tileBuild = readFileSync(join(SRC, 'tile-build.js'), 'utf8');
  for (const anchor of [VEG_BUILD_ANCHOR, TILE_SLICE_ANCHOR, PAUSE_FRAME_ANCHOR, LANDCOVER_MAT_ANCHOR, LEAF_INFO_ANCHOR, PARENT_INFO_ANCHOR, WALL_WINDOW_ANCHOR, MAKE_PARENT_BUILDINGS_ANCHOR, TILE_PUMP_POST_ANCHOR, TILE_FINISH_MAKE_ANCHOR]) {
    assert.equal(tileBuild.split(anchor).length - 1, 1, `tile-build.js anchor changed: ${anchor.slice(0, 40)}`);
  }
  const patchedTile = patchWebgpuPerf(tileBuild);
  assert.ok(patchedTile?.includes('globalThis.__vtCrownsSkipVeg'));
  assert.ok(patchedTile?.includes('globalThis.__vtPresenter ? 1.2 : 8'));
  assert.ok(patchedTile?.includes('skipRaster: true'));

  const worker = readFileSync(join(SRC, 'tile-worker.js'), 'utf8');
  for (const anchor of [WORKER_RASTER_FN_ANCHOR, WORKER_RASTER_PARENT_ANCHOR, WORKER_PARENT_POST_ANCHOR, WORKER_LEAF_FETCH_ANCHOR, WORKER_RASTER_LEAF_ANCHOR, WORKER_LEAF_POST_ANCHOR]) {
    assert.equal(worker.split(anchor).length - 1, 1, `tile-worker.js anchor changed: ${anchor.slice(0, 40)}`);
  }
  const patchedWorker = patchWebgpuPerf(worker);
  assert.ok(patchedWorker?.includes('if (info?.skipRaster)'));

  const roadTraffic = readFileSync(join(SRC, 'road-traffic.js'), 'utf8');
  for (const anchor of [ROAD_TRAFFIC_ASYNC_ANCHOR, ROAD_TRAFFIC_ADVANCE_ANCHOR, ROAD_TRAFFIC_DONE_ANCHOR, ROAD_TRAFFIC_WARMUP_ANCHOR, ROAD_TRAFFIC_NEAR_ANCHOR, ROAD_TRAFFIC_FULL_ANCHOR]) {
    assert.equal(roadTraffic.split(anchor).length - 1, 1, `road-traffic.js anchor changed: ${anchor.slice(0, 40)}`);
  }
  const patchedTraffic = patchWebgpuPerf(roadTraffic);
  assert.ok(patchedTraffic?.includes('__vtCarQ'));
  assert.ok(patchedTraffic?.includes('__vtBuilt>=1'));

  const transitStreet = readFileSync(join(SRC, 'transit-street.js'), 'utf8');
  for (const anchor of [TRANSIT_ASSETS_ANCHOR, TRANSIT_NEAR_ANCHOR, TRANSIT_FULL_ANCHOR, TRANSIT_DISPOSE_ANCHOR]) {
    assert.equal(transitStreet.split(anchor).length - 1, 1, `transit-street.js anchor changed: ${anchor.slice(0, 40)}`);
  }
  const patchedTransit = patchWebgpuPerf(transitStreet);
  assert.ok(patchedTransit?.includes('__vtPool'));
  assert.ok(patchedTransit?.includes('__vtBuilt>=1'));

  const tileLighting = readFileSync(join(SRC, 'tile-lighting.js'), 'utf8');
  for (const anchor of [LIGHTING_TICK_ANCHOR, LIGHTING_PREPARE_ANCHOR, LIGHTING_COARSE_ANCHOR, LIGHTING_OFFER_ANCHOR]) {
    assert.equal(tileLighting.split(anchor).length - 1, 1, `tile-lighting.js anchor changed: ${anchor.slice(0, 40)}`);
  }
  const patchedLighting = patchWebgpuPerf(tileLighting);
  assert.ok(patchedLighting?.includes('if (globalThis.__vtPresenter) return false;'));
  assert.ok(patchedLighting?.includes('if (globalThis.__vtPresenter) return [];'));

  const baseLayer = readFileSync(join(SRC, 'base-layer.js'), 'utf8');
  assert.equal(baseLayer.split(BASE_DETAIL_ANCHOR).length - 1, 1, 'base-layer.js detail anchor changed');
  const patchedBase = patchWebgpuPerf(baseLayer);
  assert.ok(patchedBase?.includes('!globalThis.__vtPresenter'));

  const main = readFileSync(join(SRC, 'main.js'), 'utf8');
  for (const anchor of [IMPOSTOR_ENABLE_ANCHOR, COMPASS_TURN_ANCHOR, SURFACE_HEIGHT_RAY_ANCHOR, EDGE_SKIRT_ANCHOR, MAIN_ROAD_LOOP_ANCHOR, MAIN_ROAD_TICK_ANCHOR]) {
    assert.equal(main.split(anchor).length - 1, 1, `main.js anchor changed: ${anchor.slice(0, 40)}`);
  }
  const patchedMain = patchWebgpuPerf(main);
  assert.ok(patchedMain?.includes("!globalThis.__vtCrownsSkipVeg"));
  assert.ok(patchedMain?.includes('compassTurn.__vtDeg'));
  assert.ok(patchedMain?.includes('mesh.geometry?.boundsTree'));
  assert.ok(patchedMain?.includes('__vtTrafficDue'));

  const fabric = readFileSync(join(SRC, 'fabric-materials.js'), 'utf8');
  assert.equal(fabric.split(FABRIC_PIXELS_ANCHOR).length - 1, 1, 'fabric-materials.js layerPixels anchor changed');
  const patchedFabric = patchWebgpuPerf(fabric);
  assert.ok(patchedFabric?.includes('if (globalThis.__vtPresenter) return new Uint8Array(width * height * 4);'));

  const warmup = readFileSync(join(SRC, 'warmup.js'), 'utf8');
  for (const anchor of [WARMUP_REGISTER_ANCHOR, WARMUP_INSTALL_ANCHOR]) {
    assert.equal(warmup.split(anchor).length - 1, 1, `warmup.js anchor changed: ${anchor.slice(0, 40)}`);
  }
  const patchedWarmup = patchWebgpuPerf(warmup);
  assert.ok(patchedWarmup?.includes('if (globalThis.__vtPresenter) return;'));

  const fleetArtwork = readFileSync(join(SRC, 'fleet-artwork.js'), 'utf8');
  assert.equal(fleetArtwork.split(FLEET_ARTWORK_TEX_ANCHOR).length - 1, 1, 'fleet-artwork.js texture anchor changed');
  const patchedArtwork = patchWebgpuPerf(fleetArtwork);
  assert.ok(patchedArtwork?.includes('if (globalThis.__vtPresenter) return new T.DataTexture'));

  const vehicleFleet = readFileSync(join(SRC, 'vehicle-fleet.js'), 'utf8');
  for (const anchor of [VEHICLE_LETTERING_ANCHOR, VEHICLE_SURFACE_TEX_ANCHOR]) {
    assert.equal(vehicleFleet.split(anchor).length - 1, 1, `vehicle-fleet.js anchor changed: ${anchor.slice(0, 40)}`);
  }
  const patchedFleet = patchWebgpuPerf(vehicleFleet);
  assert.ok(patchedFleet?.includes('if (globalThis.__vtPresenter) return new T.DataTexture'));

  const tiles = readFileSync(join(SRC, 'tiles.js'), 'utf8');
  for (const anchor of [TILES_FETCH_LEAF_ANCHOR, TILES_LOAD_LEAF_ANCHOR, TILES_INDEX_RENDER_ANCHOR]) {
    assert.equal(tiles.split(anchor).length - 1, 1, `tiles.js anchor changed: ${anchor.slice(0, 40)}`);
  }
  const patchedTiles = patchWebgpuPerf(tiles);
  assert.ok(patchedTiles?.includes('if (globalThis.__vtLivePacing)'));
  assert.ok(patchedTiles?.includes('__vtLeafUrl'));

  assert.equal(patchWebgpuPerf('no matching anchor'), null);
});

test('facade: initTexture records __version, fires onUpdate when dataReady, and gl constants avoid helper', () => {
  const {facade, helpers} = rig();
  const tex = new THREE.DataTexture(new Uint8Array(16), 2, 2);
  tex.version = 3;
  let updated = 0;
  tex.onUpdate = () => { updated++; };
  // Storage-only pass (source.dataReady = false) must not release data early.
  tex.source.dataReady = false;
  facade.initTexture(tex);
  assert.equal(facade.properties.get(tex).__version, 3);
  assert.equal(updated, 0);
  // Full upload triggers onUpdate (releaseAfterUpload frees CPU buffer).
  tex.source.dataReady = true;
  facade.initTexture(tex);
  assert.equal(updated, 1);
  // Standard WebGL2 enum constants on getContext() must not instantiate the helper WebGLRenderer.
  const gl = facade.getContext();
  assert.equal(gl.TEXTURE_2D, 0x0de1);
  assert.equal(gl.RGBA, 0x1908);
  assert.equal(gl.UNSIGNED_BYTE, 0x1401);
  assert.equal(helpers(), 0);
});
