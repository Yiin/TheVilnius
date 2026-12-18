// Scene classification, census fixture, material-key transform and scene sync (bead P2-08).
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import * as THREE from 'three';
import {BIN, MATERIAL_SLOTS, SLOT} from '../src/webgpu/engine/contract.js';
import {classify, classifyPart, createCensus, censusSummary, describe, slotForKey} from '../src/webgpu/engine/classify.js';
import {FULL_WALK_FRAMES, createSceneSync} from '../src/webgpu/engine/scene-sync.js';
import {MATERIAL_KEY_ANCHORS, MATERIAL_KEY_FILES, materialKeys, tagMaterialKeys} from '../src/webgpu/bridge/material-keys.js';

const SRC = new URL('../src/', import.meta.url);
const census = JSON.parse(readFileSync(new URL('fixtures/webgpu-census.json', import.meta.url), 'utf8'));
const named = slot => MATERIAL_SLOTS[slot]?.name !== 'reserved';

test('guard: every material-key anchor matches the linked tile-build.js exactly once', () => {
  const source = readFileSync(new URL('tile-build.js', SRC), 'utf8');
  for (const anchor of MATERIAL_KEY_ANCHORS) {
    assert.equal(source.split(anchor).length - 1, 1, `tile-build.js changed near "${anchor}": update material-keys.js`);
  }
  const patched = tagMaterialKeys(source);
  assert.ok(patched, 'transform refused the linked tile-build.js');
  assert.ok(patched.includes('materials.set(key, __vtTagMaterial(create(key, params), key))'));
  assert.ok(patched.includes('const made = __vtTagMaterial(tileMaterialFor(key, computed, tile, shared, info), key);'));
  assert.ok(materialKeys.test.test('/x/game/src/tile-build.js'));
  assert.equal(tagMaterialKeys(source.replace(MATERIAL_KEY_ANCHORS[1], '')), null, 'a missing anchor must refuse');
});

test('guard: the water-bank anchor matches the linked hydrography.js exactly once', () => {
  const source = readFileSync(new URL('hydrography.js', SRC), 'utf8');
  for (const anchor of MATERIAL_KEY_FILES['hydrography.js']) {
    assert.equal(source.split(anchor).length - 1, 1, `hydrography.js changed near "${anchor}": update material-keys.js`);
  }
  const patched = tagMaterialKeys(source);
  assert.ok(patched?.includes("'water bank')"), 'transform refused the linked hydrography.js');
  assert.ok(materialKeys.test.test('/x/game/src/hydrography.js'));
  assert.equal(classify({key: 'water bank', type: 'Mesh', material: 'MeshStandardMaterial', program: '', name: '',
    context: 'Provisional water', flags: ''}).slot, SLOT['mud']);
});

test('census fixture: unknown slot share of drawn triangles is under 1 %', () => {
  const summary = censusSummary(census.rows);
  assert.ok(summary.drawn > 1e6, `census drew only ${summary.drawn} triangles`);
  assert.ok(summary.unknownShare < 0.01, `unknown share ${(summary.unknownShare * 100).toFixed(3)} %`);
  assert.equal(summary.drawn, census.summary.drawn, 'fixture summary is stale: re-run the census tour');
  assert.equal(summary.unknown, census.summary.unknown, 'fixture summary is stale: re-run the census tour');
  for (const slot of Object.keys(summary.bySlot)) assert.ok(named(Number(slot)), `slot ${slot} is reserved`);
  for (const bin of [BIN.VT36_OPAQUE, BIN.VM16_MASSING, BIN.FOLIAGE, BIN.TRANSIT, BIN.WATER]) {
    assert.ok(summary.byBin[bin] > 0, `bin ${bin} drew nothing in the census`);
  }
  assert.ok(summary.bySkip.sky > 0 || census.rows.some(r => classify(r).skip === 'sky'), 'sky dome not seen');
});

test('census fixture: samples the centre and outer districts', () => {
  const stops = census.stops.map(s => s.name);
  for (const name of ['Old Town', 'Antakalnis', 'Žirmūnai', 'whole city overview']) {
    assert.ok(stops.some(s => s.startsWith(name)), `missing stop ${name}`);
  }
  assert.ok(stops.filter(s => s.startsWith('grid ')).length >= 10, 'too few outer grid stops');
});

test('every tile-build key kind maps to a named slot', () => {
  const keys = ['geo:water', 'geo:road', 'geo:plaza', 'geo:rail', 'status:built', 'heightVertex', 'court',
    'landmark', 'landmarkFinish:brick', 'landmarkFinish:white', 'landmarkFinish:setts', 'shell:metal', 'shell:felt',
    'shell:tile', 'fabric:roof', 'fabric:wall', 'tile:landcover', 'tile:plaza:3', 'street|main|asphalt',
    'street|main|wire', 'street|stop|stopGlass', 'street|any|posterLit:2'];
  for (const key of keys) {
    const slot = slotForKey(key);
    assert.ok(Number.isInteger(slot) && slot > 0 && named(slot), `${key} -> ${slot}`);
  }
  assert.equal(slotForKey('street|plaza|plazaWalk'), null);
  assert.equal(slotForKey('vegetation'), undefined);
});

function mesh(name, material, parent = null) {
  const object = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), material);
  object.name = name;
  parent?.add(object);
  return object;
}

const keyed = key => Object.assign(new THREE.MeshStandardMaterial(), {userData: {vtKey: key}});
const run = object => classify(describe(object, Array.isArray(object.material) ? object.material[0] : object.material));

test('classification covers the Vilnius object types and skips sky, shadows and helpers', () => {
  const scene = new THREE.Scene();
  const group = name => { const g = new THREE.Group(); g.name = name; scene.add(g); return g; };
  const veg = group('Vegetation'), bus = group('Scheduled 42'), street = group('Street space'), ads = group('Outdoor advertising');
  const cases = [
    [mesh('roofs', keyed('fabric:roof'), scene), SLOT['clay roof tile'], BIN.VT36_OPAQUE],
    [mesh('walls', keyed('fabric:wall'), scene), SLOT['Old Town plaster'], BIN.VT36_OPAQUE],
    [mesh('cathedral', keyed('landmark'), scene), SLOT['landmark stone'], BIN.VT36_OPAQUE],
    [mesh('river', keyed('geo:water'), scene), SLOT['river water'], BIN.WATER],
    [mesh('road', keyed('street|main|asphalt'), street), SLOT['asphalt road'], BIN.VT36_OPAQUE],
    [mesh('square', keyed('tile:plaza:1'), scene), SLOT['granite slab'], BIN.VT36_OPAQUE],
    [mesh('ground', keyed('tile:landcover'), scene), SLOT['orthophoto ground'], BIN.VT36_OPAQUE],
    [mesh('linden leaf sprays', new THREE.MeshStandardMaterial(), veg), SLOT['broadleaf leaves'], BIN.FOLIAGE],
    [mesh('conifer overview', new THREE.MeshStandardMaterial(), veg), SLOT['needles'], BIN.FOLIAGE],
    [mesh('Trunks', new THREE.MeshStandardMaterial(), veg), SLOT['bark'], BIN.FOLIAGE],
    [mesh('#304854', new THREE.MeshStandardMaterial(), bus), SLOT['vehicle glass'], BIN.TRANSIT],
    [mesh('body', new THREE.MeshStandardMaterial(), bus), SLOT['vehicle paint'], BIN.TRANSIT],
    [mesh('Lighting heads', new THREE.MeshStandardMaterial({emissive: 0xffffff}), scene), SLOT['emissive only'], BIN.VT36_OPAQUE],
    [mesh('board', new THREE.MeshStandardMaterial({map: new THREE.Texture()}), ads), SLOT['emissive only'], BIN.VT36_OPAQUE],
    [mesh('Business signs', new THREE.MeshStandardMaterial(), scene), SLOT['emissive only'], BIN.VT36_OPAQUE],
    [mesh('Massing m1 7', Object.assign(new THREE.MeshStandardMaterial(), {name: 'massing owner'}), scene), SLOT['weathered plaster'], BIN.VM16_MASSING],
  ];
  for (const [object, slot, bin] of cases) assert.deepEqual(run(object), {slot, bin}, object.name);

  const wire = new THREE.LineSegments(new THREE.BufferGeometry(), keyed('street|main|wire'));
  street.add(wire);
  assert.deepEqual(run(wire), {slot: SLOT['wire'], bin: BIN.LINES});

  assert.equal(run(mesh('Sky dome', new THREE.MeshBasicMaterial(), scene)).skip, 'sky');
  const shadow = mesh('tree', new THREE.MeshStandardMaterial(), veg);
  shadow.userData.shadowOnly = true;
  assert.equal(run(shadow).skip, 'shadow');
  assert.equal(run(mesh('pick', Object.assign(keyed('geo:road'), {colorWrite: false}), scene)).skip, 'invisible');
  const outline = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial());
  scene.add(outline);
  assert.equal(run(outline).skip, 'helper');
  assert.equal(run(mesh('?', new THREE.MeshStandardMaterial(), scene)).slot, SLOT['debug unknown']);
});

test('census counts instances and drawRange once per part, and follows visibility and layers', () => {
  const scene = new THREE.Scene();
  const inst = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), keyed('geo:road'), 10);
  inst.count = 4;
  scene.add(inst);
  const hidden = mesh('hidden', keyed('geo:road'), scene);
  hidden.visible = false;
  const layered = mesh('layer 3', keyed('geo:road'), scene);
  layered.layers.set(3);
  const camera = new THREE.PerspectiveCamera();
  const c = createCensus();
  c.add(scene, camera);
  inst.count = 2;
  c.add(scene, camera); // the larger count stays
  const [row] = c.rows();
  assert.equal(c.rows().length, 1);
  assert.equal(row.triangles, 12 * 4);
  assert.equal(row.objects, 1);
});

function syncScene() {
  const scene = new THREE.Scene();
  const tiles = new THREE.Group();
  tiles.name = 'Tiles';
  scene.add(tiles);
  const camera = new THREE.PerspectiveCamera();
  return {scene, tiles, camera};
}

test('scene sync runs render hooks, respects layers and skips the sky', () => {
  const {scene, tiles, camera} = syncScene();
  const road = mesh('road', keyed('geo:road'), tiles);
  const water = mesh('river', keyed('geo:water'), tiles);
  mesh('Sky dome', new THREE.MeshBasicMaterial(), scene);
  const layered = mesh('pick layer', keyed('geo:road'), tiles);
  layered.layers.set(2);
  let hooks = 0;
  road.onBeforeRender = () => { hooks++; road.position.x = 5; road.updateMatrixWorld(); };
  layered.onBeforeRender = () => { throw new Error('layer-hidden hook ran'); };

  const sync = createSceneSync();
  const out = sync.frame(scene, camera);
  assert.equal(hooks, 1);
  assert.equal(out.recordCount, 2);
  assert.deepEqual(out.draws.map(d => d.object), [road, water], 'records sorted by bin: opaque before water');
  assert.equal(out.binStart[BIN.WATER], 1);
  assert.equal(out.skipped.sky, 36);

  const records = new DataView(out.records), instances = new DataView(out.instances);
  assert.equal(records.getUint32(24, true), 36, 'indexCount');
  assert.equal(records.getUint32(40, true), BIN.VT36_OPAQUE);
  assert.equal(records.getUint32(44, true), SLOT['asphalt road']);
  assert.equal(records.getUint32(64 + 40, true), BIN.WATER);
  assert.equal(out.origins[0], 5, 'origin follows the moved object after its hook');
  assert.equal(instances.getFloat32(12, true), 0, 'translation is origin-relative');

  // Facade path: the draws list arrives with hooks already run.
  hooks = 0;
  const again = sync.frame(scene, camera, {draws: [road]});
  assert.equal(hooks, 0);
  assert.equal(again.recordCount, 1);
});

test('scene sync finds added subtrees at once and hand-set children on the full walk', () => {
  const {scene, tiles, camera} = syncScene();
  const sync = createSceneSync();
  sync.frame(scene, camera);
  assert.equal(sync.known(scene), 0);

  const tile = new THREE.Group();
  mesh('road', keyed('geo:road'), tile);
  tiles.add(tile);
  assert.equal(sync.frame(scene, camera).recordCount, 1, 'patched add marks the subtree dirty');

  tile.removeFromParent();
  assert.equal(sync.frame(scene, camera).recordCount, 0, 'removed tile drops out');

  const sneaky = mesh('road', keyed('geo:road'));
  sneaky.parent = tiles;
  tiles.children.push(sneaky);
  let frames = 0, count = 0;
  while (!count && frames < FULL_WALK_FRAMES + 1) { count = sync.frame(scene, camera).recordCount; frames++; }
  assert.equal(count, 1, 'full walk finds a child added without add()');
  assert.ok(frames > 1 && frames <= FULL_WALK_FRAMES);
});

test('scene sync keeps state per scene root and writes one instance per InstancedMesh instance', () => {
  const a = syncScene(), b = syncScene();
  const inst = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), keyed('geo:road'), 3);
  inst.setMatrixAt(1, new THREE.Matrix4().makeTranslation(2, 0, 0));
  a.tiles.add(inst);
  mesh('river', keyed('geo:water'), b.tiles);
  const sync = createSceneSync();
  const outA = sync.frame(a.scene, a.camera);
  assert.equal(outA.instanceCount, 3);
  assert.equal(new DataView(outA.records).getUint32(36, true), 3, 'instCount');
  assert.equal(new DataView(outA.instances).getFloat32(64 + 12, true), 2, 'instance 1 translation x');
  const outB = sync.frame(b.scene, b.camera);
  assert.equal(outB.draws[0].bin, BIN.WATER);
  assert.equal(sync.known(a.scene), 1);
  assert.equal(sync.known(b.scene), 1);
});

test('classifyPart caches per material and object', () => {
  const m = keyed('geo:water'), o = mesh('river', m);
  assert.equal(classifyPart(o, m), classifyPart(o, m));
  assert.equal(classifyPart(o, m).bin, BIN.WATER);
});
