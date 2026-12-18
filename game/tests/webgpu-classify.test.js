// Scene classification, census fixture, material-key transform and scene sync (bead P2-08).
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import * as THREE from 'three';
import {BIN, INSTANCE_BYTES, MATERIAL_SLOTS, ORIGIN_BYTES, DRAW_RECORD_BYTES, SLOT} from '../src/webgpu/engine/contract.js';
import {classify, classifyPart, createCensus, censusSummary, describe, slotForKey} from '../src/webgpu/engine/classify.js';
import {FULL_WALK_FRAMES, WALK_BUDGET_NODES, createSceneSync, extractWireLines, foliageLodKind} from '../src/webgpu/engine/scene-sync.js';
import {LOD_KIND, LOD_KIND_SHIFT} from '../src/webgpu/passes/foliage.js';
import {createVramTracker} from '../src/webgpu/engine/device.js';
import {createPoseTracker} from '../src/webgpu/passes/transit.js';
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

// --- LOD_KIND, GPU drawBuffers.instances, and scene.transit (beads yxl.71, yxl.67) --------------------------

test('scene sync encodes foliage LOD_KIND in DrawRecord.slotFlags bits 24-25', () => {
  const {scene, camera} = syncScene();
  const veg = new THREE.Group();
  veg.name = 'Vegetation';
  scene.add(veg);
  const crown = mesh('broadleaf overview', new THREE.MeshStandardMaterial(), veg);
  const cards = mesh('linden leaf sprays', new THREE.MeshStandardMaterial(), veg);
  const impostor = mesh('birch impostors', new THREE.MeshStandardMaterial(), veg);
  const trunks = mesh('Trunks', new THREE.MeshStandardMaterial(), veg);
  const road = mesh('road', keyed('geo:road'), scene);

  assert.equal(foliageLodKind(crown), LOD_KIND.CROWN);
  assert.equal(foliageLodKind(cards), LOD_KIND.CARDS);
  assert.equal(foliageLodKind(impostor), LOD_KIND.IMPOSTOR);
  assert.equal(foliageLodKind(trunks), LOD_KIND.CROWN);

  const sync = createSceneSync();
  const out = sync.frame(scene, camera);
  const view = new DataView(out.records);
  const flagFor = (obj) => {
    const idx = out.draws.findIndex((d) => d.object === obj);
    assert.ok(idx >= 0, `missing record for ${obj.name}`);
    return view.getUint32(idx * DRAW_RECORD_BYTES + 44, true);
  };
  assert.equal((flagFor(crown) >>> LOD_KIND_SHIFT) & 3, LOD_KIND.CROWN);
  assert.equal(flagFor(crown) & 0xffff, SLOT['broadleaf leaves']);
  assert.equal((flagFor(cards) >>> LOD_KIND_SHIFT) & 3, LOD_KIND.CARDS);
  assert.equal(flagFor(cards) & 0xffff, SLOT['broadleaf leaves']);
  assert.equal((flagFor(impostor) >>> LOD_KIND_SHIFT) & 3, LOD_KIND.IMPOSTOR);
  assert.equal(flagFor(impostor) & 0xffff, SLOT['broadleaf leaves']);
  assert.equal((flagFor(trunks) >>> LOD_KIND_SHIFT) & 3, LOD_KIND.CROWN);
  assert.equal(flagFor(trunks) & 0xffff, SLOT['bark']);
  assert.equal((flagFor(road) >>> LOD_KIND_SHIFT) & 3, 0, 'non-foliage keeps zero LOD bits');
});

test('scene sync allocates, uploads, tracks and disposes GPU scene.drawBuffers.instances', () => {
  const {scene, tiles, camera} = syncScene();
  camera.position.set(100, 10, 200);
  camera.updateMatrixWorld();
  const inst = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), keyed('geo:road'), 4);
  for (let i = 0; i < 4; i++) inst.setMatrixAt(i, new THREE.Matrix4().makeTranslation(i * 3, 0, 0));
  tiles.add(inst);

  const writes = [];
  const created = [];
  const fakeDev = {
    createBuffer: (desc) => {
      const b = {...desc, destroyed: false, destroy() { this.destroyed = true; }};
      created.push(b);
      return b;
    },
    queue: {writeBuffer: (buffer, offset, data, dataOffset, size) => writes.push({buffer, offset, size})},
  };
  const vram = createVramTracker();
  const target = {};
  const sync = createSceneSync({device: fakeDev, target, vram});
  const out = sync.frame(scene, camera);

  assert.ok(target.drawBuffers, 'publishes drawBuffers on target scene');
  assert.equal(target.drawBuffers, out.drawBuffers);
  assert.ok(target.drawBuffers.instances, 'publishes GPU instances buffer');
  assert.equal(target.drawBuffers.instances.label, 'vt:scene:instances');
  assert.equal(target.drawBuffers.instances.usage, 0x80 | 0x8, 'STORAGE | COPY_DST');
  assert.equal(target.drawBuffers.recordCount, 1);
  assert.equal(target.drawBuffers.instanceCount, 4);
  assert.equal(target.drawBuffers.generation, 1);
  const labels = vram.snapshot().pools.drawlists.labels;
  assert.ok(labels['drawlists/instances'] >= 64 * INSTANCE_BYTES, 'tracked under drawlists/instances');
  assert.ok(labels['drawlists/records'] >= 64 * DRAW_RECORD_BYTES);
  assert.ok(labels['drawlists/origins'] >= 64 * ORIGIN_BYTES);
  assert.ok(writes.some((w) => w.buffer === target.drawBuffers.instances && w.size === 4 * INSTANCE_BYTES));

  // Growing past initial 64-instance capacity reallocates, bumps generation, and frees the old buffer.
  const big = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), keyed('geo:road'), 100);
  tiles.add(big);
  const oldInstances = target.drawBuffers.instances;
  sync.frame(scene, camera);
  assert.ok(oldInstances.destroyed, 'old instances buffer destroyed on growth');
  assert.equal(target.drawBuffers.generation, 2);
  assert.equal(target.drawBuffers.instanceCount, 104);

  sync.dispose();
  assert.equal(target.drawBuffers, null);
  assert.ok(created.every((b) => b.destroyed), 'every GPU buffer destroyed on dispose');
  assert.equal(vram.snapshot().total, 0, 'VRAM tracker returns to 0 after dispose');
});

test('scene sync publishes scene.transit with rigid buses, articulated trolleybuses, cars and cached wire polylines', () => {
  const {scene, camera} = syncScene();

  // 1. Articulated trolleybus: 'Scheduled t1' with front segment + 'joint' rear segment + tall pole geometry.
  const trolley = new THREE.Group();
  trolley.name = 'Scheduled t1';
  trolley.position.set(100, 0.48, 200);
  const frontSeg = new THREE.Group();
  frontSeg.position.set(4.5, 0, 0);
  const frontPaint = new THREE.Mesh(new THREE.BoxGeometry(9.6, 3.0, 2.5), new THREE.MeshStandardMaterial({color: '#c4122f'}));
  frontPaint.name = 'paint';
  frontSeg.add(frontPaint);
  trolley.add(frontSeg);
  const joint = new THREE.Group();
  joint.name = 'joint';
  joint.position.set(-0.8, 0, 0);
  joint.rotation.y = 0.25;
  const rearSeg = new THREE.Group();
  rearSeg.position.set(-3.8, 0, 0);
  const rearBody = new THREE.Mesh(new THREE.BoxGeometry(7.2, 3.0, 2.5), new THREE.MeshStandardMaterial({color: '#c4122f'}));
  const rearTail = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.2, 0.2), new THREE.MeshStandardMaterial({emissive: 0xff0000, emissiveIntensity: 3.0}));
  rearTail.name = 'tail';
  const poleMesh = new THREE.Mesh(new THREE.BoxGeometry(0.1, 5.2, 0.1), new THREE.MeshStandardMaterial());
  poleMesh.position.y = 2.6; // reaches y = 5.2 > 4.2 -> trolleybus detection
  rearSeg.add(rearBody, rearTail, poleMesh);
  joint.add(rearSeg);
  trolley.add(joint);
  scene.add(trolley);

  // 2. Rigid bus: 'Scheduled b2'.
  const bus = new THREE.Group();
  bus.name = 'Scheduled b2';
  bus.position.set(50, 0.48, 80);
  const busSeg = new THREE.Group();
  const busPaint = new THREE.Mesh(new THREE.BoxGeometry(12, 3.0, 2.5), new THREE.MeshStandardMaterial({color: '#1f4e96'}));
  busPaint.name = 'paint';
  busSeg.add(busPaint);
  bus.add(busSeg);
  scene.add(bus);

  // 3. Near road traffic car batch: 'Road traffic hatchback'.
  const carGroup = new THREE.Group();
  carGroup.name = 'Road traffic hatchback';
  const carPaint = new THREE.InstancedMesh(new THREE.BoxGeometry(4.5, 1.4, 1.8), new THREE.MeshStandardMaterial(), 2);
  carPaint.name = 'paint';
  carPaint.setMatrixAt(0, new THREE.Matrix4().makeTranslation(10, 0.43, 20));
  carPaint.setMatrixAt(1, new THREE.Matrix4().makeRotationY(Math.PI / 2).setPosition(30, 0.43, 40));
  carPaint.setColorAt(0, new THREE.Color('#224488'));
  carPaint.setColorAt(1, new THREE.Color('#eeeeee'));
  const carTail = new THREE.InstancedMesh(new THREE.BoxGeometry(0.1, 0.1, 0.1), new THREE.MeshBasicMaterial(), 2);
  carTail.name = 'tail';
  carTail.setMatrixAt(0, new THREE.Matrix4().makeTranslation(10, 0.43, 20));
  carTail.setMatrixAt(1, new THREE.Matrix4().makeTranslation(30, 0.43, 40));
  carTail.setColorAt(0, new THREE.Color('#ff3a22')); // braking
  carTail.setColorAt(1, new THREE.Color('#7b261c')); // day non-braking
  carGroup.add(carPaint, carTail);
  scene.add(carGroup);

  // 4. Far road traffic trolleybus + car ('Far road traffic ...').
  const farGeo = new THREE.BoxGeometry(1, 1, 1);
  farGeo.setAttribute('trafficLights', new THREE.InstancedBufferAttribute(new Float32Array([1, 1, 0, 0]), 4));
  const farTrolley = new THREE.InstancedMesh(farGeo, new THREE.MeshStandardMaterial(), 1);
  farTrolley.name = 'Far road traffic trolleybus';
  farTrolley.setMatrixAt(0, new THREE.Matrix4().makeScale(12, 3.1, 2.5).setPosition(400, 0, 500));
  farTrolley.setColorAt(0, new THREE.Color('#c4122f'));
  scene.add(farTrolley);

  // 5. Overhead trolley wire quad-strip Mesh ('street|main|wire') + LineSegments wire.
  const street = new THREE.Group();
  street.name = 'Street space';
  scene.add(street);
  const stripGeo = new THREE.BufferGeometry();
  // Two chained quad segments: (0, 5.8, 0) -> (10, 5.8, 0) -> (20, 5.8, 2), half-width 0.027 m in Z.
  const verts = [
    0, 5.8, -0.027, 0, 5.8, 0.027, 10, 5.8, -0.027, 0, 5.8, 0.027, 10, 5.8, 0.027, 10, 5.8, -0.027,
    10, 5.8, -0.027, 10, 5.8, 0.027, 20, 5.8, 1.973, 10, 5.8, 0.027, 20, 5.8, 2.027, 20, 5.8, 1.973,
  ];
  stripGeo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
  const wireMesh = new THREE.Mesh(stripGeo, keyed('street|main|wire'));
  wireMesh.name = 'wire';
  street.add(wireMesh);

  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute('position', new THREE.Float32BufferAttribute([100, 5.8, 0, 120, 5.8, 0], 3));
  const wireLines = new THREE.LineSegments(lineGeo, keyed('street|main|wire'));
  street.add(wireLines);

  const target = {};
  const sync = createSceneSync({target});
  const out1 = sync.frame(scene, camera);
  assert.equal(target.transit, out1.transit);
  const {vehicles, wires} = target.transit;
  assert.equal(vehicles.length, 5, 'articulated trolleybus + rigid bus + 2 near cars + 1 far trolleybus');

  const vt = vehicles.find((v) => v.id === 't1');
  assert.equal(vt.kind, 'trolleybus');
  assert.equal(vt.parts.length, 2, 'articulated trolleybus publishes front and rear parts');
  assert.equal(vt.braking, true);
  assert.equal(vt.color, 0xc4122f);
  assert.ok(Math.abs(vt.parts[0].position[0] - 104.5) < 1e-4);
  assert.ok(Math.abs(vt.parts[1].dir[2] + Math.sin(0.25)) < 1e-4, 'rear part follows joint bend');

  const vb = vehicles.find((v) => v.id === 'b2');
  assert.equal(vb.kind, 'bus');
  assert.equal(vb.parts.length, 1);
  assert.equal(vb.braking, false);
  assert.equal(vb.color, 0x1f4e96);

  const car0 = vehicles.find((v) => v.id === 'Road traffic hatchback:0');
  const car1 = vehicles.find((v) => v.id === 'Road traffic hatchback:1');
  assert.equal(car0.kind, 'car');
  assert.equal(car0.braking, true);
  assert.equal(car0.color, 0x224488);
  assert.equal(car1.braking, false);
  assert.ok(Math.abs(car1.parts[0].dir[2] + 1) < 1e-4, 'rotated car faces -Z');

  const farT = vehicles.find((v) => v.id === 'Far road traffic trolleybus:0');
  assert.equal(farT.kind, 'trolleybus');
  assert.equal(farT.braking, true);
  assert.ok(Math.abs(farT.parts[0].length - 12) < 1e-4);

  // Wire polylines: chained quad strip (3 points = 9 floats) + LineSegments (2 points = 6 floats).
  assert.equal(wires.version, 1);
  assert.equal(wires.lines.length, 2);
  assert.equal(wires.lines[0].points.length, 9, 'consecutive quad segments chain into one polyline');
  assert.deepEqual(wires.lines[0].points.map((v) => +v.toFixed(3)), [0, 5.8, 0, 10, 5.8, 0, 20, 5.8, 2]);
  assert.deepEqual(wires.lines[1].points.map((v) => +v.toFixed(3)), [100, 5.8, 0, 120, 5.8, 0]);
  assert.equal(extractWireLines(wireMesh).length, 1);

  // Double-buffered vehicle pool preserves previous frame poses for PoseTracker, and static wires keep same version.
  const tracker = createPoseTracker();
  tracker.update(target.transit.vehicles);
  bus.position.x = 52;
  bus.updateMatrixWorld(true);
  const out2 = sync.frame(scene, camera);
  assert.equal(out2.transit.wires, wires, 'unchanged wires reuse exact cached object without bumping version');
  const tracked2 = tracker.update(out2.transit.vehicles);
  const tb = tracked2.find((t) => t.vehicle.id === 'b2');
  assert.ok(Math.abs(tb.prev[0].pos[0] - 50) < 1e-4 && Math.abs(tb.curr[0].pos[0] - 52) < 1e-4,
    'ping-pong pool keeps previous frame pose intact for motion vectors');

  // Removing a wire mesh bumps wires.version.
  wireLines.removeFromParent();
  const out3 = sync.frame(scene, camera);
  assert.equal(out3.transit.wires.version, 2);
  assert.equal(out3.transit.wires.lines.length, 1);
});

test('scene sync amortizes large periodic full walks across frames without stalling', () => {
  const {scene, tiles, camera} = syncScene();
  const mat = keyed('geo:road');
  const total = WALK_BUDGET_NODES + 40;
  for (let i = 0; i < total; i++) mesh(`tile-${i}`, mat, tiles);
  const sync = createSceneSync();
  assert.equal(sync.frame(scene, camera).recordCount, total);
  // Hand-push one sneaky child beyond the per-frame walk budget.
  const sneaky = mesh('sneaky-road', mat);
  sneaky.parent = tiles;
  tiles.children.push(sneaky);
  let foundAt = -1;
  for (let f = 1; f <= FULL_WALK_FRAMES + 5; f++) {
    const out = sync.frame(scene, camera);
    if (out.recordCount === total + 1) { foundAt = f; break; }
  }
  assert.ok(foundAt >= FULL_WALK_FRAMES, `amortized walk finished across multiple frames (found at ${foundAt})`);
  assert.ok(foundAt <= FULL_WALK_FRAMES + 4, `amortized walk bounded (found at ${foundAt})`);
});
