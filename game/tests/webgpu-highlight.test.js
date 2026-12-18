// Selection outline & landmark/route highlight pass tests (bead P5-01A / vilnius-yxl.73).
// Covers: minimal-mock safety (createPass({}) === null), discovery of Tyaicoon landmarkHighlight / route /
// glow / outline objects (mesh, quad-ribbon, Line, LineSegments), zero GPU work when idle, camera-relative
// float64->float32 precision, dynamic buffer caching & growth, VRAM track/untrack to 0 on dispose(),
// and WGSL composition with common.wgsl.

import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {
  BoxGeometry, BufferGeometry, Color, EdgesGeometry, Float32BufferAttribute,
  Group, Line, LineBasicMaterial, LineSegments, Mesh, MeshBasicMaterial,
  MeshStandardMaterial, Scene,
} from 'three';

import {
  createPass, classifyHighlight, collectHighlights, packHighlights, packHighlightParams, resolveColor,
  HIGHLIGHT_PARAMS_BYTES, MESH_VERTEX_BYTES, RIBBON_SEGMENT_BYTES,
} from '../src/webgpu/passes/highlight.js';
import {createShaderLib, stripComments} from '../src/webgpu/engine/shader-lib.js';
import {createTargets} from '../src/webgpu/engine/targets.js';
import {createVramTracker} from '../src/webgpu/engine/device.js';
import {FRAME_BYTES} from '../src/webgpu/engine/contract.js';

const SHADERS = new URL('../src/webgpu/shaders/', import.meta.url);
const readShader = async (name) => {
  try { return await readFile(new URL(`${name}.wgsl`, SHADERS), 'utf8'); } catch { return null; }
};

function fakeDevice() {
  const log = [];
  const buffers = [];
  const createBuffer = (desc) => {
    const b = {...desc, destroyed: false, destroy() { this.destroyed = true; }};
    buffers.push(b);
    return b;
  };
  const pass = (desc) => {
    const entry = {type: 'render', desc, calls: [], ended: false};
    log.push(entry);
    const rec = (name) => (...args) => entry.calls.push([name, ...args]);
    return {
      setPipeline: rec('setPipeline'),
      setBindGroup: rec('setBindGroup'),
      setVertexBuffer: rec('setVertexBuffer'),
      draw: rec('draw'),
      end: () => { entry.ended = true; },
    };
  };
  return {
    log, buffers,
    limits: {maxTextureDimension2D: 8192},
    createBuffer,
    createTexture: (desc) => ({desc, destroyed: false, destroy() { this.destroyed = true; }, createView: () => ({desc})}),
    createShaderModule: (d) => { log.push({type: 'shader', d}); return {d}; },
    createBindGroupLayout: (d) => ({d}),
    createPipelineLayout: (d) => ({d}),
    createBindGroup: (d) => ({d}),
    createRenderPipeline: (d) => { log.push({type: 'pipeline', d}); return {d}; },
    createCommandEncoder: () => ({
      beginRenderPass: (desc) => pass(desc),
      finish: () => ({}),
    }),
    queue: {
      writeBuffer: (buf, offset, data) => log.push({type: 'writeBuffer', label: buf.label, offset, bytes: data.byteLength}),
    },
  };
}

function makeFrame(targets, scene, camPos = [12000.25, 45.5, -8400.75]) {
  const wrote = new Set(['hdr', 'depth']);
  return {
    index: 0,
    scene,
    uniforms: {label: 'vt:frame', size: FRAME_BYTES},
    camera: {position: camPos, proj: [1, 0, 0, 0, 0, 2.1445069, 0, 0, 0, 0, 0, -1, 0, 0, 0.1, 0], height: 1080, near: 0.1},
    wrote,
    stats: {calls: 0, triangles: 0},
    attach: (name) => ({view: targets.get(name).view, loadOp: 'load', storeOp: 'store'}),
  };
}

// Build a Tyaicoon-style 6-vertex-per-segment route quad ribbon mesh.
function makeRouteRibbonMesh(points, half = 0.6) {
  const positions = [];
  for (let i = 0; i < points.length - 1; i++) {
    const [x0, y0, z0] = points[i], [x1, y1, z1] = points[i + 1];
    const len = Math.hypot(x1 - x0, z1 - z0);
    const nx = -(z1 - z0) / len * half, nz = (x1 - x0) / len * half;
    positions.push(
      x0 - nx, y0, z0 - nz, x0 + nx, y0, z0 + nz, x1 + nx, y1, z1 + nz,
      x0 - nx, y0, z0 - nz, x1 + nx, y1, z1 + nz, x1 - nx, y1, z1 - nz,
    );
  }
  const geom = new BufferGeometry();
  geom.setAttribute('position', new Float32BufferAttribute(positions, 3));
  const mat = new MeshBasicMaterial({color: '#e9c88a', toneMapped: false, transparent: true, opacity: 0.9});
  const mesh = new Mesh(geom, mat);
  mesh.userData.route = true;
  mesh.renderOrder = 2;
  return mesh;
}

test('createPass returns null safely on minimal mock contexts (webgpu-graph.test.js compatibility)', () => {
  assert.equal(createPass({}), null);
  assert.equal(createPass(null), null);
  assert.equal(createPass({device: {createRenderPipeline() {}}}), null);
});

test('highlight.wgsl composes cleanly after common.wgsl and exposes all expected entry points', async () => {
  const shaders = createShaderLib({read: readShader});
  await shaders.load(['common', 'highlight']);
  const composed = shaders.compose({name: 'highlight'}, {include: ['common']});
  assert.deepEqual(composed.modules, ['common', 'highlight']);
  const code = stripComments(composed.code);
  for (const fn of ['meshVs', 'meshVisibleFs', 'meshOccludedFs', 'ribbonVs', 'ribbonVisibleFs', 'ribbonOccludedFs']) {
    assert.match(code, new RegExp(`\\bfn\\s+${fn}\\b`), `entry point ${fn} present`);
  }
  assert.match(code, /struct\s+HighlightParams\b/);
  assert.match(code, /struct\s+RibbonSegment\b/);
});

test('discovers Tyaicoon landmarkHighlight, route meshes, route lines, glow meshes, and edge outlines while ignoring ordinary scene meshes', () => {
  const three = new Scene();

  // Ordinary building mesh (must NOT be highlighted)
  const ordinary = new Mesh(new BoxGeometry(10, 10, 10), new MeshStandardMaterial({color: 0xcccccc}));
  three.add(ordinary);

  // Ordinary line inside a named scene context (must NOT be highlighted)
  const wiresGroup = new Group();
  wiresGroup.name = 'Street space';
  const wireLine = new LineSegments(new EdgesGeometry(new BoxGeometry(1, 1, 1)), new LineBasicMaterial({toneMapped: false}));
  wiresGroup.add(wireLine);
  three.add(wiresGroup);

  // 1. Landmark highlight mesh (nested child of a landmark batch, as in Tyaicoon architecture.js)
  const batch = new Mesh(new BoxGeometry(1, 1, 1), new MeshStandardMaterial());
  const lmMat = new MeshStandardMaterial({emissive: 0x1a2924});
  const landmark = new Mesh(new BoxGeometry(12, 20, 12), lmMat);
  landmark.userData.landmarkHighlight = true;
  batch.add(landmark);
  three.add(batch);

  // 2. Hidden landmark highlight (must be skipped)
  const hiddenLm = new Mesh(new BoxGeometry(4, 4, 4), lmMat);
  hiddenLm.userData.landmarkHighlight = true;
  hiddenLm.visible = false;
  three.add(hiddenLm);

  // 3. Tyaicoon route quad ribbon mesh
  const routeMesh = makeRouteRibbonMesh([[0, 1, 0], [10, 1, 0], [10, 1, 15]]);
  three.add(routeMesh);

  // 4. Route polyline (THREE.Line with userData.route)
  const routeLineGeom = new BufferGeometry().setAttribute('position', new Float32BufferAttribute([0, 2, 0, 5, 2, 5, 10, 2, 0], 3));
  const routeLine = new Line(routeLineGeom, new LineBasicMaterial({color: 0xffaa00, toneMapped: false}));
  routeLine.userData.route = true;
  three.add(routeLine);

  // 5. Building selection glow + edge outline (selection-glow.js)
  const glowGeom = new BufferGeometry();
  glowGeom.setAttribute('position', new Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 5, 0], 3));
  glowGeom.setAttribute('color', new Float32BufferAttribute([1, 0.8, 0.4, 0.2, 1, 0.8, 0.4, 0.2, 1, 0.8, 0.4, 0.8], 4));
  const glowMesh = new Mesh(glowGeom, new MeshBasicMaterial({vertexColors: true, transparent: true, depthWrite: false, toneMapped: false}));
  three.add(glowMesh);

  const outline = new LineSegments(new EdgesGeometry(new BoxGeometry(6, 8, 6)), new LineBasicMaterial({color: '#e9c88a', toneMapped: false}));
  three.add(outline);

  assert.equal(classifyHighlight(ordinary), null);
  assert.equal(classifyHighlight(wireLine), null);
  assert.equal(classifyHighlight(hiddenLm), null);

  const items = collectHighlights({three});
  const kinds = new Map(items.map((it) => [it.object, it.kind]));
  assert.equal(items.length, 5);
  assert.equal(kinds.get(landmark), 'landmark');
  assert.equal(kinds.get(routeMesh), 'route');
  assert.equal(kinds.get(routeLine), 'route');
  assert.equal(kinds.get(glowMesh), 'glow');
  assert.equal(kinds.get(outline), 'outline');

  // Pack all 5 and verify mesh + ribbon counts and color lifting.
  const packed = packHighlights(items);
  // BoxGeometry has 12 tris = 36 verts; glowMesh has 1 tri = 3 verts -> 39 verts total.
  assert.equal(packed.meshVertexCount, 39);
  assert.equal(packed.meshData.byteLength, 39 * MESH_VERTEX_BYTES);
  // routeMesh: 2 quad segments -> 2 ribbon segs; routeLine: 3 pts -> 2 segs; EdgesGeometry(Box): 12 edges -> 12 segs => 16 segs.
  assert.equal(packed.ribbonSegmentCount, 16);
  assert.equal(packed.ribbonData.byteLength, 16 * RIBBON_SEGMENT_BYTES);

  // Dark Tyaicoon emissive (0x1a2924) is lifted into luminous linear space while preserving green > blue > red.
  const lmColor = resolveColor(landmark, 'landmark');
  assert.ok(lmColor[1] > lmColor[2] && lmColor[2] > lmColor[0], 'teal hue preserved');
  assert.ok(Math.max(lmColor[0], lmColor[1], lmColor[2]) >= 0.5, 'lifted to readable linear intensity');
});

test('camera-relative float64 anchor keeps sub-millimetre precision 20 km from origin', () => {
  const geom = new BufferGeometry().setAttribute('position', new Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
  const mesh = new Mesh(geom, new MeshBasicMaterial({color: 0xe9c88a}));
  mesh.position.set(20000.125, 100.5, -18500.75);
  mesh.userData.landmarkHighlight = true;

  const packed = packHighlights([{object: mesh, kind: 'landmark'}]);
  assert.deepEqual(packed.anchor, [20000.125, 100.5, -18500.75]);
  // First vertex is exactly at anchor -> (0, 0, 0).
  assert.equal(packed.meshData[0], 0);
  assert.equal(packed.meshData[1], 0);
  assert.equal(packed.meshData[2], 0);

  const paramsBuf = packHighlightParams({
    anchor: packed.anchor,
    cam: {position: [20000.0, 100.0, -18500.0], proj: [1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, -1, 0, 0, 0.1, 0], height: 1080, near: 0.1},
  });
  const f = new Float32Array(paramsBuf);
  assert.ok(Math.abs(f[0] - 0.125) < 1e-6);
  assert.ok(Math.abs(f[1] - 0.5) < 1e-6);
  assert.ok(Math.abs(f[2] - (-0.75)) < 1e-6);
});

test('idle frame performs zero GPU draws and zero buffer writes; active frame draws and dispose untracks VRAM to 0', async () => {
  const device = fakeDevice();
  const vram = createVramTracker();
  const targets = createTargets({device, vram});
  targets.resize(1920, 1080);
  const shaders = createShaderLib({read: readShader});
  await shaders.load(['common', 'highlight']);

  const three = new Scene();
  three.add(new Mesh(new BoxGeometry(10, 10, 10), new MeshStandardMaterial()));
  const scene = {three, version: 1};

  const pass = await createPass({device, shaders, targets, scene, vram});
  assert.equal(pass.name, 'highlight');
  assert.deepEqual(pass.budgetMs, {laptop: 0.05, rtx5090: 0.02});

  const initialTracked = vram.snapshot().pools.drawlists?.labels['drawlists/highlight'] ?? 0;
  assert.equal(initialTracked, HIGHLIGHT_PARAMS_BYTES + RIBBON_SEGMENT_BYTES);

  // 1. Idle frame: 0 render passes, 0 buffer writes.
  device.log.length = 0;
  const idleFrame = makeFrame(targets, scene);
  pass.prepare(idleFrame);
  pass.encode(device.createCommandEncoder(), idleFrame);
  assert.equal(device.log.filter((e) => e.type === 'render').length, 0, 'no render pass when idle');
  assert.equal(device.log.filter((e) => e.type === 'writeBuffer').length, 0, 'no buffer writes when idle');
  assert.equal(idleFrame.stats.calls, 0);

  // 2. Active frame: landmark mesh + route ribbon -> 1 render pass, 4 draws (visible + occluded for mesh & ribbon).
  const lm = new Mesh(new BoxGeometry(10, 20, 10), new MeshStandardMaterial({emissive: 0x1a2924}));
  lm.userData.landmarkHighlight = true;
  const route = makeRouteRibbonMesh([[0, 1, 0], [50, 1, 0], [100, 1, 50]]);
  three.add(lm, route);
  scene.version = 2;

  device.log.length = 0;
  const activeFrame = makeFrame(targets, scene);
  pass.prepare(activeFrame);
  pass.encode(device.createCommandEncoder(), activeFrame);

  const renders = device.log.filter((e) => e.type === 'render');
  assert.equal(renders.length, 1, 'single HDR render pass for all highlights');
  assert.equal(renders[0].desc.label, 'vt:highlight');
  assert.equal(renders[0].ended, true);
  assert.equal(activeFrame.stats.calls, 4);

  // 3. Second active frame with same selection: only 64 B uniform buffer is written (no vertex/ribbon re-upload!).
  device.log.length = 0;
  const secondFrame = makeFrame(targets, scene, [12005, 45.5, -8400]);
  pass.prepare(secondFrame);
  pass.encode(device.createCommandEncoder(), secondFrame);
  const writes = device.log.filter((e) => e.type === 'writeBuffer');
  assert.equal(writes.length, 1, 'only params uniform updated when selection unchanged');
  assert.equal(writes[0].bytes, HIGHLIGHT_PARAMS_BYTES);

  // 4. Explicit scene.highlights = [] returns immediately to idle (0 GPU draws).
  device.log.length = 0;
  const clearedFrame = makeFrame(targets, {...scene, highlights: []});
  pass.prepare(clearedFrame);
  pass.encode(device.createCommandEncoder(), clearedFrame);
  assert.equal(device.log.filter((e) => e.type === 'render').length, 0);

  // 5. Dispose untracks every byte cleanly to 0 and destroys all buffers.
  pass.dispose();
  assert.equal(vram.snapshot().pools.drawlists?.labels['drawlists/highlight'] ?? 0, 0);
  assert.ok(device.buffers.every((b) => b.destroyed), 'all dynamic buffers destroyed');
  targets.dispose();
});
