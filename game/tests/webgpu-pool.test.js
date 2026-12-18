import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import {VT36_LAYOUT, VM16_LAYOUT, VT_FLAG, BANK_MAX_BYTES} from '../src/webgpu/engine/contract.js';
import {createVramTracker} from '../src/webgpu/engine/device.js';
import {convertGeometry, octEncode, octDecode, originToCamera, chooseFormat} from '../src/webgpu/engine/convert.js';
import {createRangeAllocator, createGeometryPool, UPLOAD_BYTES_PER_FRAME, UPLOAD_MS_PER_FRAME} from '../src/webgpu/engine/pool.js';

// ---------------------------------------------------------------------------
// Helpers

// Decode one vertex using only the contract layout, so the packer is checked against contract.js.
function decodeVertex(layout, bytes, i) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset + i * layout.arrayStride, layout.arrayStride);
  const read = {
    float32x3: (o) => [0, 1, 2].map((k) => dv.getFloat32(o + 4 * k, true)),
    float32x2: (o) => [0, 1].map((k) => dv.getFloat32(o + 4 * k, true)),
    snorm16x2: (o) => [0, 1].map((k) => dv.getInt16(o + 2 * k, true)),
    uint16x2: (o) => [0, 1].map((k) => dv.getUint16(o + 2 * k, true)),
    unorm8x4: (o) => [0, 1, 2, 3].map((k) => dv.getUint8(o + k)),
    uint32: (o) => dv.getUint32(o, true),
    sint16x4: (o) => [0, 1, 2, 3].map((k) => dv.getInt16(o + 2 * k, true)),
  };
  return layout.attributes.map((a) => read[a.format](a.offset));
}

function translation(x, y, z, scale = 1) {
  return new THREE.Matrix4().makeScale(scale, scale, scale).setPosition(x, y, z).elements;
}

function mockDevice({maxBufferSize = 2 ** 30} = {}) {
  const fences = [];
  const device = {
    limits: {maxBufferSize},
    created: [],
    writes: [],
    createBuffer({label, size, usage}) {
      const b = {label, size, usage, data: new Uint8Array(size), destroyed: false, destroy() { this.destroyed = true; }};
      device.created.push(b);
      return b;
    },
    queue: {
      writeBuffer(buffer, offset, data, dataOffset, size) {
        assert.equal(offset % 4, 0, 'writeBuffer offset must be 4-aligned');
        assert.equal(size % 4, 0, 'writeBuffer size must be 4-aligned');
        buffer.data.set(data.subarray(dataOffset, dataOffset + size), offset);
        device.writes.push({buffer, offset, size});
      },
      onSubmittedWorkDone() {
        return new Promise((resolve) => fences.push(resolve));
      },
    },
    signalFences() { fences.splice(0).forEach((r) => r()); },
  };
  return device;
}

function box(vertices, {x = 0, z = 0} = {}) {
  // Indexed grid strip with `vertices` vertices: positions, normals, uv, colours.
  const g = new THREE.BufferGeometry();
  const pos = new Float32Array(3 * vertices), nrm = new Float32Array(3 * vertices), uv = new Float32Array(2 * vertices);
  for (let i = 0; i < vertices; i++) {
    pos.set([x + (i >> 1) * 0.5, (i & 1) * 3, z + Math.sin(i) * 2], 3 * i);
    nrm.set([0, 0, 1], 3 * i);
    uv.set([i * 0.25, i & 1], 2 * i);
  }
  const index = new Uint32Array(3 * Math.max(0, vertices - 2));
  for (let t = 0; t < vertices - 2; t++) index.set([t, t + 1, t + 2], 3 * t);
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  g.setIndex(new THREE.BufferAttribute(index, 1));
  g.computeBoundingSphere();
  return g;
}

// ---------------------------------------------------------------------------
// Allocator

test('allocator: best fit, fragmentation and full coalescing', () => {
  const a = createRangeAllocator(100);
  const r = [10, 20, 30, 15].map((n) => a.alloc(n));
  assert.deepEqual(r, [0, 10, 30, 60]);
  a.free(10, 20);
  a.free(60, 15);  // joins the tail (75..100): 60..100
  assert.deepEqual(a.stats(), {capacity: 100, used: 40, free: 60, largestFree: 40, fragments: 2});
  assert.equal(a.alloc(18), 10, 'best fit takes the 20-unit hole, not the 40-unit tail');
  assert.equal(a.alloc(50), -1, 'no hole holds 50 units');
  a.free(10, 18);
  assert.throws(() => a.free(12, 4), /double free/);
  a.free(30, 30);  // 10..60 joins 60..100
  a.free(0, 10);
  assert.deepEqual(a.stats(), {capacity: 100, used: 0, free: 100, largestFree: 100, fragments: 1});
  assert.equal(a.alloc(100), 0);
});

test('allocator: random alloc/free stress matches a reference bitmap and coalesces to one range', () => {
  const cap = 4096;
  const a = createRangeAllocator(cap);
  const owner = new Int32Array(cap).fill(-1);
  const live = [];
  let seed = 12345;
  const rand = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 2 ** 32);
  for (let it = 0; it < 4000; it++) {
    if (live.length && rand() < 0.45) {
      const [o, n] = live.splice(Math.floor(rand() * live.length), 1)[0];
      a.free(o, n);
      owner.fill(-1, o, o + n);
    } else {
      const n = 1 + Math.floor(rand() * 64);
      const o = a.alloc(n);
      if (o < 0) continue;
      for (let k = o; k < o + n; k++) assert.equal(owner[k], -1, 'allocator handed out a used unit');
      owner.fill(it, o, o + n);
      live.push([o, n]);
    }
    const s = a.stats();
    assert.equal(s.used, owner.reduce((sum, v) => sum + (v >= 0), 0));
  }
  for (const [o, n] of live) a.free(o, n);
  assert.deepEqual(a.stats(), {capacity: cap, used: 0, free: cap, largestFree: cap, fragments: 1});
});

// ---------------------------------------------------------------------------
// Conversion

test('octahedral normals round-trip within 0.01 degrees', () => {
  let worst = 0;
  for (let i = 0; i < 2000; i++) {
    const t = Math.acos(1 - 2 * ((i + 0.5) / 2000)), p = i * 2.399963;
    const n = [Math.sin(t) * Math.cos(p), Math.cos(t), Math.sin(t) * Math.sin(p)];
    const d = octDecode(...octEncode(...n));
    worst = Math.max(worst, Math.acos(Math.min(1, n[0] * d[0] + n[1] * d[1] + n[2] * d[2])));
  }
  assert.ok(worst * 180 / Math.PI < 0.01, `worst ${worst * 180 / Math.PI} deg`);
});

test('VT36 fixture matches the contract.js layout field by field', () => {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0, 4, 0, 0, 0, 6, 0], 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 4, 0, 0, 6], 2));
  g.setAttribute('color', new THREE.BufferAttribute(new Uint8Array([255, 0, 0, 0, 255, 0, 0, 0, 255]), 3, true));
  g.setIndex([0, 1, 2]);
  const ao = new THREE.Float32BufferAttribute([1, 0.5, 0], 1);
  const flags = VT_FLAG.NIGHT_SURFACE | VT_FLAG.DOUBLE_SIDED | (3 << 2);
  const out = convertGeometry(g, {
    matrix: translation(20000, 10, -15000), slot: 4, flags, featureKey: 0xdeadbeef, attributes: {ao},
  });
  assert.equal(out.format, 'VT36');
  assert.equal(out.vertices.byteLength, 3 * 36);
  assert.deepEqual([...out.origin], [20002, 13, -15000], 'origin = float64 bounding-box centre in world space');
  assert.deepEqual([...out.indices], [0, 1, 2]);
  const [pos, nrm, uv, slotFlags, tintAo, key] = decodeVertex(VT36_LAYOUT, out.vertices, 1);
  assert.deepEqual(pos, [2, -3, 0]);
  assert.deepEqual(octDecode(...nrm).map((v) => Math.round(v * 1e4) / 1e4), [0, 0, 1]);
  assert.deepEqual(uv, [4, 0]);
  assert.deepEqual(slotFlags, [4, flags]);
  assert.deepEqual(tintAo, [0, 255, 0, 128]);
  assert.equal(key, 0xdeadbeef);
  assert.equal(decodeVertex(VT36_LAYOUT, out.vertices, 0)[4][3], 255, 'AO 1 packs as 255');
  assert.ok(Math.abs(out.sphere[3] - Math.hypot(2, 3)) < 1e-6);
});

test('VT36: rotated mesh normals, missing normals, material groups, non-indexed', () => {
  const g = new THREE.BufferGeometry();
  // Two triangles in the XZ plane, wound to face +Y. No normal attribute.
  g.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1], 3));
  g.addGroup(0, 3, 0);
  g.addGroup(3, 3, 1);
  const out = convertGeometry(g, {slot: [16, 33]});
  assert.deepEqual([...out.indices], [0, 1, 2, 3, 4, 5]);
  for (let i = 0; i < 6; i++) {
    const [, nrm, , [slot]] = decodeVertex(VT36_LAYOUT, out.vertices, i);
    assert.deepEqual(octDecode(...nrm).map((v) => Math.round(v * 1e4) / 1e4), [0, 1, 0]);
    assert.equal(slot, i < 3 ? 16 : 33);
  }
  // A 90-degree rotation about X turns a +Z normal into -Y.
  const r = box(4);
  const m = new THREE.Matrix4().makeRotationX(Math.PI / 2).setPosition(100, 0, 0).elements;
  const [, nrm] = decodeVertex(VT36_LAYOUT, convertGeometry(r, {matrix: m}).vertices, 0);
  assert.deepEqual(octDecode(...nrm).map((v) => Math.round(v * 1e4) / 1e4 + 0), [0, -1, 0]);
  // Non-uniform scale uses the inverse transpose: a 45-degree normal under y*4 tilts towards x.
  const s = box(4);
  s.setAttribute('normal', new THREE.Float32BufferAttribute(new Array(4).fill([Math.SQRT1_2, Math.SQRT1_2, 0]).flat(), 3));
  const [, sn] = decodeVertex(VT36_LAYOUT, convertGeometry(s, {matrix: new THREE.Matrix4().makeScale(1, 4, 1).elements}).vertices, 0);
  const want = [1, 0.25, 0].map((v) => v / Math.hypot(1, 0.25));
  octDecode(...sn).forEach((v, k) => assert.ok(Math.abs(v - want[k]) < 1e-4));
});

test('VM16 fixture keeps integer positions, raw colour + owner byte, and takes scale as posScale', () => {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Int16Array([-20000, 5, 20000, 300, 0, -7, 32767, -32768, 1]), 3));
  g.setAttribute('color', new THREE.BufferAttribute(new Uint8Array([10, 20, 30, 0xc5, 40, 50, 60, 0x3f, 1, 2, 3, 0x80]), 4, true));
  g.setIndex(new THREE.BufferAttribute(new Uint16Array([0, 1, 2]), 1));
  assert.equal(chooseFormat(g), 'VM16');
  const out = convertGeometry(g, {matrix: translation(-4000.4, 0, 12000.2, 0.2), slot: 36, flags: VT_FLAG.ASSUMED});
  assert.equal(out.format, 'VM16');
  assert.equal(out.vertices.byteLength, 3 * 16);
  assert.equal(out.posScale, 0.2);
  assert.deepEqual([...out.origin], [-4000.4, 0, 12000.2]);
  assert.deepEqual(decodeVertex(VM16_LAYOUT, out.vertices, 0), [[-20000, 5, 20000, 0], [10, 20, 30, 0xc5], [36, VT_FLAG.ASSUMED]]);
  assert.deepEqual(decodeVertex(VM16_LAYOUT, out.vertices, 2), [[32767, -32768, 1, 0], [1, 2, 3, 0x80], [36, VT_FLAG.ASSUMED]]);
  assert.ok(out.indices instanceof Uint32Array);
  assert.throws(() => convertGeometry(g, {matrix: new THREE.Matrix4().makeRotationY(0.3).elements}), /uniform scale/);
});

test('float64 origins keep camera-relative error under 1 mm at 20 km', () => {
  // A 60 m building 20 km out, its tile at a non-round float64 offset, camera 3 m away.
  const tile = [20000.123456789, 7.25, -20000.987654321];
  const g = box(400);
  const camera = [tile[0] + 2.0000004, tile[1] + 1.7, tile[2] - 3.1234567];
  const out = convertGeometry(g, {matrix: translation(...tile)});
  const rel = originToCamera(out.origin, camera);
  assert.ok(rel instanceof Float32Array);
  const pos = g.attributes.position.array;
  let worst = 0, naive = 0;
  for (let i = 0; i < 400; i++) {
    const [p] = decodeVertex(VT36_LAYOUT, out.vertices, i);
    for (let c = 0; c < 3; c++) {
      const truth = tile[c] + pos[3 * i + c] - camera[c];                   // float64 reference
      const gpu = Math.fround(rel[c] + p[c]);                                // f32 add in the vertex shader
      worst = Math.max(worst, Math.abs(gpu - truth));
      naive = Math.max(naive, Math.abs(Math.fround(Math.fround(tile[c] + pos[3 * i + c]) - Math.fround(camera[c])) - truth));
    }
  }
  assert.ok(worst < 1e-3, `float64 origin error ${worst * 1e3} mm`);
  assert.ok(worst < 1e-4, `expected micrometre-level error, got ${worst * 1e3} mm`);
  assert.ok(naive > worst * 10, `float32 world positions (${naive * 1e3} mm) should be far worse than origins (${worst * 1e3} mm)`);
});

// ---------------------------------------------------------------------------
// Pool

test('bank size is min(maxBufferSize, 256 MiB); oversize geometry is rejected', () => {
  assert.equal(createGeometryPool({device: mockDevice({maxBufferSize: 2 ** 32})}).bankBytes, BANK_MAX_BYTES);
  assert.equal(createGeometryPool({device: mockDevice({maxBufferSize: 64 << 20})}).bankBytes, 64 << 20);
  const pool = createGeometryPool({device: mockDevice(), bankBytes: 36 * 100});
  assert.throws(() => pool.request(box(101)), /exceeds one/);
});

test('chunked uploads stay under 8 MiB per frame and land byte-exact', () => {
  const device = mockDevice();
  const pool = createGeometryPool({device, uploadMs: Infinity, bankBytes: 64 << 20});
  const geometries = [box(150000), box(90000, {x: 50}), box(3, {x: 9})];
  const opts = (i) => ({matrix: translation(1000 * i, 0, -500 * i), slot: i + 1, featureKey: i});
  geometries.forEach((g, i) => pool.request(g, opts(i)));
  let frames = 0;
  let uploaded = 0;
  while (pool.stats().queued) {
    const f = pool.update({camera: [0, 0, 0]});
    assert.ok(f.bytes <= UPLOAD_BYTES_PER_FRAME, `frame wrote ${f.bytes} bytes`);
    uploaded += f.bytes;
    frames++;
  }
  const total = geometries.reduce((s, g) => s + pool.get(g).bytes, 0);
  assert.equal(uploaded, total);
  // Every frame but the last fills the cap to within one vertex stride.
  assert.ok(frames >= Math.ceil(total / UPLOAD_BYTES_PER_FRAME) && frames <= Math.ceil(total / (UPLOAD_BYTES_PER_FRAME - 36)), `${frames} frames`);
  geometries.forEach((g, i) => {
    const e = pool.get(g);
    const ref = convertGeometry(g, opts(i));
    assert.equal(e.state, 'resident');
    assert.deepEqual([...e.origin], [...ref.origin]);
    const vb = e.vertexBuffer.data.subarray(e.baseVertex * 36, (e.baseVertex + ref.vertexCount) * 36);
    assert.ok(Buffer.from(vb).equals(Buffer.from(ref.vertices)), `vertex bytes of geometry ${i}`);
    const ib = new Uint32Array(e.indexBuffer.data.buffer, e.firstIndex * 4, ref.indexCount);
    assert.deepEqual(ib, ref.indices);
  });
  assert.equal(pool.stats().resident, 3);
});

test('per-frame packing time stops at the 0.55 ms cap', () => {
  let t = 0;
  const tick = 0.02;  // every clock read costs 20 us of simulated work
  const pool = createGeometryPool({device: mockDevice(), now: () => (t += tick)});
  pool.request(box(200000));
  const frame = pool.update();
  assert.equal(UPLOAD_MS_PER_FRAME, 0.55);
  assert.ok(frame.ms <= UPLOAD_MS_PER_FRAME + 3 * tick, `frame took ${frame.ms} ms`);
  assert.ok(frame.steps >= 1);
  assert.equal(pool.stats().queued, 1, 'the rest waits for later frames');
});

test('upload queue serves the nearest geometry first and re-sorts as the camera moves', () => {
  const order = [];
  const pool = createGeometryPool({
    device: mockDevice(), uploadMs: Infinity, uploadBytes: 20 * 36 + 18 * 3 * 4,
    onResident: (e) => order.push(e.options.name),
  });
  const at = {far: 1000, mid: 300, near: 50, late: 5};
  for (const name of ['far', 'mid', 'near']) pool.request(box(20), {name, center: [at[name], 0, 0]});
  pool.update({camera: [0, 0, 0]});
  pool.update({camera: [0, 0, 0]});
  assert.deepEqual(order, ['near', 'mid']);
  pool.request(box(20), {name: 'late', center: [at.late, 0, 0]});
  pool.update({camera: [990, 0, 0]});  // camera flew to 'far'
  pool.update({camera: [990, 0, 0]});
  assert.deepEqual(order, ['near', 'mid', 'far', 'late']);
});

test('dispose frees ranges only after onSubmittedWorkDone resolves', async () => {
  const device = mockDevice();
  const released = [];
  const pool = createGeometryPool({device, uploadMs: Infinity, onRelease: (e) => released.push(e)});
  const a = box(100), b = box(100);
  pool.request(a);
  pool.update();
  const ea = pool.get(a);
  const usedBefore = pool.stats().banks.VT36[0].used;
  a.dispose();
  assert.equal(pool.get(a), null);
  assert.equal(released[0], ea);
  assert.equal(ea.state, 'retiring');
  assert.equal(pool.stats().banks.VT36[0].used, usedBefore, 'ranges stay allocated before the fence');
  const fence = pool.afterSubmit();
  pool.request(b);
  pool.update();
  assert.notEqual(pool.get(b).baseVertex, ea.baseVertex, 'in-flight range must not be reused');
  assert.equal(pool.stats().fenced, 2);
  device.signalFences();
  await fence;
  assert.equal(pool.stats().fenced, 0);
  assert.equal(pool.stats().banks.VT36[0].used, 100, 'only geometry b remains');
  // The freed range is reused now.
  const c = box(100);
  pool.request(c);
  pool.update();
  assert.equal(pool.get(c).baseVertex, ea.baseVertex);
});

test('dispose during a partial upload retires the partial ranges; dispose while queued frees nothing', async () => {
  const device = mockDevice();
  const pool = createGeometryPool({device, uploadMs: Infinity, uploadBytes: 1 << 20});
  const big = box(100000), queued = box(10);
  pool.request(big, {center: [0, 0, 0]});
  pool.request(queued, {center: [99, 0, 0]});
  pool.update({camera: [0, 0, 0]});
  assert.equal(pool.get(big).state, 'uploading');
  big.dispose();
  queued.dispose();
  assert.equal(pool.stats().queued, 0);
  assert.equal(pool.stats().retiring, 2);
  const fence = pool.afterSubmit();
  device.signalFences();
  await fence;
  for (const kind of ['VT36', 'index']) assert.equal(pool.stats().banks[kind][0].used, 0);
  assert.equal(pool.afterSubmit(), null, 'nothing left to fence');
});

test('banks report to the VRAM tracker and destroy returns the bytes', () => {
  const vram = createVramTracker();
  const device = mockDevice();
  const pool = createGeometryPool({device, vram, uploadMs: Infinity, bankBytes: 1 << 20});
  pool.request(box(20000));  // 720 KB of VT36 and 240 KB of indices: one bank each
  const vm = new THREE.BufferGeometry();
  vm.setAttribute('position', new THREE.BufferAttribute(new Int16Array(30), 3));
  pool.request(vm);
  while (pool.stats().queued) pool.update();
  pool.request(box(20000, {x: 1}));  // needs a second VT36 bank
  while (pool.stats().queued) pool.update();
  const geo = vram.snapshot().pools.geometry;
  assert.equal(geo.labels['geometry/VT36'], 2 * Math.floor((1 << 20) / 36) * 36);
  assert.equal(geo.labels['geometry/VM16'], 1 << 20);
  assert.equal(geo.labels['geometry/index'], 1 << 20);
  assert.ok(device.created.every((b) => b.size % 4 === 0));
  pool.destroy();
  assert.equal(vram.snapshot().total, 0);
  assert.ok(device.created.every((b) => b.destroyed));
});

test('bankBytesByKind sizes VT36 independently and sourceGeometry uploads incrementally after stub release', () => {
  const device = mockDevice({maxBufferSize: 1024 * 1024 * 1024});
  const pool = createGeometryPool({
    device,
    bankBytesByKind: {VT36: 512 * 1024 * 1024},
    uploadMs: Infinity,
    uploadBytes: 36 * 20,
  });
  assert.equal(pool.bankBytes, BANK_MAX_BYTES, 'default bankBytes stays BANK_MAX_BYTES');
  const g = box(60);
  const origPos = g.attributes.position.array;
  const origNrm = g.attributes.normal.array;
  const origUv = g.attributes.uv.array;
  const origIdx = g.index.array;
  const ref = convertGeometry(g);
  const snapshot = {
    attributes: {
      position: {array: origPos, count: 60, itemSize: 3, normalized: false},
      normal: {array: origNrm, count: 60, itemSize: 3, normalized: false},
      uv: {array: origUv, count: 60, itemSize: 2, normalized: false},
    },
    index: {array: origIdx, count: origIdx.length, itemSize: 1, normalized: false},
    groups: [],
    boundingSphere: g.boundingSphere.clone(),
  };
  // Simulate Tyaicoon releaseArray() replacing attr.array with a 1-element stub immediately after snapshot.
  g.attributes.position.array = new Float32Array(3);
  g.attributes.normal.array = new Float32Array(3);
  g.index.array = new Uint32Array(1);

  const opts = {sourceGeometry: snapshot};
  pool.request(g, opts);
  let frames = 0;
  while (pool.stats().queued) { pool.update(); frames++; }
  assert.ok(frames >= 2, 'large upload spans multiple budgeted frames');
  const e = pool.get(g);
  assert.equal(e.state, 'resident');
  assert.equal(opts.sourceGeometry, null, 'sourceGeometry cleared after upload so CPU arrays are GC-eligible');
  const vb = e.vertexBuffer.data.subarray(e.baseVertex * 36, (e.baseVertex + ref.vertexCount) * 36);
  assert.ok(Buffer.from(vb).equals(Buffer.from(ref.vertices)), 'byte-exact VT36 vertices uploaded from snapshot');
  pool.destroy();
});
