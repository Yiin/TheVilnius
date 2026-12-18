import test from 'node:test';
import assert from 'node:assert/strict';
import {requestEngineDevice, createVramTracker, WANTED_FEATURES, POOL_CAPS, GB} from '../src/webgpu/engine/device.js';
import {createGpuProfiler, percentile, frameIntervalStats, installProfiler, formatHud, RING} from '../src/webgpu/engine/profiler.js';

function mockBuffer(size) {
  const b = {size, mapped: false, data: new BigUint64Array(size / 8), maps: 0};
  b.mapAsync = () => new Promise((res) => { b.maps++; b.resolveMap = () => { b.mapped = true; res(); }; });
  b.getMappedRange = () => b.data.buffer;
  b.unmap = () => { b.mapped = false; };
  return b;
}
function mockDevice(features = ['timestamp-query']) {
  return {
    features: new Set(features),
    createQuerySet: (d) => ({...d}),
    createBuffer: ({size}) => mockBuffer(size),
  };
}
function mockEncoder() {
  const e = {copies: [], resolves: []};
  e.resolveQuerySet = (...a) => e.resolves.push(a);
  e.copyBufferToBuffer = (src, so, dst, do_, n) => { e.copies.push(dst); dst.data.set(new BigUint64Array([...Array(n / 8).keys()].map((i) => BigInt((i + 1) * 1_000_000)))); };
  return e;
}
const tick = () => new Promise((r) => setImmediate(r));

test('device: requests supported features and adapter maxima, reports loss', async () => {
  let req;
  const lostCalls = [];
  const adapter = {
    features: new Set(['timestamp-query', 'float32-filterable', 'depth-clip-control']),
    limits: {maxStorageBufferBindingSize: 2 ** 30, maxBufferSize: 2 ** 31, other: 1},
    info: {vendor: 'v', architecture: 'a', description: 'd'},
    requestDevice: async (d) => { req = d; return {lost: Promise.resolve({reason: 'destroyed', message: 'm'})}; },
  };
  const r = await requestEngineDevice({gpu: {requestAdapter: async () => adapter}, onLost: (d) => lostCalls.push(d)});
  assert.deepEqual(req.requiredFeatures, ['timestamp-query', 'float32-filterable']);
  assert.deepEqual(req.requiredLimits, {maxStorageBufferBindingSize: 2 ** 30, maxBufferSize: 2 ** 31});
  assert.equal(r.info.features['texture-compression-bc'], false);
  assert.equal(r.info.features['timestamp-query'], true);
  assert.deepEqual(await r.lost, {reason: 'destroyed', message: 'm'});
  assert.equal(lostCalls.length, 1);
  assert.equal(await requestEngineDevice({gpu: undefined}), null);
  assert.equal(await requestEngineDevice({gpu: {requestAdapter: async () => null}}), null);
  assert.equal(WANTED_FEATURES.length, 4);
});

test('vram: per-pool accounting, caps and ceiling', () => {
  const t = createVramTracker();
  t.track('geometry/banks', 1.5 * GB);
  t.track('geometry/crowns', 0.6 * GB);
  t.track('shadows', 0.1 * GB);
  let s = t.snapshot();
  assert.equal(s.pools.geometry.bytes, 2.1 * GB);
  assert.equal(s.pools.geometry.overCap, true);
  assert.equal(s.pools.shadows.overCap, false);
  assert.equal(s.total, 2.2 * GB);
  assert.equal(s.overCeiling, false);
  t.untrack('geometry/crowns', 0.6 * GB);
  s = t.snapshot();
  assert.equal(s.pools.geometry.overCap, false);
  assert.deepEqual(Object.keys(s.pools.geometry.labels), ['geometry/banks']);
  assert.throws(() => t.untrack('geometry/banks', 2 * GB), RangeError);
  assert.throws(() => t.track('x', -1), RangeError);
  t.track('materials', POOL_CAPS.materials);
  t.track('ground', 4 * GB);
  assert.equal(t.snapshot().overCeiling, true);
});

test('stats math: percentile, frame intervals, 1% low', () => {
  const v = Array.from({length: 100}, (_, i) => i + 1);
  assert.equal(percentile(v, 95), 95);
  assert.equal(percentile(v, 99), 99);
  assert.equal(percentile([], 95), 0);
  const iv = Array(99).fill(10).concat([50]); // one slow frame in 100
  const s = frameIntervalStats(iv);
  assert.equal(s.frames, 100);
  assert.equal(s.onePctLowFps, 20);
  assert.equal(s.p95Ms, 10);
  assert.equal(s.p99Ms, 10);
  assert.ok(Math.abs(s.avgMs - 10.4) < 1e-9);
});

test('ring: 4 buffers rotate, never wait, drop when all are in flight', async () => {
  const dev = mockDevice();
  const p = createGpuProfiler({device: dev, maxPasses: 4});
  const slots = [];
  for (let i = 0; i < RING; i++) {
    p.frame(i * 16);
    assert.deepEqual(p.passWrites('gbuffer'), {querySet: {type: 'timestamp', count: 8}, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1});
    p.passWrites('lighting');
    const enc = mockEncoder();
    const slot = p.resolve(enc);
    assert.ok(slot);
    p.submitted(slot);
    slots.push(slot);
  }
  assert.equal(new Set(slots.map((s) => s.buffer)).size, 4);
  p.frame(100);
  p.passWrites('gbuffer');
  assert.equal(p.resolve(mockEncoder()), null); // all 4 busy: skipped, no stall
  assert.equal(p.snapshot().ring.dropped, 1);
  // GPU finishes slot 0; ring slot is reusable after readback.
  slots[0].buffer.resolveMap();
  await tick();
  const snap = p.snapshot();
  assert.equal(snap.ring.resolved, 1);
  assert.equal(snap.passes.gbuffer.avg, 1); // (2e6 - 1e6) ns
  assert.equal(snap.passes.lighting.avg, 1);
  assert.equal(snap.gpuEnvelopeMs.avg, 3);
  p.frame(116);
  p.passWrites('gbuffer');
  assert.equal(p.resolve(mockEncoder()), slots[0]);
});

test('profiler without timestamp-query still gives frame stats and no GPU work', () => {
  const p = createGpuProfiler({device: mockDevice([])});
  p.frame(0); p.frame(16); p.frame(33);
  assert.equal(p.passWrites('x'), undefined);
  assert.equal(p.resolve(mockEncoder()), null);
  const s = p.snapshot();
  assert.equal(s.timestamps, false);
  assert.equal(s.frame.frames, 2);
});

test('window.__vtProf.snapshot and HUD flag', () => {
  const p = createGpuProfiler({device: mockDevice([])});
  p.setCounter('draws', 12);
  const els = [];
  const doc = {createElement: () => { const e = {style: {}, remove() {}}; els.push(e); return e; }, body: {appendChild() {}}};
  const win = {location: {search: '?a=1'}, setInterval: () => 1, clearInterval() {}};
  installProfiler(p, {win, doc});
  assert.equal(win.__vtProf.snapshot().counters.draws, 12);
  assert.equal(els.length, 0);
  const win2 = {location: {search: '?gpuprof=1'}, setInterval: () => 1, clearInterval() {}};
  installProfiler(p, {win: win2, doc});
  assert.equal(els.length, 1);
  assert.match(formatHud(p.snapshot()), /vram 0.00 GB/);
});
