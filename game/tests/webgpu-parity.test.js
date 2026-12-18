// WebGPU parity tests (P5-01 / ARCH1 6.4): default 'auto' backend selection, one-shot device-loss
// WebGL fallback guard (no reload loops), facade camera/picking invariance across 20 screen points,
// and selection highlight discovery through the facade draw list.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import {createPresenter} from '../src/webgpu/bridge/facade.js';
import {
  DEFAULT_BACKEND, FALLBACK_KEY, fallBack, fallbackUrl, handleDeviceLost,
  isExplicitWebGPU, isSoftwareAdapter, pickBackend, recordBackend,
} from '../src/webgpu/bridge/fallback.js';
import {collectHighlights} from '../src/webgpu/passes/highlight.js';

function fakeStorage() {
  const map = new Map();
  return {
    getItem: k => map.get(k) ?? null,
    setItem: (k, v) => map.set(k, String(v)),
    removeItem: k => map.delete(k),
  };
}

test('parity: DEFAULT_BACKEND is auto and adapter/URL selection follows P5-01 rules', () => {
  assert.equal(DEFAULT_BACKEND, 'auto');
  const gpu = {};
  const storage = fakeStorage();
  assert.equal(pickBackend('', DEFAULT_BACKEND, gpu, storage), 'webgpu');
  assert.equal(pickBackend('', DEFAULT_BACKEND, null, storage), 'webgl');
  assert.equal(pickBackend('?renderer=webgl', DEFAULT_BACKEND, gpu, storage), 'webgl');
  assert.equal(pickBackend('?renderer=webgpu', DEFAULT_BACKEND, null, storage), 'webgpu');
  assert.equal(isExplicitWebGPU('?renderer=webgpu&cam=1,2,3'), true);
  assert.equal(isExplicitWebGPU('?renderer=auto'), false);
  assert.equal(isExplicitWebGPU('?renderer=webgl'), false);
  assert.equal(isExplicitWebGPU(''), false);

  assert.equal(isSoftwareAdapter(null), true);
  assert.equal(isSoftwareAdapter({info: {isFallbackAdapter: true}}), true);
  assert.equal(isSoftwareAdapter({isFallbackAdapter: true}), true);
  assert.equal(isSoftwareAdapter({info: {vendor: 'nvidia', architecture: 'blackwell', isFallbackAdapter: false}}), false);
});

test('parity: unrecovered device.lost reloads once to WebGL and never reload-loops', () => {
  const href = 'https://vilnius.yiin.dev/?scene=/generated/vilnius-tiles/scene.json&cam=25.2830,54.6900,160,0,78&time=14:30&season=summer';
  const reloads = [];
  const location = {href, replace: url => reloads.push(url)};
  const storage = fakeStorage();
  const win = {};
  const canvas = {width: 1920, height: 1080, style: {}};

  const presenter = createPresenter({
    canvas,
    engine: {frame: () => ({calls: 1, triangles: 12})},
    helper: () => ({getContext: () => ({}), dispose() {}}),
    onFail: reason => fallBack(reason, {location, storage, win}),
    onFirstFrame: () => { win.__vtBackend.presented = true; },
    raf: () => 1,
    caf: () => {},
  });
  recordBackend('webgpu', {storage, win});
  const facade = presenter.facade({});
  const cam = new THREE.PerspectiveCamera(50, 16 / 9, 0.1, 10000);
  facade.render(new THREE.Scene(), cam);
  assert.equal(win.__vtBackend.presented, true);
  assert.equal(facade.getContext().isContextLost(), false);

  // Intentional destroy during teardown must NOT trigger fallback reload.
  assert.equal(handleDeviceLost({reason: 'destroyed', message: 'page unload'}, {presenter}), false);
  assert.equal(reloads.length, 0);
  assert.equal(storage.getItem(FALLBACK_KEY), null);

  // Unrecovered device loss triggers a single reload to renderer=webgl with all view params preserved.
  const warn = console.warn; console.warn = () => {};
  try {
    assert.equal(handleDeviceLost({reason: 'unknown', message: 'GPU reset'}, {presenter}), true);
    // Repeated loss events in the same boot must not reload a second time.
    assert.equal(handleDeviceLost({reason: 'unknown', message: 'GPU reset again'}, {presenter}), true);
    assert.equal(fallBack('third failure', {location, storage, win}), false);
  } finally { console.warn = warn; }

  assert.equal(reloads.length, 1);
  assert.equal(reloads[0], fallbackUrl(href));
  const reloadedUrl = new URL(reloads[0]);
  assert.equal(reloadedUrl.searchParams.get('renderer'), 'webgl');
  assert.equal(reloadedUrl.searchParams.get('cam'), '25.2830,54.6900,160,0,78');
  assert.equal(reloadedUrl.searchParams.get('time'), '14:30');
  assert.equal(reloadedUrl.searchParams.get('season'), 'summer');
  assert.equal(storage.getItem(FALLBACK_KEY), 'device lost: GPU reset');
  assert.equal(facade.getContext().isContextLost(), true);

  // Even if the reload URL dropped ?renderer=webgl, the unconsumed one-shot sessionStorage flag forces WebGL.
  assert.equal(pickBackend('', DEFAULT_BACKEND, {}, storage), 'webgl');
  assert.equal(pickBackend('?renderer=auto', DEFAULT_BACKEND, {}, storage), 'webgl');
  assert.equal(pickBackend(reloadedUrl.search, DEFAULT_BACKEND, {}, storage), 'webgl');

  // WebGL boot records the reason and consumes the one-shot flag.
  const state = recordBackend('webgl', {storage, win});
  assert.deepEqual(state, {backend: 'webgl', reason: 'device lost: GPU reset'});
  assert.equal(storage.getItem(FALLBACK_KEY), null);
});

test('parity: early device.lost before presenter creation is captured via onEarlyLost', () => {
  const captured = [];
  assert.equal(handleDeviceLost({reason: 'destroyed'}, {onEarlyLost: msg => captured.push(msg)}), false);
  assert.deepEqual(captured, []);
  assert.equal(handleDeviceLost({reason: 'unknown', message: 'driver hung'}, {onEarlyLost: msg => captured.push(msg)}), true);
  assert.deepEqual(captured, ['device lost: driver hung']);
});

test('parity: 20-point CPU raycast picking and camera matrices stay identical across facade renders', () => {
  const scene = new THREE.Scene();
  const mat = new THREE.MeshStandardMaterial({color: 0xcccccc});
  // Build a grid of named buildings + ground plane so 20 deterministic screen rays hit varied features.
  for (let gx = -2; gx <= 2; gx++) {
    for (let gz = -2; gz <= 2; gz++) {
      const h = 10 + ((gx + 2) * 3 + (gz + 2) * 5) % 25;
      const geom = new THREE.BoxGeometry(14, h, 14);
      // Mirror Tyaicoon: non-picking normal attribute may be released on upload, position stays intact for picking.
      geom.attributes.normal.onUpload(function () { this.array = new Float32Array(3); });
      const mesh = new THREE.Mesh(geom, mat);
      mesh.position.set(gx * 24, h / 2, gz * 24);
      mesh.userData.feature = {id: `building-${gx}_${gz}`};
      scene.add(mesh);
    }
  }
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(400, 400).rotateX(-Math.PI / 2), mat);
  ground.userData.feature = {id: 'ground'};
  scene.add(ground);

  const cam = new THREE.PerspectiveCamera(50, 1920 / 1080, 0.5, 5000);
  cam.position.set(0, 65, 115);
  cam.lookAt(0, 8, 0);
  cam.updateProjectionMatrix();
  cam.updateMatrixWorld(true);
  scene.updateMatrixWorld(true);
  const projBefore = [...cam.projectionMatrix.elements];
  const worldBefore = [...cam.matrixWorld.elements];

  const points20 = [];
  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < 5; col++) {
      points20.push([(col + 0.5) / 5, (row + 0.5) / 4]);
    }
  }
  const raycaster = new THREE.Raycaster();
  const samplePicks = () => points20.map(([u, v]) => {
    raycaster.setFromCamera(new THREE.Vector2(u * 2 - 1, 1 - v * 2), cam);
    const hits = raycaster.intersectObjects(scene.children, true);
    return hits[0]?.object?.userData?.feature?.id ?? null;
  });

  const webglPicks = samplePicks();
  assert.ok(webglPicks.filter(id => id?.startsWith('building-')).length >= 8, 'grid should hit multiple buildings');

  const uploaded = [];
  const canvas = {width: 300, height: 150, style: {}};
  const presenter = createPresenter({
    canvas,
    engine: {
      upload: g => uploaded.push(g.attributes.position.array.length),
      frame: () => ({calls: 1, triangles: 100}),
    },
    helper: () => ({getContext: () => ({}), dispose() {}}),
    raf: () => 1,
    caf: () => {},
  });
  const facade = presenter.facade({});
  facade.setPixelRatio(1.5);
  facade.setSize(1920, 1080, false);
  assert.deepEqual([canvas.width, canvas.height], [2880, 1620]);
  assert.deepEqual(facade.getSize(new THREE.Vector2()).toArray(), [1920, 1080]);
  assert.deepEqual(facade.getDrawingBufferSize(new THREE.Vector2()).toArray(), [2880, 1620]);

  facade.render(scene, cam);
  assert.equal(uploaded.length, 26);
  assert.deepEqual([...cam.projectionMatrix.elements], projBefore);
  assert.deepEqual([...cam.matrixWorld.elements], worldBefore);

  const webgpuPicks = samplePicks();
  assert.deepEqual(webgpuPicks, webglPicks, 'all 20 screen points must pick identically after WebGPU facade render');
});

test('parity: facade projects Tyaicoon selection glow, outline, landmark and street highlights to highlight pass', () => {
  const scene = new THREE.Scene();

  // 1. Building selection glow mesh (selection-glow.js)
  const glowGeom = new THREE.BoxGeometry(10, 10, 10);
  glowGeom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(glowGeom.attributes.position.count * 4).fill(1), 4));
  const glowMat = new THREE.MeshBasicMaterial({toneMapped: false, transparent: true, depthWrite: false, vertexColors: true});
  const glowMesh = new THREE.Mesh(glowGeom, glowMat);
  scene.add(glowMesh);

  // 2. Selection outline LineSegments
  const outline = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(10, 10, 10)),
    new THREE.LineBasicMaterial({color: 0xe9c88a, toneMapped: false}),
  );
  scene.add(outline);

  // 3. Landmark highlight mesh
  const landmark = new THREE.Mesh(new THREE.BoxGeometry(8, 20, 8), new THREE.MeshStandardMaterial({emissive: 0x1a2924}));
  landmark.userData.landmarkHighlight = true;
  scene.add(landmark);

  // 4. Street highlight ribbon (main.js streetLineMaterial)
  const ribbon = new THREE.Mesh(
    new THREE.PlaneGeometry(4, 30).rotateX(-Math.PI / 2),
    new THREE.MeshBasicMaterial({color: 0xe9c88a, toneMapped: false, transparent: true, opacity: 0.9, polygonOffset: true}),
  );
  ribbon.renderOrder = 2;
  scene.add(ribbon);

  let capturedDraws = null;
  const presenter = createPresenter({
    canvas: {width: 1280, height: 720, style: {}},
    engine: {
      frame: (threeScene, _cam, {draws}) => {
        capturedDraws = collectHighlights({three: threeScene, draws});
        return {calls: draws.length, triangles: 0};
      },
    },
    helper: () => ({getContext: () => ({}), dispose() {}}),
    raf: () => 1,
    caf: () => {},
  });
  const facade = presenter.facade({});
  const cam = new THREE.PerspectiveCamera(50, 16 / 9, 0.1, 1000);
  cam.position.set(0, 25, 45);
  cam.lookAt(0, 5, 0);
  cam.updateMatrixWorld(true);
  facade.render(scene, cam);

  assert.ok(Array.isArray(capturedDraws));
  const kinds = capturedDraws.map(d => d.kind).sort();
  assert.deepEqual(kinds, ['glow', 'landmark', 'outline', 'route']);
});
