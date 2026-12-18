// Pass "fog" (ARCH1 3.9, 4; bead P4-11): volumetric mist, haze and shadowed sun shafts in a 160x90x48 froxel
// grid (shaders/fog.wgsl). Budget: 0.50 ms on RTX 4080 Laptop, 0.20 ms on RTX 5090 (row 7 shares 1.15 / 0.45
// with the sky pass).
//
// GPU work per frame, two profiler scopes:
//   "fog"   one compute pass: inject + temporal reprojection into this frame's froxel volume (A/B ping-pong),
//           then the front-to-back march into the integrated volume
//   "fog/2" one fullscreen draw over HDR with the whole froxel range: the sky dome fogged before opaque draws
// pools.fog.apply(encoder, frame) is the scene composite (depth-tested pixels, sky rejected). It must run after
// the last pass that writes HDR and depth and before post; the frame graph has no slot there yet, so the pass
// that owns that point calls it (follow-up bead in the P4-11 close note).
//
// Medium presets follow the time of day (true sun elevation and side of the sky) and the season: Baltic
// morning mist pooled in the Neris valley, warm golden-hour haze for the shafts, crisp midday air, damp night
// air that halos the street lamps. The froxel volumes hold no state the CPU needs, so history only drops on
// camera cuts (frame.historyReset), after a skipped frame and on the first frame.

import {track, untrack} from '../engine/device.js';
import {skyState, directionFrom, DEFAULT_MOON} from './sky.js';

const TEXTURE = {TEXTURE_BINDING: 0x4, STORAGE_BINDING: 0x8, RENDER_ATTACHMENT: 0x10};
const BUFFER = {COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80};

export const FROXEL_GRID = Object.freeze([160, 90, 48]);
export const FOG_NEAR_M = 1;
export const FOG_FAR_M = 3000;
export const HISTORY_WEIGHT = 0.9;
export const FOG_PARAMS_BYTES = 128;
export const FROXEL_VOLUME_BYTES = FROXEL_GRID[0] * FROXEL_GRID[1] * FROXEL_GRID[2] * 8;   // rgba16float
export const FOG_VRAM_LABEL = 'water/fog-froxels';
export const WORKGROUP = Object.freeze([8, 8, 1]);
export const DISPATCH = Object.freeze({
  inject: [Math.ceil(FROXEL_GRID[0] / 8), Math.ceil(FROXEL_GRID[1] / 8), FROXEL_GRID[2]],
  accumulate: [Math.ceil(FROXEL_GRID[0] / 8), Math.ceil(FROXEL_GRID[1] / 8), 1],
});
const CASCADES_BYTES = 224;   // common.wgsl struct Cascades (fallback when the shadows pass is off)
const SUN_E = 4.0;            // sky.js SKY_SUN_E: sun irradiance in sky radiance units

const RAD = Math.PI / 180;
const smoothstep = (a, b, x) => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};
const mix = (a, b, t) => a + (b - a) * t;

/** View depth (m) at continuous slice z of the froxel grid (fog.wgsl sliceDepth). */
export const sliceDepth = (z, near = FOG_NEAR_M, far = FOG_FAR_M) => near * Math.exp(z / FROXEL_GRID[2] * Math.log(far / near));
/** Continuous slice of view depth d (fog.wgsl depthSlice). */
export const depthSlice = (d, near = FOG_NEAR_M, far = FOG_FAR_M) => Math.log(Math.max(d, 1e-4) / near) / Math.log(far / near) * FROXEL_GRID[2];
/** Slice jitter of frame i: the R1 (golden ratio) sequence, so 10 frames cover a slice evenly. */
export const sliceJitter = (i) => (0.5 + i * 0.6180339887498949) % 1;

/**
 * Season from the game's URL parameters (Tyaicoon keeps date and season there) or a month number (1-12).
 * Returns 'winter' | 'spring' | 'summer' | 'autumn'.
 */
export function seasonOf({search = '', month = null} = {}) {
  const params = new URLSearchParams(search);
  if (params.get('season') === 'summer') return 'summer';
  const date = /^(\d{4})-(\d{2})/.exec(params.get('date') ?? '');
  const m = date ? Number(date[2]) : month;
  if (!(m >= 1 && m <= 12)) return 'summer';
  if (m === 12 || m <= 2) return 'winter';
  if (m <= 5) return 'spring';
  if (m <= 8) return 'summer';
  return 'autumn';
}

// Season multipliers: autumn has the most river fog in Lithuania, winter frost haze is dense but low, summer
// mornings still mist over the Neris and burn off fast.
export const SEASONS = Object.freeze({
  summer: Object.freeze({haze: 0.9, mist: 0.85, mistHeight: 1.0}),
  autumn: Object.freeze({haze: 1.15, mist: 1.6, mistHeight: 1.35}),
  winter: Object.freeze({haze: 1.25, mist: 1.0, mistHeight: 0.7}),
  spring: Object.freeze({haze: 1.0, mist: 1.15, mistHeight: 1.0}),
});

/**
 * Medium preset for a true sun direction (towards the sun, +x east) and season. Densities are extinction in 1/m:
 * 1.3e-4 is about 30 km visibility, 1.6e-3 about 2.4 km.
 */
export function fogPreset(sun, season = 'summer') {
  const el = Math.asin(Math.min(Math.max(sun[1], -1), 1)) / RAD;
  const east = smoothstep(-0.15, 0.15, sun[0]);   // morning sun stands in the east
  const day = smoothstep(-6, 0, el);
  const night = 1 - day;
  const low = smoothstep(-2, 2, el) * (1 - smoothstep(8, 22, el));   // golden hour and sunrise
  const morning = east * day * (1 - smoothstep(6, 24, el));          // dawn mist until it burns off
  const s = SEASONS[season] ?? SEASONS.summer;
  const haze = (0.35e-4 + 0.65e-4 * low + 0.45e-4 * morning + 0.45e-4 * night) * s.haze;
  const mist = (0.04e-3 + 1.5e-3 * morning + 0.22e-3 * low * (1 - east) + 0.45e-3 * night) * s.mist;
  return {
    haze, hazeHeight: 380,
    mist, mistHeight: mix(14, 22, morning) * s.mistHeight, mistBase: 0,
    patchiness: mix(0.55, 0.8, morning),
    g: mix(0.6, 0.72, Math.max(low, morning)),
    albedo: 0.95,
    ambient: 1,
    lamps: night,
    lampG: 0.35,
    wind: [1.1, 0.35],   // m/s, prevailing westerly drift
  };
}

/**
 * True sun and moon for the fog. The scene's DirectionalLight goes off below the horizon and the brightest
 * light can be the moon, so the Tyaicoon sky dome's sunDirection uniform comes first (same rule as sky.js).
 * The uniform and the 'Moon' light are looked up once per three scene, not every frame.
 */
export function fogSources(scene = {}, cache = {}) {
  const three = scene.three;
  if (three && cache.three !== three) {
    cache.three = three;
    cache.dome = three.getObjectByName?.('Sky dome')?.material?.uniforms?.sunDirection ?? null;
    const moon = three.getObjectByName?.('Moon');
    cache.moon = moon?.isDirectionalLight ? moon : null;
  }
  const unit = (v) => { const l = Math.hypot(...v); return l > 1e-6 ? v.map((x) => x / l) : null; };
  const d = three ? cache.dome?.value : null;
  const sun = (d && unit([d.x, d.y, d.z])) ?? (scene.sun?.dir && unit(scene.sun.dir)) ?? cache.sun ?? directionFrom(180, 30);
  cache.sun = sun;
  let moon = null;
  const m = three ? cache.moon : null;
  if (m) {
    const p = m.position, t = m.target?.position ?? {x: 0, y: 0, z: 0};
    moon = unit([p.x - t.x, p.y - t.y, p.z - t.z]);
  }
  return {sun, moon: moon ?? directionFrom(DEFAULT_MOON.azimuth, DEFAULT_MOON.elevation), frameSun: scene.sun?.dir ?? null};
}

/** Pack the FogParams uniform (fog.wgsl struct FogParams, 128 B). */
export function packFogParams({sources, preset, sky, jitter, cameraMove, historyWeight, seconds},
  out = new Float32Array(FOG_PARAMS_BYTES / 4)) {
  const el = Math.asin(Math.min(Math.max(sources.sun[1], -1), 1)) / RAD;
  out.set([...sources.sun, SUN_E * smoothstep(-1, 1.5, el)], 0);
  out.set([...sources.moon, sky.moonE], 4);
  out.set([preset.haze, preset.hazeHeight, preset.mist, preset.mistHeight], 8);
  out.set([preset.mistBase, preset.patchiness, preset.wind[0], preset.wind[1]], 12);
  out.set([preset.g, preset.albedo, preset.ambient, preset.lamps], 16);
  out.set([FOG_NEAR_M, FOG_FAR_M, Math.log(FOG_FAR_M / FOG_NEAR_M), jitter], 20);
  out.set([...cameraMove, historyWeight], 24);
  out.set([seconds % 3600, sky.altitudeKm, preset.lampG, 0], 28);
  return out;
}

export function createPass(ctx) {
  const device = ctx?.device;
  // No compute (test fakes, very old adapters): the fog stays off.
  if (typeof device?.createComputePipeline !== 'function' || !ctx.shaders) return null;
  return build(ctx);
}

async function build(ctx) {
  const {device, shaders, targets, pools, scene} = ctx;
  const include = ['common', 'sky-sample', 'shadow-sample'];
  await shaders.load([...include, 'fog']);
  const module = shaders.createModule(device, 'vt:fog', shaders.compose({name: 'fog'}, {include}));

  const volume = (label) => {
    const texture = device.createTexture({label: `vt:fog:${label}`, size: FROXEL_GRID, dimension: '3d',
      format: 'rgba16float', usage: TEXTURE.STORAGE_BINDING | TEXTURE.TEXTURE_BINDING});
    return {texture, view: texture.createView({dimension: '3d'})};
  };
  const froxels = [volume('froxels-a'), volume('froxels-b')];
  const integrated = volume('integrated');
  const vramBytes = FROXEL_VOLUME_BYTES * 3;
  track(FOG_VRAM_LABEL, vramBytes);
  const params = device.createBuffer({label: 'vt:fog:params', size: FOG_PARAMS_BYTES, usage: BUFFER.UNIFORM | BUFFER.COPY_DST});
  const paramData = new Float32Array(FOG_PARAMS_BYTES / 4);

  const compute = (entryPoint) => device.createComputePipeline({label: `vt:fog:${entryPoint}`, layout: 'auto',
    compute: {module, entryPoint}});
  // hdr = hdr * T + inscatter: the fragment writes (inscatter, T).
  const blend = {color: {srcFactor: 'one', dstFactor: 'src-alpha', operation: 'add'},
    alpha: {srcFactor: 'zero', dstFactor: 'one', operation: 'add'}};
  const composite = (entryPoint) => device.createRenderPipeline({label: `vt:fog:${entryPoint}`, layout: 'auto',
    vertex: {module, entryPoint: 'applyVs'},
    fragment: {module, entryPoint, targets: [{format: 'rgba16float', blend}]},
    primitive: {topology: 'triangle-list'}});
  const pipes = {inject: compute('injectMain'), accumulate: compute('accumulateMain'),
    sky: composite('applySkyFs'), scene: composite('applySceneFs')};

  // Fallbacks for a frame without the shadows or clusters pass: splits 0 (sunShadow returns 1), no lamps.
  let fallback = null;
  const fallbacks = () => fallback ??= (() => {
    const depth = device.createTexture({label: 'vt:fog:no-shadow', size: [1, 1, 1], format: 'depth32float',
      usage: TEXTURE.TEXTURE_BINDING | TEXTURE.RENDER_ATTACHMENT});
    const storage = () => device.createBuffer({label: 'vt:fog:no-lights', size: 16, usage: BUFFER.STORAGE});
    return {
      shadows: {view: depth.createView({dimension: '2d-array'}),
        sampler: device.createSampler({label: 'vt:fog:no-shadow', compare: 'greater-equal'}),
        uniforms: device.createBuffer({label: 'vt:fog:no-cascades', size: CASCADES_BYTES, usage: BUFFER.UNIFORM})},
      lights: {lights: storage(), cells: storage(), indices: storage()},
      destroy() { depth.destroy?.(); for (const b of [this.shadows.uniforms, ...Object.values(this.lights)]) b.destroy?.(); },
    };
  })();

  const group = (pipe, index, entries) => device.createBindGroup({label: `vt:fog:${index}`,
    layout: pipe.getBindGroupLayout(index), entries: entries.map(([binding, resource]) => ({binding, resource}))});
  const groups = (pipe, g0, g2, g3) => [group(pipe, 0, g0), group(pipe, 1, []), group(pipe, 2, g2), group(pipe, 3, g3)];
  const setGroups = (pass, list) => list.forEach((g, i) => pass.setBindGroup(i, g));
  const buf = (buffer) => ({buffer});

  let bind = null, bindKey = null;
  let sceneBind = null, sceneKey = null;
  const sourceCache = {};
  let count = 0;            // frames this pass encoded; parity picks the froxel volume written
  let historyValid = false;
  let encodedLast = false;
  let ready = false;

  function inputs(frame) {
    const sky = pools?.sky;
    if (!sky || !frame.uniforms) return null;
    const shadows = frame.shadows?.view ? frame.shadows : fallbacks().shadows;
    const clusterBuffers = pools?.lights?.clusterBuffers;
    const lights = clusterBuffers?.lights ? clusterBuffers : fallbacks().lights;
    return {sky, shadows, lights};
  }

  function buildGroups(frame, {sky, shadows, lights}) {
    const g0 = [[0, buf(frame.uniforms)], [7, sky.sampler], [8, sky.transmittance], [9, sky.skyView]];
    const g2 = [[0, shadows.view], [1, shadows.sampler], [2, buf(shadows.uniforms)],
      [3, buf(lights.lights)], [4, buf(lights.cells)], [5, buf(lights.indices)]];
    const parity = [0, 1].map((p) => {
      const write = froxels[p], read = froxels[1 - p];
      return {
        inject: groups(pipes.inject, g0, g2, [[0, buf(params)], [1, read.view], [2, write.view]]),
        accumulate: groups(pipes.accumulate, [[0, buf(frame.uniforms)]], [],
          [[0, buf(params)], [3, write.view], [4, integrated.view]]),
      };
    });
    const sky3 = [[0, buf(params)], [5, integrated.view]];
    return {parity, sky: [group(pipes.sky, 0, [[7, sky.sampler]]), group(pipes.sky, 1, []), group(pipes.sky, 2, []),
      group(pipes.sky, 3, sky3)]};
  }

  const memoKey = (frame, i) => [frame.uniforms, i.sky.skyView, i.sky.sampler, i.shadows.view, i.shadows.uniforms,
    i.lights.lights, i.lights.cells, i.lights.indices];
  const sameKey = (a, b) => a && b && a.length === b.length && a.every((x, k) => x === b[k]);

  const pass = {
    name: 'fog',
    budgetMs: {laptop: 0.50, rtx5090: 0.20},
    resize() {},

    prepare(frame) {
      const cam = frame.camera;
      const sources = fogSources(frame.scene ?? scene, sourceCache);
      const cameraY = cam ? cam.cameraWorldHi[1] + cam.cameraWorldLo[1] : 0;
      const sky = skyState(sources, cameraY);
      const season = frame.season ?? seasonOf({search: globalThis.location?.search ?? '', month: new Date().getMonth() + 1});
      const preset = fogPreset(sources.sun, season);
      const reset = !historyValid || !encodedLast || !!frame.historyReset || !cam?.prevPosition;
      const cameraMove = cam?.prevPosition ? cam.position.map((p, k) => p - cam.prevPosition[k]) : [0, 0, 0];
      device.queue.writeBuffer(params, 0, packFogParams({sources, preset, sky, jitter: sliceJitter(frame.index ?? count),
        cameraMove, historyWeight: reset ? 0 : HISTORY_WEIGHT, seconds: frame.time ?? 0}, paramData));
      encodedLast = false;
    },

    encode(encoder, frame) {
      const live = inputs(frame);
      if (!live) { historyValid = false; return; }
      const key = memoKey(frame, live);
      if (!sameKey(key, bindKey)) { bind = buildGroups(frame, live); bindKey = key; }
      const g = bind.parity[count & 1];

      const cp = encoder.beginComputePass({label: 'vt:fog:froxels'});
      cp.setPipeline(pipes.inject);
      setGroups(cp, g.inject);
      cp.dispatchWorkgroups(...DISPATCH.inject);
      cp.setPipeline(pipes.accumulate);
      setGroups(cp, g.accumulate);
      cp.dispatchWorkgroups(...DISPATCH.accumulate);
      cp.end();
      count++;
      historyValid = true;
      encodedLast = true;
      ready = true;

      // The sky dome is the only HDR content before opaque: fog it over the whole froxel range.
      if (!frame.wrote?.has('hdr')) return;
      const rp = encoder.beginRenderPass({label: 'vt:fog:sky', colorAttachments: [frame.attach('hdr')]});
      rp.setPipeline(pipes.sky);
      setGroups(rp, bind.sky);
      rp.draw(3);
      rp.end();
      frame.stats.calls++;
    },

    dispose() {
      for (const v of [...froxels, integrated]) v.texture.destroy?.();
      untrack(FOG_VRAM_LABEL, vramBytes);
      params.destroy?.();
      fallback?.destroy();
      if (pools?.fog === shared) delete pools.fog;
    },
  };

  // Scene composite for the pass that runs after every HDR and depth writer (see the header).
  const shared = {
    pass,
    integrated: integrated.view,
    apply(encoder, frame) {
      if (!ready || !encodedLast || !frame.wrote?.has('hdr') || !frame.wrote?.has('depth') || !pools?.sky) return false;
      const depth = targets.get('depth').view;
      const key = [frame.uniforms, depth, pools.sky.sampler];
      if (!sameKey(key, sceneKey)) {
        sceneBind = [group(pipes.scene, 0, [[0, buf(frame.uniforms)], [7, pools.sky.sampler]]), group(pipes.scene, 1, []),
          group(pipes.scene, 2, []), group(pipes.scene, 3, [[0, buf(params)], [5, integrated.view], [6, depth]])];
        sceneKey = key;
      }
      const rp = encoder.beginRenderPass({label: 'vt:fog:scene', colorAttachments: [frame.attach('hdr')]});
      rp.setPipeline(pipes.scene);
      setGroups(rp, sceneBind);
      rp.draw(3);
      rp.end();
      frame.stats.calls++;
      return true;
    },
  };
  if (pools) pools.fog = shared;
  return pass;
}
