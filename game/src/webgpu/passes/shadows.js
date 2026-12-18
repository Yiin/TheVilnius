// Pass "shadows" (ARCH1 3.9, 4 row 3): cascaded sun shadows into targets.shadowCascades (3 x 2048², reverse-Z
// depth32float), with cached static casters.
// Budget: 2.20 ms on RTX 4080 Laptop, 0.85 ms on RTX 5090.
//
// Cascades. The view depth range [SHADOW.near, SHADOW.far] (scaled by 2 or 4 for a high camera) splits with the
// practical log/linear blend. Each cascade's orthographic box fits the bounding sphere of its depth slice, so
// its size never changes with camera rotation, plus a slack margin. The box centre is snapped to the cascade's
// texel grid in absolute (float64) light space, so a world point always lands on the same texel and shadows do
// not shimmer while the camera pans or orbits. Matrices are rebuilt every frame camera-relative, like the eye
// view, and the Cascades uniform (common.wgsl, 224 B) carries them with the splits and texel sizes.
//
// Static cache. A cascade's static casters re-render only when
//   - the camera's slice sphere leaves the box core (the slack), or the range or field of view changed: now;
//   - the sun moved more than SHADOW.sunStepDeg: queued;
//   - geometry residency changed (pools.geometry resident count): queued.
// Queued cascades render one per frame, oldest first, nearest on ties, and a request waiting maxLagFrames
// renders alongside. A deferred cascade keeps its old map and its old placement, so it stays consistent.
// With a still camera and sun, the pass encodes nothing.
//
// Casters. Every pass with encodeShadow(pass, cascade, viewProj, info) is a caster (frame.casters). Passes
// with `shadowDynamic: true` (transit, wind-blown foliage) redraw every frame into cascades 0-1 on top of a
// copy of the static cache; the far cascade never re-renders for them. info = {cascade, cull: {planes, sphere} (cascadeCull), mode: 'static' |
// 'dynamic', viewProj, pipelines: {vt36, vm16}, sunDir, texel}. The pass has already set groups 0, 2, 3; the
// caster sets one of the pipelines, group 1 (contract scene layout) and its buffers (see shaders/shadow.wgsl).
//
// Lit passes read frame.shadows = {view, sampler, uniforms, active} in their prepare() (this pass prepares
// first) for group 2 bindings 0-2. At night (sun elevation <= 0) the splits are 0, sunShadow() returns 1 and
// nothing is encoded.

import {BIND_GROUP_LAYOUTS, STRUCTS, VM16_LAYOUT, VT36_LAYOUT} from '../engine/contract.js';
import {SHADOW_CASCADE_SIZE, TEXTURE_USAGE} from '../engine/targets.js';
import {track, untrack} from '../engine/device.js';

const BUF = {COPY_DST: 0x8, UNIFORM: 0x40};
const STAGE = {VERTEX: 1, FRAGMENT: 2};

export const CASCADE_COUNT = 3;
export const CASCADES_BYTES = STRUCTS.Cascades.size;
export const CASTER_PARAMS_BYTES = 96;
const CASTER_STRIDE = 256;   // minUniformBufferOffsetAlignment
const VRAM_LABEL = 'shadows/cache';

export const SHADOW = Object.freeze({
  size: SHADOW_CASCADE_SIZE,
  near: 2,                  // metres: start of the split range
  far: 950,                 // metres: end of cascade 2 at the base range (tighter box = sharper + ~55% fewer casters)
  lambda: 0.72,             // practical split blend -> about 100 / 265 / 950 m
  blend: 0.1,               // share of each cascade cross-faded into the next (shadow-sample.wgsl band)
  slack: [0.18, 0.28, 0.35], // box half-extent beyond the slice sphere, absorbs pan/dolly/orbit motion
  altitudeStep: 350,        // camera height (m) per doubling of the range, up to maxRangeScale
  maxRangeScale: 4,
  sunStepDeg: 0.25,         // sun movement that re-renders a cascade
  casterReach: 450,         // metres towards the sun that casters are kept from (covers Vilnius hills/towers at low sun)
  maxLagFrames: 2,
  dynamicCascades: 2,       // cascades that dynamic casters draw into
  sunIlluminanceMin: 0.005, // skip all shadow work at night (0.000 ms)
  normalInsetTexels: 0.5,   // caster inset along its normal at grazing sun (shadow.wgsl)
  casterPushMetres: 0.02,   // caster push away from the sun (shadow.wgsl)
});

// --- pure cascade math -----------------------------------------------------------------------------------------

/** Far split distance of each cascade: lambda * log + (1 - lambda) * uniform. Strictly increasing. */
export function practicalSplits(near, far, count = CASCADE_COUNT, lambda = SHADOW.lambda) {
  return Array.from({length: count}, (_, i) => {
    const t = (i + 1) / count;
    return lambda * near * (far / near) ** t + (1 - lambda) * (near + (far - near) * t);
  });
}

/** Range multiplier for a camera height: 1, 2 or 4, stepped so small height changes keep the cascades. */
export function rangeScale(height, {altitudeStep, maxRangeScale} = SHADOW) {
  const steps = Math.ceil(Math.log2(Math.max(1, height / altitudeStep)));
  return Math.min(maxRangeScale, 2 ** Math.max(0, steps));
}

/** Minimal sphere around a symmetric frustum slice [n, f]; k = tan of the half-diagonal angle. */
export function sliceSphere(k, n, f) {
  const centre = (f + n) * (1 + k * k) / 2;
  if (centre >= f) return {centre: f, radius: f * k};
  return {centre, radius: Math.hypot(f - centre, f * k)};
}

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const normalize = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** Light basis: w towards the sun, u and v span the shadow map. */
export function lightBasis(dir) {
  const w = normalize(dir);
  const u = Math.abs(w[1]) > 0.999 ? [1, 0, 0] : normalize(cross([0, 1, 0], w));
  return {u, v: cross(w, u), w};
}

/** Angle in degrees between two directions. */
export function angleDeg(a, b) {
  return Math.acos(Math.min(1, Math.max(-1, dot(normalize(a), normalize(b))))) * 180 / Math.PI;
}

/** The slice sphere of cascade i in world space: {centre: [x, y, z] float64, radius (whole metres)}. */
export function cascadeSphere(camera, n, f) {
  const ty = Math.tan(camera.fovY / 2), tx = ty * camera.aspect;
  const s = sliceSphere(Math.hypot(tx, ty), n, f);
  const p = camera.position, d = camera.forward;
  // Whole metres: the box and texel size stay bit-identical while fov and aspect stay put.
  return {centre: [p[0] + d[0] * s.centre, p[1] + d[1] * s.centre, p[2] + d[2] * s.centre], radius: Math.ceil(s.radius)};
}

/** Texel-snapped placement of a cascade box around a sphere, in absolute light space (float64). */
export function placeCascade(sphere, basis, {slack, size = SHADOW.size, reach = SHADOW.casterReach}) {
  const half = sphere.radius * (1 + slack);
  const texel = 2 * half / size;
  const snap = (x) => Math.round(x / texel) * texel;
  const w = dot(sphere.centre, basis.w);
  return {basis, radius: sphere.radius, half, texel, u: snap(dot(sphere.centre, basis.u)), v: snap(dot(sphere.centre, basis.v)),
    wMin: w - half, wMax: w + half + reach};
}

/** True while the sphere stays inside the placed box (its slack absorbs camera motion). */
export function sphereInside(p, sphere) {
  const core = p.half - sphere.radius;
  const c = sphere.centre, b = p.basis;
  const w = dot(c, b.w);
  return Math.abs(dot(c, b.u) - p.u) <= core && Math.abs(dot(c, b.v) - p.v) <= core &&
    w - sphere.radius >= p.wMin && w + sphere.radius <= p.wMin + 2 * p.half;
}

/**
 * Camera-relative view-projection of a placement (column-major, like WGSL mat4x4): x, y in [-1, 1] across the
 * box, z = reverse-Z depth in [0, 1] with 1 nearest the sun. The offsets are float64 differences rounded once.
 */
export function cascadeMatrix(p, cameraPosition, out = new Float32Array(16)) {
  const {u, v, w} = p.basis;
  const h = p.half, range = p.wMax - p.wMin;
  out.set([
    u[0] / h, v[0] / h, w[0] / range, 0,
    u[1] / h, v[1] / h, w[1] / range, 0,
    u[2] / h, v[2] / h, w[2] / range, 0,
    (dot(cameraPosition, u) - p.u) / h, (dot(cameraPosition, v) - p.v) / h, (dot(cameraPosition, w) - p.wMin) / range, 1,
  ]);
  return out;
}

/** Shadow-map texel coordinate (float) of a camera-relative point under a cascade matrix. */
export function texelOf(m, rel, size = SHADOW.size) {
  const x = m[0] * rel[0] + m[4] * rel[1] + m[8] * rel[2] + m[12];
  const y = m[1] * rel[0] + m[5] * rel[1] + m[9] * rel[2] + m[13];
  const z = m[2] * rel[0] + m[6] * rel[1] + m[10] * rel[2] + m[14];
  return [(x * 0.5 + 0.5) * size, (0.5 - y * 0.5) * size, z];
}

/**
 * Culling data of a cascade for casters (opaque.js culls its shadow draws with it). Everything is camera-relative
 * like the caster matrix. planes: 6 x [nx, ny, nz, d], unit normals pointing into the box, a point p is inside
 * when dot(n, p) + d >= 0 for all six (left, right, bottom, top, sun-far, sun-near). sphere: [x, y, z, radius]
 * bounding the whole box, the cheap first test. `m` is the cascade's column-major matrix from cascadeMatrix().
 */
export function cascadeCull(p, m, cameraPosition) {
  const row = (r) => [m[r], m[4 + r], m[8 + r], m[12 + r]];
  const [r0, r1, r2, r3] = [row(0), row(1), row(2), row(3)];
  const add = (a, b, k) => a.map((x, i) => x + k * b[i]);
  const planes = [add(r3, r0, 1), add(r3, r0, -1), add(r3, r1, 1), add(r3, r1, -1), add(r3, r2, -1), r2].map((q) => {
    const len = Math.hypot(q[0], q[1], q[2]) || 1;
    return q.map((x) => x / len);
  });
  const {u, v, w} = p.basis;
  const mid = (p.wMin + p.wMax) / 2;
  const centre = [0, 1, 2].map((k) => p.u * u[k] + p.v * v[k] + mid * w[k] - cameraPosition[k]);
  return {planes, sphere: [...centre, Math.hypot(p.half * Math.SQRT2, (p.wMax - p.wMin) / 2)]};
}

/** Pack the Cascades uniform (common.wgsl, 224 B): 3 viewProj, splits (w 0), texelSize (w 0). */
export function packCascades({matrices = [], splits = [0, 0, 0], texels = [0, 0, 0]} = {}, out = new ArrayBuffer(CASCADES_BYTES)) {
  const f32 = new Float32Array(out);
  f32.fill(0);
  const field = Object.fromEntries(STRUCTS.Cascades.fields.map(([name, offset]) => [name, offset / 4]));
  matrices.forEach((m, i) => f32.set(m, field.viewProj + 16 * i));
  f32.set([...splits, 0], field.splits);
  f32.set([...texels, 0], field.texelSize);
  return out;
}

/** CasterParams (shadow.wgsl, 96 B) for one cascade. */
export function packCasterParams(matrix, placement, out = new ArrayBuffer(CASTER_PARAMS_BYTES)) {
  const f32 = new Float32Array(out);
  f32.set(matrix, 0);
  f32.set([...placement.basis.w, placement.texel * SHADOW.normalInsetTexels], 16);
  f32.set([SHADOW.casterPushMetres, 0, 0, 0], 20);
  return out;
}

const sunUp = (sun, minIlluminance = SHADOW.sunIlluminanceMin) =>
  !!sun && sun.dir?.[1] > 0 && !(sun.illuminance <= minIlluminance);

/**
 * Cascade placement and static-cache scheduling, without the GPU. update({camera, sun, residency, frameIndex})
 * returns {active, render: cascade indices whose static casters render this frame, splits, placements}.
 * camera: engine camera state (position float64, forward, fovY, aspect). sun: {dir towards the sun,
 * illuminance} or null. residency: any value; a change queues every cascade.
 */
export function createShadowSchedule(config = SHADOW) {
  const cascades = Array.from({length: CASCADE_COUNT}, () => ({placement: null, wanted: null}));
  let targetSun = null, basis = null, residency, active = false;
  const minLum = config.sunIlluminanceMin ?? SHADOW.sunIlluminanceMin;

  function want(c, reason, frameIndex) {
    if (!c.wanted) c.wanted = {since: frameIndex, reasons: new Set()};
    c.wanted.reasons.add(reason);
  }

  return {
    cascades,
    get basis() { return basis; },

    update({camera, sun, residency: resident, frameIndex = 0}) {
      if (!sunUp(sun, minLum) || !camera) {
        // Night: forget every placement, so the first sunlit frame renders all three at once.
        for (const c of cascades) { c.placement = null; c.wanted = null; }
        targetSun = null;
        active = false;
        return {active, render: [], splits: [0, 0, 0], placements: cascades.map(() => null)};
      }
      active = true;
      if (!targetSun || angleDeg(sun.dir, targetSun) > config.sunStepDeg) {
        targetSun = normalize(sun.dir);
        basis = lightBasis(targetSun);
      }
      const residencyChanged = resident !== residency;
      residency = resident;

      const scale = rangeScale(camera.position[1], config);
      const splits = practicalSplits(config.near * scale, config.far * scale, CASCADE_COUNT, config.lambda);
      const now = [], spheres = [];
      cascades.forEach((c, i) => {
        const n = i === 0 ? 0 : splits[i - 1] * (1 - config.blend);
        const sphere = spheres[i] = cascadeSphere(camera, n, splits[i]);
        const p = c.placement;
        if (!p || p.radius !== sphere.radius || !sphereInside(p, sphere)) {
          // Cold start and radius changes render immediately; if a cached far cascade slips out of slack on the
          // same frame as a nearer cascade, queue it for the next frame so static work stays amortized.
          if (!p || p.radius !== sphere.radius || i === 0 || now.length === 0) now.push(i);
          else want(c, 'move', frameIndex);
        } else {
          if (p.basis !== basis) want(c, 'sun', frameIndex);
          if (residencyChanged) want(c, 'residency', frameIndex);
        }
      });

      // One queued cascade per frame (oldest, then nearest), plus any that waited maxLagFrames.
      const queued = cascades.map((c, i) => i).filter((i) => cascades[i].wanted && !now.includes(i))
        .sort((a, b) => cascades[a].wanted.since - cascades[b].wanted.since || a - b);
      const render = [...now];
      if (queued.length && !now.length) render.push(queued.shift());
      for (const i of queued) if (frameIndex - cascades[i].wanted.since >= config.maxLagFrames) { render.push(i); break; }

      for (const i of render) {
        cascades[i].placement = placeCascade(spheres[i], basis, {slack: config.slack[i], size: config.size, reach: config.casterReach});
        cascades[i].wanted = null;
      }
      render.sort((a, b) => a - b);
      return {active, render, splits, placements: cascades.map((c) => c.placement)};
    },
  };
}

// --- GPU pass --------------------------------------------------------------------------------------------------

/** null (feature off) without a device that can build explicit layouts, shaders or the cascade target. */
export function createPass(ctx) {
  const device = ctx?.device;
  if (typeof device?.createPipelineLayout !== 'function' || typeof device?.createBindGroupLayout !== 'function' ||
    !ctx.shaders || !ctx.targets?.shadowCascades) return null;
  return build(ctx);
}

async function build(ctx) {
  const {device, profiler, shaders, targets, pools} = ctx;
  await shaders.load(['shadow']);
  const module = shaders.createModule(device, 'vt:shadow', shaders.compose({name: 'shadow'}, {include: ['common']}));

  const empty = device.createBindGroupLayout({label: 'vt:shadows:empty', entries: []});
  const scene = device.createBindGroupLayout(BIND_GROUP_LAYOUTS.scene);
  const casterG3 = device.createBindGroupLayout({label: 'vt:shadows:g3', entries: [
    {binding: 0, visibility: STAGE.VERTEX, buffer: {type: 'uniform'}}]});
  const blitG3 = device.createBindGroupLayout({label: 'vt:shadows:blit', entries: [
    {binding: 1, visibility: STAGE.FRAGMENT, texture: {sampleType: 'depth', viewDimension: '2d'}}]});
  const casterLayout = device.createPipelineLayout({label: 'vt:shadows:caster', bindGroupLayouts: [empty, scene, empty, casterG3]});
  const blitLayout = device.createPipelineLayout({label: 'vt:shadows:blit', bindGroupLayouts: [empty, empty, empty, blitG3]});

  const format = targets.shadowCascades.format;
  // Reverse-Z: keep the depth nearest the sun. The negative slope bias pushes steep casters away from the sun.
  const depthStencil = {format, depthWriteEnabled: true, depthCompare: 'greater', depthBias: 0, depthBiasSlopeScale: -1.0};
  const casterPipeline = (entryPoint, layout) => device.createRenderPipeline({label: `vt:shadows:${entryPoint}`,
    layout: casterLayout, vertex: {module, entryPoint, buffers: [layout]},
    primitive: {topology: 'triangle-list', cullMode: 'none'}, depthStencil});
  const pipelines = Object.freeze({vt36: casterPipeline('shadowVT36', VT36_LAYOUT), vm16: casterPipeline('shadowVM16', VM16_LAYOUT)});
  const blit = device.createRenderPipeline({label: 'vt:shadows:blit', layout: blitLayout,
    vertex: {module, entryPoint: 'shadowBlitVs'}, fragment: {module, entryPoint: 'shadowBlitFs', targets: []},
    primitive: {topology: 'triangle-list'}, depthStencil: {format, depthWriteEnabled: true, depthCompare: 'always'}});

  const uniforms = device.createBuffer({label: 'vt:shadows:cascades', size: CASCADES_BYTES, usage: BUF.UNIFORM | BUF.COPY_DST});
  const params = device.createBuffer({label: 'vt:shadows:caster', size: CASTER_STRIDE * CASCADE_COUNT, usage: BUF.UNIFORM | BUF.COPY_DST});
  const sampler = device.createSampler({label: 'vt:shadows:compare', compare: 'greater-equal',
    magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge'});
  const emptyGroup = device.createBindGroup({label: 'vt:shadows:empty', layout: empty, entries: []});
  const casterGroups = Array.from({length: CASCADE_COUNT}, (_, i) => device.createBindGroup({label: `vt:shadows:g3:${i}`,
    layout: casterG3, entries: [{binding: 0, resource: {buffer: params, offset: i * CASTER_STRIDE, size: CASTER_PARAMS_BYTES}}]}));
  const array = targets.shadowCascades.texture;
  const layers = Array.from({length: CASCADE_COUNT}, (_, i) =>
    array.createView({label: `vt:shadows:layer${i}`, dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1}));

  // Static caches for the cascades dynamic casters draw into.
  const size = SHADOW.size;
  const cacheBytes = size * size * 4;
  const caches = Array.from({length: SHADOW.dynamicCascades}, (_, i) => {
    const texture = device.createTexture({label: `vt:shadows:cache${i}`, size: [size, size], format,
      usage: TEXTURE_USAGE.RENDER_ATTACHMENT | TEXTURE_USAGE.TEXTURE_BINDING});
    const view = texture.createView();
    const group = device.createBindGroup({label: `vt:shadows:blit${i}`, layout: blitG3, entries: [{binding: 1, resource: view}]});
    return {texture, view, group};
  });
  track(VRAM_LABEL, cacheBytes * caches.length);

  const schedule = createShadowSchedule();
  const uniformData = new ArrayBuffer(CASCADES_BYTES);
  const paramData = new ArrayBuffer(CASTER_PARAMS_BYTES);
  const matrices = Array.from({length: CASCADE_COUNT}, () => new Float32Array(16));
  const published = {view: targets.shadowCascades.view, sampler, uniforms, active: false};
  let plan = {active: false, render: []};
  let uploadedInactive = false;
  let staticCasters = [], dynamicCasters = [];

  function depthPass(encoder, label, view) {
    const pass = encoder.beginRenderPass({label, colorAttachments: [],
      depthStencilAttachment: {view, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store'}});
    pass.setBindGroup(0, emptyGroup);
    pass.setBindGroup(2, emptyGroup);
    return pass;
  }

  let lastCameraPosition = [0, 0, 0];
  let domeThree = null, domeSun = null;

  // At night Tyaicoon disables the Sun DirectionalLight and engine.js sunFrom() can fall back to the Moon;
  // check the Sky dome's true sunDirection first (same rule as sky.js and fog.js) so night encodes 0.000 ms.
  function resolveSun(sceneObj) {
    const three = sceneObj?.three;
    if (three && three !== domeThree) {
      domeThree = three;
      domeSun = three.getObjectByName?.('Sky dome')?.material?.uniforms?.sunDirection ?? null;
    }
    const d = three ? domeSun?.value : null;
    if (d && Math.hypot(d.x, d.y, d.z) > 1e-6 && d.y <= 0) return null;
    return sceneObj?.sun ?? null;
  }

  function cast(pass, casters, i, mode) {
    const cameraPosition = lastCameraPosition;
    const p = plan.placements[i];
    const info = {cascade: i, mode, viewProj: matrices[i], pipelines, sunDir: p.basis.w, texel: p.texel,
      cull: cascadeCull(p, matrices[i], cameraPosition)};
    for (const caster of casters) {
      pass.setBindGroup(3, casterGroups[i]);
      caster.encodeShadow(pass, i, matrices[i], info);
    }
  }

  let lastResidencySeen = undefined;
  let lastResidencyFwd = undefined;
  let lastResidencyFrame = -100;

  return {
    name: 'shadows',
    budgetMs: {laptop: 2.20, rtx5090: 0.85},
    pipelines,
    schedule,
    /** Last frame's plan (tests, debug overlay). */
    get plan() { return plan; },

    resize() {},

    prepare(frame) {
      const casters = frame.casters ?? [];
      staticCasters = casters.filter((c) => !c.shadowDynamic);
      dynamicCasters = casters.filter((c) => c.shadowDynamic);
      const rawResidency = pools?.geometry?.stats?.().resident;
      const fi = frame.index ?? 0;
      if (rawResidency !== lastResidencySeen) {
        lastResidencySeen = rawResidency;
        if (lastResidencyFwd === undefined || frame.warmup || fi <= 3 || (fi - lastResidencyFrame) >= 12) {
          lastResidencyFwd = rawResidency;
          lastResidencyFrame = fi;
        }
      } else if (lastResidencyFwd !== lastResidencySeen && (fi - lastResidencyFrame) >= 12) {
        lastResidencyFwd = lastResidencySeen;
        lastResidencyFrame = fi;
      }
      const residency = lastResidencyFwd;
      lastCameraPosition = frame.camera.position;
      plan = schedule.update({camera: frame.camera, sun: resolveSun(frame.scene), residency, frameIndex: frame.index});
      published.active = plan.active;
      frame.shadows = published;
      profiler?.setCounter?.('shadows.static', plan.render.length);
      if (!plan.active) {
        if (!uploadedInactive) device.queue.writeBuffer(uniforms, 0, packCascades({}, uniformData));
        uploadedInactive = true;
        return;
      }
      uploadedInactive = false;
      plan.placements.forEach((p, i) => {
        cascadeMatrix(p, frame.camera.position, matrices[i]);
        device.queue.writeBuffer(params, i * CASTER_STRIDE, packCasterParams(matrices[i], p, paramData));
      });
      device.queue.writeBuffer(uniforms, 0, packCascades({matrices, splits: plan.splits,
        texels: plan.placements.map((p) => p.texel)}, uniformData));
    },

    encode(encoder) {
      if (!plan.active) return;
      for (let i = 0; i < CASCADE_COUNT; i++) {
        const fresh = plan.render.includes(i);
        const cache = caches[i];
        if (fresh) {
          const pass = depthPass(encoder, `vt:shadows:static${i}`, cache ? cache.view : layers[i]);
          cast(pass, staticCasters, i, 'static');
          pass.end();
        }
        if (cache && (fresh || dynamicCasters.length)) {
          const pass = depthPass(encoder, `vt:shadows:layer${i}`, layers[i]);
          pass.setPipeline(blit);
          pass.setBindGroup(1, emptyGroup);
          pass.setBindGroup(3, cache.group);
          pass.draw(3);
          cast(pass, dynamicCasters, i, 'dynamic');
          pass.end();
        }
      }
    },

    dispose() {
      uniforms.destroy?.();
      params.destroy?.();
      for (const c of caches) c.texture.destroy?.();
      untrack(VRAM_LABEL, cacheBytes * caches.length);
    },
  };
}
