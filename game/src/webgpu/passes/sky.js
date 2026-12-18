// Pass "sky" (ARCH1 3.9, 4): Hillaire 2020 atmosphere LUTs (transmittance, multi-scatter, sky-view, aerial)
// and the sky background. Budget: 1.15 (with fog) ms on RTX 4080 Laptop, 0.45 (with fog) ms on RTX 5090.
//
// Startup: transmittance and multi-scatter LUTs (they depend on the air only). Every frame: one compute pass
// that re-renders the sky-view and aerial LUTs only when the sun, moon, camera altitude or night state moved
// past a threshold (often empty), then one fullscreen draw of the dome into HDR (sun disk, moon, stars).
// The dome runs before opaque, so it clears HDR and later passes draw over it; it needs no depth test.
// ctx.pools.sky shares the LUT views and the clamp sampler for group 0 bindings 7-10 of lit pipelines.

const TEXTURE = {COPY_DST: 0x2, TEXTURE_BINDING: 0x4, STORAGE_BINDING: 0x8};
const BUFFER = {UNIFORM: 0x40, COPY_DST: 0x8};

// Illuminance of the sun at the top of the atmosphere, in the units of the sky radiance (sky.wgsl).
export const SKY_SUN_E = 4.0;
// Warm urban skyglow at full strength: sodium and 3000 K LED light scattered back over Vilnius.
export const SKY_GLOW_RGB = Object.freeze([0.020, 0.017, 0.015]);
export const VILNIUS_LATITUDE = 54.687;
// Moon when the scene has no 'Moon' light: south-south-east, 36 degrees up.
export const DEFAULT_MOON = Object.freeze({azimuth: 160, elevation: 36});
export const SKY_PARAMS_BYTES = 128;
// Refresh thresholds of the sky-view and aerial LUTs.
export const REFRESH = Object.freeze({angleDeg: 0.1, altitudeKm: 0.02, altitudeRel: 0.03, fade: 0.02});

const RAD = Math.PI / 180;
const smoothstep = (a, b, x) => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};
const normalize = (v) => {
  const l = Math.hypot(...v) || 1;
  return v.map((x) => x / l);
};
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Direction towards a body at azimuth (degrees clockwise from north, north = -z) and elevation. */
export function directionFrom(azimuthDeg, elevationDeg) {
  const a = azimuthDeg * RAD, e = elevationDeg * RAD;
  return [Math.cos(e) * Math.sin(a), Math.sin(e), -Math.cos(e) * Math.cos(a)];
}

/** Camera altitude in km above the planet surface; sky-sample.wgsl writes the same formula inline. */
export const skyAltitudeKm = (cameraY) => Math.max(cameraY, 0) / 1000 + 0.15;

/**
 * Azimuth reference of the aerial LUT: the horizontal part of the frame sun (frame.sunDir.xz), or +x when it
 * has none. sky-sample.wgsl derives the same vector from frame.sunDir, so both must agree.
 */
export function aerialReference(frameSunDir) {
  const x = frameSunDir?.[0] ?? 0, z = frameSunDir?.[2] ?? 0;
  const len2 = x * x + z * z;
  return len2 > 1e-8 ? [x / Math.sqrt(len2), z / Math.sqrt(len2)] : [1, 0];
}

const skySceneCache = new WeakMap();

function findChildOrScene(three, name) {
  const ch = three.children;
  if (ch) {
    for (let i = 0; i < ch.length; i++) if (ch[i]?.name === name) return ch[i];
  }
  return three.getObjectByName?.(name) ?? null;
}

function cachedSkyObjects(three) {
  if (!three) return {dome: null, moon: null};
  const childCount = three.children?.length ?? -1;
  let entry = skySceneCache.get(three);
  const domeDetached = entry?.dome && entry.dome.parent === null;
  const moonDetached = entry?.moon && entry.moon.parent === null;
  if (!entry || entry.childCount !== childCount || domeDetached || moonDetached) {
    // When three has no children array (synthetic test stub with custom getObjectByName), skip caching so stub changes show up.
    if (childCount < 0) {
      return {
        dome: three.getObjectByName?.('Sky dome') ?? null,
        moon: three.getObjectByName?.('Moon') ?? null,
      };
    }
    entry = {
      childCount,
      dome: findChildOrScene(three, 'Sky dome'),
      moon: findChildOrScene(three, 'Moon'),
    };
    skySceneCache.set(three, entry);
  }
  return entry;
}

/**
 * The sun, moon and frame-sun directions of the scene. The DirectionalLight goes off below the horizon, so the
 * true sun comes from the Tyaicoon sky dome's sunDirection uniform first.
 */
export function skySources(scene = {}, last = null) {
  const three = scene.three;
  const {dome: domeObj, moon: moonLight} = cachedSkyObjects(three);
  const dome = domeObj?.material?.uniforms?.sunDirection?.value;
  let sun = null;
  if (dome && Math.hypot(dome.x, dome.y, dome.z) > 1e-6) sun = normalize([dome.x, dome.y, dome.z]);
  else if (scene.sun?.dir) sun = normalize(scene.sun.dir);
  else sun = last?.sun ?? directionFrom(180, 30);
  let moon = null;
  if (moonLight?.isDirectionalLight) {
    const p = moonLight.position, t = moonLight.target?.position ?? {x: 0, y: 0, z: 0};
    const d = [p.x - t.x, p.y - t.y, p.z - t.z];
    if (Math.hypot(...d) > 1e-6) moon = normalize(d);
  }
  return {sun, moon: moon ?? directionFrom(DEFAULT_MOON.azimuth, DEFAULT_MOON.elevation), frameSun: scene.sun?.dir ?? null};
}

/**
 * State the LUTs depend on. sources: skySources(). cameraY: world metres.
 */
export function skyState({sun, moon, frameSun}, cameraY) {
  const el = Math.asin(Math.min(Math.max(sun[1], -1), 1)) / RAD;
  return {
    sun, moon,
    sunE: SKY_SUN_E,
    moonE: 0.07 * (1 - smoothstep(-4, 6, el)),
    altitudeKm: skyAltitudeKm(cameraY),
    night: 1 - smoothstep(-6, 2, el),
    glow: 1 - smoothstep(-5, 1, el),
    stars: 1 - smoothstep(-4, 4, el),
    refDir: aerialReference(frameSun),
  };
}

/** True when the sky-view and aerial LUTs no longer match `next` (always true without `prev`). */
export function needsRefresh(prev, next) {
  if (!prev) return true;
  const cosLimit = Math.cos(REFRESH.angleDeg * RAD);
  if (dot(prev.sun, next.sun) < cosLimit || dot(prev.moon, next.moon) < cosLimit) return true;
  const dAlt = Math.abs(prev.altitudeKm - next.altitudeKm);
  if (dAlt > Math.max(REFRESH.altitudeKm, REFRESH.altitudeRel * prev.altitudeKm)) return true;
  for (const key of ['night', 'glow', 'stars', 'moonE']) {
    if (Math.abs(prev[key] - next[key]) > REFRESH.fade) return true;
  }
  const [a, b] = [prev.refDir, next.refDir];
  return a[0] * b[0] + a[1] * b[1] < cosLimit;
}

/**
 * World -> celestial rotation rows for the starfield: the pole at Vilnius latitude, longitude locked to the
 * sun's hour angle so the stars turn with the time of day.
 */
export function starBasis(sun, latitudeDeg = VILNIUS_LATITUDE) {
  const lat = latitudeDeg * RAD;
  const pole = [0, Math.sin(lat), -Math.cos(lat)];
  const s = dot(sun, pole);
  let e1 = [sun[0] - pole[0] * s, sun[1] - pole[1] * s, sun[2] - pole[2] * s];
  if (Math.hypot(...e1) < 1e-6) e1 = [1, 0, 0];
  e1 = normalize(e1);
  return [e1, cross(pole, e1), pole];
}

/** Pack the SkyParams uniform (sky.wgsl struct SkyParams, 128 B). */
export function packSkyParams(state, seconds = 0, out = new Float32Array(SKY_PARAMS_BYTES / 4)) {
  const [e1, e2, pole] = starBasis(state.sun);
  out.set([...state.sun, state.sunE], 0);
  out.set([...state.moon, state.moonE], 4);
  out.set([state.altitudeKm, state.night, state.glow, state.stars], 8);
  out.set([...SKY_GLOW_RGB, seconds % 3600], 12);
  out.set([state.refDir[0], state.refDir[1], 0, 0], 16);
  out.set([...e1, 0], 20);
  out.set([...e2, 0], 24);
  out.set([...pole, 0], 28);
  return out;
}

export function createPass(ctx) {
  const device = ctx?.device;
  // No compute (test fakes, very old adapters): the sky stays off and the present fallback clears to sky blue.
  if (typeof device?.createComputePipeline !== 'function' || !ctx.shaders) return null;
  return build(ctx);
}

async function build(ctx) {
  const {device, shaders, scene, pools} = ctx;
  const {TEXTURES} = ctx.contract;
  await shaders.load(['sky']);
  const module = shaders.createModule(device, 'vt:sky', shaders.compose({name: 'sky'}, {include: ['common']}));

  const texture = (label, spec) => device.createTexture({
    label, size: spec.size, format: spec.format, dimension: spec.dimension ?? '2d',
    usage: TEXTURE.STORAGE_BINDING | TEXTURE.TEXTURE_BINDING,
  });
  const luts = {
    transmittance: texture('vt:sky:transmittance', TEXTURES.transmittanceLut),
    multi: texture('vt:sky:multi', {size: [32, 32], format: 'rgba16float'}),
    skyView: texture('vt:sky:sky-view', TEXTURES.skyViewLut),
    aerial: texture('vt:sky:aerial', TEXTURES.aerialLut),
  };
  const views = Object.fromEntries(Object.entries(luts).map(([k, t]) => [k, t.createView()]));
  const sampler = device.createSampler({label: 'vt:sky:clamp', magFilter: 'linear', minFilter: 'linear',
    addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge'});
  const params = device.createBuffer({label: 'vt:sky:params', size: SKY_PARAMS_BYTES, usage: BUFFER.UNIFORM | BUFFER.COPY_DST});
  const paramData = new Float32Array(SKY_PARAMS_BYTES / 4);

  const compute = (entryPoint) => device.createComputePipeline({label: `vt:sky:${entryPoint}`, layout: 'auto',
    compute: {module, entryPoint}});
  const pipes = {
    transmittance: compute('transmittanceMain'),
    multi: compute('multiMain'),
    skyView: compute('skyViewMain'),
    aerial: compute('aerialMain'),
    dome: device.createRenderPipeline({label: 'vt:sky:dome', layout: 'auto',
      vertex: {module, entryPoint: 'domeVs'},
      fragment: {module, entryPoint: 'domeFs', targets: [{format: 'rgba16float'}]},
      primitive: {topology: 'triangle-list'}}),
  };

  // Auto layouts hold only the bindings each entry point uses; groups 1 and 2 are empty but must be set.
  const group = (pipe, index, entries) => device.createBindGroup({label: `vt:sky:${index}`,
    layout: pipe.getBindGroupLayout(index), entries: entries.map(([binding, resource]) => ({binding, resource}))});
  const lutGroup0 = (pipe) => group(pipe, 0, [[7, sampler], [8, views.transmittance]]);
  const groups = (pipe, g0, g3) => [g0, group(pipe, 1, []), group(pipe, 2, []), group(pipe, 3, g3)];
  const bind = {
    transmittance: groups(pipes.transmittance, group(pipes.transmittance, 0, []), [[1, views.transmittance]]),
    multi: groups(pipes.multi, lutGroup0(pipes.multi), [[2, views.multi]]),
    skyView: groups(pipes.skyView, lutGroup0(pipes.skyView), [[0, {buffer: params}], [3, views.skyView], [5, views.multi]]),
    aerial: groups(pipes.aerial, lutGroup0(pipes.aerial), [[0, {buffer: params}], [4, views.aerial], [5, views.multi]]),
    dome: null,   // group 0 needs the engine's frame uniform buffer: built on the first frame
  };
  const setGroups = (pass, list) => list.forEach((g, i) => pass.setBindGroup(i, g));

  pools.sky = {transmittance: views.transmittance, skyView: views.skyView, aerial: views.aerial, sampler};

  let startup = true;
  let built = null;        // state the sky-view and aerial LUTs hold
  let current = null;      // state this frame
  let refresh = false;
  let lastSources = null;

  return {
    name: 'sky',
    budgetMs: {laptop: 1.15, rtx5090: 0.45},
    resize() {},

    prepare(frame) {
      lastSources = skySources(frame.scene ?? scene, lastSources);
      const cam = frame.camera;
      const cameraY = cam ? cam.cameraWorldHi[1] + cam.cameraWorldLo[1] : 0;
      current = skyState(lastSources, cameraY);
      refresh = needsRefresh(built, current);
      device.queue.writeBuffer(params, 0, packSkyParams(current, frame.time ?? 0, paramData));
    },

    encode(encoder, frame) {
      // Always one compute pass, so the profiler names stay stable: "sky" = LUTs, "sky/2" = dome.
      const cp = encoder.beginComputePass({label: 'vt:sky:luts'});
      if (startup) {
        cp.setPipeline(pipes.transmittance);
        setGroups(cp, bind.transmittance);
        cp.dispatchWorkgroups(32, 8);
        cp.setPipeline(pipes.multi);
        setGroups(cp, bind.multi);
        cp.dispatchWorkgroups(32, 32);
        startup = false;
      }
      if (refresh) {
        cp.setPipeline(pipes.skyView);
        setGroups(cp, bind.skyView);
        cp.dispatchWorkgroups(24, 27);
        cp.setPipeline(pipes.aerial);
        setGroups(cp, bind.aerial);
        cp.dispatchWorkgroups(4, 4);
        built = current;
        refresh = false;
      }
      cp.end();

      if (!bind.dome || bind.dome.uniforms !== frame.uniforms) {
        const list = groups(pipes.dome, group(pipes.dome, 0, [[0, {buffer: frame.uniforms}], [7, sampler],
          [8, views.transmittance], [9, views.skyView]]), [[0, {buffer: params}]]);
        bind.dome = Object.assign(list, {uniforms: frame.uniforms});
      }
      const rp = encoder.beginRenderPass({label: 'vt:sky:dome', colorAttachments: [frame.attach('hdr')]});
      rp.setPipeline(pipes.dome);
      setGroups(rp, bind.dome);
      rp.draw(3);
      rp.end();
      frame.stats.calls++;
    },

    dispose() {
      for (const t of Object.values(luts)) t.destroy();
      params.destroy();
      if (pools.sky?.skyView === views.skyView) delete pools.sky;
    },
  };
}
