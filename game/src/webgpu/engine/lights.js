// Local lights (ARCH1 3.7). Every Vilnius street lamp stays resident on the GPU as one 16-byte Light:
//   pos    : vec3<f32>  world metres relative to a float64 origin (the lamp centroid); passes/clusters.js makes
//                       it camera-relative in the per-frame visible cull
//   packed : u32        bits 0-3 colour class, 4-15 intensity (log), 16-23 range (0.25 m steps), 24-31 LIGHT_FLAG_*
//
// Sources, in buffer order:
//   1. the city's distant lamps (Tyaicoon massing sidecar, 62,795 lamps, int16 decimetres + owner leaf),
//   2. the near street-lighting lamps of loaded tiles (Tyaicoon street_lighting features, one light per head),
//   3. dynamic lights: vehicle headlights and taillights through registerDynamic(id, light).
// Sources 1 and 2 form the static region, re-uploaded only when a source changes. The dynamic region after it is
// rewritten each frame it has lights.
//
// light (registerDynamic and setTileLamps records): {position: [x, y, z] float64 world metres, colorClass 0-15,
// intensity (render units, about candela), range (m), flags LIGHT_FLAG_*}

import {LIGHT_FLAG, WGSL_CONSTANTS} from './contract.js';
import {track, untrack} from './device.js';

const BUFFER_STORAGE = 0x80, BUFFER_COPY_DST = 0x8;
export const LIGHT_STRIDE = 16;
// The cluster sort key keeps 17 bits of the resident index (clusters.wgsl), so the buffer never grows past this.
export const LIGHT_RESIDENT_CAP = 1 << 17;
export const MIN_GPU_LIGHTS = 1 << 16;

// --- Colour temperature classes --------------------------------------------------------------------------------

/** Linear Rec.709 colour of a black body (Kim et al. Planckian locus, 1667-25000 K) with luminance 1. */
export function kelvinToLinear(kelvin) {
  const t = Math.min(25000, Math.max(1667, kelvin));
  const x = t <= 4000
    ? -0.2661239e9 / t ** 3 - 0.2343589e6 / t ** 2 + 0.8776956e3 / t + 0.17991
    : -3.0258469e9 / t ** 3 + 2.1070379e6 / t ** 2 + 0.2226347e3 / t + 0.24039;
  const y = t <= 2222 ? -1.1063814 * x ** 3 - 1.3481102 * x ** 2 + 2.18555832 * x - 0.20219683
    : t <= 4000 ? -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
    : 3.081758 * x ** 3 - 5.8733867 * x ** 2 + 3.75112997 * x - 0.37001483;
  return xyToLinear(x, y);
}

function xyToLinear(x, y) {
  const X = x / y, Z = (1 - x - y) / y;
  const rgb = [3.2404542 * X - 1.5371385 - 0.4985314 * Z, -0.969266 * X + 1.8760108 + 0.041556 * Z,
    0.0556434 * X - 0.2040259 + 1.0572252 * Z].map((v) => Math.max(0, v));
  const lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
  return rgb.map((v) => v / lum);
}

// Vilnius lamp classes. Sodium (HPS) still lights many residential streets, the Old Town has warm LED lanterns,
// arterials carry neutral LED, and landmarks have warm or neutral floodlights aimed up. `aim` is the spot axis
// when LIGHT_FLAG_SPOT is set: -1 down (cut-off street optics), +1 up (architectural uplights), 0 none.
export const COLOR_CLASSES = Object.freeze([
  {name: 'sodium-2000', kelvin: 2000, aim: -1},
  {name: 'sodium-2200', kelvin: 2200, aim: -1},
  {name: 'led-2700', kelvin: 2700, aim: -1},
  {name: 'led-3000', kelvin: 3000, aim: -1},
  {name: 'led-3500', kelvin: 3500, aim: -1},
  {name: 'led-4000', kelvin: 4000, aim: -1},
  {name: 'led-5000', kelvin: 5000, aim: -1},
  {name: 'led-6500', kelvin: 6500, aim: -1},
  {name: 'uplight-3000', kelvin: 3000, aim: 1},
  {name: 'floodlight-4000', kelvin: 4000, aim: 1},
  {name: 'headlight', kelvin: 5500, aim: 0},
  {name: 'taillight', xy: [0.69, 0.3], aim: 0},
  {name: 'lantern-1900', kelvin: 1900, aim: -1},
  {name: 'neutral-13', kelvin: 4000, aim: 0},
  {name: 'neutral-14', kelvin: 4000, aim: 0},
  {name: 'neutral-15', kelvin: 4000, aim: 0},
].map((c) => Object.freeze({...c, rgb: Object.freeze(c.xy ? xyToLinear(...c.xy) : kelvinToLinear(c.kelvin))})));

export const CLASS = Object.freeze(Object.fromEntries(COLOR_CLASSES.map((c, i) => [c.name, i])));
const STREET_CLASSES = [CLASS['lantern-1900'], CLASS['sodium-2000'], CLASS['sodium-2200'], CLASS['led-2700'],
  CLASS['led-3000'], CLASS['led-3500'], CLASS['led-4000'], CLASS['led-5000'], CLASS['led-6500']];

/** Street-lamp class nearest to a colour temperature, compared in mireds (how the eye spaces them). */
export function colorClassForKelvin(kelvin) {
  if (!(kelvin > 0)) return CLASS['led-3000'];
  let best = STREET_CLASSES[0], gap = Infinity;
  for (const c of STREET_CLASSES) {
    const d = Math.abs(1e6 / kelvin - 1e6 / COLOR_CLASSES[c].kelvin);
    if (d < gap) { gap = d; best = c; }
  }
  return best;
}

// --- Packing ---------------------------------------------------------------------------------------------------

// Intensity code 1-4095 is exp2((code - 2048) / 128): 2^-16 to 2^16 in 0.54 % steps. Code 0 is off.
export const INTENSITY_BIAS = 2048, INTENSITY_STEPS = 128;
export const RANGE_STEP_M = 0.25, RANGE_MAX_M = 255 * RANGE_STEP_M;
// Forward headlight cone encoding when LIGHT_FLAG_VEHICLE | LIGHT_FLAG_SPOT are both set:
// 6-bit azimuth yaw (64 headings, 5.625 deg steps) packed into unused bits 28-31 (hi 4), 26 (bit 1), 24 (bit 0),
// with a dipped low-beam pitch (~8.8 deg down onto the road).
export const HEADLIGHT_YAW_BITS = 6;
export const HEADLIGHT_YAW_STEPS = 1 << HEADLIGHT_YAW_BITS;
export const HEADLIGHT_DIP_Y = -0.154;
export const HEADLIGHT_HORIZ = 0.988;

export function encodeSpotYaw(dir) {
  if (!dir) return 0;
  const dx = dir[0] ?? 1, dz = dir[2] ?? 0;
  if (Math.hypot(dx, dz) < 1e-9) return 0;
  const frac = ((Math.atan2(dz, dx) / (2 * Math.PI)) % 1 + 1) % 1;
  return Math.round(frac * HEADLIGHT_YAW_STEPS) & (HEADLIGHT_YAW_STEPS - 1);
}

export function decodeSpotDir(yawCode) {
  const angle = (yawCode & (HEADLIGHT_YAW_STEPS - 1)) * (2 * Math.PI / HEADLIGHT_YAW_STEPS);
  return [Math.cos(angle) * HEADLIGHT_HORIZ, HEADLIGHT_DIP_Y, Math.sin(angle) * HEADLIGHT_HORIZ];
}

export function encodeIntensity(intensity) {
  if (!(intensity > 0)) return 0;
  return Math.min(4095, Math.max(1, Math.round(Math.log2(intensity) * INTENSITY_STEPS + INTENSITY_BIAS)));
}
export const decodeIntensity = (code) => (code ? 2 ** ((code - INTENSITY_BIAS) / INTENSITY_STEPS) : 0);

const VEH_SPOT = (LIGHT_FLAG.VEHICLE | LIGHT_FLAG.SPOT) >>> 0;

/**
 * The Light.packed word. flags are LIGHT_FLAG_* values (already in bits 24-31).
 * For vehicle headlights (`flags & LIGHT_FLAG.VEHICLE` with `dir`), sets LIGHT_FLAG.SPOT and packs the
 * 6-bit forward azimuth into bits 28-31, 26 and 24 (cluster-sample.wgsl / fog.wgsl decode the forward cone).
 */
export function packLight({colorClass = 0, intensity = 0, range = 0, flags = 0, dir = null}) {
  const r = Math.min(255, Math.max(0, Math.round(range / RANGE_STEP_M)));
  let high = (flags & 0xff000000) >>> 0;
  if (dir && (high & LIGHT_FLAG.VEHICLE)) {
    const yaw = encodeSpotYaw(dir);
    high = (VEH_SPOT | ((yaw & 0x3c) << 26) | ((yaw & 0x2) << 25) | ((yaw & 0x1) << 24)) >>> 0;
  }
  return ((colorClass & 0xf) | (encodeIntensity(intensity) << 4) | (r << 16) | high) >>> 0;
}

export function unpackLight(packed) {
  const base = {
    colorClass: packed & 0xf,
    intensity: decodeIntensity((packed >>> 4) & 0xfff),
    range: ((packed >>> 16) & 0xff) * RANGE_STEP_M,
    flags: (packed & 0xff000000) >>> 0,
  };
  if ((packed & VEH_SPOT) === VEH_SPOT) {
    const yaw = ((packed >>> 26) & 0x3c) | ((packed >>> 25) & 0x2) | ((packed >>> 24) & 0x1);
    return {...base, flags: VEH_SPOT, yaw, dir: decodeSpotDir(yaw)};
  }
  return base;
}

// --- Sources ---------------------------------------------------------------------------------------------------

// Render-unit calibration: the city's look (Tyaicoon street-lighting.js) puts about 1.0 of diffuse light under a
// roadway lamp at night. E = I / h^2 at the foot of a pole, so I = LAMP_FOOT_E * h^2 gives every pole that pool.
export const LAMP_FOOT_E = 3.0;
const DISTANT = {height: 8, range: 24};   // the sidecar has no mount height: a typical Vilnius street pole
// Old Town (Cathedral to the Gate of Dawn) in Tyaicoon's scene frame: x east, z south of (25.255 E, 54.7 N).
const OLD_TOWN = {x: 2150, z: 2150, r: 900};

const hash = (x, z) => {
  let h = (Math.imul(Math.round(x * 10) | 0, 0x27d4eb2d) ^ Math.imul(Math.round(z * 10) | 0, 0x165667b1)) >>> 0;
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b) >>> 0;
  return ((h ^ (h >>> 13)) >>> 0) / 4294967296;
};

/** Class of a distant lamp, which carries no colour: warm LED in the Old Town, else a fixed sodium/LED mix. */
export function distantLampClass(x, z) {
  const h = hash(x, z);
  if (Math.hypot(x - OLD_TOWN.x, z - OLD_TOWN.z) < OLD_TOWN.r) return h < 0.6 ? CLASS['led-2700'] : CLASS['led-3000'];
  return h < 0.45 ? CLASS['sodium-2200'] : h < 0.6 ? CLASS['led-3000'] : CLASS['led-4000'];
}

/**
 * Decode Tyaicoon's distant-lamp sidecar (massing index `lamps`, version 1): per lamp int16 x, y, z decimetres and
 * an owner leaf (x = floor(owner / 256), z = owner mod 256 - 128) of leafSize metres. Returns {positions
 * Float64Array (xyz), count}.
 */
export function decodeDistantLamps(buffer, count = buffer.byteLength / 8, {leafSize = 500} = {}) {
  if (!Number.isInteger(count) || buffer.byteLength !== count * 8) throw new Error('Distant lamp data length mismatch');
  const src = new Int16Array(buffer.buffer ?? buffer, buffer.byteOffset ?? 0, count * 4);
  const positions = new Float64Array(count * 3);
  for (let i = 0; i < count; i++) {
    const owner = src[i * 4 + 3], lx = Math.floor(owner / 256), lz = owner - lx * 256 - 128;
    positions[i * 3] = src[i * 4] * 0.1 + lx * leafSize;
    positions[i * 3 + 1] = src[i * 4 + 1] * 0.1;
    positions[i * 3 + 2] = src[i * 4 + 2] * 0.1 + lz * leafSize;
  }
  return {positions, count};
}

/**
 * Lights for Tyaicoon street_lighting features (one per lamp head). project(lonLat) -> [x, z] and
 * elevation(x, z) -> ground y place the pole like street-lighting.js does (deck mounts sit on the ground here).
 */
export function tileLampLights(features, {project, elevation = () => 0}) {
  const out = [];
  for (const f of features ?? []) {
    const p = f.properties ?? {};
    if (p.style === 'unresolved-mount' || !f.geometry) continue;
    const [x, z] = project(f.geometry.coordinates);
    const y = elevation(x, z) + 0.16;
    for (const head of p.heads ?? []) {
      const h = head.mountHeight ?? p.height ?? DISTANT.height;
      const theta = (head.bearing ?? 0) * Math.PI / 180;
      const arm = p.style === 'wall' ? 0.9 : Math.min(2.4, 0.22 * h);
      const street = head.role === 'roadway';
      const flood = p.style === 'floodlight' || head.role === 'facade';
      out.push({
        position: [x + arm * Math.sin(theta), y + h, z - arm * Math.cos(theta)],
        colorClass: flood ? (head.kelvin > 3500 ? CLASS['floodlight-4000'] : CLASS['uplight-3000']) : colorClassForKelvin(head.kelvin),
        intensity: LAMP_FOOT_E * h * h * (street ? 1 : 0.6),
        range: Math.min(RANGE_MAX_M, h * (street ? 3 : 2.4)),
        flags: LIGHT_FLAG.SPOT,
      });
    }
  }
  return out;
}

/**
 * Lamp power: 0 by day, 1 at night. Pass Tyaicoon's sky state `night` through setNight() when it is known. The
 * fallback reads the brightest directional light (engine sunFrom): none, or one as weak as Tyaicoon's moon (0.3),
 * means night; the full sun (2.13) means day.
 */
export function nightFromSun(sun) {
  if (!sun || !(sun.illuminance > 0)) return 1;
  const t = Math.min(1, Math.max(0, (sun.illuminance - 0.35) / (1.2 - 0.35)));
  return 1 - t * t * (3 - 2 * t);
}

// --- Registry --------------------------------------------------------------------------------------------------

export function createLights({capacity = LIGHT_RESIDENT_CAP} = {}) {
  const dynamic = new Map();
  const tiles = new Map();         // key -> light[]
  let distant = null;              // {positions, packed}
  let origin = null;               // float64 [x, y, z]
  let staticCount = 0, staticDirty = true;
  let distantPacked = false, distantDirty = false, distantUploaded = false, tilesDirty = false;
  let data = new ArrayBuffer(0), f32 = new Float32Array(data), u32 = new Uint32Array(data);
  let gpu = null;                  // {device, buffer, capacity}
  let generation = 0;
  let night = null;                // explicit lamp power, or null for nightFromSun
  let camera = null;

  function ensure(n) {
    if (n * 4 <= f32.length) return;
    const next = new ArrayBuffer(Math.max(n, 1024, (f32.length / 4) * 2) * LIGHT_STRIDE);
    new Uint8Array(next).set(new Uint8Array(data));
    data = next; f32 = new Float32Array(data); u32 = new Uint32Array(data);
  }

  function put(i, x, y, z, packed) {
    f32[i * 4] = x - origin[0];
    f32[i * 4 + 1] = y - origin[1];
    f32[i * 4 + 2] = z - origin[2];
    u32[i * 4 + 3] = packed;
  }

  function setOrigin(positions, n) {
    if (origin || !n) return;
    const sum = [0, 0, 0];
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) sum[k] += positions(i, k);
    origin = sum.map((s) => s / n);
  }

  function rebuildStatic() {
    const distN = distant?.count ?? 0;
    let n = distN;
    for (const list of tiles.values()) n += list.length;
    if (n + dynamic.size > capacity) throw new Error(`lights: ${n + dynamic.size} lights exceed the ${capacity} cap`);
    ensure(n + dynamic.size);
    if (distant && !distantPacked) {
      const p = distant.positions;
      for (let k = 0; k < distN; k++) put(k, p[k * 3], p[k * 3 + 1], p[k * 3 + 2], distant.packed[k]);
      distantPacked = true;
    }
    let i = distN;
    for (const list of tiles.values()) {
      for (const l of list) put(i++, l.position[0], l.position[1], l.position[2], packLight(l));
    }
    staticCount = n;
    staticDirty = false;
  }

  function writeDynamic() {
    ensure(staticCount + dynamic.size);
    let i = staticCount;
    for (const l of dynamic.values()) put(i++, l.position[0], l.position[1], l.position[2], packLight(l));
  }

  function anyOrigin(list) {
    if (!origin && list.length) setOrigin((i, k) => list[i].position[k], list.length);
  }

  const self = {
    /** Float64 world origin the resident positions are relative to (null until the first light). */
    get origin() { return origin; },
    get count() { return self.staticCount + dynamic.size; },
    get staticCount() {
      if (staticDirty) rebuildStatic();
      return staticCount;
    },
    get dynamicCount() { return dynamic.size; },
    /** Bumps whenever the GPU buffer is replaced (bind groups must be rebuilt). */
    get generation() { return generation; },
    get camera() { return camera; },
    /** Set by passes/clusters.js: {lights, cells, indices, grid, generation} for group 2 bindings 3-5, or null. */
    clusterBuffers: null,

    /** Tyaicoon's distant-lamp sidecar (ArrayBuffer of count * 8 bytes). Replaces any earlier one. */
    loadDistantLamps(buffer, count, options) {
      const {positions} = decodeDistantLamps(buffer, count, options);
      const n = positions.length / 3;
      setOrigin((i, k) => positions[i * 3 + k], n);
      const packed = new Uint32Array(n);
      for (let i = 0; i < n; i++) {
        packed[i] = packLight({colorClass: distantLampClass(positions[i * 3], positions[i * 3 + 2]),
          intensity: LAMP_FOOT_E * DISTANT.height ** 2, range: DISTANT.range, flags: LIGHT_FLAG.SPOT});
      }
      distant = {positions, packed, count: n};
      distantPacked = false;
      distantDirty = true;
      staticDirty = true;
      return n;
    },

    /** Near lamps of one loaded tile (light records, see tileLampLights). An empty list removes the tile. */
    setTileLamps(key, list) {
      if (list?.length) { anyOrigin(list); tiles.set(key, list); } else tiles.delete(key);
      tilesDirty = true;
      staticDirty = true;
    },
    removeTile(key) {
      const removed = tiles.delete(key);
      if (removed) { tilesDirty = true; staticDirty = true; }
    },

    registerDynamic(id, light) {
      if (!origin) anyOrigin([light]);
      dynamic.set(id, light);
    },
    remove(id) { return dynamic.delete(id); },
    get(id) { return dynamic.get(id) ?? null; },

    /** Lamp power 0-1 from Tyaicoon's sky state; null returns to the directional-light fallback. */
    setNight(value) { night = value == null ? null : Math.min(1, Math.max(0, value)); },
    night(sun) { return night ?? nightFromSun(sun); },

    /** Packed resident data as the GPU sees it (tests, debugging): {f32, u32, count}. */
    snapshot() {
      if (staticDirty) rebuildStatic();
      writeDynamic();
      const n = staticCount + dynamic.size;
      return {f32: f32.subarray(0, n * 4), u32: u32.subarray(0, n * 4), count: n};
    },

    /** Per-frame hook from engine.js: keeps the camera for the light cull. */
    update(cam) { camera = cam; },

    /**
     * Upload what changed and return {buffer, count, generation}. The buffer holds at least MIN_GPU_LIGHTS
     * lights and doubles when the lights outgrow it.
     */
    sync(device) {
      const rebuilt = staticDirty;
      if (rebuilt) rebuildStatic();
      const n = staticCount + dynamic.size;
      if (!gpu || gpu.device !== device || gpu.capacity < n) {
        if (gpu) { gpu.buffer.destroy?.(); untrack('drawlists/lights', gpu.capacity * LIGHT_STRIDE); }
        let cap = gpu && gpu.device === device ? gpu.capacity : MIN_GPU_LIGHTS;
        while (cap < n) cap *= 2;
        cap = Math.min(cap, Math.max(capacity, MIN_GPU_LIGHTS));
        gpu = {device, capacity: cap, buffer: device.createBuffer({label: 'vt:lights:resident',
          size: cap * LIGHT_STRIDE, usage: BUFFER_STORAGE | BUFFER_COPY_DST})};
        track('drawlists/lights', cap * LIGHT_STRIDE);
        generation++;
        distantUploaded = false;
        if (staticCount) {
          device.queue.writeBuffer(gpu.buffer, 0, data, 0, staticCount * LIGHT_STRIDE);
          distantUploaded = true;
          distantDirty = false;
          tilesDirty = false;
        }
      } else if (rebuilt && staticCount) {
        if (!distantUploaded || distantDirty) {
          device.queue.writeBuffer(gpu.buffer, 0, data, 0, staticCount * LIGHT_STRIDE);
          distantUploaded = true;
          distantDirty = false;
          tilesDirty = false;
        } else if (tilesDirty) {
          const distN = distant?.count ?? 0;
          const tileN = staticCount - distN;
          if (tileN > 0) {
            device.queue.writeBuffer(gpu.buffer, distN * LIGHT_STRIDE, data, distN * LIGHT_STRIDE, tileN * LIGHT_STRIDE);
          }
          tilesDirty = false;
        }
      }
      if (dynamic.size) {
        writeDynamic();
        device.queue.writeBuffer(gpu.buffer, staticCount * LIGHT_STRIDE, data, staticCount * LIGHT_STRIDE, dynamic.size * LIGHT_STRIDE);
      }
      return {buffer: gpu.buffer, count: n, generation};
    },

    dispose() {
      dynamic.clear();
      tiles.clear();
      distant = null;
      distantPacked = false;
      distantDirty = false;
      distantUploaded = false;
      tilesDirty = false;
      if (gpu) { gpu.buffer.destroy?.(); untrack('drawlists/lights', gpu.capacity * LIGHT_STRIDE); gpu = null; }
    },
  };
  return self;
}

export const CLUSTER = Object.freeze({tilePx: WGSL_CONSTANTS.CLUSTER_TILE_PX, slices: WGSL_CONSTANTS.CLUSTER_SLICES,
  maxLights: WGSL_CONSTANTS.CLUSTER_MAX_LIGHTS, visibleCap: WGSL_CONSTANTS.VISIBLE_LIGHT_CAP});
