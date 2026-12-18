// Vilnius WebGPU data contract (ARCH1 section 3, bead P2-01).
//
// JS mirror of shaders/common.wgsl. Struct offsets below are written out by
// hand on purpose: tests/webgpu-contract.test.js computes the WGSL layout
// independently and fails on any difference. Change both files only through
// a contract bead. No GPU or browser API is used here, so Node tests import it.

// GPUShaderStage bit values from the WebGPU spec (the global is browser-only).
export const STAGE = Object.freeze({ VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 });
const V = STAGE.VERTEX;
const F = STAGE.FRAGMENT;
const C = STAGE.COMPUTE;

// ---------------------------------------------------------------------------
// Constants. Every `const` in common.wgsl has an entry here with the same name.

export const WGSL_CONSTANTS = Object.freeze({
  VT_FLAG_NIGHT_SURFACE: 0x1,
  VT_FLAG_NIGHT_WASH: 0x2,
  VT_ROOF_CLASS_SHIFT: 2,
  VT_ROOF_CLASS_MASK: 0x7,
  VT_FLAG_ASSUMED: 0x20,
  VT_FLAG_WINDOW_MASK: 0x40,
  VT_FLAG_DOUBLE_SIDED: 0x80,

  VM_OWNER_CODE_MASK: 0x3f,
  VM_OWNER_PROFILE: 0x40,
  VM_OWNER_FLAG: 0x80,
  OWNER_LEAF_COUNT: 1961,

  MATERIAL_SLOT_COUNT: 64,
  SLOT_DEBUG_UNKNOWN: 0,

  LAYER_INDEX_MASK: 0xff,
  LAYER_TIER_1K: 0x100,
  LAYER_UNTEXTURED: 0x200,
  LAYER_PASS_ARRAY: 0x400,

  PROC_NONE: 0,
  PROC_STANDING_SEAM: 1,
  PROC_CURTAIN_WALL: 2,
  PROC_BIRCH_BARK: 3,
  PROC_LANE_PAINT: 4,
  PROC_WATER: 5,
  PROC_LEAVES: 6,
  PROC_TIMBER_PLANKS: 7,
  PROC_CLEARCOAT: 8,
  PROC_SKY_GLASS: 9,
  PROC_PANEL_JOINTS: 10,

  WEATHER_MOSS: 0x1,
  WEATHER_RAIN_STREAK: 0x2,
  WEATHER_SOOT: 0x4,
  WEATHER_WATERLINE: 0x8,
  WEATHER_SNOW: 0x10,
  WEATHER_EDGE_WEAR: 0x20,
  WEATHER_VERDIGRIS: 0x40,

  EMISSIVE_NONE: 0,
  EMISSIVE_WINDOW_MASK: 1,
  EMISSIVE_SIGN: 2,
  EMISSIVE_LAMP_HEAD: 3,

  NO_INSTANCE: 0xffffffff,
  SLOT_OVERRIDE_NONE: 0xffff,

  BIN_VT36_OPAQUE: 0,
  BIN_VM16_MASSING: 1,
  BIN_FOLIAGE: 2,
  BIN_TRANSIT: 3,
  BIN_WATER: 4,
  BIN_LINES: 5,
  BIN_COUNT: 6,

  FRAME_FLAG_DEBUG_VIEW_MASK: 0xff,
  FRAME_FLAG_PROCEDURAL_ONLY: 0x100,

  LIGHT_FLAG_SHADOW: 0x01000000,
  LIGHT_FLAG_SPOT: 0x02000000,
  LIGHT_FLAG_WINDOW: 0x04000000,
  LIGHT_FLAG_VEHICLE: 0x08000000,

  CLUSTER_TILE_PX: 32,
  CLUSTER_SLICES: 24,
  CLUSTER_MAX_LIGHTS: 64,
  VISIBLE_LIGHT_CAP: 16384,

  SHADOW_CASCADE_COUNT: 3,
  CROWN_CHUNK_METRES: 2000,
});

function group(prefix) {
  const out = {};
  for (const [k, v] of Object.entries(WGSL_CONSTANTS)) {
    if (k.startsWith(prefix)) out[k.slice(prefix.length)] = v;
  }
  return Object.freeze(out);
}

export const BIN = group('BIN_');
export const PROC = group('PROC_');
export const WEATHER = group('WEATHER_');
export const EMISSIVE = group('EMISSIVE_');
export const LAYER = group('LAYER_');
export const VT_FLAG = group('VT_FLAG_');
export const LIGHT_FLAG = group('LIGHT_FLAG_');

export const DEPTH = Object.freeze({ format: 'depth32float', clearValue: 0, compare: 'greater' });
export const INDEX_FORMAT = 'uint32';
export const BANK_MAX_BYTES = 256 * 1024 * 1024; // use min(device.limits.maxBufferSize, this)

// ---------------------------------------------------------------------------
// Vertex formats

export const VERTEX_FORMAT_BYTES = Object.freeze({
  float32x2: 8, float32x3: 12, snorm16x2: 4, uint16x2: 4, unorm8x4: 4, uint32: 4, sint16x4: 8,
});

export const VT36_LAYOUT = Object.freeze({
  arrayStride: 36,
  stepMode: 'vertex',
  attributes: Object.freeze([
    { shaderLocation: 0, offset: 0, format: 'float32x3' },  // position
    { shaderLocation: 1, offset: 12, format: 'snorm16x2' }, // normalOct
    { shaderLocation: 2, offset: 16, format: 'float32x2' }, // uv
    { shaderLocation: 3, offset: 24, format: 'uint16x2' },  // slotFlags
    { shaderLocation: 4, offset: 28, format: 'unorm8x4' },  // tintAo
    { shaderLocation: 5, offset: 32, format: 'uint32' },    // featureKey
  ]),
});

export const VM16_LAYOUT = Object.freeze({
  arrayStride: 16,
  stepMode: 'vertex',
  attributes: Object.freeze([
    { shaderLocation: 0, offset: 0, format: 'sint16x4' },  // position
    { shaderLocation: 1, offset: 8, format: 'unorm8x4' },  // colorOwner
    { shaderLocation: 2, offset: 12, format: 'uint16x2' }, // slotFlags
  ]),
});

// ---------------------------------------------------------------------------
// Struct layouts. fields: [name, offset, size]. Host-shareable layout rules.

export const STRUCTS = Object.freeze({
  Instance: { size: 64, align: 16, fields: [
    ['transform', 0, 48], ['originIndex', 48, 4], ['featureKey', 52, 4],
    ['slotFlags', 56, 4], ['color', 60, 4],
  ] },
  MaterialSlot: { size: 32, align: 4, fields: [
    ['layer', 0, 4], ['procedural', 4, 4], ['tileMetres', 8, 4], ['roughness', 12, 4],
    ['weathering', 16, 4], ['emissive', 20, 4], ['tintMix', 24, 4], ['pad', 28, 4],
  ] },
  DrawRecord: { size: 64, align: 16, fields: [
    ['sphere', 0, 16], ['originIndex', 16, 4], ['firstIndex', 20, 4], ['indexCount', 24, 4],
    ['baseVertex', 28, 4], ['firstInst', 32, 4], ['instCount', 36, 4], ['bin', 40, 4],
    ['slotFlags', 44, 4], ['featureKey', 48, 4], ['lodError', 52, 4], ['prevOrigin', 56, 4],
    ['posScale', 60, 4],
  ] },
  DrawIndexedIndirectArgs: { size: 20, align: 4, fields: [
    ['indexCount', 0, 4], ['instanceCount', 4, 4], ['firstIndex', 8, 4],
    ['baseVertex', 12, 4], ['firstInstance', 16, 4],
  ] },
  Frame: { size: 512, align: 16, fields: [
    ['viewProj', 0, 64], ['viewProjNoJitter', 64, 64], ['prevViewProj', 128, 64],
    ['invViewProj', 192, 64], ['cameraWorldHi', 256, 16], ['cameraWorldLo', 272, 16],
    ['jitter', 288, 16], ['sunDir', 304, 16], ['sunColor', 320, 16], ['screen', 336, 16],
    ['time', 352, 16], ['city', 368, 16], ['clusters', 384, 16], ['clusterZ', 400, 16],
    ['frameIndex', 416, 4], ['flags', 420, 4], ['pad0', 424, 4], ['pad1', 428, 4],
    ['reserved', 432, 80],
  ] },
  Light: { size: 16, align: 16, fields: [['pos', 0, 12], ['packed', 12, 4]] },
  ClusterCell: { size: 8, align: 4, fields: [['offset', 0, 4], ['count', 4, 4]] },
  Cascades: { size: 224, align: 16, fields: [
    ['viewProj', 0, 192], ['splits', 192, 16], ['texelSize', 208, 16],
  ] },
  CrownRecord: { size: 16, align: 4, fields: [
    ['xz', 0, 4], ['yHeightRadius', 4, 4], ['speciesConditionSeed', 8, 4], ['flagsReserved', 12, 4],
  ] },
});

export const FRAME_BYTES = STRUCTS.Frame.size;
export const DRAW_RECORD_BYTES = STRUCTS.DrawRecord.size;
export const INSTANCE_BYTES = STRUCTS.Instance.size;
export const INDIRECT_ARGS_BYTES = STRUCTS.DrawIndexedIndirectArgs.size;
export const LIGHT_BYTES = STRUCTS.Light.size;
export const MATERIAL_SLOT_BYTES = STRUCTS.MaterialSlot.size;
export const MATERIAL_TABLE_BYTES = MATERIAL_SLOT_BYTES * WGSL_CONSTANTS.MATERIAL_SLOT_COUNT;
export const ORIGIN_BYTES = 32; // two vec4<f32> per origin: current, previous

// Byte fields packed inside CrownRecord (little-endian): [name, byteOffset, bytes].
export const CROWN_FIELDS = Object.freeze([
  ['x', 0, 2], ['z', 2, 2], ['y', 4, 2], ['height', 6, 1], ['radius', 7, 1],
  ['species', 8, 1], ['condition', 9, 1], ['seed', 10, 2], ['flags', 12, 2], ['reserved', 14, 2],
]);
export const CROWN_UNITS = Object.freeze({ xz: 0.1, y: 0.1, height: 0.25, radius: 0.1 });

// ---------------------------------------------------------------------------
// Texture layers and the 64-slot material table

export const SURF2K_LAYERS = Object.freeze([
  'lime plaster', 'weathered plaster', 'clay roof tile', 'Gothic brick', 'precast panel concrete',
  'pebble-dash', 'granite setts', 'granite slab', 'asphalt', 'concrete pavers', 'grass',
  'embankment granite',
]);

export const SURF1K_LAYERS = Object.freeze([
  'yellow plaster', 'red castle brick', 'concrete slab wall', 'copper', 'zinc', 'gravel', 'mud',
  'forest floor', 'pine bark', 'fir bark', 'oak bark', 'linden and maple bark', 'willow bark',
  'cobblestone square', 'damaged asphalt', 'granite wall',
]);

const W = WGSL_CONSTANTS;
const tex2k = (i) => i;
const tex1k = (i) => W.LAYER_TIER_1K | i;
const NONE = W.LAYER_UNTEXTURED;
const PASS = W.LAYER_PASS_ARRAY;
const { MOSS, RAIN_STREAK: STREAK, SOOT, WATERLINE, SNOW, EDGE_WEAR, VERDIGRIS } = WEATHER;

function slot(name, layer, o = {}) {
  return Object.freeze({
    name, layer,
    procedural: o.proc ?? PROC.NONE,
    tileMetres: o.tile ?? 1,
    roughness: o.rough ?? 0,
    weathering: o.weather ?? 0,
    emissive: o.emissive ?? EMISSIVE.NONE,
    tintMix: o.tint ?? 0,
  });
}

const WIN = EMISSIVE.WINDOW_MASK;
const DEFINED_SLOTS = {
  0: slot('debug unknown', NONE, { tint: 0 }), // shader draws slot 0 magenta
  1: slot('Old Town plaster', tex2k(0), { tile: 3, weather: STREAK | SOOT | EDGE_WEAR, emissive: WIN, tint: 1 }),
  2: slot('weathered plaster', tex2k(1), { tile: 3, weather: STREAK | MOSS, emissive: WIN, tint: 1 }),
  3: slot('yellow plaster', tex1k(0), { tile: 3, weather: STREAK, emissive: WIN, tint: 0.5 }),
  4: slot('Gothic brick', tex2k(3), { tile: 1.5, weather: SOOT, emissive: WIN, tint: 0.2 }),
  5: slot('red brick, generic', tex1k(1), { tile: 1.5, weather: SOOT, emissive: WIN, tint: 0.2 }),
  6: slot('precast panel', tex2k(4), { proc: PROC.PANEL_JOINTS, tile: 3, weather: STREAK, emissive: WIN, tint: 0.3 }),
  7: slot('pebble-dash', tex2k(5), { tile: 2, weather: STREAK, emissive: WIN, tint: 0.3 }),
  8: slot('curtain wall', NONE, { proc: PROC.CURTAIN_WALL, tile: 3.6, emissive: WIN, tint: 1 }),
  9: slot('concrete, generic', tex1k(2), { tile: 2, weather: STREAK, emissive: WIN, tint: 0.5 }),
  10: slot('timber', NONE, { proc: PROC.TIMBER_PLANKS, tile: 2, emissive: WIN, tint: 1 }),
  11: slot('metal cladding', tex1k(4), { tile: 2, emissive: WIN, tint: 0.5 }),
  16: slot('clay roof tile', tex2k(2), { tile: 2, weather: MOSS | SNOW, tint: 0.2 }),
  17: slot('copper standing seam', tex1k(3), { proc: PROC.STANDING_SEAM, tile: 2, weather: VERDIGRIS }),
  18: slot('zinc standing seam', tex1k(4), { proc: PROC.STANDING_SEAM, tile: 2 }),
  19: slot('flat bitumen roof', tex2k(8), { tile: 4, weather: SNOW }),
  20: slot('flat concrete roof', tex1k(2), { tile: 2, weather: SNOW | STREAK }),
  24: slot('landmark stone', tex2k(7), { tile: 2, weather: SOOT, emissive: WIN }),
  25: slot('landmark white', tex2k(0), { tile: 3, weather: SOOT, emissive: WIN, tint: 0.3 }),
  26: slot('landmark metal', tex1k(3), { tile: 2, weather: VERDIGRIS }),
  32: slot('asphalt road', tex2k(8), { proc: PROC.LANE_PAINT, tile: 4 }),
  33: slot('granite setts', tex2k(6), { tile: 1.5, weather: MOSS }),
  34: slot('concrete pavers', tex2k(9), { tile: 2, weather: EDGE_WEAR }),
  35: slot('granite slab', tex2k(7), { tile: 2 }),
  36: slot('grass', tex2k(10), { tile: 4, weather: SNOW }),
  37: slot('gravel', tex1k(5), { tile: 2 }),
  38: slot('mud', tex1k(6), { tile: 3 }),
  39: slot('forest floor', tex1k(7), { tile: 4 }),
  40: slot('embankment granite', tex2k(11), { tile: 2, weather: WATERLINE }),
  41: slot('rail ballast', tex1k(5), { tile: 2, tint: 0.3 }),
  42: slot('orthophoto ground', PASS, { tile: 1 }),
  48: slot('river water', NONE, { proc: PROC.WATER, tile: 8 }),
  52: slot('broadleaf leaves', PASS, { proc: PROC.LEAVES, tint: 1 }),
  53: slot('needles', PASS, { proc: PROC.LEAVES, tint: 1 }),
  // Bark base layer is pine (1k:8); the shader adds the species offset 0..4.
  54: slot('bark', tex1k(8), { proc: PROC.BIRCH_BARK, tile: 1 }),
  56: slot('vehicle paint', NONE, { proc: PROC.CLEARCOAT, tint: 1 }),
  57: slot('vehicle glass', NONE, { proc: PROC.SKY_GLASS, tint: 1 }),
  58: slot('vehicle dark parts', NONE, { tint: 1 }),
  60: slot('wire', NONE, { tint: 1 }),
  62: slot('emissive only', NONE, { emissive: EMISSIVE.LAMP_HEAD, tint: 1 }),
  63: slot('unlit', NONE, { tint: 1 }),
};

export const MATERIAL_SLOTS = Object.freeze(
  Array.from({ length: W.MATERIAL_SLOT_COUNT }, (_, i) =>
    DEFINED_SLOTS[i] ?? slot('reserved', NONE)),
);

export const SLOT = Object.freeze(Object.fromEntries(
  MATERIAL_SLOTS.map((s, i) => [s.name, i]).filter(([n]) => n !== 'reserved'),
));

// Packs MATERIAL_SLOTS into the 2048-byte storage buffer for group 0 binding 5.
export function packMaterialTable(slots = MATERIAL_SLOTS) {
  if (slots.length !== W.MATERIAL_SLOT_COUNT) throw new Error(`material table needs ${W.MATERIAL_SLOT_COUNT} slots, got ${slots.length}`);
  const buf = new ArrayBuffer(MATERIAL_TABLE_BYTES);
  const dv = new DataView(buf);
  const off = Object.fromEntries(STRUCTS.MaterialSlot.fields.map(([n, o]) => [n, o]));
  slots.forEach((s, i) => {
    const b = i * MATERIAL_SLOT_BYTES;
    dv.setUint32(b + off.layer, s.layer, true);
    dv.setUint32(b + off.procedural, s.procedural, true);
    dv.setFloat32(b + off.tileMetres, s.tileMetres, true);
    dv.setFloat32(b + off.roughness, s.roughness, true);
    dv.setUint32(b + off.weathering, s.weathering, true);
    dv.setUint32(b + off.emissive, s.emissive, true);
    dv.setFloat32(b + off.tintMix, s.tintMix, true);
  });
  return buf;
}

// ---------------------------------------------------------------------------
// Bind group layouts (GPUBindGroupLayoutDescriptor shapes; pass to
// device.createBindGroupLayout as-is). Groups 0-2 match the @group vars in
// common.wgsl. Compute passes (cull, clusters, Hi-Z, AO, post compute) declare
// their own layouts next to their code.

const uniform = (binding, visibility) => ({ binding, visibility, buffer: { type: 'uniform' } });
const storage = (binding, visibility) => ({ binding, visibility, buffer: { type: 'read-only-storage' } });
const texture = (binding, visibility, viewDimension, sampleType = 'float') =>
  ({ binding, visibility, texture: { sampleType, viewDimension } });
const sampler = (binding, visibility, type = 'filtering') => ({ binding, visibility, sampler: { type } });

const GROUP0_ENTRIES = [
  uniform(0, V | F | C),
  texture(1, F, '2d-array'), texture(2, F, '2d-array'),
  texture(3, F, '2d-array'), texture(4, F, '2d-array'),
  storage(5, F),
  sampler(6, F),
  sampler(7, V | F | C),
  texture(8, F | C, '2d'),
  texture(9, F | C, '2d'),
  texture(10, F, '3d'),
  texture(11, F, '2d-array'),
  texture(12, F, '2d-array', 'uint'),
];

export const BIND_GROUP_LAYOUTS = Object.freeze({
  frame: { label: 'vt:g0:frame', entries: GROUP0_ENTRIES },
  // Water drops the orthophoto and near-ground arrays (bindings 11, 12) to stay at 14 sampled textures.
  frameWater: { label: 'vt:g0:frame-water', entries: GROUP0_ENTRIES.filter((e) => e.binding < 11) },
  scene: { label: 'vt:g1:scene', entries: [
    storage(0, V | C), storage(1, V | C), storage(2, V), storage(3, V | C), storage(4, V), storage(5, F),
  ] },
  lighting: { label: 'vt:g2:lighting', entries: [
    texture(0, F, '2d-array', 'depth'),
    sampler(1, F, 'comparison'),
    uniform(2, V | F),
    storage(3, F), storage(4, F), storage(5, F),
    texture(6, F, '2d'),
    texture(7, F, '2d'),
  ] },
  // Group 3 is pass-local.
  water: { label: 'vt:g3:water', entries: [
    texture(0, F | C, '2d'),                         // reflection colour
    texture(1, F | C, '2d', 'unfilterable-float'),   // reflection depth (r32float copy)
    texture(2, F | C, '2d'),                         // scene HDR copy
    texture(3, F | C, '2d', 'unfilterable-float'),   // scene depth copy (r32float)
  ] },
  post: { label: 'vt:g3:post', entries: [
    texture(0, F | C, '2d'),                         // history A
    texture(1, F | C, '2d'),                         // history B
    texture(2, F | C, '2d'),                         // velocity rg16float
    { binding: 3, visibility: F | C, buffer: { type: 'storage' } }, // exposure buffer
  ] },
});

// Pipeline layouts as group lists.
export const PIPELINE_GROUPS = Object.freeze({
  opaque: ['frame', 'scene', 'lighting'],
  water: ['frameWater', 'scene', 'lighting', 'water'],
});

// Texture targets bound by the layouts above.
export const TEXTURES = Object.freeze({
  transmittanceLut: { size: [256, 64], format: 'rgba16float' },
  skyViewLut: { size: [192, 108], format: 'rgba16float' },
  aerialLut: { size: [32, 32, 32], format: 'rgba16float', dimension: '3d' },
  orthoPages: { size: [2048, 2048], format: 'rgba8unorm-srgb' },
  nearGroundPages: { format: 'rgba8uint' },
  aoHalfRes: { format: 'r8unorm' },
  skyVisibilityAtlas: { format: 'rgba8unorm' },
  shadowCascades: { format: 'depth32float', layers: W.SHADOW_CASCADE_COUNT },
});

// ---------------------------------------------------------------------------
// Pass interface (ARCH1 3.9). passes/<name>.js exports createPass(ctx), where
// ctx = {device, contract, targets, pools, profiler, scene}, and returns a pass
// object or null when the feature is off.

export const PASS_METHODS = Object.freeze(['resize', 'prepare', 'encode', 'dispose']);
export const PASS_OPTIONAL_METHODS = Object.freeze(['encodeShadow', 'encodeLate']);
export const PASS_CONTEXT_KEYS = Object.freeze(['device', 'contract', 'targets', 'pools', 'profiler', 'scene']);

// Throws when `pass` breaks the interface. Returns the pass for chaining.
export function assertPass(pass) {
  if (pass === null) return pass;
  if (typeof pass !== 'object') throw new TypeError('pass must be an object or null');
  if (typeof pass.name !== 'string' || !pass.name) throw new TypeError('pass.name must be a non-empty string');
  const b = pass.budgetMs;
  if (!b || !(b.laptop >= 0) || !(b.rtx5090 >= 0)) throw new TypeError(`pass ${pass.name}: budgetMs needs laptop and rtx5090 numbers`);
  for (const m of PASS_METHODS) {
    if (typeof pass[m] !== 'function') throw new TypeError(`pass ${pass.name}: missing ${m}()`);
  }
  for (const m of PASS_OPTIONAL_METHODS) {
    if (m in pass && typeof pass[m] !== 'function') throw new TypeError(`pass ${pass.name}: ${m} must be a function`);
  }
  return pass;
}

// engine/shader-lib.js concatenates these modules in this order, then the entry file.
export const SHADER_MODULE_ORDER = Object.freeze([
  'common', 'sky-sample', 'shadow-sample', 'cluster-sample', 'ao-sample', 'lighting', 'material', 'ground',
]);

// The one function each *-sample.wgsl file exposes.
export const SAMPLE_FUNCTIONS = Object.freeze({
  'sky-sample': ['fn skyAmbient(n: vec3f) -> vec3f', 'fn aerial(posCam: vec3f, color: vec3f) -> vec3f'],
  'shadow-sample': ['fn sunShadow(posCam: vec3f, nrm: vec3f, depthVS: f32) -> f32'],
  'cluster-sample': ['fn localLights(posCam: vec3f, nrm: vec3f, v: vec3f, mat: Surface, frag: vec4f) -> vec3f'],
  'ao-sample': ['fn ambientOcclusion(frag: vec4f, bakedAo: f32) -> f32'],
});
