// Vilnius WebGPU data contract (ARCH1 section 3, bead P2-01).
//
// This file is the first module engine/shader-lib.js concatenates into every
// pipeline. engine/contract.js mirrors every struct, constant and binding here,
// and tests/webgpu-contract.test.js checks both sides byte for byte.
// Change it only through a contract bead.
//
// Coordinates: metres, Y up. Positions, origins and lights are camera-relative
// float32 (origin_world f64 - camera_world f64, computed on the CPU each frame).
// Depth is reverse-Z depth32float: clear 0, compare greater, infinite far plane.

// ---------------------------------------------------------------------------
// Vertex formats

// VT36: detail geometry, 36-byte stride.
struct VT36In {
  @location(0) position   : vec3<f32>,  // float32x3 @ 0, origin-relative metres
  @location(1) normalOct  : vec2<f32>,  // snorm16x2 @ 12, octahedral normal
  @location(2) uv         : vec2<f32>,  // float32x2 @ 16
  @location(3) slotFlags  : vec2<u32>,  // uint16x2  @ 24, x = material slot, y = VT_FLAG_* bits
  @location(4) tintAo     : vec4<f32>,  // unorm8x4  @ 28, rgb tint, a = baked AO (1 = none)
  @location(5) featureKey : u32,        // uint32    @ 32
}

// VM16: massing geometry, 16-byte stride.
struct VM16In {
  @location(0) position  : vec4<i32>,   // sint16x4 @ 0, block-relative source units, w = 0; metres = xyz * DrawRecord.posScale
  @location(1) colorOwner: vec4<f32>,   // unorm8x4 @ 8, rgb colour, a = owner byte (VM_OWNER_* bits)
  @location(2) slotFlags : vec2<u32>,   // uint16x2 @ 12, same tables as VT36
}

// VT36 / VM16 vertex flag bits (u16).
const VT_FLAG_NIGHT_SURFACE : u32 = 0x1u;
const VT_FLAG_NIGHT_WASH    : u32 = 0x2u;
const VT_ROOF_CLASS_SHIFT   : u32 = 2u;
const VT_ROOF_CLASS_MASK    : u32 = 0x7u;   // 3 bits at VT_ROOF_CLASS_SHIFT
const VT_FLAG_ASSUMED       : u32 = 0x20u;
const VT_FLAG_WINDOW_MASK   : u32 = 0x40u;
const VT_FLAG_DOUBLE_SIDED  : u32 = 0x80u;

// VM16 owner byte (colour alpha, read as u8 = round(a * 255)).
const VM_OWNER_CODE_MASK : u32 = 0x3fu;
const VM_OWNER_PROFILE   : u32 = 0x40u;
const VM_OWNER_FLAG      : u32 = 0x80u;
const OWNER_LEAF_COUNT   : u32 = 1961u;

// Per-instance record, 64 B, group 1 binding 1.
// transform rows: worldRel = vec4(localPos, 1) * transform (row-major 3x4 affine,
// stored as three vec4 columns of a mat3x4).
struct Instance {
  transform   : mat3x4<f32>,
  originIndex : u32,
  featureKey  : u32,
  slotFlags   : u32,        // bits 0-15 slot, 16-31 VT_FLAG_* bits
  color       : u32,        // instanceColor as rgba8 (unpack4x8unorm)
}

// ---------------------------------------------------------------------------
// Material slots, group 0 binding 5: array<MaterialSlot, MATERIAL_SLOT_COUNT>.

struct MaterialSlot {
  layer      : u32,  // bits 0-7 layer, bit 8 tier (0 surf2k, 1 surf1k), bit 9 untextured, bit 10 pass-owned array
  procedural : u32,  // PROC_*
  tileMetres : f32,  // physical size of one texture repeat
  roughness  : f32,  // bias added to the texture roughness
  weathering : u32,  // WEATHER_* bits
  emissive   : u32,  // EMISSIVE_*
  tintMix    : f32,  // 0 = texture albedo, 1 = vertex tint x texture luminance
  pad        : f32,
}

const MATERIAL_SLOT_COUNT : u32 = 64u;
const SLOT_DEBUG_UNKNOWN  : u32 = 0u;

const LAYER_INDEX_MASK  : u32 = 0xffu;
const LAYER_TIER_1K     : u32 = 0x100u;
const LAYER_UNTEXTURED  : u32 = 0x200u;
const LAYER_PASS_ARRAY  : u32 = 0x400u;  // leaf atlas, orthophoto: the owning pass binds the array

const PROC_NONE           : u32 = 0u;
const PROC_STANDING_SEAM  : u32 = 1u;
const PROC_CURTAIN_WALL   : u32 = 2u;
const PROC_BIRCH_BARK     : u32 = 3u;
const PROC_LANE_PAINT     : u32 = 4u;
const PROC_WATER          : u32 = 5u;
const PROC_LEAVES         : u32 = 6u;
const PROC_TIMBER_PLANKS  : u32 = 7u;
const PROC_CLEARCOAT      : u32 = 8u;
const PROC_SKY_GLASS      : u32 = 9u;
const PROC_PANEL_JOINTS   : u32 = 10u;

const WEATHER_MOSS        : u32 = 0x1u;
const WEATHER_RAIN_STREAK : u32 = 0x2u;
const WEATHER_SOOT        : u32 = 0x4u;
const WEATHER_WATERLINE   : u32 = 0x8u;
const WEATHER_SNOW        : u32 = 0x10u;
const WEATHER_EDGE_WEAR   : u32 = 0x20u;
const WEATHER_VERDIGRIS   : u32 = 0x40u;

const EMISSIVE_NONE        : u32 = 0u;
const EMISSIVE_WINDOW_MASK : u32 = 1u;
const EMISSIVE_SIGN        : u32 = 2u;
const EMISSIVE_LAMP_HEAD   : u32 = 3u;

// ---------------------------------------------------------------------------
// Draw records, origins and indirect commands

struct DrawRecord {        // 64 B, group 1 binding 0
  sphere      : vec4<f32>, // origin-relative centre xyz, radius w (m)
  originIndex : u32,
  firstIndex  : u32,
  indexCount  : u32,
  baseVertex  : i32,
  firstInst   : u32,       // into instances, or NO_INSTANCE
  instCount   : u32,
  bin         : u32,       // BIN_*
  slotFlags   : u32,       // object-level slot override (bits 0-15) and flags (16-31)
  featureKey  : u32,
  lodError    : f32,       // metres, for screen-space error
  prevOrigin  : u32,       // previous-frame origin slot, for motion vectors
  posScale    : f32,       // metres per position unit: 1.0 for VT36, layer scale for VM16
}

const NO_INSTANCE : u32 = 0xffffffffu;
const SLOT_OVERRIDE_NONE : u32 = 0xffffu;  // DrawRecord.slotFlags low half: use the vertex slot

const BIN_VT36_OPAQUE : u32 = 0u;
const BIN_VM16_MASSING: u32 = 1u;
const BIN_FOLIAGE     : u32 = 2u;
const BIN_TRANSIT     : u32 = 3u;
const BIN_WATER       : u32 = 4u;
const BIN_LINES       : u32 = 5u;
const BIN_COUNT       : u32 = 6u;

// One per draw record, written by cull.wgsl. 20 B stride.
struct DrawIndexedIndirectArgs {
  indexCount    : u32,
  instanceCount : u32,
  firstIndex    : u32,
  baseVertex    : i32,
  firstInstance : u32,
}

// origins[2 * i] = current camera-relative xyz, origins[2 * i + 1] = previous frame.
fn originCurrent(i: u32) -> vec3<f32> { return origins[2u * i].xyz; }
fn originPrevious(i: u32) -> vec3<f32> { return origins[2u * i + 1u].xyz; }

// ---------------------------------------------------------------------------
// Frame uniforms, group 0 binding 0, 512 B.

struct Frame {
  viewProj         : mat4x4<f32>,
  viewProjNoJitter : mat4x4<f32>,
  prevViewProj     : mat4x4<f32>,
  invViewProj      : mat4x4<f32>,
  cameraWorldHi    : vec4<f32>,   // f64 split, for world-space noise and weathering seeds
  cameraWorldLo    : vec4<f32>,
  jitter           : vec4<f32>,   // xy this frame, zw previous
  sunDir           : vec4<f32>,   // w = sun illuminance (lux)
  sunColor         : vec4<f32>,   // w = sky illuminance scale
  screen           : vec4<f32>,   // width, height, 1/w, 1/h
  time             : vec4<f32>,   // seconds, sim minute of day, day of year, season 0..1 (0 summer, 1 snow)
  city             : vec4<f32>,   // cityLight, darkness, nightTone, exposure bias
  clusters         : vec4<u32>,   // tilesX, tilesY, slices, maxPerCluster
  clusterZ         : vec4<f32>,   // log slice scale, bias, near, far
  frameIndex       : u32,
  flags            : u32,         // FRAME_FLAG_*
  pad0             : u32,
  pad1             : u32,
  reserved         : array<vec4<u32>, 5>,  // keeps the block at 512 B; new fields take these via a contract bead
}

const FRAME_FLAG_DEBUG_VIEW_MASK     : u32 = 0xffu;   // 0 = off, else debug view id
const FRAME_FLAG_PROCEDURAL_ONLY     : u32 = 0x100u;  // ignore texture arrays

// ---------------------------------------------------------------------------
// Lighting

struct Light {             // 16 B, group 2 binding 3
  pos    : vec3<f32>,      // camera-relative after the per-frame light cull
  packed : u32,            // bits 0-3 colour-temperature class, 4-15 intensity (log), 16-23 range (0.25 m), 24-31 LIGHT_FLAG_*
}

const LIGHT_FLAG_SHADOW  : u32 = 0x01000000u;
const LIGHT_FLAG_SPOT    : u32 = 0x02000000u;
const LIGHT_FLAG_WINDOW  : u32 = 0x04000000u;
const LIGHT_FLAG_VEHICLE : u32 = 0x08000000u;

const CLUSTER_TILE_PX       : u32 = 32u;
const CLUSTER_SLICES        : u32 = 24u;
const CLUSTER_MAX_LIGHTS    : u32 = 64u;
const VISIBLE_LIGHT_CAP     : u32 = 16384u;

// Group 2 binding 4: one per cluster. Light indices are u16, two per u32 in binding 5.
struct ClusterCell {
  offset : u32,            // first u16 entry in clusterLightIndices
  count  : u32,
}

const SHADOW_CASCADE_COUNT : u32 = 3u;

struct Cascades {          // group 2 binding 2, uniform
  viewProj  : array<mat4x4<f32>, 3>,
  splits    : vec4<f32>,   // far split distance per cascade (view metres), w unused
  texelSize : vec4<f32>,   // world metres per shadow texel per cascade, w unused
}

// Tree crown record, 16 B (ARCH1 3.8). Byte layout, little-endian:
// 0 x u16 dm, 2 z u16 dm (chunk-centre offset), 4 y base u16 dm, 6 height u8 (0.25 m),
// 7 radius u8 (0.1 m), 8 species u8, 9 condition u8, 10 seed u16, 12 flags u16, 14 reserved u16.
struct CrownRecord {
  xz                 : u32,
  yHeightRadius      : u32,
  speciesConditionSeed : u32,
  flagsReserved      : u32,
}

const CROWN_CHUNK_METRES : f32 = 2000.0;

// ---------------------------------------------------------------------------
// Bind groups 0-2 (group 3 is pass-local; compute passes declare their own).

@group(0) @binding(0)  var<uniform> frame : Frame;
@group(0) @binding(1)  var surf2kAlbedo : texture_2d_array<f32>;
@group(0) @binding(2)  var surf2kNra : texture_2d_array<f32>;
@group(0) @binding(3)  var surf1kAlbedo : texture_2d_array<f32>;
@group(0) @binding(4)  var surf1kNra : texture_2d_array<f32>;
@group(0) @binding(5)  var<storage, read> materials : array<MaterialSlot, 64>;
@group(0) @binding(6)  var repeatSampler : sampler;
@group(0) @binding(7)  var clampSampler : sampler;
@group(0) @binding(8)  var transmittanceLut : texture_2d<f32>;
@group(0) @binding(9)  var skyViewLut : texture_2d<f32>;
@group(0) @binding(10) var aerialLut : texture_3d<f32>;
@group(0) @binding(11) var orthoPages : texture_2d_array<f32>;
@group(0) @binding(12) var nearGroundPages : texture_2d_array<u32>;

@group(1) @binding(0) var<storage, read> drawRecords : array<DrawRecord>;
@group(1) @binding(1) var<storage, read> instances : array<Instance>;
@group(1) @binding(2) var<storage, read> visibleIds : array<u32>;
@group(1) @binding(3) var<storage, read> origins : array<vec4<f32>>;
@group(1) @binding(4) var<storage, read> ownerBits : array<u32>;
@group(1) @binding(5) var<storage, read> hiddenFeatureBits : array<u32>;

@group(2) @binding(0) var shadowCascades : texture_depth_2d_array;
@group(2) @binding(1) var shadowSampler : sampler_comparison;
@group(2) @binding(2) var<uniform> cascades : Cascades;
@group(2) @binding(3) var<storage, read> lights : array<Light>;
@group(2) @binding(4) var<storage, read> clusterCells : array<ClusterCell>;
@group(2) @binding(5) var<storage, read> clusterLightIndices : array<u32>;
@group(2) @binding(6) var aoHalfRes : texture_2d<f32>;
@group(2) @binding(7) var skyVisibilityAtlas : texture_2d<f32>;
