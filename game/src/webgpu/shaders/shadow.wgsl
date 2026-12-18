// Sun shadow casters (ARCH1 3.9, 4 row 3). Composed after common.wgsl by engine/shader-lib.js.
// passes/shadows.js owns the pipelines; caster passes draw with them inside encodeShadow().
//
// Depth is reverse-Z orthographic along the sun: 1 = nearest the sun, clear 0, compare 'greater'.
// Positions are camera-relative float32, exactly like the eye view, so the matrix in `caster.viewProj` is
// rebuilt every frame from the float64 camera and the cascade's texel-snapped light-space placement.
//
// Caster convention (what a pass binds before it draws with these pipelines):
//   group 1  the contract scene group (instances, visibleIds, origins; the other entries are unused here)
//   draw     firstInstance is a pair index into visibleIds (passes/cull.js): visibleIds[2 * ii] is the draw record id,
//            visibleIds[2 * ii + 1] its instance id or NO_INSTANCE (the record then draws once at its own origin)
//   instance worldRel = vec4(local, 1) * transform + originCurrent(originIndex)
//   VM16     local = vec3f(position.xyz); the caster bakes DrawRecord.posScale into the instance transform
// Group 3 binding 0 is this cascade's CasterParams (the pass sets it); groups 0 and 2 are empty here.

struct CasterParams {
  viewProj : mat4x4<f32>,  // camera-relative position -> cascade clip space
  sunDir   : vec4<f32>,    // xyz towards the sun, w = normal inset in metres (half a texel)
  bias     : vec4<f32>,    // x = constant push away from the sun in metres, yzw unused
}

@group(3) @binding(0) var<uniform> caster : CasterParams;
@group(3) @binding(1) var cacheDepth : texture_depth_2d;

fn casterWorld(local: vec3f, inst: Instance) -> vec3f {
  return (vec4f(local, 1.0) * inst.transform) + originCurrent(inst.originIndex);
}

// The visible pair of a draw: its instance, or a uniform-scale (posScale) instance at the record's origin for NO_INSTANCE.
fn casterInstance(ii: u32) -> Instance {
  let id = visibleIds[2u * ii + 1u];
  if (id != NO_INSTANCE) { return instances[id]; }
  let rec = drawRecords[visibleIds[2u * ii]];
  let k = rec.posScale;
  return Instance(mat3x4<f32>(vec4f(k, 0.0, 0.0, 0.0), vec4f(0.0, k, 0.0, 0.0), vec4f(0.0, 0.0, k, 0.0)),
    rec.originIndex, 0u, SLOT_OVERRIDE_NONE, 0xffffffffu);
}

fn octDecode(e: vec2f) -> vec3f {
  var n = vec3f(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}

fn casterClip(p: vec3f) -> vec4f {
  // Push every caster a little away from the sun: together with the receiver's normal offset this removes
  // acne without a visible gap at contact points (the push is a few centimetres, a fraction of a texel).
  return caster.viewProj * vec4f(p - caster.sunDir.xyz * caster.bias.x, 1.0);
}

@vertex
fn shadowVT36(v: VT36In, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  let inst = casterInstance(ii);
  let n = normalize((vec4f(octDecode(v.normalOct), 0.0) * inst.transform).xyz);
  // Normal inset grows at grazing sun angles, where depth slopes are steepest.
  let slope = 1.0 - abs(dot(n, caster.sunDir.xyz));
  let p = casterWorld(v.position, inst) - n * (caster.sunDir.w * slope);
  return casterClip(p);
}

@vertex
fn shadowVM16(v: VM16In, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  let inst = casterInstance(ii);
  return casterClip(casterWorld(vec3f(v.position.xyz), inst));
}

// Static cache -> cascade layer copy. The cascade array has no COPY_DST usage, so a full-screen triangle
// writes the cached depth with depthCompare 'always'; dynamic casters then draw on top.
@vertex
fn shadowBlitVs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn shadowBlitFs(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 {
  return textureLoad(cacheDepth, vec2i(pos.xy), 0);
}
