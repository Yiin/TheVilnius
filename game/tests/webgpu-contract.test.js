// Checks game/src/webgpu/shaders/common.wgsl against engine/contract.js byte for byte.
// The WGSL layout is computed here from the WGSL source with the host-shareable
// alignment rules (WGSL spec, "Memory Layout"), independent of contract.js.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import * as contract from '../src/webgpu/engine/contract.js';

const {
  STRUCTS, WGSL_CONSTANTS, VT36_LAYOUT, VM16_LAYOUT, VERTEX_FORMAT_BYTES, BIND_GROUP_LAYOUTS,
  PIPELINE_GROUPS, MATERIAL_SLOTS, SLOT, SURF2K_LAYERS, SURF1K_LAYERS, CROWN_FIELDS, STAGE,
} = contract;

const SOURCE = readFileSync(new URL('../src/webgpu/shaders/common.wgsl', import.meta.url), 'utf8');
const CODE = SOURCE.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');

// --- WGSL parsing --------------------------------------------------------------

function splitTopLevel(text, sep = ',') {
  const parts = [];
  let depth = 0;
  let cur = '';
  for (const ch of text) {
    if (ch === '<' || ch === '(') depth++;
    if (ch === '>' || ch === ')') depth--;
    if (ch === sep && depth === 0) { parts.push(cur); cur = ''; } else cur += ch;
  }
  if (cur.trim()) parts.push(cur);
  return parts.map((p) => p.trim()).filter(Boolean);
}

function parseStructs(code) {
  const structs = new Map();
  for (const m of code.matchAll(/\bstruct\s+(\w+)\s*\{([^}]*)\}/g)) {
    const fields = splitTopLevel(m[2]).map((f) => {
      const fm = f.match(/^((?:@\w+(?:\([^)]*\))?\s*)*)(\w+)\s*:\s*(.+)$/s);
      assert.ok(fm, `cannot parse field "${f}" in struct ${m[1]}`);
      const loc = fm[1].match(/@location\((\d+)\)/);
      return { name: fm[2], type: fm[3].replace(/\s+/g, ''), location: loc ? Number(loc[1]) : null };
    });
    assert.ok(!structs.has(m[1]), `duplicate struct ${m[1]}`);
    structs.set(m[1], fields);
  }
  return structs;
}

const STRUCTS_WGSL = parseStructs(CODE);

const VEC_ALIAS = { f: 'f32', u: 'u32', i: 'i32' };

function parseType(t) {
  let m;
  if (/^(f32|u32|i32)$/.test(t)) return { kind: 'scalar', scalar: t };
  if ((m = t.match(/^vec([234])<(\w+)>$/))) return { kind: 'vec', n: +m[1], scalar: m[2] };
  if ((m = t.match(/^vec([234])([fui])$/))) return { kind: 'vec', n: +m[1], scalar: VEC_ALIAS[m[2]] };
  if ((m = t.match(/^mat([234])x([234])<f32>$/)) || (m = t.match(/^mat([234])x([234])f$/))) {
    return { kind: 'mat', cols: +m[1], rows: +m[2] };
  }
  if ((m = t.match(/^array<(.+?)(?:,(\d+)u?)?>$/))) return { kind: 'array', elem: m[1], count: m[2] ? +m[2] : null };
  if (STRUCTS_WGSL.has(t)) return { kind: 'struct', name: t };
  throw new Error(`unknown WGSL type ${t}`);
}

const roundUp = (k, n) => Math.ceil(n / k) * k;

// Returns {align, size, stride?} following WGSL host-shareable rules.
function layoutOf(typeText) {
  const t = parseType(typeText);
  switch (t.kind) {
    case 'scalar': return { align: 4, size: 4 };
    case 'vec': return { align: t.n === 2 ? 8 : 16, size: 4 * t.n };
    case 'mat': {
      const col = layoutOf(`vec${t.rows}<f32>`);
      return { align: col.align, size: t.cols * roundUp(col.align, col.size) };
    }
    case 'array': {
      const e = layoutOf(t.elem);
      const stride = roundUp(e.align, e.size);
      return { align: e.align, size: t.count === null ? null : t.count * stride, stride, runtime: t.count === null };
    }
    case 'struct': return structLayout(t.name);
    default: throw new Error(typeText);
  }
}

function structLayout(name) {
  const fields = STRUCTS_WGSL.get(name);
  let offset = 0;
  let align = 0;
  const out = [];
  fields.forEach((f, i) => {
    const l = layoutOf(f.type);
    if (l.runtime) assert.equal(i, fields.length - 1, `${name}.${f.name}: runtime array must be last`);
    offset = roundUp(l.align, offset);
    out.push([f.name, offset, l.size]);
    offset += l.size ?? 0;
    align = Math.max(align, l.align);
  });
  return { align, size: roundUp(align, offset), fields: out };
}

function parseConsts(code) {
  const consts = new Map();
  for (const m of code.matchAll(/\bconst\s+(\w+)\s*(?::\s*(\w+))?\s*=\s*([^;]+);/g)) {
    const raw = m[3].trim();
    let value;
    if (/^0x[0-9a-f]+u?$/i.test(raw)) value = Number.parseInt(raw.replace(/u$/i, ''), 16);
    else if (/^-?\d+(\.\d+)?[uif]?$/.test(raw)) value = Number(raw.replace(/[uif]$/, ''));
    else throw new Error(`const ${m[1]}: unsupported literal ${raw}`);
    assert.ok(!consts.has(m[1]), `duplicate const ${m[1]}`);
    consts.set(m[1], { type: m[2] ?? null, value });
  }
  return consts;
}

function parseBindings(code) {
  const out = [];
  for (const m of code.matchAll(/@group\((\d+)\)\s*@binding\((\d+)\)\s*var(?:<([^>]+)>)?\s+(\w+)\s*:\s*([^;]+);/g)) {
    out.push({ group: +m[1], binding: +m[2], space: m[3]?.replace(/\s+/g, '') ?? null, name: m[4], type: m[5].replace(/\s+/g, '') });
  }
  return out;
}

// --- struct layouts --------------------------------------------------------------

const VERTEX_INPUTS = new Set(['VT36In', 'VM16In']);

test('every WGSL struct has a JS layout and every JS layout has a WGSL struct', () => {
  const wgsl = [...STRUCTS_WGSL.keys()].filter((n) => !VERTEX_INPUTS.has(n)).sort();
  assert.deepEqual(wgsl, Object.keys(STRUCTS).sort());
});

for (const name of Object.keys(STRUCTS)) {
  test(`struct ${name}: size, align and every field offset match common.wgsl`, () => {
    assert.ok(STRUCTS_WGSL.has(name), `common.wgsl has no struct ${name}`);
    const wgsl = structLayout(name);
    const js = STRUCTS[name];
    assert.deepEqual(js.fields, wgsl.fields, `${name} fields [name, offset, size]`);
    assert.equal(js.size, wgsl.size, `${name} size`);
    assert.equal(js.align, wgsl.align, `${name} align`);
    // Array stride equals size for every contract struct, so JS can pack arrays at `size`.
    assert.equal(roundUp(wgsl.align, wgsl.size), js.size, `${name} array stride`);
  });
}

test('blueprint sizes: Frame 512, DrawRecord 64, Instance 64, MaterialSlot 32, Light 16, indirect 20, crown 16', () => {
  assert.equal(STRUCTS.Frame.size, 512);
  assert.equal(STRUCTS.DrawRecord.size, 64);
  assert.equal(STRUCTS.Instance.size, 64);
  assert.equal(STRUCTS.MaterialSlot.size, 32);
  assert.equal(STRUCTS.Light.size, 16);
  assert.equal(STRUCTS.DrawIndexedIndirectArgs.size, 20);
  assert.equal(STRUCTS.CrownRecord.size, 16);
  assert.equal(contract.MATERIAL_TABLE_BYTES, 64 * 32);
  assert.equal(contract.FRAME_BYTES, 512);
});

test('indirect args follow the WebGPU drawIndexedIndirect order', () => {
  assert.deepEqual(STRUCTS.DrawIndexedIndirectArgs.fields.map(([n]) => n),
    ['indexCount', 'instanceCount', 'firstIndex', 'baseVertex', 'firstInstance']);
});

test('uniform-bound structs satisfy the uniform address space rules', () => {
  const check = (name) => {
    for (const f of STRUCTS_WGSL.get(name)) {
      const t = parseType(f.type);
      if (t.kind === 'array') assert.equal(layoutOf(f.type).stride % 16, 0, `${name}.${f.name} uniform array stride`);
      if (t.kind === 'struct') check(t.name);
    }
  };
  for (const b of parseBindings(CODE).filter((x) => x.space === 'uniform')) check(b.type);
});

test('CrownRecord byte fields tile 16 bytes without gaps or overlap', () => {
  let next = 0;
  for (const [name, offset, bytes] of CROWN_FIELDS) {
    assert.equal(offset, next, `${name} offset`);
    assert.equal(Math.floor(offset / 4), Math.floor((offset + bytes - 1) / 4), `${name} crosses a u32 word`);
    next += bytes;
  }
  assert.equal(next, STRUCTS.CrownRecord.size);
});

// --- constants -------------------------------------------------------------------

test('every WGSL const equals the JS constant with the same name, both ways', () => {
  const consts = parseConsts(CODE);
  assert.deepEqual([...consts.keys()].sort(), Object.keys(WGSL_CONSTANTS).sort());
  for (const [name, { type, value }] of consts) {
    assert.equal(value, WGSL_CONSTANTS[name], name);
    if (type === 'u32') assert.ok(Number.isInteger(value) && value >= 0 && value <= 0xffffffff, `${name} fits u32`);
  }
});

test('grouped constant views and fixed values', () => {
  assert.deepEqual(contract.BIN, { VT36_OPAQUE: 0, VM16_MASSING: 1, FOLIAGE: 2, TRANSIT: 3, WATER: 4, LINES: 5, COUNT: 6 });
  assert.equal(WGSL_CONSTANTS.NO_INSTANCE, 0xffffffff);
  assert.equal(WGSL_CONSTANTS.OWNER_LEAF_COUNT, 1961);
  assert.equal(contract.BANK_MAX_BYTES, 256 * 1024 * 1024);
  assert.deepEqual(contract.DEPTH, { format: 'depth32float', clearValue: 0, compare: 'greater' });
  // VT flag bits match ARCH1 3.2: roofClass is bits 2-4, nothing above bit 7.
  const VF = contract.VT_FLAG;
  assert.equal(WGSL_CONSTANTS.VT_ROOF_CLASS_MASK << WGSL_CONSTANTS.VT_ROOF_CLASS_SHIFT, 0x1c);
  const bits = [VF.NIGHT_SURFACE, VF.NIGHT_WASH, 0x1c, VF.ASSUMED, VF.WINDOW_MASK, VF.DOUBLE_SIDED];
  assert.equal(bits.reduce((a, b) => a | b, 0), 0xff);
  assert.equal(bits.reduce((a, b) => a + b, 0), 0xff, 'VT flag bits overlap');
});

// --- vertex formats ----------------------------------------------------------------

const FORMAT_WGSL_TYPE = {
  float32x2: 'vec2<f32>', float32x3: 'vec3<f32>', snorm16x2: 'vec2<f32>', uint16x2: 'vec2<u32>',
  unorm8x4: 'vec4<f32>', uint32: 'u32', sint16x4: 'vec4<i32>',
};

for (const [name, layout, struct, stride] of [['VT36', VT36_LAYOUT, 'VT36In', 36], ['VM16', VM16_LAYOUT, 'VM16In', 16]]) {
  test(`${name}: attributes tile ${stride} bytes and match ${struct} locations and types`, () => {
    assert.equal(layout.arrayStride, stride);
    assert.equal(layout.stepMode, 'vertex');
    let next = 0;
    for (const a of layout.attributes) {
      const bytes = VERTEX_FORMAT_BYTES[a.format];
      assert.ok(bytes, `unknown format ${a.format}`);
      assert.equal(a.offset, next, `${name} location ${a.shaderLocation} offset`);
      assert.equal(a.offset % Math.min(4, bytes), 0, `${name} location ${a.shaderLocation} alignment`);
      next += bytes;
    }
    assert.equal(next, stride, `${name} attributes cover the stride`);
    const fields = STRUCTS_WGSL.get(struct);
    assert.equal(fields.length, layout.attributes.length);
    for (const a of layout.attributes) {
      const f = fields.find((x) => x.location === a.shaderLocation);
      assert.ok(f, `${struct} has no @location(${a.shaderLocation})`);
      assert.equal(f.type, FORMAT_WGSL_TYPE[a.format], `${struct}.${f.name} type for ${a.format}`);
    }
  });
}

// --- bind groups -----------------------------------------------------------------

const GROUP_KEYS = ['frame', 'scene', 'lighting'];

function entryMatchesWgsl(entry, b) {
  if (b.space === 'uniform') return entry.buffer?.type === 'uniform';
  if (b.space === 'storage,read') return entry.buffer?.type === 'read-only-storage';
  if (b.type === 'sampler') return entry.sampler?.type === 'filtering';
  if (b.type === 'sampler_comparison') return entry.sampler?.type === 'comparison';
  const tex = {
    'texture_2d<f32>': ['2d', 'float'], 'texture_2d_array<f32>': ['2d-array', 'float'],
    'texture_2d_array<u32>': ['2d-array', 'uint'], 'texture_3d<f32>': ['3d', 'float'],
    texture_depth_2d_array: ['2d-array', 'depth'],
  }[b.type];
  return !!tex && entry.texture?.viewDimension === tex[0] && entry.texture?.sampleType === tex[1];
}

test('groups 0-2: every WGSL binding has a matching JS layout entry, both ways', () => {
  const bindings = parseBindings(CODE);
  for (let g = 0; g < GROUP_KEYS.length; g++) {
    const wgsl = bindings.filter((b) => b.group === g).map((b) => b.binding).sort((a, b) => a - b);
    const js = BIND_GROUP_LAYOUTS[GROUP_KEYS[g]].entries.map((e) => e.binding).sort((a, b) => a - b);
    assert.deepEqual(wgsl, js, `group ${g} binding numbers`);
  }
  assert.ok(bindings.every((b) => b.group < 3), 'group 3 is pass-local and stays out of common.wgsl');
  for (const b of bindings) {
    const e = BIND_GROUP_LAYOUTS[GROUP_KEYS[b.group]].entries.find((x) => x.binding === b.binding);
    assert.ok(entryMatchesWgsl(e, b), `group ${b.group} binding ${b.binding} (${b.name}: ${b.type}) vs ${JSON.stringify(e)}`);
  }
});

test('buffer bindings use the contract record sizes', () => {
  const byName = Object.fromEntries(parseBindings(CODE).map((b) => [b.name, b]));
  assert.equal(structLayout(byName.frame.type).size, contract.FRAME_BYTES);
  assert.equal(layoutOf(byName.materials.type).size, contract.MATERIAL_TABLE_BYTES);
  assert.equal(layoutOf(byName.drawRecords.type).stride, contract.DRAW_RECORD_BYTES);
  assert.equal(layoutOf(byName.instances.type).stride, contract.INSTANCE_BYTES);
  assert.equal(layoutOf(byName.lights.type).stride, contract.LIGHT_BYTES);
  assert.equal(layoutOf(byName.origins.type).stride * 2, contract.ORIGIN_BYTES);
  assert.equal(layoutOf(byName.cascades.type).size, STRUCTS.Cascades.size);
});

test('pipelines stay within WebGPU default per-stage limits', () => {
  const LIMITS = { storage: 8, uniform: 12, texture: 16, sampler: 16, groups: 4 };
  for (const [pipe, groups] of Object.entries(PIPELINE_GROUPS)) {
    assert.ok(groups.length <= LIMITS.groups, `${pipe}: bind groups`);
    for (const [stage, bit] of Object.entries(STAGE)) {
      const n = { storage: 0, uniform: 0, texture: 0, sampler: 0 };
      for (const key of groups) {
        for (const e of BIND_GROUP_LAYOUTS[key].entries) {
          if (!(e.visibility & bit)) continue;
          if (e.buffer) n[e.buffer.type === 'uniform' ? 'uniform' : 'storage']++;
          if (e.texture) n.texture++;
          if (e.sampler) n.sampler++;
          if (bit === STAGE.VERTEX) assert.notEqual(e.buffer?.type, 'storage', `${key}.${e.binding}: writable storage in vertex stage`);
        }
      }
      for (const k of Object.keys(n)) assert.ok(n[k] <= LIMITS[k], `${pipe} ${stage}: ${n[k]} ${k} > ${LIMITS[k]}`);
    }
  }
});

test('water uses group 0 without bindings 11 and 12', () => {
  const water = BIND_GROUP_LAYOUTS.frameWater.entries.map((e) => e.binding);
  assert.deepEqual(water, [...Array(11).keys()]);
});

// --- material table ----------------------------------------------------------------

test('material table: 64 slots, blueprint slots named and textured layers in range', () => {
  assert.equal(MATERIAL_SLOTS.length, 64);
  const named = {
    0: 'debug unknown', 1: 'Old Town plaster', 6: 'precast panel', 8: 'curtain wall', 16: 'clay roof tile',
    17: 'copper standing seam', 24: 'landmark stone', 32: 'asphalt road', 33: 'granite setts',
    36: 'grass', 40: 'embankment granite', 42: 'orthophoto ground', 48: 'river water',
    52: 'broadleaf leaves', 54: 'bark', 56: 'vehicle paint', 60: 'wire', 62: 'emissive only', 63: 'unlit',
  };
  for (const [i, n] of Object.entries(named)) assert.equal(MATERIAL_SLOTS[i].name, n, `slot ${i}`);
  assert.equal(Object.keys(SLOT).length, 41, 'defined slots');
  const { LAYER_INDEX_MASK, LAYER_TIER_1K, LAYER_UNTEXTURED, LAYER_PASS_ARRAY } = WGSL_CONSTANTS;
  for (const [i, s] of MATERIAL_SLOTS.entries()) {
    assert.equal(s.layer & ~(LAYER_INDEX_MASK | LAYER_TIER_1K | LAYER_UNTEXTURED | LAYER_PASS_ARRAY), 0, `slot ${i} layer bits`);
    if (!(s.layer & (LAYER_UNTEXTURED | LAYER_PASS_ARRAY))) {
      const layers = s.layer & LAYER_TIER_1K ? SURF1K_LAYERS : SURF2K_LAYERS;
      assert.ok((s.layer & LAYER_INDEX_MASK) < layers.length, `slot ${i} layer index`);
    }
    assert.ok(s.tileMetres > 0, `slot ${i} tileMetres`);
    assert.ok(s.tintMix >= 0 && s.tintMix <= 1, `slot ${i} tintMix`);
  }
  assert.equal(SURF2K_LAYERS.length, 12);
  assert.equal(SURF1K_LAYERS.length, 16);
  // Bark adds a species offset 0..4 to pine bark (1k:8) and must stay inside the array.
  assert.equal((MATERIAL_SLOTS[SLOT.bark].layer & LAYER_INDEX_MASK) + 4, SURF1K_LAYERS.indexOf('willow bark'));
});

test('packMaterialTable writes 2048 bytes at the WGSL offsets', () => {
  const buf = contract.packMaterialTable();
  assert.equal(buf.byteLength, 2048);
  const dv = new DataView(buf);
  const plaster = 1 * 32;
  assert.equal(dv.getUint32(plaster + 0, true), 0);
  assert.equal(dv.getFloat32(plaster + 8, true), 3);
  const W = contract.WEATHER;
  assert.equal(dv.getUint32(plaster + 16, true), W.RAIN_STREAK | W.SOOT | W.EDGE_WEAR);
  assert.equal(dv.getUint32(plaster + 20, true), contract.EMISSIVE.WINDOW_MASK);
  assert.equal(dv.getFloat32(plaster + 24, true), 1);
  const copper = SLOT['copper standing seam'] * 32;
  assert.equal(dv.getUint32(copper + 0, true), WGSL_CONSTANTS.LAYER_TIER_1K | 3);
  assert.equal(dv.getUint32(copper + 4, true), contract.PROC.STANDING_SEAM);
  assert.throws(() => contract.packMaterialTable(MATERIAL_SLOTS.slice(1)));
});

// --- pass interface ------------------------------------------------------------------

test('assertPass accepts complete passes and null, rejects broken ones', () => {
  const noop = () => {};
  const pass = { name: 'opaque', budgetMs: { laptop: 3.25, rtx5090: 1.25 }, resize: noop, prepare: noop, encode: noop, dispose: noop, encodeLate: noop };
  assert.equal(contract.assertPass(pass), pass);
  assert.equal(contract.assertPass(null), null);
  assert.throws(() => contract.assertPass({ ...pass, encode: undefined }), /encode/);
  assert.throws(() => contract.assertPass({ ...pass, budgetMs: { laptop: 1 } }), /budgetMs/);
  assert.throws(() => contract.assertPass({ ...pass, encodeShadow: 1 }), /encodeShadow/);
  assert.throws(() => contract.assertPass({ ...pass, name: '' }), /name/);
});

test('shader module order starts with common', () => {
  assert.equal(contract.SHADER_MODULE_ORDER[0], 'common');
  for (const mod of Object.keys(contract.SAMPLE_FUNCTIONS)) assert.ok(contract.SHADER_MODULE_ORDER.includes(mod), mod);
});
