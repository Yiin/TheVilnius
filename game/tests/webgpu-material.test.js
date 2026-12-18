// Vilnius PBR materials, material table and GGX lighting (ARCH1 3.3, 3.9, bead P3-04).
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

import {
  LAYER, MATERIAL_SLOTS, MATERIAL_SLOT_BYTES, MATERIAL_TABLE_BYTES,
  SAMPLE_FUNCTIONS, SURF1K_LAYERS, SURF2K_LAYERS, WGSL_CONSTANTS,
} from '../src/webgpu/engine/contract.js';
import {
  createMaterialTable, FAMILY, GROUND_FAMILIES, packMaterialTable,
  packPayload, resolveSlots, SLOT_EXTRAS, TILE_METRES, unpackPayload, WINDOW,
} from '../src/webgpu/engine/material-table.js';
import {createShaderLib, MODULE_ORDER, stripComments} from '../src/webgpu/engine/shader-lib.js';

const SHADERS = new URL('../src/webgpu/shaders/', import.meta.url);
const MANIFEST_URL = new URL('../../configs/vilnius-materials.json', import.meta.url);

const readShader = async (name) => {
  try { return await readFile(new URL(`${name}.wgsl`, SHADERS), 'utf8'); } catch { return null; }
};

function parseWgslConsts(code, prefix) {
  const out = {};
  const re = new RegExp(`\\bconst\\s+(${prefix}\\w+)\\s*:\\s*u32\\s*=\\s*(0x[0-9a-fA-F]+|\\d+)u\\s*;`, 'g');
  for (const m of stripComments(code).matchAll(re)) out[m[1].slice(prefix.length)] = Number(m[2]);
  return out;
}

function parseStructFields(code, name) {
  const clean = stripComments(code);
  const m = clean.match(new RegExp(`\\bstruct\\s+${name}\\s*\\{([^}]*)\\}`));
  assert.ok(m, `struct ${name} found`);
  const fields = {};
  for (const line of m[1].split(/[\n,]+/)) {
    const fm = line.trim().match(/^(\w+)\s*:\s*([\w<>]+)$/);
    if (fm) fields[fm[1]] = fm[2];
  }
  return fields;
}

// --- Material manifest & table completeness -------------------------------------------------------------

test('TILE_METRES matches configs/vilnius-materials.json layer for layer', async () => {
  const manifest = JSON.parse(await readFile(MANIFEST_URL, 'utf8'));
  const byTier = {surf2k: [], surf1k: []};
  for (const s of manifest.surfaces) byTier[s.tier][s.layer] = s.tile_metres;
  assert.equal(byTier.surf2k.length, SURF2K_LAYERS.length);
  assert.equal(byTier.surf1k.length, SURF1K_LAYERS.length);
  assert.deepEqual(Array.from(TILE_METRES.surf2k), byTier.surf2k);
  assert.deepEqual(Array.from(TILE_METRES.surf1k), byTier.surf1k);
  for (const v of [...TILE_METRES.surf2k, ...TILE_METRES.surf1k]) {
    assert.ok(Number.isFinite(v) && v > 0, `tile_metres ${v} > 0`);
  }
});

test('FAMILY and WINDOW constants match MATF_* and WIN_* in material.wgsl', async () => {
  const matWgsl = await readShader('material');
  assert.ok(matWgsl, 'material.wgsl exists');
  assert.deepEqual(parseWgslConsts(matWgsl, 'MATF_'), {...FAMILY});
  assert.deepEqual(parseWgslConsts(matWgsl, 'WIN_'), {...WINDOW});
  // Ground families stay contiguous (SETTS..LOOSE) because material.wgsl tests a range.
  const gMin = Math.min(...GROUND_FAMILIES);
  const gMax = Math.max(...GROUND_FAMILIES);
  assert.equal(gMin, FAMILY.SETTS);
  assert.equal(gMax, FAMILY.LOOSE);
  assert.equal(GROUND_FAMILIES.length, gMax - gMin + 1);
});

test('packPayload / unpackPayload round-trips losslessly through float32 (no NaN or precision loss)', () => {
  const cases = [
    {metallic: 0, spec: 0, snow: 0, weather: 0, family: 0, window: 0},
    {metallic: 15, spec: 15, snow: 15, weather: 15, family: 15, window: 15},
    {metallic: 12, spec: 5, snow: 13, weather: 9, family: FAMILY.METAL, window: WINDOW.INDUSTRIAL},
  ];
  for (const c of cases) {
    const p = packPayload(c);
    assert.ok(p >= 0 && p <= 0xffffff, '24-bit integer fits float32 mantissa exactly');
    assert.equal(Math.fround(p), p, 'exact float32 round-trip');
    const u = unpackPayload(Math.fround(p));
    assert.equal(u.metallic, c.metallic / 15);
    assert.equal(u.f0, c.spec === 0 ? 0.04 : c.spec * 0.01);
    assert.equal(u.snow, c.snow / 15);
    assert.equal(u.weather, c.weather / 15);
    assert.equal(u.family, c.family);
    assert.equal(u.window, c.window);
  }
  assert.throws(() => packPayload({metallic: 16, spec: 0, snow: 0, weather: 0, family: 0, window: 0}));
  assert.throws(() => packPayload({metallic: -1, spec: 0, snow: 0, weather: 0, family: 0, window: 0}));
});

test('every MATERIAL_SLOTS entry packs cleanly into 2048 B with valid tile scales, layers and finite floats', () => {
  const resolved = resolveSlots();
  assert.equal(resolved.length, WGSL_CONSTANTS.MATERIAL_SLOT_COUNT);
  const buf = packMaterialTable(resolved);
  assert.equal(buf.byteLength, MATERIAL_TABLE_BYTES);
  const dv = new DataView(buf);

  for (let i = 0; i < MATERIAL_SLOTS.length; i++) {
    const b = i * MATERIAL_SLOT_BYTES;
    const layer = dv.getUint32(b + 0, true);
    const tileMetres = dv.getFloat32(b + 8, true);
    const roughness = dv.getFloat32(b + 12, true);
    const tintMix = dv.getFloat32(b + 24, true);
    const pad = dv.getFloat32(b + 28, true);

    assert.ok(Number.isFinite(tileMetres) && tileMetres > 0, `slot ${i} tileMetres=${tileMetres}`);
    assert.ok(Number.isFinite(roughness), `slot ${i} roughness`);
    assert.ok(Number.isFinite(tintMix) && tintMix >= 0 && tintMix <= 1, `slot ${i} tintMix=${tintMix}`);
    assert.ok(Number.isFinite(pad) && pad >= 0 && Number.isInteger(pad), `slot ${i} pad=${pad}`);

    if (!(layer & (LAYER.UNTEXTURED | LAYER.PASS_ARRAY))) {
      const idx = layer & LAYER.INDEX_MASK;
      const max = (layer & LAYER.TIER_1K) ? SURF1K_LAYERS.length : SURF2K_LAYERS.length;
      assert.ok(idx < max, `slot ${i} (${MATERIAL_SLOTS[i].name}) layer ${idx} < ${max}`);
      const expectedTile = (layer & LAYER.TIER_1K) ? TILE_METRES.surf1k[idx] : TILE_METRES.surf2k[idx];
      assert.ok(Math.abs(tileMetres - expectedTile) < 1e-6, `slot ${i} uses manifest tileMetres`);
    }
    const decoded = unpackPayload(pad);
    assert.ok(decoded.f0 >= 0.01 && decoded.f0 <= 0.15, `slot ${i} f0`);
  }
  // Key architectural slots carry expected Vilnius families, metals and windows.
  assert.equal(SLOT_EXTRAS[1].family, FAMILY.PLASTER);
  assert.equal(SLOT_EXTRAS[6].window, WINDOW.PANEL);
  assert.equal(SLOT_EXTRAS[8].family, FAMILY.GLASS);
  assert.equal(SLOT_EXTRAS[16].family, FAMILY.ROOF_TILE);
  assert.equal(SLOT_EXTRAS[17].metallic, 15);
  assert.equal(SLOT_EXTRAS[11].metallic, 12);
});

test('resolveSlots falls back to untextured when loaded texture arrays lack a slot layer (including bark span)', () => {
  const partial = resolveSlots(MATERIAL_SLOTS, {surf2k: 4, surf1k: 10});
  assert.equal(partial[1].layer & LAYER.UNTEXTURED, 0, 'slot 1 (2k:0) stays textured');
  assert.notEqual(partial[6].layer & LAYER.UNTEXTURED, 0, 'slot 6 (2k:4) falls back when surf2k has 4 layers');
  assert.notEqual(partial[54].layer & LAYER.UNTEXTURED, 0, 'bark slot 54 needs 1k layers 8..12 (span 5)');
  const fullBark = resolveSlots(MATERIAL_SLOTS, {surf2k: 12, surf1k: 13});
  assert.equal(fullBark[54].layer & LAYER.UNTEXTURED, 0, 'bark slot 54 stays textured with 13 1k layers');
});

test('createMaterialTable uploads once, repacks only when textures.version changes, and disposes cleanly', () => {
  const writes = [];
  let destroyed = false;
  const device = {
    createBuffer: (desc) => ({desc, destroy: () => { destroyed = true; }}),
    queue: {writeBuffer: (buf, off, data) => writes.push({buf, off, bytes: data.byteLength})},
  };
  const textures = {
    proceduralOnly: true, version: 0,
    arrays: {surf2kAlbedo: {layers: 1}, surf2kNra: {layers: 1}, surf1kAlbedo: {layers: 1}, surf1kNra: {layers: 1}},
  };
  const table = createMaterialTable({device, textures});
  assert.equal(writes.length, 1);
  assert.equal(writes[0].bytes, MATERIAL_TABLE_BYTES);
  assert.equal(table.sync(), false, 'unchanged version skips upload');
  assert.equal(writes.length, 1);

  // Texture pack arrives with partial surf2k (6 layers) and full surf1k (16 layers).
  textures.proceduralOnly = false;
  textures.arrays.surf2kAlbedo.layers = 6;
  textures.arrays.surf2kNra.layers = 6;
  textures.arrays.surf1kAlbedo.layers = 16;
  textures.arrays.surf1kNra.layers = 16;
  textures.version = 1;
  assert.equal(table.sync(), true, 'version bump repacks and uploads');
  assert.equal(writes.length, 2);
  assert.notEqual(table.slots[32].layer & LAYER.UNTEXTURED, 0, 'asphalt (2k:8) marked untextured when only 6 layers exist');
  assert.equal(table.slots[1].layer & LAYER.UNTEXTURED, 0, 'plaster (2k:0) stays textured');

  table.dispose();
  assert.equal(destroyed, true);
});

// --- WGSL composition & contract checks -----------------------------------------------------------------

test('struct Surface in material.wgsl keeps exact cluster-sample fields plus lighting fields', async () => {
  const matWgsl = await readShader('material');
  const fields = parseStructFields(matWgsl, 'Surface');
  // Required by cluster-sample.wgsl:
  assert.equal(fields.albedo, 'vec3f');
  assert.equal(fields.roughness, 'f32');
  assert.equal(fields.f0, 'vec3f');
  assert.equal(fields.metallic, 'f32');
  // Required by lighting.wgsl:
  assert.equal(fields.normal, 'vec3f');
  assert.equal(fields.ao, 'f32');
  assert.equal(fields.emissive, 'vec3f');
  assert.equal(fields.coat, 'f32');
  assert.equal(fields.geomNormal, 'vec3f');
  assert.equal(fields.coatRoughness, 'f32');
});

test('shader-lib composes common + samples + lighting + material with zero duplicate symbols or Surface fallback', async () => {
  const lib = createShaderLib({read: readShader});
  await lib.load([...MODULE_ORDER, 'transit', 'water']);
  const include = ['common', 'sky-sample', 'shadow-sample', 'cluster-sample', 'ao-sample', 'lighting', 'material'];
  const entry = `
@fragment fn fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
  var inp : SurfaceInput;
  inp.posCam = vec3f(0.0, 2.0, -10.0);
  inp.normal = vec3f(0.0, 0.0, 1.0);
  inp.tint = vec3f(1.0);
  inp.bakedAo = 1.0;
  inp.slot = 1u;
  inp.flags = VT_FLAG_WINDOW_MASK;
  inp.featureKey = 42u;
  inp.heightAG = 4.0;
  inp.activity = vec4f(-1.0);
  let s = surfaceAt(inp);
  return vec4f(shadeSurface(s, inp.posCam, frag), 1.0);
}`;
  const composed = lib.compose(entry, {include});
  assert.deepEqual(composed.modules, [...include, 'entry']);
  assert.ok(!composed.modules.includes('surface-fallback'), 'real Surface replaces fallback');

  const clean = stripComments(composed.code);
  assert.equal((clean.match(/\bstruct\s+Surface\b/g) ?? []).length, 1, 'exactly one struct Surface');
  const fns = [...clean.matchAll(/\bfn\s+(\w+)/g)].map((m) => m[1]);
  assert.equal(new Set(fns).size, fns.length, 'no duplicate function names across composed modules');

  // Verify every required lighting + material + sample API symbol exists.
  for (const fn of ['surfaceAt', 'shadeSurface', 'shadeDirect', 'shadeAmbient', 'skyAmbient', 'aerial', 'sunShadow', 'localLights', 'ambientOcclusion']) {
    assert.ok(fns.includes(fn), `composed shader defines ${fn}()`);
  }
  const lightClean = stripComments(await readShader('lighting'));
  for (const call of ['skyAmbient(', 'sunShadow(', 'localLights(', 'ambientOcclusion(', 'aerial(']) {
    assert.ok(lightClean.includes(call), `lighting.wgsl integrates ${call}`);
  }
  for (const sig of Object.values(SAMPLE_FUNCTIONS).flat()) {
    assert.ok(clean.includes(sig.replace(/\s+/g, ' ')) || composed.code.includes(sig), `keeps ${sig}`);
  }

  // Existing passes that omit lighting/material still compose with surface-fallback and no conflicts.
  const transit = lib.compose({name: 'transit'}, {include: ['common', 'sky-sample', 'shadow-sample', 'cluster-sample']});
  assert.ok(transit.modules.includes('surface-fallback'), 'transit keeps surface-fallback');
  const water = lib.compose({name: 'water'}, {include: ['common', 'sky-sample', 'shadow-sample', 'cluster-sample']});
  assert.ok(water.modules.includes('surface-fallback'), 'water keeps surface-fallback');
});

test('material.wgsl and lighting.wgsl preserve Vilnius Baroque pastels, structured far windows and warm courtyard bounce', async () => {
  const mat = stripComments(await readShader('material'));
  const lit = stripComments(await readShader('lighting'));
  assert.match(mat, /fn matBaroqueTint\(/);
  assert.match(mat, /farSpeckle/);
  assert.match(lit, /canyonBounce/);
  assert.match(lit, /sunTint/);
});
