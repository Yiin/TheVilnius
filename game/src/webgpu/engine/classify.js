// Scene classification (ARCH1 3.3, bead P2-08): every drawable the Tyaicoon scene holds maps to one of the
// 64 material slots in contract.js and to a render bin, or is skipped (sky dome, shadow-only copies, pick
// routes, selection helpers, overlays).
//
// Two steps keep the census and the runtime on the same rule:
//   describe(object, material) -> a small serialisable descriptor (material key, object type, name, context)
//   classify(descriptor)       -> {slot, bin} or {skip: reason}
// The census (census(scene) -> globalThis.__vtCensus) stores descriptors with triangle counts;
// tests/fixtures/webgpu-census.json is one whole-city run and webgpu-classify.test.js re-classifies it.
//
// Sources, in order: material.userData.vtKey (written at build time by bridge/material-keys.js for every
// tile-build.js material), material.name (massing, base layer, sky), then the object's name and its named
// ancestor (vegetation, transit, lighting, fountains, ads). No GPU or DOM API is used, so Node tests import it.
import {BIN, SLOT} from './contract.js';

const S = SLOT;
const OPAQUE = BIN.VT36_OPAQUE;

// Ancestor names that set the context of everything below them (nearest wins). Matched by prefix.
const CONTEXTS = ['Vegetation', 'Street space', 'Fountains', 'Outdoor advertising', 'Business signs',
  'City massing (M)', 'Base layer (L0)', 'Scheduled ', 'Road traffic', 'Far road traffic', 'Far traffic',
  'Provisional water', 'Lighting ', 'Tiles'];

// Names that carry an id; the census keeps only the prefix so one row stands for every instance.
const NAME_PREFIXES = /^(Scheduled|Road traffic|Far road traffic|Massing arrival|Massing (?:m1|m2|landmarks|canopy|far|canopy block)|Intro landmark|tile)\b/;

export function normalizeName(name = '') {
  const m = NAME_PREFIXES.exec(name);
  if (m) return `${m[1]} *`;
  if (name.startsWith('#')) return name; // vehicle part colours ('#304854' glass)
  return name.replace(/\d+/g, '#');
}

function context(object) {
  for (let o = object; o; o = o.parent) {
    const name = o.name;
    if (!name) continue;
    for (const c of CONTEXTS) if (name.startsWith(c)) return c.trim();
  }
  return '';
}

// Custom cache keys name Tyaicoon's patched shaders ('fabric-windows-4', 'massing-owner-...-v4'). The default
// key is the onBeforeCompile source, which says nothing, so only short keys are kept.
function programKey(material) {
  if (typeof material.customProgramCacheKey !== 'function') return '';
  let key = '';
  try { key = String(material.customProgramCacheKey()); } catch { return ''; }
  return key.length <= 96 && !/[{}\n]/.test(key) ? key : '';
}

const SIGNAL_ATTRIBUTES = ['fabricLayer', 'windowKey', 'current', 'trafficPanel', 'glow', 'nightSurface', 'beyond'];

// Descriptor of one (object, material) pair. Every field is a string or boolean so the census serialises it.
export function describe(object, material) {
  const user = object.userData ?? {};
  const mu = material?.userData ?? {};
  const attrs = object.geometry?.attributes ?? {};
  const flags = [];
  if (user.shadowOnly) flags.push('shadowOnly');
  if (user.landmarkHighlight) flags.push('highlight');
  if (user.route) flags.push('route');
  if (user.lamp) flags.push('lamp');
  if (user.massing) flags.push('massing');
  if (user.baseLayer) flags.push('baseLayer');
  if (user.adLighting || mu.adLighting) flags.push('adLighting');
  if (user.lightingReceiver) flags.push(`receiver:${user.lightingReceiver}`);
  const role = user.feature?.properties?.role;
  if (typeof role === 'string') flags.push(`role:${role}`);
  if (material?.colorWrite === false) flags.push('noColor');
  if (material?.map) flags.push('map');
  if (material?.emissiveMap || (material?.emissive && material.emissive.getHex?.() !== 0)) flags.push('emissive');
  for (const a of SIGNAL_ATTRIBUTES) if (attrs[a]) flags.push(`attr:${a}`);
  return {
    key: String(mu.vtKey ?? material?.name ?? ''),
    type: object.isInstancedMesh ? 'InstancedMesh' : object.isLineSegments ? 'LineSegments' : object.isLine ? 'Line'
      : object.isPoints ? 'Points' : object.isSprite ? 'Sprite' : 'Mesh',
    material: material?.type ?? '',
    program: material ? programKey(material) : '',
    name: normalizeName(object.name),
    context: context(object),
    flags: flags.sort().join(','),
  };
}

// ---------------------------------------------------------------------------
// Key tables (Tyaicoon f703751). Prefix match on the part before ':' or the street kind.

const GEO = {
  water: S['river water'], road: S['asphalt road'], path: S['concrete pavers'], plaza: S['granite slab'],
  rail: S['rail ballast'], railHead: S['metal cladding'], bridge: S['concrete, generic'],
  tunnel: S['concrete, generic'], court: S['concrete pavers'], stadium: S['grass'], memorial: S['granite slab'],
  fuel_station: S['asphalt road'],
};

// Ground finishes (terrain-palette.js `surface` and street-space.js kinds), shared by street|* and
// landmarkFinish:* keys.
const SURFACE = {
  asphalt: S['asphalt road'], parking: S['asphalt road'], transit: S['asphalt road'], marking: S['asphalt road'],
  markingYellow: S['asphalt road'], cycle: S['asphalt road'], rubber: S['asphalt road'],
  pavement: S['concrete pavers'], paving: S['concrete pavers'], cyclePavers: S['concrete pavers'],
  platform: S['concrete pavers'], litPlatform: S['concrete pavers'], concrete: S['concrete pavers'],
  hardstanding: S['concrete pavers'], plazaBorder: S['granite slab'], plaza: S['granite slab'],
  kerb: S['granite slab'], stone: S['granite setts'], setts: S['granite setts'], lightSetts: S['granite setts'],
  graniteInlay: S['granite setts'], gravel: S['gravel'], earth: S['mud'], sand: S['mud'], lawn: S['grass'],
  meadow: S['grass'], turf: S['grass'], woodland: S['forest floor'], scrub: S['forest floor'],
  water: S['river water'], rail: S['rail ballast'], railHead: S['metal cladding'], bridge: S['concrete, generic'],
  unknown: S['concrete, generic'],
};

// Street furniture and stop kinds (street-space.js, transport-stops.js).
const FURNITURE = {
  wire: S['wire'], pole: S['metal cladding'], poleBlack: S['vehicle dark parts'],
  signalCase: S['vehicle dark parts'], signalLens: S['emissive only'], stopSign: S['emissive only'],
  signBack: S['metal cladding'], shelterRoof: S['vehicle glass'], stopGlow: S['emissive only'],
  stopGlass: S['vehicle glass'], stopVault: S['vehicle glass'], stopIcon: S['emissive only'],
  stopName: S['emissive only'], stopDisplay: S['emissive only'], poster: S['emissive only'],
  posterLit: S['emissive only'], face: S['emissive only'], stopRib: S['metal cladding'],
  stopFrame: S['metal cladding'], stopConcrete: S['concrete, generic'], stopWall: S['concrete, generic'],
  stopSeat: S['timber'], stopBin: S['vehicle dark parts'], stopPaper: S['unlit'],
};

const SHELL = {metal: S['zinc standing seam'], felt: S['flat bitumen roof'], tile: S['clay roof tile']};

function finishSlot(name) {
  if (name in SURFACE) return SURFACE[name];
  if (name.startsWith('brick')) return S['Gothic brick'];
  if (name.startsWith('white')) return S['landmark white'];
  if (name.startsWith('metal')) return S['landmark metal'];
  return S['landmark stone'];
}

function streetKind(kind) {
  const base = kind.split(':')[0];
  if (base === 'plazaWalk') return null; // invisible pick route (colorWrite false)
  if (base in FURNITURE) return FURNITURE[base];
  if (base.startsWith('posterLit')) return FURNITURE.posterLit;
  return SURFACE[base];
}

// slot for a tile-build.js key, or undefined.
export function slotForKey(key) {
  if (key.startsWith('street|')) return streetKind(key.split('|')[2] ?? '');
  const split = key.indexOf(':');
  const kind = split < 0 ? key : key.slice(0, split);
  const name = split < 0 ? '' : key.slice(split + 1);
  switch (kind) {
    case 'geo': return GEO[name];
    case 'status': return S['weathered plaster'];
    case 'heightVertex': return S['concrete, generic'];
    case 'court': return S['asphalt road'];
    case 'landmark': return S['landmark stone'];
    case 'landmarkFinish': return finishSlot(name);
    case 'shell': return SHELL[name] ?? S['Old Town plaster'];
    case 'fabric': return name === 'roof' ? S['clay roof tile'] : S['Old Town plaster'];
    case 'tile': return name === 'landcover' ? S['orthophoto ground'] : S['granite slab']; // tile:plaza:<n>
    default: return undefined;
  }
}

// Vegetation meshes (vegetation.js) by name: '<form> overview', '<form> branches', '<form> leaf sprays',
// '<form> impostors', 'Trunks', 'Tree pits'.
function vegetationSlot(name) {
  if (name === 'Trunks' || name.endsWith(' branches') || name.startsWith('stump') || name.startsWith('dead')) return S['bark'];
  if (name === 'Tree pits') return S['mud'];
  return name.startsWith('conifer') ? S['needles'] : S['broadleaf leaves'];
}

// Vehicle parts (vehicle-fleet.js): mesh name is the part key.
const VEHICLE = {
  '#304854': S['vehicle glass'], '#25282a': S['vehicle dark parts'], '#495052': S['vehicle dark parts'],
  '#383c3e': S['vehicle dark parts'], '#b7bdbe': S['vehicle dark parts'],
  indicatorLeft: S['emissive only'], indicatorRight: S['emissive only'], head: S['emissive only'],
  tail: S['emissive only'], blueL: S['emissive only'], blueR: S['emissive only'], sign: S['emissive only'],
  wordmark: S['emissive only'], service: S['emissive only'],
};

const MASSING = {'massing owner': S['weathered plaster'], 'massing ground': S['orthophoto ground'],
  'massing canopy': S['broadleaf leaves']};

const skip = reason => ({skip: reason});
const hit = (slot, bin = OPAQUE) => ({slot, bin});

// {slot, bin} for drawn content, {skip} for what the engine never draws as scene geometry.
// Unmapped content returns slot 0 (debug unknown, drawn magenta) in the opaque bin.
export function classify(d) {
  const {key, type, name, context: ctx, program} = d;
  const flags = d.flags ? d.flags.split(',') : [];
  const has = f => flags.includes(f);

  // Never drawn as geometry: sky (the sky pass draws it), shadow-only copies, pick routes, helpers, overlays.
  if (name === 'Sky dome' || key === 'sky dome') return skip('sky');
  if (has('shadowOnly') || name.endsWith(' impostor casters') || / shadow( \d+)?$/.test(name)) return skip('shadow');
  if (has('noColor')) return skip('invisible');
  if (has('highlight') || has('route') || /Helper$/.test(type)) return skip('helper');
  if (name.startsWith('Massing arrival') || name.startsWith('Intro title') || key.startsWith('massing arrive')) return skip('overlay');
  if (type === 'Points') return skip('lights'); // 'Distant street lights', 'Traffic lamp cores': the light buffer draws them
  if (type === 'Sprite') return skip('helper');
  if ((type === 'Line' || type === 'LineSegments') && !ctx) return skip('helper'); // selection outlines

  const lines = type === 'Line' || type === 'LineSegments';

  // Massing chunks and merged blocks: VM16.
  if (key in MASSING) return hit(MASSING[key], BIN.VM16_MASSING);
  if (ctx === 'City massing (M)' || has('massing')) return hit(name.includes('canopy') ? MASSING['massing canopy'] : MASSING['massing owner'], BIN.VM16_MASSING);

  // River banks (hydrography.js, keyed by bridge/material-keys.js) sit with the water but are earth.
  if (key === 'water bank') return hit(S['mud']);

  // Water from any source: tile 'geo:water', rivers (attribute 'current'), fountains, provisional water.
  if (key === 'geo:water' || has('attr:current') || ctx === 'Provisional water' || /^fountain-(pool|spray)/.test(program)) {
    return hit(S['river water'], BIN.WATER);
  }

  // Tile-build keys (bridge/material-keys.js).
  const keyed = key ? slotForKey(key) : undefined;
  if (keyed === null) return skip('invisible');
  if (keyed !== undefined) return hit(keyed, lines ? BIN.LINES : OPAQUE);

  if (ctx === 'Vegetation') return hit(vegetationSlot(name), BIN.FOLIAGE);

  // Transit and traffic: scheduled buses and trolleybuses, cars, far vehicle boxes, pedestrians.
  if (ctx === 'Scheduled' || ctx === 'Road traffic' || ctx === 'Far road traffic' || has('attr:trafficPanel')
    || name === 'Pedestrians on crossings') {
    if (has('lamp')) return hit(S['emissive only'], BIN.TRANSIT);
    return hit(VEHICLE[name] ?? S['vehicle paint'], BIN.TRANSIT);
  }
  if (ctx === 'Far traffic') return hit(S['unlit'], lines ? BIN.LINES : OPAQUE);

  // Base layer L0 and its far building backdrop.
  if (key === 'base layer' || name === 'Base terrain' || has('baseLayer')) return hit(S['orthophoto ground']);
  if (name === 'Base building backdrop') return hit(S['concrete, generic']);
  if (name === 'Tile edge skirt' || has('attr:beyond')) return hit(S['orthophoto ground']);
  if (name === 'Tile bank') return hit(S['mud']);

  // Street lighting: luminous lamp glass vs pole bodies (street-lighting.js).
  if (name.startsWith('Lighting ') || ctx === 'Lighting') return hit(has('emissive') || name === 'Lighting lens' ? S['emissive only'] : S['metal cladding']);
  if (name === 'Business signs' || ctx === 'Business signs') return hit(S['emissive only']);
  if (ctx === 'Outdoor advertising') return hit(has('adLighting') || has('map') ? S['emissive only'] : S['metal cladding']);
  if (name === 'Night structures' || has('attr:glow')) return hit(S['emissive only']);
  if (ctx === 'Fountains') return hit(S['landmark stone']);
  if (has('role:pier')) return hit(S['timber']);

  // Landmark batches that lost their key (base-layer fuel stations, clones) keep their shader key.
  if (/^landmark(-finish)?-tone|^authored-building-light/.test(program)) return hit(S['landmark stone']);
  if (/^fabric-windows/.test(program) || has('attr:windowKey')) return hit(S['Old Town plaster']);
  if (/^fabric-layers/.test(program)) return hit(S['clay roof tile']);
  if (/^terrain-/.test(program) || has('receiver:ground')) return hit(S['orthophoto ground']);

  return hit(S['debug unknown'], lines ? BIN.LINES : OPAQUE);
}

// Every (material, group) three would draw for one object.
export function eachMaterial(object, fn) {
  const material = object.material;
  if (Array.isArray(material)) {
    const groups = object.geometry?.groups ?? [];
    if (!groups.length && material[0]) fn(material[0], null);
    for (const group of groups) {
      const m = material[group.materialIndex];
      if (m) fn(m, group);
    }
  } else if (material) fn(material, null);
}

// Triangles three would draw for one (object, group): index or position count, clipped by drawRange and
// group, times instances. Lines and points draw no triangles.
export function triangles(object, group) {
  const geometry = object.geometry;
  if (!geometry || !(object.isMesh || object.isSprite)) return 0;
  if (object.isSprite) return 2;
  const total = geometry.index ? geometry.index.count : geometry.attributes.position?.count ?? 0;
  let start = Math.max(0, geometry.drawRange?.start ?? 0);
  let end = Math.min(total, start + (geometry.drawRange?.count ?? Infinity));
  if (group) {
    start = Math.max(start, group.start);
    end = Math.min(end, group.start + group.count);
  }
  const instances = object.isInstancedMesh ? object.count : 1;
  return Math.max(0, Math.floor((end - start) / 3)) * instances;
}

// One classification per (object, material). Results are cached by material identity and descriptor, so a
// material swap (fade twin, night clone) re-classifies and a re-render does not.
const cache = new WeakMap();
export function classifyPart(object, material) {
  let byObject = cache.get(material);
  if (!byObject) cache.set(material, byObject = new WeakMap());
  let result = byObject.get(object);
  if (!result) {
    const descriptor = describe(object, material);
    result = {...classify(descriptor), descriptor};
    byObject.set(object, result);
  }
  return result;
}

export const descriptorKey = d => [d.key, d.type, d.material, d.program, d.name, d.context, d.flags].join('\u0001');

// Census: every distinct descriptor with object count, drawn triangles and its classification. add() can run
// many times (a camera tour across districts); each (object, material group) counts once, at the largest
// instance count seen, so tiles that stream in and out are not counted twice. Follows three's visibility
// (object and ancestors, material.visible) and, with a camera, its layer test, as a draw would.
export function createCensus() {
  const rows = new Map();
  const counted = new WeakMap(); // object -> Map(group index -> {row, triangles})
  function add(scene, camera = null) {
    const walk = object => {
      if (object.visible === false) return;
      if (camera && !object.layers.test(camera.layers)) { for (const child of object.children) walk(child); return; }
      if (object.isMesh || object.isLine || object.isPoints || object.isSprite) {
        let parts = counted.get(object);
        if (!parts) counted.set(object, parts = new Map());
        let index = 0;
        eachMaterial(object, (material, group) => {
          const at = index++;
          if (material.visible === false) return;
          const tris = triangles(object, group);
          const prior = parts.get(at);
          if (prior) {
            if (tris > prior.triangles) { prior.row.triangles += tris - prior.triangles; prior.triangles = tris; }
            return;
          }
          const descriptor = describe(object, material);
          const id = descriptorKey(descriptor);
          let row = rows.get(id);
          if (!row) rows.set(id, row = {...descriptor, objects: 0, triangles: 0});
          row.objects++;
          row.triangles += tris;
          parts.set(at, {row, triangles: tris});
        });
      }
      for (const child of object.children) walk(child);
    };
    walk(scene);
  }
  return {add, rows: () => [...rows.values()].map(row => ({...row}))};
}

// Totals of a census: triangles per slot and bin, skipped and unknown share. Used by the fixture test and
// by globalThis.__vtCensus in the browser.
export function censusSummary(rows) {
  let drawn = 0, unknown = 0, skipped = 0;
  const bySlot = {}, byBin = {}, bySkip = {};
  for (const row of rows) {
    const c = classify(row);
    if (c.skip) {
      skipped += row.triangles;
      bySkip[c.skip] = (bySkip[c.skip] ?? 0) + row.triangles;
      continue;
    }
    drawn += row.triangles;
    if (c.slot === S['debug unknown']) unknown += row.triangles;
    bySlot[c.slot] = (bySlot[c.slot] ?? 0) + row.triangles;
    byBin[c.bin] = (byBin[c.bin] ?? 0) + row.triangles;
  }
  return {drawn, skipped, unknown, unknownShare: drawn ? unknown / drawn : 0, bySlot, byBin, bySkip};
}
