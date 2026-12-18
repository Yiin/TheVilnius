// WGSL composition (ARCH1 3.9). WGSL has no #include, so every pipeline's code is the shared modules in the
// fixed contract order (common, sky-sample, shadow-sample, cluster-sample, ao-sample, lighting, material,
// ground) followed by the entry file. Each module appears once; a pass picks the subset it needs, order kept.
// Errors map back to module and line through the "// @module <name>" markers.
//
// Sources load by name from game/src/webgpu/shaders/<name>.wgsl. In the browser, shader-sources.js globs the shader
// files through Vite; Node tests pass their own `read`.

import {SHADER_MODULE_ORDER} from './contract.js';

export const MODULE_ORDER = SHADER_MODULE_ORDER;
// Modules a later bead creates. Until it lands, composition skips them.
export const OPTIONAL_MODULES = Object.freeze(['lighting', 'material', 'ground']);

// The cluster-sample signature takes a Surface. material.wgsl (P2-10, then P3-04) owns the real struct; until a
// composed module declares one, this fallback keeps every shader that includes cluster-sample compiling.
export const SURFACE_FALLBACK = `struct Surface {
  albedo    : vec3f,
  roughness : f32,
  f0        : vec3f,
  metallic  : f32,
}`;

const MARKER = '// @module ';

/** read(name) over a glob map ({'../shaders/<name>.wgsl': text}): the text, or null for a module without a file. */
export const readFromSources = (sources) => async (name) => sources[`../shaders/${name}.wgsl`] ?? null;

const readBundled = async (name) => readFromSources((await import('./shader-sources.js')).SHADER_SOURCES)(name);

const declares = (code, kind, name) => new RegExp(`\\b${kind}\\s+${name}\\b`).test(stripComments(code));
export const stripComments = (code) => code.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');

/**
 * Pure composition. modules: Map or object name -> source (missing or null = skipped). include: the shared
 * modules this shader wants, any order (output order is always MODULE_ORDER). Returns {code, modules, locate}.
 */
export function composeShader({entry, entryName = 'entry', modules, include = MODULE_ORDER}) {
  const get = (name) => (modules instanceof Map ? modules.get(name) : modules?.[name]) ?? null;
  for (const name of include) {
    if (!MODULE_ORDER.includes(name)) throw new Error(`composeShader: unknown module "${name}"`);
  }
  const parts = [];
  for (const name of MODULE_ORDER) {
    if (!include.includes(name)) continue;
    const source = get(name);
    if (source === null) {
      if (OPTIONAL_MODULES.includes(name)) continue;
      throw new Error(`composeShader: module "${name}" is not loaded`);
    }
    parts.push([name, source]);
  }
  const all = parts.map(([, s]) => s).join('\n') + '\n' + entry;
  if (/\bSurface\b/.test(stripComments(all)) && !declares(all, 'struct', 'Surface')) {
    const at = parts.findIndex(([n]) => n === 'common') + 1;
    parts.splice(at, 0, ['surface-fallback', SURFACE_FALLBACK]);
  }
  parts.push([entryName, entry]);

  const starts = [];   // [first line (1-based) of module body, name]
  let code = '';
  let line = 1;
  for (const [name, source] of parts) {
    const body = source.endsWith('\n') ? source : source + '\n';
    code += `${MARKER}${name}\n`;
    line++;
    starts.push([line, name]);
    code += body;
    line += body.split('\n').length - 1;
  }
  return {
    code,
    modules: parts.map(([n]) => n),
    /** Composed line (1-based) -> {module, line} in that module's own file. */
    locate(composedLine) {
      let hit = null;
      for (const s of starts) if (s[0] <= composedLine) hit = s;
      return hit ? {module: hit[1], line: composedLine - hit[0] + 1} : null;
    },
  };
}

/**
 * Shader library with a source cache. read(name) -> Promise<string|null>; default fetches the shader file.
 * load(names) preloads; compose() is synchronous over loaded sources; createModule() compiles and reports
 * errors with module-relative lines.
 */
export function createShaderLib({read = readBundled, log = console} = {}) {
  const sources = new Map();

  async function loadOne(name) {
    if (sources.has(name)) return sources.get(name);
    let text = null;
    try { text = await read(name); } catch { text = null; }
    sources.set(name, text);
    return text;
  }

  return {
    sources,
    /** Load shared modules (default: all) plus any entry names. Missing required modules throw. */
    async load(names = MODULE_ORDER) {
      const texts = await Promise.all(names.map(loadOne));
      names.forEach((name, i) => {
        if (texts[i] === null && MODULE_ORDER.includes(name) && !OPTIONAL_MODULES.includes(name)) {
          throw new Error(`shader module ${name}.wgsl failed to load`);
        }
      });
      return texts;
    },
    /** Source of a loaded file, or null. */
    source: (name) => sources.get(name) ?? null,
    /** Compose an entry. entry: WGSL text, or {name} of a loaded entry file. */
    compose(entry, {include} = {}) {
      const named = typeof entry === 'object';
      const text = named ? sources.get(entry.name) : entry;
      if (text == null) throw new Error(`shader entry ${entry.name} is not loaded`);
      return composeShader({entry: text, entryName: named ? entry.name : 'entry', modules: sources, include});
    },
    /** Compile a composed shader. Compilation messages are logged with module-relative lines. */
    createModule(device, label, composed) {
      const module = device.createShaderModule({label, code: composed.code});
      module.getCompilationInfo?.().then((info) => {
        for (const m of info.messages) {
          const at = composed.locate(m.lineNum);
          const where = at ? `${at.module}.wgsl:${at.line}` : `line ${m.lineNum}`;
          log[m.type === 'error' ? 'error' : 'warn'](`WGSL ${m.type} in ${label} (${where}): ${m.message}`);
        }
      }).catch(() => {});
      return module;
    },
  };
}
