// Regression for vilnius-yxl.61: the WebGPU path logged `404 /assets/undefined` three times per load, one for each
// optional shader module (lighting, material, ground) that had no .wgsl file yet. Sources now come from a glob map,
// so a missing module reads as null and nothing is fetched.

import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

import {OPTIONAL_MODULES, createShaderLib, readFromSources} from '../src/webgpu/engine/shader-lib.js';

test('readFromSources returns the text of a globbed file and null for a module without one', async () => {
  const read = readFromSources({'../shaders/common.wgsl': 'const A = 1;'});
  assert.equal(await read('common'), 'const A = 1;');
  for (const name of OPTIONAL_MODULES) assert.equal(await read(name), null, name);
});

test('the default shader read never touches the network', async () => {
  const source = await readFile(new URL('../src/webgpu/engine/shader-lib.js', import.meta.url), 'utf8');
  assert.doesNotMatch(source, /\bfetch\(/);
  assert.doesNotMatch(source, /new URL\(/);
  const glob = await readFile(new URL('../src/webgpu/engine/shader-sources.js', import.meta.url), 'utf8');
  assert.match(glob, /import\.meta\.glob\('\.\.\/shaders\/\*\.wgsl', \{[^}]*eager: true/);
});

test('a lib over a glob map skips the optional modules quietly', async () => {
  const fetched = [];
  const saved = globalThis.fetch;
  globalThis.fetch = (...args) => { fetched.push(args); return Promise.reject(new Error('no network')); };
  try {
    const lib = createShaderLib({read: readFromSources({'../shaders/common.wgsl': '// @module common\n'}), log: {error() {}, warn() {}}});
    await lib.load(['common', ...OPTIONAL_MODULES]);
  } finally { globalThis.fetch = saved; }
  assert.deepEqual(fetched, []);
});
