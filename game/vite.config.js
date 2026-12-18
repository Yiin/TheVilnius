import {socialPages} from './scripts/social-pages.mjs';
import {execSync} from 'node:child_process';
import {readdirSync, readFileSync} from 'node:fs';
import {dirname, join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {defineConfig} from 'vite';
import {generatorHash} from './scripts/lib/generator-hash.mjs';
import {webgpuVite} from './src/webgpu/bridge/vite-plugin.js';

// __TILE_GENERATOR__: the generator version of baked HLOD parents (docs/PERFORMANCE.md 2.7), from the source of
// the modules this viewer is built from; tile-build.js uses a bundle's baked parents only when it matches. The
// dev server leaves it out (sources change while it runs), so there every parent is built at runtime.
// __BUILD__ {commit, time}: which build this is (build-id.js), shown in ?perf=1 and kept with the flight recorder's
// events, so a kill report says which build died. The same values go to dist/version.json, which the page fetches
// uncached at start to find out whether it is running a stale copy (version-check.js).
function buildId() {
  const git = command => { try { return execSync(command, {stdio: ['ignore', 'pipe', 'ignore']}).toString().trim(); } catch { return ''; } };
  const commit = (process.env.GITHUB_SHA ?? git('git rev-parse HEAD')).slice(0, 7) || 'unknown';
  const dirty = !process.env.GITHUB_SHA && git('git status --porcelain -- src index.html') ? '+' : '';
  return {commit: commit + dirty, time: new Date().toISOString().slice(0, 16) + 'Z'};
}

// Start in time (src/start-page.js, docs/GAME-SHELL.md): a small classic script, bundled from the viewer's own clock
// and sky modules with the bundled daylight profiles, inlined as the first element of <body>. It runs before the
// first paint and needs no request of its own.
// A configured scene has a reviewed board. OPENING_BOARD can select a local study
// for a preview, or be set to an empty string to disable the opening.
function postcardSettings(file, scene) {
  if (file === '' || (!scene && !file)) return null;
  if (!scene) throw Error('A postcard needs VITE_DEFAULT_SCENE');
  const board = file ? JSON.parse(readFileSync(file, 'utf8'))
    : JSON.parse(readFileSync(new URL('../configs/openings.json', import.meta.url), 'utf8'))[scene];
  if (!board) return null;
  const {opening, studies} = board;
  if (board.version !== 1 || !studies.length || studies.length > 8) throw Error('Invalid opening board');
  const shots = studies.map(study => {
    const shot = opening.shots.find(s => s.id === study.shot);
    if (study.style !== 'postcard' || !shot || shot.assessment !== 'proposed') throw Error('Expected a reviewed postcard shot');
    return {study, landmark:shot.landmark};
  });
  const {title, greetings, absence_days} = opening;
  return {scene,title,greetings,absence_days,shots};
}

// Run as soon as the status markup has been parsed, before the viewer module.
function showStreetPair(profiles) {
  if (!document.body.classList.contains('game-view')) return;
  const scene = new URLSearchParams(location.search).get('scene');
  const profile = profiles.find(p=>p.scene === (scene || p.defaultScene));
  if (!profile) return;
  const root = document.querySelector('.street-pair');
  const key = 'street-pair.' + profile.scene;
  let index = 0;
  try {
    index = Math.max(0,parseInt(sessionStorage.getItem(key),10)) % profile.pairs.length || 0;
    if (!window.__postcard) sessionStorage.setItem(key, String(index + 1));
  } catch {}
  root.querySelector('.street-kicker').textContent = profile.city + ' · Street names';
  root.querySelectorAll('.street-word').forEach((el,i) => {
    const [name,meaning] = profile.pairs[index][i];
    el.querySelector('b').textContent = name;
    el.querySelector('span').textContent = meaning;
  });
  root.hidden = false;
}

function streetProfiles() {
  const dir = join(dirname(fileURLToPath(import.meta.url)), '..', 'configs');
  const read = name => JSON.parse(readFileSync(join(dir,name),'utf8'));
  return readdirSync(dir).filter(name=>name.endsWith('-entry.json')).map(file=>{
    const config = read(file);
    const {glosses} = read(read(config.facts).cards);
    const pairs = config.street_pairs.map(pair=>pair.map(name=>{
      if (!glosses[name]) throw Error('Missing street translation: ' + name);
      return [name,glosses[name]];
    }));
    return {scene:config.scene,city:config.city,pairs,defaultScene:process.env.VITE_DEFAULT_SCENE};
  });
}

function startPageScript(postcard) {
  let code = null;
  return {
    name: 'start-page',
    async transformIndexHtml() {
      if (!code) {
        const root = dirname(fileURLToPath(import.meta.url));
        const configs = join(root, '..', 'configs');
        const profiles = readdirSync(configs).filter(name => name.endsWith('-daylight.json')).sort().map(name => {
          const {timeZone, date, latitude, longitude} = JSON.parse(readFileSync(join(configs, name), 'utf8'));
          return {timeZone, date, latitude, longitude};
        });
        const {build} = await import('esbuild');
        const extra = postcard ? `import {paintPostcard} from './src/postcard-page.js'; paintPostcard(${JSON.stringify(postcard).replaceAll('<','\\u003c')},page,${JSON.stringify(profiles)});` : '';
        const result = await build({preserveSymlinks: true, bundle: true, write: false, minify: true, format: 'iife', target: 'es2020',
          stdin: {contents: `import {applyStartPage} from './src/start-page.js'; const page=applyStartPage(document, window, ${JSON.stringify(profiles)}); ${extra}`,
            resolveDir: root, loader: 'js'}});
        code = result.outputFiles[0].text.trim();
      }
      const pairs = JSON.stringify(streetProfiles()).replaceAll('<','\\u003c');
      return [{tag: 'script', children: code, injectTo: 'body-prepend'},
        {tag: 'script', children: '(' + showStreetPair.toString() + ')(' + pairs + ');', injectTo: 'body'}];
    },
  };
}

export default defineConfig(({command}) => {
  const build = command === 'build' ? buildId() : null;
  return {
    // Resolve shared files against the host so workers, local catalogues and Three.js use this app.
    resolve: {preserveSymlinks:true},
    worker: {plugins: () => [webgpuVite()]},
    optimizeDeps: {exclude:['three-mesh-bvh'],esbuildOptions:{preserveSymlinks:true}},
    define: build ? {__TILE_GENERATOR__: JSON.stringify(generatorHash()), __BUILD__: JSON.stringify(build)} : {},
    plugins: [webgpuVite(), socialPages(), startPageScript(build && postcardSettings(process.env.OPENING_BOARD, process.env.VITE_DEFAULT_SCENE)), ...(build ? [{
      name: 'version-file',
      generateBundle() { this.emitFile({type: 'asset', fileName: 'version.json', source: JSON.stringify(build) + '\n'}); },
    }] : [])],
  };
});
