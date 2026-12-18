// GPU benchmark and visual contact-sheet harness (ARCH1 blueprint 6.2). Deterministic views, 30 s of continuous
// camera motion per view and time, frame stats, per-pass times, VRAM, fallback detection, PNGs and a contact sheet.
//
//   node --preserve-symlinks --preserve-symlinks-main game/scripts/bench-webgpu.mjs --url https://vilnius.yiin.dev \
//     --suite fast|tour21|trolleybus|all --renderer webgl|webgpu --out <dir> [--gate laptop|5090] \
//     [--times 14:30,19:45,22:20] [--seconds 30] [--warm 5] [--only id,id] [--chrome <path>] [--vsync]
//
// Run it on a leased GPU host (dev-hosts pick --gpu). It needs only node and playwright-core. It exits 1 when
// software rendering is detected, a view fails, a WebGPU run falls back, or a --gate bar is missed.
// Without window.__vtProf (classic WebGL) it measures rAF intervals only.
import { chromium } from 'playwright-core'
import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'

const argv = process.argv.slice(2)
const arg = (k, d) => { const i = argv.indexOf('--' + k); return i >= 0 && i + 1 < argv.length ? argv[i + 1] : d }
const has = k => argv.includes('--' + k)
const here = dirname(fileURLToPath(import.meta.url))
const cfg = JSON.parse(readFileSync(arg('views', join(here, 'bench-webgpu-views.json')), 'utf8'))

const SUITES = { fast: ['fast'], tour21: ['tour21'], tour: ['tour21'], trolleybus: ['trolleybus'], follow: ['trolleybus'], all: ['fast', 'tour21', 'trolleybus'] }
const GATES = {
  laptop: { p95_ms: 16.67, low1_fps: 50, vram_mb: 8192, fallback: false },
  '5090': { p95_ms: 6.5, envelope_p95_ms: 5.5, fallback: false },
}
const SOFTWARE = /swiftshader|llvmpipe|softpipe|software|microsoft basic|basic render/i

const o = {
  url: arg('url', 'https://vilnius.yiin.dev'), suite: arg('suite', 'fast'), renderer: arg('renderer', 'webgl'),
  out: arg('out', 'bench-out'), gate: arg('gate', null), seconds: +arg('seconds', 30), warm: +arg('warm', 5),
  timeoutS: +arg('timeout', 240), chrome: arg('chrome', null), only: arg('only', null)?.split(',') ?? null,
}
if (!SUITES[o.suite]) throw new Error(`--suite must be one of ${Object.keys(SUITES).join('|')}`)
if (!['webgl', 'webgpu'].includes(o.renderer)) throw new Error('--renderer must be webgl or webgpu')
if (o.gate && !GATES[o.gate]) throw new Error('--gate must be laptop or 5090')
const timeList = arg('times', null)
const times = timeList
  ? timeList.split(',').map(t => { const c = t.includes(':') ? t : t.padStart(4, '0').replace(/(\d\d)(\d\d)/, '$1:$2'); return cfg.times.find(x => x.time === c) ?? { id: c.replace(':', ''), time: c, label: c } })
  : cfg.times

const r2 = v => v == null || !Number.isFinite(v) ? null : Math.round(v * 100) / 100
const bearing = (a, b) => { // degrees clockwise from north, a to b (lon, lat)
  const k = Math.cos(a[1] * Math.PI / 180)
  return (Math.atan2((b[0] - a[0]) * k, b[1] - a[1]) * 180 / Math.PI + 360) % 360
}

/** Frame statistics from rAF intervals in ms. 1% low = 1000 / mean of the slowest 1% intervals. */
function frameStats(iv) {
  const n = iv.length
  if (!n) return { frames: 0 }
  const s = [...iv].sort((a, b) => a - b), sum = iv.reduce((a, b) => a + b, 0)
  const at = p => s[Math.min(n - 1, Math.floor(p * n))]
  const slow = s.slice(Math.min(n - 1, Math.floor(n * 0.99)))
  return { frames: n, seconds: r2(sum / 1000), avg_fps: r2(1000 * n / sum), avg_ms: r2(sum / n), p50_ms: r2(at(.5)), p95_ms: r2(at(.95)),
    p99_ms: r2(at(.99)), max_ms: r2(s[n - 1]), low1_fps: r2(1000 / (slow.reduce((a, b) => a + b, 0) / slow.length)) }
}

/** Pull per-pass ms (any {name: number|{p95,ms,...}} map or [{name,...}] list) from one __vtProf snapshot. */
function passTimes(snap) {
  const src = snap?.passes ?? snap?.pass ?? null
  const out = {}
  const val = v => typeof v === 'number' ? v : v && typeof v === 'object' ? (v.p95 ?? v.ms ?? v.gpuMs ?? v.ema ?? null) : null
  if (Array.isArray(src)) for (const p of src) { const v = val(p); if (p?.name && v != null) out[p.name] = v }
  else if (src && typeof src === 'object') for (const [k, v] of Object.entries(src)) { const x = val(v); if (x != null) out[k] = x }
  return out
}

function nvidia(query) {
  try { return execFileSync('nvidia-smi', [`--query-gpu=${query}`, '--format=csv,noheader,nounits'], { encoding: 'utf8', timeout: 8000 }).trim().split('\n')[0] } catch { return null }
}
const vramUsedMb = () => { const v = +nvidia('memory.used'); return Number.isFinite(v) && v > 0 ? v : null }

mkdirSync(o.out, { recursive: true })
const tag = (id, t) => `${id}--${t.time.replace(':', '')}`

// ---- view lists -----------------------------------------------------------------------------------------------
function viewsFor(suite) {
  if (suite === 'fast') return cfg.fast.map(v => ({ ...v, suite, cam: v.cam }))
  if (suite === 'tour21') {
    const home = cfg.districtViews.street.lookAt, out = []
    for (const d of cfg.districts) {
      const st = cfg.districtViews.street, ae = cfg.districtViews.aerial
      out.push({ suite, id: `${d.id}-street`, label: `${d.nr} ${d.name} street`, motion: st.motion, district: d.id,
        cam: [d.lon, d.lat, st.distance, r2(bearing([d.lon, d.lat], home)), st.tilt] })
      out.push({ suite, id: `${d.id}-aerial`, label: `${d.nr} ${d.name} aerial`, motion: ae.motion, district: d.id,
        cam: [d.lon, d.lat, ae.distance, ae.heading, ae.tilt] })
    }
    return out
  }
  const f = cfg.follow
  return [{ suite, id: f.id, label: f.label, motion: 'follow', cam: f.startCam, follow: f }]
}
let views = SUITES[o.suite].flatMap(viewsFor)
if (o.only) views = views.filter(v => o.only.includes(v.id))

// ---- browser --------------------------------------------------------------------------------------------------
const flags = ['--headless=new', '--use-angle=vulkan', '--enable-features=Vulkan', '--enable-unsafe-webgpu', '--ignore-gpu-blocklist',
  '--enable-webgpu-developer-features', '--enable-gpu-rasterization', '--disable-background-timer-throttling',
  '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows', '--hide-scrollbars',
  ...(has('vsync') ? [] : ['--disable-gpu-vsync', '--disable-frame-rate-limit'])]
const { width, height } = cfg.viewport
const vramBase = vramUsedMb()
const log = []
let browser, ctx, page
// A fresh browser per cell: every cell starts from the same cold state and one browser crash costs one cell.
async function open() {
  browser = await chromium.launch({ executablePath: o.chrome ?? '/usr/bin/google-chrome-stable', headless: true, args: flags })
  ctx = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 1 })
  page = await ctx.newPage()
  page.on('console', m => { if (/error|warning/.test(m.type())) { log.push(m.text().slice(0, 240)); if (log.length > 30) log.shift() } })
  page.on('pageerror', e => { log.push('pageerror ' + String(e).slice(0, 240)); if (log.length > 30) log.shift() })
}
const close = () => browser?.close().catch(() => {})
await open()
const chromeVersion = browser.version()

/** Adapter facts from a blank page: the WebGL unmasked renderer and, when present, the WebGPU adapter. */
async function probeAdapter() {
  const p = await ctx.newPage()
  await p.goto('about:blank')
  const info = await p.evaluate(async () => {
    const r = { webgl: null, webgpu: null }
    const gl = document.createElement('canvas').getContext('webgl2')
    const e = gl?.getExtension('WEBGL_debug_renderer_info')
    r.webgl = gl ? { renderer: e ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER), vendor: e ? gl.getParameter(e.UNMASKED_VENDOR_WEBGL) : null } : null
    try {
      const a = await navigator.gpu?.requestAdapter()
      if (a) { const i = a.info ?? (await a.requestAdapterInfo?.()) ?? {}
        r.webgpu = { vendor: i.vendor, architecture: i.architecture, device: i.device, description: i.description, isFallbackAdapter: !!(a.isFallbackAdapter ?? i.isFallbackAdapter),
          timestampQuery: a.features.has('timestamp-query') } }
    } catch (err) { r.webgpuError = String(err).slice(0, 160) }
    return r
  })
  await p.close()
  const names = [info.webgl?.renderer, info.webgl?.vendor, info.webgpu?.description, info.webgpu?.device, info.webgpu?.vendor].filter(Boolean).join(' ')
  info.software = !info.webgl || SOFTWARE.test(names) || !!info.webgpu?.isFallbackAdapter
  if (o.renderer === 'webgpu' && !info.webgpu) info.software = true
  return info
}

const adapter = await probeAdapter()
await close()
console.log('adapter', JSON.stringify(adapter))
const report = { tool: 'bench-webgpu.mjs', date: new Date().toISOString(), url: o.url, suite: o.suite, renderer: o.renderer, gate: o.gate,
  seconds: o.seconds, warm_s: o.warm, viewport: `${width}x${height}@1`, chrome: chromeVersion, flags, adapter,
  gpu_name: nvidia('name'), vram_baseline_mb: vramBase, cells: [], failures: [] }
const save = () => writeFileSync(join(o.out, 'bench.json'), JSON.stringify(report, null, 1))
if (adapter.software) {
  report.failures.push('software rendering detected (SwiftShader/llvmpipe or no hardware adapter); the run is invalid')
  save(); await close(); console.error('FAIL: ' + report.failures[0]); process.exit(1)
}

// ---- one cell -------------------------------------------------------------------------------------------------
// In-page loop: drives the camera and records rAF intervals. Returns when the time is up.
const sampler = async ({ motion, seconds, follow }) => {
  const cam = window.__viewer.camera, deg = Math.PI / 180
  const iv = [], snaps = [], t0 = performance.now()
  let last = null, tickAt = t0, id = null, notes = {}
  if (motion === 'follow') {
    const t = window.__viewer.debug.traffic, model = window.__viewer.debug.streaming.model
    const [bx, bz] = model.project(follow.near)
    const moving = t.transitTrips().filter(x => x.mode === follow.mode && x.simulated)
      .map(x => ({ x, s: t.transitState(x.id) })).filter(v => v.s && !v.s.stopped && v.s.speed > 2)
      .map(v => { const [px, pz] = model.project(v.s.xy); return { id: v.x.id, d: Math.hypot(px - bx, pz - bz) } }).sort((a, b) => a.d - b.d)
    if (!moving.length) return { error: 'no moving ' + follow.mode }
    id = moving[0].id; notes = { trip: id, start_distance_m: Math.round(moving[0].d), moving_candidates: moving.length }
  }
  const snapTimer = setInterval(() => { try { const s = window.__vtProf?.snapshot?.(); if (s) snaps.push(JSON.parse(JSON.stringify(s))) } catch {} }, 1000)
  const dir = (() => { const p = cam.pose(), dx = p.target.x - p.position[0], dz = p.target.z - p.position[2], l = Math.hypot(dx, dz) || 1; return [dx / l, dz / l] })()
  await new Promise(done => {
    const step = now => {
      if (last != null) iv.push(now - last)
      last = now
      const e = (now - t0) / 1000, dt = (now - tickAt) / 1000
      tickAt = now
      const p = cam.pose()
      try {
        if (motion === 'orbit') cam.flyTo({ azimuth: p.azimuth + dt * 360 / Math.max(60, seconds * 2) * deg }, { instant: true })      // half-turn in the run
        else if (motion === 'dolly') cam.flyTo({ target: { x: p.target.x + dir[0] * 6 * dt, z: p.target.z + dir[1] * 6 * dt } }, { instant: true }) // 6 m/s
        else if (motion === 'follow') {
          const s = window.__viewer.debug.traffic.transitState(id)
          if (s) { const [x, z] = window.__viewer.debug.streaming.model.project(s.xy); cam.flyTo({ target: { x, z }, distance: follow.distance, polar: follow.tilt * deg }, { instant: true }) }
        }
      } catch (err) { notes.motionError = String(err).slice(0, 120) }
      if (e < seconds) requestAnimationFrame(step); else done()
    }
    requestAnimationFrame(step)
  })
  clearInterval(snapTimer)
  return { iv, snaps, notes, backend: window.__vtBackend ?? null, hasProf: !!window.__vtProf,
    heap_mb: performance.memory ? Math.round(performance.memory.usedJSHeapSize / 1048576) : null }
}

async function runCell(view, t) {
  const cell = { suite: view.suite, view: view.id, label: view.label, time_id: t.id, time: t.time, motion: view.motion }
  const u = new URL(o.url)
  const set = { cam: view.cam.join(','), time: t.time, season: 'summer', hud: '0', renderer: o.renderer, survey: '0' }
  if (view.motion === 'follow') set.perf = '1'
  for (const [k, v] of Object.entries(set)) u.searchParams.set(k, v)
  cell.page_url = u.toString()
  const started = Date.now()
  try {
    await open()
    await page.goto(cell.page_url, { waitUntil: 'load', timeout: o.timeoutS * 1000 })
    await page.waitForFunction(() => window.__sceneReady, null, { timeout: o.timeoutS * 1000 })
    await page.evaluate(ms => Promise.race([window.__sceneReady, new Promise((_, j) => setTimeout(() => j(new Error('sceneReady timeout')), ms))]), o.timeoutS * 1000)
    await page.waitForFunction(() => !window.__vtProf?.snapshot?.()?.uploadBacklog, null, { timeout: 60000 }).catch(() => {})
    cell.scene_ready_s = r2((Date.now() - started) / 1000)
    await page.evaluate(() => window.__viewer?.camera?.settle?.()).catch(() => {})
    if (view.motion === 'follow') await page.waitForFunction(() => window.__viewer?.debug?.traffic?.transitTrips?.().some(x => x.simulated), null, { timeout: 120000 }).catch(() => { throw new Error('no simulated transit trips appeared in 120 s (is the transit simulation on in this build?)') })
    await page.waitForTimeout(o.warm * 1000)
    const vramPoll = []
    const poll = setInterval(() => { const v = vramUsedMb(); if (v != null) vramPoll.push(v) }, 1000)
    let m
    try {
      m = await page.evaluate(`(${sampler.toString()})(${JSON.stringify({ motion: view.motion, seconds: o.seconds, follow: view.follow ?? null })})`)
    } finally { clearInterval(poll) }
    if (m.error) throw new Error(m.error)
    Object.assign(cell, { frame: frameStats(m.iv), notes: m.notes, has_vtprof: m.hasProf, backend: m.backend, js_heap_mb: m.heap_mb })
    const passes = {}
    for (const s of m.snaps) for (const [k, v] of Object.entries(passTimes(s))) (passes[k] ??= []).push(v)
    cell.pass_p95_ms = Object.fromEntries(Object.entries(passes).map(([k, a]) => [k, r2([...a].sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(.95 * a.length))])]))
    const last = m.snaps.at(-1)
    if (last) { cell.vtprof_last = last; cell.envelope_p95_ms = r2(last.gpu?.p95 ?? last.gpuEnvelope?.p95 ?? last.envelope?.p95 ?? null) }
    const peak = vramPoll.length ? Math.max(...vramPoll) : null
    cell.vram_peak_mb = peak != null && vramBase != null ? peak - vramBase : peak
    cell.vram_total_peak_mb = peak
    const fellBack = o.renderer === 'webgpu' ? m.backend?.backend !== 'webgpu' : false
    cell.fallback = { backend: m.backend, fell_back: fellBack || (m.backend?.reason != null && o.renderer === 'webgpu') }
    const png = `${tag(view.id, t)}.png`
    await page.screenshot({ path: join(o.out, png) })
    cell.png = png
  } catch (e) {
    cell.error = String(e).slice(0, 300)
    cell.console = log.slice(-6)
    try { await page.screenshot({ path: join(o.out, `${tag(view.id, t)}-ERR.png`) }) } catch {}
  }
  await close()
  cell.wall_s = r2((Date.now() - started) / 1000)
  return cell
}

// ---- gate -----------------------------------------------------------------------------------------------------
function gateCell(c) {
  const bad = []
  if (c.error) return [`error: ${c.error}`]
  if (c.fallback?.fell_back) bad.push(`fell back to ${c.fallback.backend?.backend ?? 'unknown'} (${c.fallback.backend?.reason ?? 'no reason'})`)
  const g = GATES[o.gate]
  if (!g) return bad
  const f = c.frame
  if (g.p95_ms != null && f.p95_ms > g.p95_ms) bad.push(`p95 ${f.p95_ms} ms > ${g.p95_ms}`)
  if (g.low1_fps != null && f.low1_fps < g.low1_fps) bad.push(`1% low ${f.low1_fps} fps < ${g.low1_fps}`)
  if (g.vram_mb != null && c.vram_peak_mb != null && c.vram_peak_mb > g.vram_mb) bad.push(`VRAM ${c.vram_peak_mb} MB > ${g.vram_mb}`)
  if (g.envelope_p95_ms != null && c.envelope_p95_ms != null && c.envelope_p95_ms > g.envelope_p95_ms) bad.push(`GPU envelope p95 ${c.envelope_p95_ms} ms > ${g.envelope_p95_ms}`)
  return bad
}

// ---- contact sheet (views x times grid, rendered by the browser itself) ---------------------------------------
async function contactSheet(cells) {
  const ids = [...new Set(cells.map(c => c.view))], cols = times.length, th = 270, tw = 480, lab = 54
  const by = new Map(cells.map(c => [c.view + '|' + c.time_id, c]))
  const esc = s => String(s ?? '').replace(/[&<>"]/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch])
  const img = c => c?.png ? `data:image/png;base64,${readFileSync(join(o.out, c.png)).toString('base64')}` : null
  const rows = ids.map(id => `<tr><th>${esc(cells.find(c => c.view === id)?.label)}</th>${times.map(t => {
    const c = by.get(id + '|' + t.id), src = img(c)
    const cap = !c ? 'not run' : c.error ? 'ERROR' : `${c.frame.avg_fps} fps · p95 ${c.frame.p95_ms} ms · 1% low ${c.frame.low1_fps}`
    return `<td class="${c?.gate_failures?.length || c?.error ? 'bad' : ''}">${src ? `<img src="${src}">` : '<div class="none"></div>'}<div class="cap">${esc(t.label)} ${esc(t.time)} · ${esc(cap)}</div></td>`
  }).join('')}</tr>`).join('')
  const head = `${o.suite} · ${o.renderer} · ${report.gpu_name ?? ''} · ${o.url} · ${report.date.slice(0, 16)}Z`
  const html = `<!doctype html><meta charset=utf-8><style>body{margin:0;background:#101214;color:#e8e8e8;font:13px system-ui}h1{font:600 16px system-ui;margin:10px 12px}
table{border-collapse:collapse}th{width:130px;text-align:left;padding:4px 8px;vertical-align:top;font-weight:600}td{padding:3px;vertical-align:top}
img,.none{width:${tw}px;height:${th}px;display:block;object-fit:cover;background:#222}.cap{height:${lab / 2 | 0}px;padding:3px 2px;font-size:12px;color:#b8c0c8}td.bad .cap{color:#ff8a80}</style>
<h1>${esc(head)}</h1><table>${rows}</table>`
  await open()
  const p = page
  await p.setViewportSize({ width: 140 + cols * (tw + 8), height: 60 + ids.length * (th + 40) })
  await p.setContent(html, { waitUntil: 'load' })
  await p.screenshot({ path: join(o.out, 'contact-sheet.png'), fullPage: true })
}

// ---- run ------------------------------------------------------------------------------------------------------
for (const view of views) for (const t of times) {
  const c = await runCell(view, t)
  c.gate_failures = gateCell(c)
  report.cells.push(c)
  console.log(JSON.stringify({ view: view.id, time: t.time, fps: c.frame?.avg_fps, p95: c.frame?.p95_ms, low1: c.frame?.low1_fps, max: c.frame?.max_ms,
    vram_mb: c.vram_peak_mb, prof: c.has_vtprof, fail: c.gate_failures }))
  save()
}
const ok = report.cells.filter(c => !c.error)
const pool = k => ok.map(c => c.frame?.[k]).filter(v => v != null)
report.summary = {
  cells: report.cells.length, errors: report.cells.length - ok.length,
  worst_p95_ms: r2(Math.max(...pool('p95_ms'))), worst_low1_fps: r2(Math.min(...pool('low1_fps'))), min_avg_fps: r2(Math.min(...pool('avg_fps'))),
  mean_avg_fps: r2(pool('avg_fps').reduce((a, b) => a + b, 0) / Math.max(1, pool('avg_fps').length)),
  worst_max_ms: r2(Math.max(...pool('max_ms'))), vram_peak_mb: Math.max(0, ...ok.map(c => c.vram_peak_mb ?? 0)),
}
report.failures.push(...report.cells.flatMap(c => c.gate_failures.map(f => `${c.view} @ ${c.time}: ${f}`)))
report.pass = report.failures.length === 0
try { await contactSheet(report.cells); report.contact_sheet = 'contact-sheet.png' } catch (e) { report.failures.push('contact sheet failed: ' + String(e).slice(0, 160)); report.pass = false }
save()
await close()
console.log('summary', JSON.stringify(report.summary))
if (!report.pass) { console.error('FAIL\n' + report.failures.join('\n')); process.exit(1) }
console.log('PASS')
