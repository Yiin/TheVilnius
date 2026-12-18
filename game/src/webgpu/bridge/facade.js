// The object Tyaicoon gets from `new THREE.WebGLRenderer()` on the WebGPU backend (ARCH1 2.3). It stores
// renderer state, walks each rendered scene the way three does (matrices, layers, frustum, render hooks,
// shadow-map hooks, uploads), hands the result to the engine and routes WebGL-only work to a lazily created
// helper WebGLRenderer. No DOM work at import; Node tests drive it with a fake canvas and engine.
//
// Engine interface (every member optional; P2-09 engine.js implements it):
//   frame(scene, camera, {draws, lights, facade}) -> {calls, triangles}?  draw and present one view frame
//   present()                         re-present while TAA history settles (no render call this tick)
//   upload(geometry, object)          convert a geometry; the facade then calls each attribute's onUploadCallback
//   shadow(light, scene, camera)      a shadow map refresh three would have rendered
//   texWrite(texture, write), generateMipmap(texture), initTexture(texture)   writes through getContext()
//   resize(width, height, pixelRatio), clear(color, depth, stencil), dispose()
//   memory -> {geometries, textures}  counters for info.memory
import {Color, Frustum, Matrix4, Object3D, Sphere} from 'three';
import {TextureToken, createGlWrapper} from './gl-wrapper.js';

// The explicit member table. webgpu-bridge.test.js fails when Tyaicoon uses a renderer member not listed here.
export const FACADE_MEMBERS = Object.freeze([
  'domElement', 'setSize', 'setPixelRatio', 'getSize', 'getPixelRatio', 'getDrawingBufferSize', 'setViewport',
  'render', 'setAnimationLoop',
  'toneMappingExposure', 'toneMapping', 'outputColorSpace', 'autoClear', 'autoClearColor', 'autoClearDepth',
  'autoClearStencil', 'debug', 'shadowMap',
  'getRenderTarget', 'setRenderTarget', 'setClearColor', 'getClearColor', 'getClearAlpha', 'setClearAlpha',
  'clear', 'clearColor', 'clearDepth', 'clearStencil', 'capabilities', 'dispose',
  'initTexture', 'state', 'compile', 'compileAsync', 'properties', 'getContext', 'info',
  'readRenderTargetPixels', 'readRenderTargetPixelsAsync',
]);

// Sky blue: what the WebGPU canvas shows until the engine (P2-09) draws the city.
export const SKY_BLUE = Object.freeze({r: 0.529, g: 0.808, b: 0.922, a: 1});
// Frames re-presented after the last render call, so TAA history settles (ARCH1 2.3, setAnimationLoop).
export const SETTLE_FRAMES = 16;

// gpu-upload.js pre-upload proxy scene: overrideMaterial set and every child drawing nothing.
export function isPreUploadScene(scene) {
  const children = scene?.children ?? [];
  return Boolean(scene?.overrideMaterial) && children.length > 0
    && children.every(child => child.geometry?.drawRange?.count === 0);
}

const sourceOf = attribute => attribute.isInterleavedBufferAttribute ? attribute.data : attribute;

function attributesOf(object) {
  const geometry = object.geometry;
  const list = [geometry.index, ...Object.values(geometry.attributes)];
  for (const morph of Object.values(geometry.morphAttributes ?? {})) list.push(...morph);
  if (object.isInstancedMesh) list.push(object.instanceMatrix, object.instanceColor);
  return list.filter(Boolean).map(sourceOf);
}

// Three's WebGLShadowMap.render minus the drawing: the engine gets the refresh and needsUpdate clears as in
// three. Tyaicoon wraps this method (cascades.js beforeCascade hooks, perf.js counters).
function shadowMapOf(engine) {
  return {
    enabled: false, autoUpdate: true, needsUpdate: false, type: 1,
    render(lights, scene, camera) {
      if (!this.enabled || (!this.autoUpdate && !this.needsUpdate) || lights.length === 0) return;
      for (const light of lights) {
        const shadow = light.shadow;
        if (!shadow || (!shadow.autoUpdate && !shadow.needsUpdate)) continue;
        engine?.shadow?.(light, scene, camera);
        shadow.needsUpdate = false;
      }
      this.needsUpdate = false;
    },
  };
}

function infoOf() {
  const render = {frame: 0, calls: 0, triangles: 0, points: 0, lines: 0};
  return {
    autoReset: true, memory: {geometries: 0, textures: 0}, render, programs: [],
    reset() { render.calls = 0; render.triangles = 0; render.points = 0; render.lines = 0; },
  };
}

// WebGL2-like values that keep Tyaicoon on its normal path.
function capabilitiesOf(limits = {}) {
  return {
    isWebGL2: true, precision: 'highp', logarithmicDepthBuffer: false, reversedDepthBuffer: false,
    maxTextures: 16, maxVertexTextures: 16, maxTextureSize: limits.maxTextureDimension2D ?? 8192,
    maxCubemapSize: limits.maxTextureDimension2D ?? 8192, maxAttributes: limits.maxVertexAttributes ?? 16,
    maxVertexUniforms: 4096, maxVaryings: 30, maxFragmentUniforms: 1024, maxSamples: 4, vertexTextures: true,
    getMaxAnisotropy: () => 16, getMaxPrecision: () => 'highp',
    textureFormatReadable: () => true, textureTypeReadable: () => true,
  };
}

/**
 * The facade Proxy. canvas: the WebGPU canvas. helper: () => a WebGLRenderer on its own canvas (created on
 * first use). presenter: the owner (unknownMembers, firstFrame, fail). raf/caf: the frame clock.
 */
export function createFacade({canvas, engine = null, helper, presenter, limits, raf, caf}) {
  let helperRenderer = null;
  const getHelper = () => (helperRenderer ??= helper());
  let width = canvas.width, height = canvas.height, pixelRatio = 1;
  let target = null, targetFace = 0, targetMip = 0;
  const viewport = {x: 0, y: 0, width, height};
  const clearColor = new Color(0x000000);
  let clearAlpha = 1;
  const records = new WeakMap();
  const uploaded = new WeakMap();  // attribute or interleaved buffer -> version the engine has
  const glw = createGlWrapper({helperGl: () => getHelper().getContext(), engine, isLost: () => Boolean(presenter.failed)});
  const frustum = new Frustum(), projScreen = new Matrix4(), tmpSphere = new Sphere();
  const outBuf = {draws: [], lights: [], shadows: []};
  let loop = null, rafId = null, rendered = false, settle = 0;

  // Zero-allocation fast path: only collect stale attributes when a version actually changed.
  function staleAttributesOf(object) {
    const geometry = object.geometry;
    let stale = null;
    const check = attr => {
      if (!attr) return;
      const src = sourceOf(attr);
      if (uploaded.get(src) !== src.version) (stale ??= []).push(src);
    };
    check(geometry.index);
    const attrs = geometry.attributes;
    for (const k in attrs) check(attrs[k]);
    const morphs = geometry.morphAttributes;
    if (morphs) {
      for (const k in morphs) {
        const list = morphs[k];
        if (list) for (let i = 0; i < list.length; i++) check(list[i]);
      }
    }
    if (object.isInstancedMesh) {
      check(object.instanceMatrix);
      check(object.instanceColor);
    }
    return stale;
  }

  // Engine conversion first, then three's onUploadCallback (Tyaicoon frees arrays there, ARCH1 2.5).
  function upload(object) {
    if (!object.geometry?.attributes) return;
    const stale = staleAttributesOf(object);
    if (!stale) return;
    engine?.upload?.(object.geometry, object);
    for (let i = 0; i < stale.length; i++) {
      const source = stale[i];
      uploaded.set(source, source.version);
      source.onUploadCallback?.();
    }
  }

  // Copy the state Tyaicoon set on the facade to the helper before a forwarded call.
  function syncHelper() {
    const h = getHelper();
    h.autoClear = facade.autoClear;
    h.toneMapping = facade.toneMapping;
    h.toneMappingExposure = facade.toneMappingExposure;
    h.outputColorSpace = facade.outputColorSpace;
    h.shadowMap.enabled = false;
    h.setClearColor(clearColor, clearAlpha);
    h.setRenderTarget(target, targetFace, targetMip);
    return h;
  }

  // Fast frustum test: never trigger a 20-65 ms synchronous computeBoundingSphere() on newly arriving
  // large tile meshes or InstancedMeshes (GPU cull.js frustum-culls every draw using pool.js entry.sphere).
  // Unit-scale axis-aligned matrices skip Sphere.applyMatrix4()'s 3x Math.sqrt(getMaxScaleOnAxis).
  function sphereInFrustumFast(bs, matrixWorld) {
    const e = matrixWorld.elements;
    const c = bs.center;
    if (e[0] === 1 && e[5] === 1 && e[10] === 1 && e[1] === 0 && e[2] === 0 && e[4] === 0 && e[6] === 0 && e[8] === 0 && e[9] === 0) {
      tmpSphere.center.set(c.x + e[12], c.y + e[13], c.z + e[14]);
      tmpSphere.radius = bs.radius;
    } else {
      tmpSphere.copy(bs).applyMatrix4(matrixWorld);
    }
    return frustum.intersectsSphere(tmpSphere);
  }

  function fastIntersectsObject(object) {
    if (object.isInstancedMesh) {
      if (object.boundingSphere === null) {
        if (object.count > 64) return true;
        object.computeBoundingSphere();
      }
      if (!object.boundingSphere) return true;
      return sphereInFrustumFast(object.boundingSphere, object.matrixWorld);
    }
    const geo = object.geometry;
    if (!geo) return true;
    if (geo.boundingSphere === null) {
      const pos = geo.attributes?.position;
      if (pos && pos.count > 2048) return true;
      geo.computeBoundingSphere();
    }
    if (!geo.boundingSphere) return true;
    return sphereInFrustumFast(geo.boundingSphere, object.matrixWorld);
  }

  // Fast matrixWorld update: skips hidden subtrees and already-synced static tile/massing groups.
  function allChildrenStatic(children) {
    for (let i = 0, len = children.length; i < len; i++) {
      const c = children[i];
      if (c.matrixAutoUpdate !== false || c.children.length > 0) return false;
    }
    return true;
  }

  const DEFAULT_UPDATE_MATRIX = Object3D.prototype.updateMatrix;
  function updateVisibleMatrices(object, force) {
    if (object.visible === false) return;
    if (object.matrixAutoUpdate) {
      const p = object.position, q = object.quaternion, s = object.scale;
      if (p && q && s && object.updateMatrix === DEFAULT_UPDATE_MATRIX) {
        let m = object.__vtM;
        const px = p.x, py = p.y, pz = p.z;
        const qx = q._x ?? q.x, qy = q._y ?? q.y, qz = q._z ?? q.z, qw = q._w ?? q.w;
        const sx = s.x, sy = s.y, sz = s.z;
        if (!m || m[0] !== px || m[1] !== py || m[2] !== pz || m[3] !== qx || m[4] !== qy || m[5] !== qz || m[6] !== qw
            || m[7] !== sx || m[8] !== sy || m[9] !== sz) {
          if (!m) m = object.__vtM = new Float64Array(10);
          m[0] = px; m[1] = py; m[2] = pz;
          m[3] = qx; m[4] = qy; m[5] = qz; m[6] = qw;
          m[7] = sx; m[8] = sy; m[9] = sz;
          object.updateMatrix();
        }
      } else {
        object.updateMatrix();
      }
    }
    if (object.matrixWorldNeedsUpdate || force) {
      if (object.parent === null) object.matrixWorld.copy(object.matrix);
      else object.matrixWorld.multiplyMatrices(object.parent.matrixWorld, object.matrix);
      object.matrixWorldNeedsUpdate = false;
      force = true;
    }
    const children = object.children;
    const len = children.length;
    if (len === 0) return;
    if (!force && object.matrixAutoUpdate === false && object.__vtStaticLen === len) return;
    for (let i = 0; i < len; i++) updateVisibleMatrices(children[i], force);
    if (object.matrixAutoUpdate === false && object.name && (object.name.startsWith('tile ') || object.name === 'City massing (M)' || object.name === 'Base layer (L0)')) {
      if (allChildrenStatic(children)) object.__vtStaticLen = len;
    }
  }

  // Three's projectObject: visibility, layers, LOD, frustum, lights.
  function project(object, camera, out) {
    if (object.visible === false) return;
    if (object.layers.test(camera.layers)) {
      if (object.isLOD && object.autoUpdate === true) object.update(camera);
      if (object.isLight) {
        out.lights.push(object);
        if (object.castShadow) out.shadows.push(object);
      } else if (object.isSprite) {
        if (!object.frustumCulled || frustum.intersectsSprite(object)) out.draws.push(object);
      } else if (object.isMesh || object.isLine || object.isPoints) {
        if (!object.frustumCulled || fastIntersectsObject(object)) out.draws.push(object);
      }
    }
    const children = object.children;
    for (let i = 0, len = children.length; i < len; i++) project(children[i], camera, out);
  }

  // Each material three would draw for this object, with its group.
  function eachMaterial(object, fn) {
    const material = object.material;
    if (Array.isArray(material)) {
      const groups = object.geometry?.groups;
      if (groups) {
        for (let i = 0, len = groups.length; i < len; i++) {
          const group = groups[i];
          const m = material[group.materialIndex];
          if (m?.visible) fn(m, group);
        }
      }
    } else if (material?.visible) fn(material, null);
  }

  function frame(scene, camera) {
    if (facade.info.autoReset) facade.info.reset();
    facade.info.render.frame++;
    if (scene.matrixWorldAutoUpdate === true) updateVisibleMatrices(scene, false);
    if (camera.parent === null && camera.matrixWorldAutoUpdate === true) camera.updateMatrixWorld();
    scene.onBeforeRender(facade, scene, camera, target);
    projScreen.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    frustum.setFromProjectionMatrix(projScreen);
    const out = outBuf;
    out.draws.length = 0;
    out.lights.length = 0;
    out.shadows.length = 0;
    project(scene, camera, out);
    facade.shadowMap.render(out.shadows, scene, camera);
    for (let i = 0, len = out.draws.length; i < len; i++) {
      const object = out.draws[i];
      eachMaterial(object, (material, group) => object.onBeforeRender(facade, scene, camera, object.geometry, material, group));
      upload(object);
    }
    const stats = engine?.frame?.(scene, camera, {draws: out.draws, lights: out.lights, facade});
    for (let i = 0, len = out.draws.length; i < len; i++) {
      const object = out.draws[i];
      eachMaterial(object, (material, group) => object.onAfterRender(facade, scene, camera, object.geometry, material, group));
    }
    scene.onAfterRender(facade, scene, camera, target);
    // Only three's shadow render clears these; without it cascades.pending() never drains (ARCH1 9).
    for (let i = 0, len = out.shadows.length; i < len; i++) {
      const light = out.shadows[i];
      if (light.shadow) light.shadow.needsUpdate = false;
    }
    facade.shadowMap.needsUpdate = false;
    if (stats) {
      facade.info.render.calls += stats.calls ?? 0;
      facade.info.render.triangles += stats.triangles ?? 0;
    }
    if (engine?.memory) Object.assign(facade.info.memory, engine.memory);
    rendered = true;
    settle = SETTLE_FRAMES;
    presenter.firstFrame?.();
  }

  function tick(time) {
    if (!loop) { rafId = null; return; }
    rafId = raf(tick);
    rendered = false;
    loop?.(time);
    if (!rendered && (settle > 0 || engine?.hasPendingWork?.())) {
      if (settle > 0) settle--;
      engine?.present?.();
    }
  }

  function applySize() {
    canvas.width = Math.floor(width * pixelRatio);
    canvas.height = Math.floor(height * pixelRatio);
    engine?.resize?.(width, height, pixelRatio);
  }

  const facade = {
    domElement: canvas,
    setSize(w, h, updateStyle = true) {
      width = w; height = h;
      Object.assign(viewport, {x: 0, y: 0, width: w, height: h});
      applySize();
      if (updateStyle !== false && canvas.style) { canvas.style.width = w + 'px'; canvas.style.height = h + 'px'; }
    },
    setPixelRatio(value) { if (value === undefined) return; pixelRatio = value; applySize(); },
    getSize: out => out.set(width, height),
    getPixelRatio: () => pixelRatio,
    getDrawingBufferSize: out => out.set(width * pixelRatio, height * pixelRatio).floor(),
    setViewport(x, y, w, h) {
      if (x?.isVector4) Object.assign(viewport, {x: x.x, y: x.y, width: x.z, height: x.w});
      else Object.assign(viewport, {x, y, width: w, height: h});
    },

    render(scene, camera) {
      if (presenter.failed) return;
      if (target) {
        if (isPreUploadScene(scene)) { for (const child of scene.children) upload(child); return; }
        syncHelper().render(scene, camera);
        return;
      }
      try {
        frame(scene, camera);
      } catch (error) {
        // Before the first presented frame a failure falls back to WebGL (ARCH1 2.4); after it, it is a bug.
        if (presenter.presented) throw error;
        presenter.fail?.(error);
      }
    },
    setAnimationLoop(fn) {
      loop = fn ?? null;
      if (loop && rafId === null) rafId = raf(tick);
      if (!loop && rafId !== null) { caf(rafId); rafId = null; }
    },

    toneMappingExposure: 1, toneMapping: 0, outputColorSpace: 'srgb',
    autoClear: true, autoClearColor: true, autoClearDepth: true, autoClearStencil: true,
    debug: {checkShaderErrors: true, onShaderError: null},
    shadowMap: shadowMapOf(engine),

    getRenderTarget: () => target,
    setRenderTarget(renderTarget, activeCubeFace = 0, activeMipmapLevel = 0) {
      target = renderTarget ?? null; targetFace = activeCubeFace; targetMip = activeMipmapLevel;
    },
    setClearColor(color, alpha = 1) { clearColor.set(color); clearAlpha = alpha; },
    getClearColor: out => out.copy(clearColor),
    getClearAlpha: () => clearAlpha,
    setClearAlpha(alpha) { clearAlpha = alpha; },
    clear(color = true, depth = true, stencil = true) {
      if (target) syncHelper().clear(color, depth, stencil);
      else engine?.clear?.(color, depth, stencil);
    },
    clearColor() { facade.clear(true, false, false); },
    clearDepth() { facade.clear(false, true, false); },
    clearStencil() { facade.clear(false, false, true); },
    capabilities: capabilitiesOf(limits),
    dispose() {
      facade.setAnimationLoop(null);
      engine?.dispose?.();
      helperRenderer?.dispose();
    },

    initTexture(texture) {
      engine?.initTexture?.(texture);
      if (texture) {
        const rec = facade.properties.get(texture);
        rec.__version = texture.version;
        if (texture.source?.dataReady !== false) texture.onUpdate?.(texture);
      }
    },
    state: {bindTexture: (glTarget, handle) => glw.bind(glTarget, handle)},
    // shader-compile.js iterates the result; the engine builds its pipelines itself.
    compile: () => new Set(),
    compileAsync: async scene => scene,
    properties: {
      get(object) {
        let record = records.get(object);
        if (!record) {
          record = object?.isTexture ? {__webglTexture: new TextureToken(object)} : {};
          records.set(object, record);
        }
        return record;
      },
    },
    getContext: () => glw.gl,
    info: infoOf(),

    // Impostor bakes render into helper targets and read them back there.
    readRenderTargetPixels(...args) { getHelper().readRenderTargetPixels(...args); },
    readRenderTargetPixelsAsync(...args) { return getHelper().readRenderTargetPixelsAsync(...args); },
  };

  return new Proxy(facade, {
    get(object, name) {
      if (name in object) return object[name];
      // Promise resolution probes `then`; never forward it (or symbols) to the helper.
      if (typeof name === 'symbol' || name === 'then') return undefined;
      presenter.unknown?.(name);
      const h = getHelper();
      const value = h[name];
      return typeof value === 'function' ? value.bind(h) : value;
    },
    // Tyaicoon replaces members (shader-compile.js sets compileAsync); keep them on the facade.
    set(object, name, value) { object[name] = value; return true; },
  });
}

/**
 * The presenter bootstrap.js installs as globalThis.__vtPresenter. Its first facade() call returns the facade;
 * later calls return null, so any second renderer is a real WebGLRenderer. onFail(reason, {presented}) runs
 * once: before the first frame for any failure, after it for device loss (bootstrap reloads with WebGL).
 */
export function createPresenter({canvas, engine = null, helper, limits, onFail = () => {}, onFirstFrame = () => {},
  raf = globalThis.requestAnimationFrame?.bind(globalThis), caf = globalThis.cancelAnimationFrame?.bind(globalThis)}) {
  const presenter = {
    canvas, engine, unknownMembers: new Map(), presented: false, failed: null, created: null,
    facade() {
      if (presenter.created) return null;
      presenter.created = createFacade({canvas, engine, helper, presenter, limits, raf, caf});
      return presenter.created;
    },
    unknown(name) {
      const count = presenter.unknownMembers.get(name) ?? 0;
      if (!count) console.warn(`WebGPU facade: renderer.${String(name)} goes to the helper WebGLRenderer.`);
      presenter.unknownMembers.set(name, count + 1);
    },
    firstFrame() {
      if (presenter.presented) return;
      presenter.presented = true;
      onFirstFrame();
    },
    fail(reason) {
      if (presenter.failed) return;
      presenter.failed = reason ?? 'unknown';
      onFail(presenter.failed, {presented: presenter.presented});
    },
  };
  return presenter;
}

// The engine until P2-09: every frame and settle frame clears the canvas to sky blue.
export function createClearEngine({device, context, format}) {
  context.configure({device, format, alphaMode: 'opaque'});
  const present = () => {
    const encoder = device.createCommandEncoder({label: 'vt clear'});
    const pass = encoder.beginRenderPass({colorAttachments: [{
      view: context.getCurrentTexture().createView(), clearValue: SKY_BLUE, loadOp: 'clear', storeOp: 'store'}]});
    pass.end();
    device.queue.submit([encoder.finish()]);
  };
  return {frame() { present(); return {calls: 0, triangles: 0}; }, present, dispose() { context.unconfigure(); }};
}
