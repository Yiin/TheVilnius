// What facade.getContext() returns (ARCH1 2.3). Tyaicoon writes texture rows itself: the impostor atlas
// (tree-impostors.js, after initTexture) and sliced data uploads (gpu-upload.js). Both bind the fake
// __webglTexture handle from facade.properties and call texSubImage2D. While such a token is bound, the
// writes go to engine.texWrite; every other call goes to the helper WebGL context, created on first use.

// The fake __webglTexture handle for one three texture.
export class TextureToken {
  constructor(texture) { this.texture = texture; }
}

const TEXTURE_2D = 0x0de1;

// Arguments of texImage2D / texSubImage2D as one record. The typed-array forms only: Tyaicoon writes rows
// from typed arrays; a call with an image source keeps `source` and no `data`.
function subImage(args) {
  const [, level, x, y, width, height, format, type, data, offset = 0] = args;
  if (ArrayBuffer.isView(data) || data === null) return {level, x, y, width, height, format, type, data, offset};
  return {level, x, y, format: width, type: height, source: format};
}
function image(args) {
  if (args.length >= 9) {
    const [, level, internalFormat, width, height, , format, type, data, offset = 0] = args;
    return {level, x: 0, y: 0, width, height, internalFormat, format, type, data, offset};
  }
  const [, level, internalFormat, format, type, source] = args;
  return {level, x: 0, y: 0, internalFormat, format, type, source};
}

// helperGl: () => the helper WebGL2 context. engine: optional texWrite(texture, write), generateMipmap(texture).
// isLost: () => true after the WebGPU device is lost.
export function createGlWrapper({helperGl, engine = null, isLost = () => false}) {
  let bound = null;   // the TextureToken bound to TEXTURE_2D, or null
  const unpack = {};  // pixelStorei state while a token is bound
  const own = {};     // properties Tyaicoon sets on the context (completionStalled, ...)
  const write = (kind, args) => {
    const record = kind === 'sub' ? subImage(args) : image(args);
    engine?.texWrite?.(bound.texture, {...record, kind, unpack: {...unpack}});
  };
  const overrides = {
    bindTexture(target, handle) {
      if (handle instanceof TextureToken) { bound = target === TEXTURE_2D ? handle : null; return; }
      bound = null;
      helperGl().bindTexture(target, handle);
    },
    pixelStorei(name, value) {
      if (bound) { unpack[name] = value; return; }
      helperGl().pixelStorei(name, value);
    },
    texSubImage2D(...args) { if (bound) write('sub', args); else helperGl().texSubImage2D(...args); },
    texImage2D(...args) { if (bound) write('full', args); else helperGl().texImage2D(...args); },
    generateMipmap(target) { if (bound) engine?.generateMipmap?.(bound.texture); else helperGl().generateMipmap(target); },
    isContextLost() { return isLost(); },
  };
  const wrapper = new Proxy(own, {
    get(target, name) {
      if (Object.hasOwn(overrides, name)) return overrides[name];
      if (Object.hasOwn(target, name)) return target[name];
      if (typeof name === 'symbol' || name === 'then') return undefined;
      const gl = helperGl();
      const value = gl[name];
      return typeof value === 'function' ? value.bind(gl) : value;
    },
    set(target, name, value) { target[name] = value; return true; },
    has(target, name) { return Object.hasOwn(overrides, name) || name in target || name in helperGl(); },
  });
  // bind: facade.state.bindTexture lands here, so a token bound there is the same one gl writes use.
  return {gl: wrapper, bind: (target, handle) => overrides.bindTexture(target, handle), bound: () => bound};
}
