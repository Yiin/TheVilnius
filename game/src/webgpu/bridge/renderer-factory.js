// The WebGLRenderer class Tyaicoon gets through three-shim.js (ARCH1 2.2). No DOM work and no Vite
// dependency: workers bundle this file, and Node tests import it directly.

// A subclass of the real renderer, so statics and the prototype chain stay as three has them. When
// bootstrap.js installed a WebGPU presenter, the constructor returns the presenter's facade instead; a
// derived constructor may return an object without calling super(). Workers, Node and the WebGL backend
// never set globalThis.__vtPresenter and get the real renderer.
export function rendererClass(Real) {
  return class WebGLRenderer extends Real {
    constructor(parameters) {
      const facade = globalThis.__vtPresenter?.facade?.(parameters);
      if (facade) return facade;
      super(parameters);
    }
  };
}
