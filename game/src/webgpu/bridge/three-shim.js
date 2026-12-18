// Vite aliases 'three' to this file and 'three-real' to three's build (vite-plugin.js), so Tyaicoon,
// three addons and three-mesh-bvh share one three instance. The local WebGLRenderer export shadows the
// one from the star export.
export * from 'three-real';
import {WebGLRenderer as Real} from 'three-real';
import {rendererClass} from './renderer-factory.js';

export const WebGLRenderer = rendererClass(Real);
