// Every shader file as text, keyed by its glob path. Vite expands the glob at build time and bundles the sources
// into one chunk. A module with no file yet (an OPTIONAL_MODULES entry) is simply absent, so nothing is fetched.
// Needs Vite: shader-lib.js imports this file only when no `read` is passed, so Node tests never load it.
export const SHADER_SOURCES = import.meta.glob('../shaders/*.wgsl', {query: '?raw', import: 'default', eager: true});
