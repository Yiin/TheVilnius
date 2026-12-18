// KTX2 transcode worker for textures.js. Basis ETC1S/UASTC (zstd and BasisLZ handled by the transcoder) to BC7 or RGBA8.
// The transcoder is the copy shipped inside three (offline, no CDN). Message in: {id, buffer, bc, skipMips}.
// Message out: {id, result: {layers, levels: [{width, height, bytesPerRow, rowsPerImage, data}]}} or {id, error}.
import transcoderSource from 'three/examples/jsm/libs/basis/basis_transcoder.js?raw';
import transcoderWasm from 'three/examples/jsm/libs/basis/basis_transcoder.wasm?url';
import {mipExtent} from './textures.js';

const TRANSCODER_FORMAT = {BC7: 7, RGBA32: 13}; // basis_transcoder transcoder_texture_format
let ready;

function init() {
  ready ??= fetch(transcoderWasm).then((r) => r.arrayBuffer()).then((wasmBinary) => new Promise((resolve) => {
    const BASIS = new Function(`${transcoderSource}\nreturn BASIS;`)();
    const module = {wasmBinary, onRuntimeInitialized: () => resolve(module)};
    BASIS(module);
  })).then((module) => { module.initializeBasis(); return module; });
  return ready;
}

function transcode(Basis, buffer, bc, skipMips) {
  const file = new Basis.KTX2File(new Uint8Array(buffer));
  try {
    if (!file.isValid() || !file.startTranscoding()) throw new Error('invalid or unsupported KTX2 file');
    const width = file.getWidth();
    const height = file.getHeight();
    const layers = file.getLayers() || 1;
    const format = bc ? TRANSCODER_FORMAT.BC7 : TRANSCODER_FORMAT.RGBA32;
    const levels = [];
    for (let mip = skipMips; mip < file.getLevels(); mip++) {
      const images = [];
      for (let layer = 0; layer < layers; layer++) {
        const dst = new Uint8Array(file.getImageTranscodedSizeInBytes(mip, layer, 0, format));
        if (!file.transcodeImage(dst, mip, layer, 0, format, 0, -1, -1)) throw new Error(`transcode failed at mip ${mip} layer ${layer}`);
        images.push(dst);
      }
      const data = new Uint8Array(images.reduce((n, i) => n + i.byteLength, 0));
      let offset = 0;
      for (const i of images) { data.set(i, offset); offset += i.byteLength; }
      const e = mipExtent(width, height, mip, bc);
      levels.push({width: e.width, height: e.height, bytesPerRow: bc ? (e.width / 4) * 16 : e.width * 4,
        rowsPerImage: bc ? e.height / 4 : e.height, data});
    }
    return {layers, levels};
  } finally {
    file.close();
    file.delete();
  }
}

self.onmessage = async ({data: {id, buffer, bc, skipMips = 0}}) => {
  try {
    const result = transcode(await init(), buffer, bc, skipMips);
    self.postMessage({id, result}, result.levels.map((l) => l.data.buffer));
  } catch (error) {
    self.postMessage({id, error: error.message});
  }
};
