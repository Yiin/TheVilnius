// Off-main-thread image & near-ground decoder for engine/ground.js.
// Decodes orthophoto WebP sheets + full mip chains to raw RGBA8 byte arrays via createImageBitmap +
// OffscreenCanvas off the UI thread so ground.js uploads via pure writeTexture() strips (zero main-thread
// createImageBitmap stalls and zero CrGpuMain cross-GPU copyExternalImageToTexture stalls).

const NGC1_HEADER_BYTES = 20;

async function decodeSheet(buffer, size, levels) {
  const base = await createImageBitmap(new Blob([buffer], {type: 'image/webp'}), {
    colorSpaceConversion: 'none',
    premultiplyAlpha: 'none',
  });
  const out = [];
  const transfers = [];
  const hasOffscreen = typeof OffscreenCanvas === 'function';
  let canvas = null, ctx = null;
  try {
    for (let l = 0; l < levels; l++) {
      const s = Math.max(1, size >> l);
      if (hasOffscreen) {
        if (!canvas || canvas.width !== s || canvas.height !== s) {
          canvas = new OffscreenCanvas(s, s);
          ctx = canvas.getContext('2d', {willReadFrequently: true});
        }
        ctx.clearRect(0, 0, s, s);
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'medium';
        ctx.drawImage(base, 0, 0, s, s);
        const img = ctx.getImageData(0, 0, s, s);
        const data = new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength);
        out.push({data});
        transfers.push(data.buffer);
      } else {
        const bmp = (l === 0 && base.width === s && base.height === s)
          ? base
          : await createImageBitmap(base, {resizeWidth: s, resizeHeight: s, resizeQuality: 'medium'});
        out.push(bmp);
        transfers.push(bmp);
      }
    }
  } catch (error) {
    for (const b of out) if (b !== base) b?.close?.();
    base.close?.();
    throw error;
  } finally {
    if (hasOffscreen) base.close?.();
  }
  return {levels: out, transfers};
}

async function decodeNear(buffer, expectedN, expectedOx, expectedOz) {
  const bytes = new Uint8Array(buffer);
  if (bytes.byteLength < NGC1_HEADER_BYTES) throw new Error(`NGC1: ${bytes.byteLength} bytes, header needs ${NGC1_HEADER_BYTES}`);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, NGC1_HEADER_BYTES);
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  const version = dv.getUint8(4);
  if (magic !== 'NGC1' || version !== 1) throw new Error(`NGC1: bad magic ${JSON.stringify(magic)} or version ${version}`);
  const cellM = dv.getUint8(5);
  const n = dv.getUint16(6, true);
  const tintN = dv.getUint16(8, true);
  const tintCellM = dv.getUint8(10);
  const x0 = dv.getFloat32(12, true);
  const z0 = dv.getFloat32(16, true);
  if (n !== expectedN || Math.abs(x0 - expectedOx) > 0.01 || Math.abs(z0 - expectedOz) > 0.01) {
    throw new Error(`header n ${n} cell ${cellM} at (${x0}, ${z0}), expected ${expectedN} at (${expectedOx}, ${expectedOz})`);
  }
  const stream = new Blob([bytes.subarray(NGC1_HEADER_BYTES)]).stream().pipeThrough(new DecompressionStream('deflate'));
  const raw = new Uint8Array(await new Response(stream).arrayBuffer());
  const want = n * n + tintN * tintN * 3;
  if (raw.byteLength !== want) throw new Error(`NGC1: payload ${raw.byteLength} bytes, header says ${want}`);
  const classes = raw.subarray(0, n * n);
  const tint = raw.subarray(n * n);
  const out = new Uint8Array(n * n * 4);
  const ratio = cellM / tintCellM;
  const top = Math.max(0, tintN - 2);
  for (let j = 0; j < n; j++) {
    const v = Math.min(tintN - 1, Math.max(0, (j + 0.5) * ratio - 0.5));
    const j0 = Math.min(top, Math.floor(v)), fv = v - j0, j1 = Math.min(tintN - 1, j0 + 1);
    for (let i = 0; i < n; i++) {
      const u = Math.min(tintN - 1, Math.max(0, (i + 0.5) * ratio - 0.5));
      const i0 = Math.min(top, Math.floor(u)), fu = u - i0, i1 = Math.min(tintN - 1, i0 + 1);
      const k = (j * n + i) * 4;
      out[k] = classes[j * n + i];
      const a = (j0 * tintN + i0) * 3, b = (j0 * tintN + i1) * 3, c = (j1 * tintN + i0) * 3, d = (j1 * tintN + i1) * 3;
      for (let ch = 0; ch < 3; ch++) {
        const top0 = tint[a + ch] + (tint[b + ch] - tint[a + ch]) * fu;
        const bot0 = tint[c + ch] + (tint[d + ch] - tint[c + ch]) * fu;
        out[k + 1 + ch] = Math.round(top0 + (bot0 - top0) * fv);
      }
    }
  }
  return out;
}

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    if (msg.type === 'sheet') {
      const {levels, transfers} = await decodeSheet(msg.buffer, msg.size, msg.levels);
      self.postMessage({id: msg.id, ok: true, levels}, transfers);
    } else if (msg.type === 'near') {
      const texels = await decodeNear(msg.buffer, msg.n, msg.ox, msg.oz);
      self.postMessage({id: msg.id, ok: true, texels}, [texels.buffer]);
    } else {
      throw new Error(`unknown job type: ${msg.type}`);
    }
  } catch (error) {
    self.postMessage({id: msg.id, ok: false, error: error?.message ?? String(error)});
  }
};
