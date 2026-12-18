// Pass "cull" (ARCH1 3.9, 4): GPU culling and Hi-Z: frustum + previous Hi-Z cull into indirect args; Hi-Z rebuild and phase 2 in encodeLate.
// Budget: 1.15 (with opaque) ms on RTX 4080 Laptop, 0.45 (with opaque) ms on RTX 5090.
// P2-09 stub: the feature is off. P3-01 replaces this whole file with the same export.
// createPass(ctx) gets ctx = {device, contract, targets, pools, profiler, scene, shaders} and returns
// {name, budgetMs: {laptop, rtx5090}, resize(w, h), prepare(frame), encode(encoder, frame),
//  encodeShadow?(pass, cascade), encodeLate?(encoder, frame), dispose()}, or null when the feature is off
// (or a Promise of either, so a pass can await ctx.shaders.load() first).

export function createPass(ctx) {
  return null;
}
