// Pass "sky" (ARCH1 3.9, 4): Sky LUTs (transmittance, sky-view, aerial) and the sky background.
// Budget: 1.15 (with fog) ms on RTX 4080 Laptop, 0.45 (with fog) ms on RTX 5090.
// P2-09 stub: the feature is off. P3-02 replaces this whole file with the same export.
// createPass(ctx) gets ctx = {device, contract, targets, pools, profiler, scene, shaders} and returns
// {name, budgetMs: {laptop, rtx5090}, resize(w, h), prepare(frame), encode(encoder, frame),
//  encodeShadow?(pass, cascade), encodeLate?(encoder, frame), dispose()}, or null when the feature is off
// (or a Promise of either, so a pass can await ctx.shaders.load() first).

export function createPass(ctx) {
  return null;
}
