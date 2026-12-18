// Pass "ao" (ARCH1 3.9, 4): Half-res GTAO + baked sky visibility into targets ao.
// Budget: inside the opaque row on both targets (RTX 5090 <= 0.30 ms).
// P2-09 stub: the feature is off. P4-10 replaces this whole file with the same export.
// createPass(ctx) gets ctx = {device, contract, targets, pools, profiler, scene, shaders} and returns
// {name, budgetMs: {laptop, rtx5090}, resize(w, h), prepare(frame), encode(encoder, frame),
//  encodeShadow?(pass, cascade), encodeLate?(encoder, frame), dispose()}, or null when the feature is off
// (or a Promise of either, so a pass can await ctx.shaders.load() first).

export function createPass(ctx) {
  return null;
}
