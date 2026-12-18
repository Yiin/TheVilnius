// Pass "transit" (ARCH1 3.9, 4): Transit, vehicles and wires.
// Budget: 0.70 ms on RTX 4080 Laptop, 0.25 ms on RTX 5090.
// P2-09 stub: the feature is off. P4-05 replaces this whole file with the same export.
// createPass(ctx) gets ctx = {device, contract, targets, pools, profiler, scene, shaders} and returns
// {name, budgetMs: {laptop, rtx5090}, resize(w, h), prepare(frame), encode(encoder, frame),
//  encodeShadow?(pass, cascade), encodeLate?(encoder, frame), dispose()}, or null when the feature is off
// (or a Promise of either, so a pass can await ctx.shaders.load() first).

export function createPass(ctx) {
  return null;
}
