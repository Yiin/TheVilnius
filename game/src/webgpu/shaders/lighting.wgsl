// Physically-based lighting (ARCH1 3.9, bead P3-04). Composed by engine/shader-lib.js after
// common.wgsl, sky-sample.wgsl, shadow-sample.wgsl, cluster-sample.wgsl and ao-sample.wgsl, and
// before material.wgsl (which defines struct Surface).
//
// API for lit passes (opaque.wgsl, ground.wgsl):
//   shadeSurface(s: Surface, posCam: vec3f, frag: vec4f) -> vec3f
//   shadeDirect(s: Surface, l: vec3f, v: vec3f, radiance: vec3f) -> vec3f
//   shadeAmbient(s: Surface, v: vec3f, ao: f32) -> vec3f
//
// Model: Cook-Torrance GGX (Trowbridge-Reitz NDF, height-correlated Smith visibility, Schlick
// Fresnel) with Fdez-Aguera / Kulla-Conty multi-scatter energy compensation, energy-conserving
// Burley diffuse, optional clearcoat lobe, sharp-to-rough sky-view IBL reflections, warm urban
// ground bounce, Frostbite specular occlusion, normal-map horizon fade, cascaded sun shadows,
// clustered local lights and Hillaire aerial perspective.

const LT_PI     : f32 = 3.14159265;
const LT_INV_PI : f32 = 0.31830989;

fn ltPow5(x: f32) -> f32 {
  let x2 = x * x;
  return x2 * x2 * x;
}

// Trowbridge-Reitz GGX normal distribution function.
fn ltDggx(nh: f32, a2: f32) -> f32 {
  let d = (nh * nh) * (a2 - 1.0) + 1.0;
  return a2 / (LT_PI * max(d * d, 1e-7));
}

// Heitz 2014 height-correlated Smith GGX visibility term V = G / (4 * nl * nv).
fn ltVSmithGGX(nl: f32, nv: f32, a2: f32) -> f32 {
  let ggxV = nl * sqrt(nv * nv * (1.0 - a2) + a2);
  let ggxL = nv * sqrt(nl * nl * (1.0 - a2) + a2);
  return 0.5 / max(ggxV + ggxL, 1e-5);
}

// Schlick Fresnel with Filament low-F0 grazing attenuation (f90 = 1 for all real dielectrics/metals).
fn ltFresnelSchlick(cosTheta: f32, f0: vec3f) -> vec3f {
  let f90 = saturate(dot(f0, vec3f(50.0 / 3.0)));
  return f0 + (vec3f(f90) - f0) * ltPow5(saturate(1.0 - cosTheta));
}

// Analytical GGX directional albedo scale/bias (Lazarov 2013 / Karis): (scale, bias).
fn ltEnvBrdfApprox(nv: f32, roughness: f32) -> vec2f {
  let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
  let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
  let r = roughness * c0 + c1;
  let a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
  return saturate(vec2f(-1.04, 1.04) * a004 + r.zw);
}

// Fdez-Aguera 2019 multi-scatter compensation factor for direct GGX specular.
fn ltEnergyComp(f0: vec3f, dfg: vec2f) -> vec3f {
  let ess = max(dfg.x + dfg.y, 1e-4);
  return vec3f(1.0) + f0 * (1.0 / ess - 1.0);
}

// Energy-conserving Frostbite / Burley diffuse (Lagarde 2014).
fn ltDiffuseBurley(nl: f32, nv: f32, lh: f32, roughness: f32) -> f32 {
  let f90 = 0.5 + 2.0 * roughness * lh * lh;
  let lightScatter = 1.0 + (f90 - 1.0) * ltPow5(saturate(1.0 - nl));
  let viewScatter = 1.0 + (f90 - 1.0) * ltPow5(saturate(1.0 - nv));
  let energyFactor = mix(1.0, 1.0 / 1.51, roughness);
  return lightScatter * viewScatter * energyFactor * LT_INV_PI;
}

// Frostbite specular occlusion (Lagarde & de Rousiers 2014): keeps deep cavities from glowing with IBL.
fn ltSpecAo(nv: f32, ao: f32, roughness: f32) -> f32 {
  return saturate(pow(max(nv + ao, 1e-4), exp2(-16.0 * roughness - 1.0)) - 1.0 + ao);
}

// Direct sky-view LUT lookup along a world unit direction (exact Hillaire mapping from sky.wgsl).
// Gives sharp horizon, sunset and city-glow reflections on glass, copper, zinc, wet stone and clearcoat.
fn ltSkyView(d: vec3f) -> vec3f {
  let r = 6360.0 + max(frame.cameraWorldHi.y + frame.cameraWorldLo.y, 0.0) * 0.001 + 0.15;
  let beta = acos(clamp(6360.0 / r, -1.0, 1.0));
  let horizon = LT_PI - beta;
  let zenith = acos(clamp(d.y, -1.0, 1.0));
  var v : f32;
  if (zenith < horizon) {
    v = 0.5 - 0.5 * sqrt(max(1.0 - zenith / max(horizon, 1e-4), 0.0));
  } else {
    v = 0.5 + 0.5 * sqrt(max((zenith - horizon) / max(beta, 1e-4), 0.0));
  }
  let u = fract(atan2(d.z, d.x) * (0.5 * LT_INV_PI));
  let size = vec2f(textureDimensions(skyViewLut));
  let uv = vec2f(u, clamp(v, 0.0, 1.0)) * ((size - 1.0) / size) + 0.5 / size;
  return textureSampleLevel(skyViewLut, clampSampler, uv, 0.0).rgb;
}

// Direct directional light evaluation (sun or any unit light direction l with incident radiance).
fn shadeDirect(s: Surface, l: vec3f, v: vec3f, radiance: vec3f) -> vec3f {
  let n = normalize(s.normal);
  let nl = dot(n, l);
  if (nl <= 0.0) { return vec3f(0.0); }
  let nv = max(dot(n, v), 1e-4);
  let h = normalize(l + v);
  let nh = saturate(dot(n, h));
  let vh = saturate(dot(v, h));

  let a = max(s.roughness * s.roughness, 0.002);
  let a2 = a * a;
  let f = ltFresnelSchlick(vh, s.f0);
  let dfg = ltEnvBrdfApprox(nv, s.roughness);
  let comp = ltEnergyComp(s.f0, dfg);

  let spec = f * (ltDggx(nh, a2) * ltVSmithGGX(nl, nv, a2)) * comp;
  let kd = (1.0 - s.metallic) * (vec3f(1.0) - f);
  let diff = s.albedo * kd * ltDiffuseBurley(nl, nv, vh, s.roughness);
  var lit = (diff + spec) * (radiance * nl);

  if (s.coat > 0.001) {
    let ca = max(s.coatRoughness * s.coatRoughness, 0.002);
    let ca2 = ca * ca;
    let fc = (0.04 + 0.96 * ltPow5(1.0 - vh)) * s.coat;
    let coatSpec = fc * (ltDggx(nh, ca2) * ltVSmithGGX(nl, nv, ca2));
    lit = lit * (1.0 - fc) + radiance * (coatSpec * nl);
  }
  return lit;
}

// Indirect lighting: sky irradiance, warm urban ground bounce, multi-scatter IBL sky reflection,
// horizon occlusion, specular occlusion and optional clearcoat reflection.
fn shadeAmbient(s: Surface, v: vec3f, ao: f32) -> vec3f {
  let n = normalize(s.normal);
  let ng = normalize(s.geomNormal);
  let nv = max(dot(n, v), 1e-4);
  let r = reflect(-v, n);
  let skyScale = max(frame.sunColor.w, 0.0);

  let skyIrr = skyAmbient(n) * skyScale;

  // Warm sunlit urban ground & Baroque courtyard bounce (stays active through golden hour, zero at night).
  let sunVis = smoothstep(0.0, 0.22, frame.sunDir.y);
  let golden = smoothstep(0.45, 0.06, frame.sunDir.y) * sunVis;
  let bounceBase = frame.sunColor.rgb * (frame.sunDir.w * sunVis);
  let groundBounce = bounceBase * (0.11 * (0.55 - 0.45 * n.y)) * vec3f(1.12, 0.97, 0.80);
  let canyonBounce = bounceBase * (0.045 + 0.045 * golden) * (0.55 + 0.45 * (1.0 - abs(n.y))) * vec3f(1.22, 0.92, 0.68);
  let bounceIrr = groundBounce + canyonBounce;

  // Fdez-Aguera 2019 multi-scatter energy-conserving IBL split.
  let dfg = ltEnvBrdfApprox(nv, s.roughness);
  let f90 = saturate(dot(s.f0, vec3f(50.0 / 3.0)));
  let fssEss = s.f0 * dfg.x + vec3f(f90 * dfg.y);
  let ess = dfg.x + dfg.y;
  let ems = 1.0 - ess;
  let fAvg = s.f0 + (vec3f(1.0) - s.f0) * (1.0 / 21.0);
  let fms = fssEss * fAvg / max(vec3f(1.0) - fAvg * ems, vec3f(1e-4));
  let specWeight = fssEss + fms * ems;
  let kd = (1.0 - s.metallic) * saturate(vec3f(1.0) - specWeight);

  // Albedo-tinted multi-bounce diffuse AO with soft floor so shaded courtyards and dark crevices keep readable depth.
  let softAo = mix(0.18, 1.0, ao);
  let diffAo = mix(vec3f(softAo), pow(vec3f(max(softAo, 1e-4)), vec3f(1.0) - 0.55 * s.albedo), 0.5);
  let diffuse = s.albedo * kd * ((skyIrr + bounceIrr) * LT_INV_PI) * diffAo;

  // Sharp sky-view reflection for low roughness, smoothly blending to hemispherical sky irradiance for rough surfaces.
  let sharpEnv = ltSkyView(r) * skyScale;
  let roughEnv = (skyIrr + bounceIrr) * LT_INV_PI;
  let envSpec = mix(sharpEnv, roughEnv, smoothstep(0.04, 0.72, s.roughness));

  // Normal-map horizon fade (prevents steep normal maps from reflecting sky behind the wall) + specular AO.
  let horiz = saturate(1.0 + 1.3 * dot(r, ng));
  let specOcc = ltSpecAo(nv, ao, s.roughness) * (horiz * horiz);
  var color = diffuse + specWeight * envSpec * specOcc;

  if (s.coat > 0.001) {
    let fc = (0.04 + 0.96 * ltPow5(1.0 - nv)) * s.coat;
    let coatEnv = mix(sharpEnv, roughEnv, smoothstep(0.04, 0.72, s.coatRoughness));
    let coatOcc = ltSpecAo(nv, ao, s.coatRoughness) * (horiz * horiz);
    color = color * (1.0 - fc) + coatEnv * (fc * coatOcc);
  }
  return color;
}

// Complete forward shading for one opaque fragment.
fn shadeSurface(s: Surface, posCam: vec3f, frag: vec4f) -> vec3f {
  let v = -posCam * inverseSqrt(max(dot(posCam, posCam), 1e-8));
  let n = normalize(s.normal);
  let ng = normalize(s.geomNormal);
  let ao = ambientOcclusion(frag, s.ao);

  var color = vec3f(0.0);

  // Direct sun with cascaded PCF shadow (geometric normal for acne-free bias and terminator fade).
  let sunLum = frame.sunDir.w;
  let sunLen = length(frame.sunDir.xyz);
  if (sunLum > 0.0 && sunLen > 1e-5) {
    let l = frame.sunDir.xyz / sunLen;
    let nlGeom = dot(ng, l);
    if (dot(n, l) > 0.0 && nlGeom > -0.1) {
      let depthVS = (frame.viewProj * vec4f(posCam, 1.0)).w;
      let vis = sunShadow(posCam, ng, depthVS) * smoothstep(-0.08, 0.05, nlGeom);
      // Enrich low-angle golden-hour sunlight on terracotta roofs and Baroque plaster (neutral at high noon).
      let golden = smoothstep(0.42, 0.05, l.y) * smoothstep(-0.02, 0.06, l.y);
      let sunTint = mix(vec3f(1.0), vec3f(1.15, 0.99, 0.82), golden);
      color += shadeDirect(s, l, v, frame.sunColor.rgb * sunTint * (sunLum * vis));
    }
  }

  // Sky ambient, ground bounce and sky-view IBL specular.
  color += shadeAmbient(s, v, ao);

  // Clustered Vilnius street lamps, floodlights and vehicle headlights.
  color += localLights(posCam, n, v, s, frag);

  // Emissive (warm night windows, shopfronts, facade washes, lamp heads).
  color += s.emissive;

  // Hillaire 3D aerial perspective.
  return aerial(posCam, color);
}
