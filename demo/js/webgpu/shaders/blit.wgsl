// Fullscreen blit with FXAA anti-aliasing: resolve the composite texture onto the
// canvas render target with edge-aware anti-aliasing.
//
// Used by the GPU-present path to copy the composite result (an rgba8unorm / rgba16float
// texture, written by composite_tex.wgsl) onto the swap-chain texture with no GPU->CPU
// readback. A fullscreen triangle (3 verts, no vertex buffer) + an FXAA resolve.
//
// Why FXAA here: the neural render is one sample per pixel at the baked scene resolution
// (e.g. 885x500) with no anti-aliasing, then the browser magnifies it to the (Retina)
// canvas, so geometry edges show jaggies. FXAA (Fast Approximate AA, Timothy Lottes; this
// is the quality variant from Simon Rodriguez's tutorial) detects luma edges in the source
// and blends along them. It runs per canvas fragment sampling the source with a linear
// sampler, so it anti-aliases and upscales in one pass. Cheap: one fullscreen pass.

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;

struct VSOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VSOut {
    // Fullscreen triangle covering the clip-space viewport.
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let xy = p[vi];
    var o: VSOut;
    o.pos = vec4<f32>(xy, 0.0, 1.0);
    // UV in [0,1]; flip Y so texture row 0 maps to the top of the canvas.
    o.uv = vec2<f32>((xy.x + 1.0) * 0.5, 1.0 - (xy.y + 1.0) * 0.5);
    return o;
}

// FXAA tunables.
const EDGE_THRESHOLD_MIN: f32 = 0.0312;   // skip near-flat regions (absolute)
const EDGE_THRESHOLD_MAX: f32 = 0.125;    // edge contrast (relative to local max luma)
const SUBPIXEL_QUALITY: f32 = 0.75;       // strength of the sub-pixel (soft) blend
const ITERATIONS: i32 = 12;               // edge-exploration steps each direction

fn rgb2luma(rgb: vec3<f32>) -> f32 {
    // Perceptual luma (sqrt of the linear-ish luma), matches the FXAA reference.
    return sqrt(clamp(dot(rgb, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0));
}

fn qstep(i: i32) -> f32 {
    // Edge-exploration step lengths: small near the edge, larger far out.
    var q = array<f32, 12>(1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0);
    return q[clamp(i, 0, 11)];
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(src_tex, 0));
    let uv = in.uv;

    let center = textureSampleLevel(src_tex, src_samp, uv, 0.0);
    let lumaC = rgb2luma(center.rgb);

    // 4-neighbourhood lumas.
    let lumaD = rgb2luma(textureSampleLevel(src_tex, src_samp, uv + vec2<f32>(0.0, -1.0) * texel, 0.0).rgb);
    let lumaU = rgb2luma(textureSampleLevel(src_tex, src_samp, uv + vec2<f32>(0.0,  1.0) * texel, 0.0).rgb);
    let lumaL = rgb2luma(textureSampleLevel(src_tex, src_samp, uv + vec2<f32>(-1.0, 0.0) * texel, 0.0).rgb);
    let lumaR = rgb2luma(textureSampleLevel(src_tex, src_samp, uv + vec2<f32>( 1.0, 0.0) * texel, 0.0).rgb);

    let lumaMin = min(lumaC, min(min(lumaD, lumaU), min(lumaL, lumaR)));
    let lumaMax = max(lumaC, max(max(lumaD, lumaU), max(lumaL, lumaR)));
    let lumaRange = lumaMax - lumaMin;

    // Flat region: no AA.
    if (lumaRange < max(EDGE_THRESHOLD_MIN, lumaMax * EDGE_THRESHOLD_MAX)) {
        return center;
    }

    // Corner lumas.
    let lumaDL = rgb2luma(textureSampleLevel(src_tex, src_samp, uv + vec2<f32>(-1.0, -1.0) * texel, 0.0).rgb);
    let lumaUR = rgb2luma(textureSampleLevel(src_tex, src_samp, uv + vec2<f32>( 1.0,  1.0) * texel, 0.0).rgb);
    let lumaUL = rgb2luma(textureSampleLevel(src_tex, src_samp, uv + vec2<f32>(-1.0,  1.0) * texel, 0.0).rgb);
    let lumaDR = rgb2luma(textureSampleLevel(src_tex, src_samp, uv + vec2<f32>( 1.0, -1.0) * texel, 0.0).rgb);

    let lumaDU = lumaD + lumaU;
    let lumaLR = lumaL + lumaR;
    let lumaLeftCorners = lumaDL + lumaUL;
    let lumaDownCorners = lumaDL + lumaDR;
    let lumaRightCorners = lumaDR + lumaUR;
    let lumaUpCorners = lumaUR + lumaUL;

    // Is the local edge horizontal or vertical?
    let edgeHorizontal = abs(-2.0 * lumaL + lumaLeftCorners) + abs(-2.0 * lumaC + lumaDU) * 2.0 + abs(-2.0 * lumaR + lumaRightCorners);
    let edgeVertical   = abs(-2.0 * lumaU + lumaUpCorners) + abs(-2.0 * lumaC + lumaLR) * 2.0 + abs(-2.0 * lumaD + lumaDownCorners);
    let isHorizontal = edgeHorizontal >= edgeVertical;

    // Luma on the two sides of the edge; pick the steepest gradient side.
    let luma1 = select(lumaL, lumaD, isHorizontal);
    let luma2 = select(lumaR, lumaU, isHorizontal);
    let gradient1 = luma1 - lumaC;
    let gradient2 = luma2 - lumaC;
    let is1Steepest = abs(gradient1) >= abs(gradient2);
    let gradientScaled = 0.25 * max(abs(gradient1), abs(gradient2));

    // Step one texel orthogonal to the edge, toward the steeper side.
    var stepLength = select(texel.x, texel.y, isHorizontal);
    var lumaLocalAverage = 0.0;
    if (is1Steepest) {
        stepLength = -stepLength;
        lumaLocalAverage = 0.5 * (luma1 + lumaC);
    } else {
        lumaLocalAverage = 0.5 * (luma2 + lumaC);
    }

    var currentUv = uv;
    if (isHorizontal) {
        currentUv.y = currentUv.y + stepLength * 0.5;
    } else {
        currentUv.x = currentUv.x + stepLength * 0.5;
    }

    // March along the edge in both directions until the contrast breaks.
    let offset = select(vec2<f32>(0.0, texel.y), vec2<f32>(texel.x, 0.0), isHorizontal);
    var uv1 = currentUv - offset * qstep(0);
    var uv2 = currentUv + offset * qstep(0);

    var lumaEnd1 = rgb2luma(textureSampleLevel(src_tex, src_samp, uv1, 0.0).rgb) - lumaLocalAverage;
    var lumaEnd2 = rgb2luma(textureSampleLevel(src_tex, src_samp, uv2, 0.0).rgb) - lumaLocalAverage;
    var reached1 = abs(lumaEnd1) >= gradientScaled;
    var reached2 = abs(lumaEnd2) >= gradientScaled;

    if (!reached1) { uv1 = uv1 - offset * qstep(1); }
    if (!reached2) { uv2 = uv2 + offset * qstep(1); }

    if (!(reached1 && reached2)) {
        for (var i: i32 = 2; i < ITERATIONS; i = i + 1) {
            if (!reached1) {
                lumaEnd1 = rgb2luma(textureSampleLevel(src_tex, src_samp, uv1, 0.0).rgb) - lumaLocalAverage;
                reached1 = abs(lumaEnd1) >= gradientScaled;
            }
            if (!reached2) {
                lumaEnd2 = rgb2luma(textureSampleLevel(src_tex, src_samp, uv2, 0.0).rgb) - lumaLocalAverage;
                reached2 = abs(lumaEnd2) >= gradientScaled;
            }
            if (!reached1) { uv1 = uv1 - offset * qstep(i); }
            if (!reached2) { uv2 = uv2 + offset * qstep(i); }
            if (reached1 && reached2) { break; }
        }
    }

    // Distance to each edge end; the closer end drives the blend.
    let distance1 = select(uv.y - uv1.y, uv.x - uv1.x, isHorizontal);
    let distance2 = select(uv2.y - uv.y, uv2.x - uv.x, isHorizontal);
    let isDirection1 = distance1 < distance2;
    let distanceFinal = min(distance1, distance2);
    let edgeThickness = distance1 + distance2;
    let pixelOffset = -distanceFinal / max(edgeThickness, 1e-6) + 0.5;

    // Only blend if the edge end we're closest to is on the correct side.
    let isLumaCenterSmaller = lumaC < lumaLocalAverage;
    let correctVariation = (select(lumaEnd2, lumaEnd1, isDirection1) < 0.0) != isLumaCenterSmaller;
    var finalOffset = select(0.0, pixelOffset, correctVariation);

    // Sub-pixel anti-aliasing: soften isolated high-frequency detail too.
    let lumaAverage = (1.0 / 12.0) * (2.0 * (lumaDU + lumaLR) + lumaLeftCorners + lumaRightCorners);
    let subPixelOffset1 = clamp(abs(lumaAverage - lumaC) / max(lumaRange, 1e-6), 0.0, 1.0);
    let subPixelOffset2 = (-2.0 * subPixelOffset1 + 3.0) * subPixelOffset1 * subPixelOffset1;
    let subPixelOffsetFinal = subPixelOffset2 * subPixelOffset2 * SUBPIXEL_QUALITY;
    finalOffset = max(finalOffset, subPixelOffsetFinal);

    // Sample the resolved color at the blended position.
    var finalUv = uv;
    if (isHorizontal) {
        finalUv.y = finalUv.y + finalOffset * stepLength;
    } else {
        finalUv.x = finalUv.x + finalOffset * stepLength;
    }
    let resolved = textureSampleLevel(src_tex, src_samp, finalUv, 0.0);
    return vec4<f32>(resolved.rgb, center.a);
}
