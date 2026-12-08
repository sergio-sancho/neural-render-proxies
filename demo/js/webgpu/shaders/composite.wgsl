// Compositing shader for multi-light relighting with LIGHT LAYERS.
//
// Per light there are TWO vec4s in light_colors:
//   [i*2]   = color.rgb, visibility (0/1)
//   [i*2+1] = sign (+1 additive / -1 subtractive), layer index, spare, spare
//
// Each layer accumulates signed contributions and is floored at 0 — a negative
// light cancels light ONLY within its own layer. Layer results then sum, and a
// SINGLE final clamp + gamma applies (no per-layer ceiling, so cross-layer
// highlight accumulation behaves like a plain sum). This layered ReLU
// intentionally breaks linear light transport — it is compositing, not physics.
//
// BITWISE COMPATIBILITY: with all lights in layer 0 and sign +1, the per-element
// accumulation order and expression shapes match a plain single-layer sum exactly
// (multiplying by sign=1.0 is exact; min(max(Σ,0),1) ≡ clamp(Σ,0,1)), so the
// single-layer output is byte-identical.

@group(0) @binding(0) var<uniform> comp_params: CompositeParams;
@group(0) @binding(1) var<storage, read> light_buffers: array<f32>;  // N lights × (W*H*3) interleaved
@group(0) @binding(2) var<storage, read> light_colors: array<vec4<f32>>;  // 2 vec4 per light (see above)
@group(0) @binding(3) var<storage, read_write> output_rgba: array<u32>;   // packed RGBA8

const MAX_LAYERS: u32 = 10u;

struct CompositeParams {
    width: u32,
    height: u32,
    n_lights: u32,
    pixels_per_light: u32,  // width * height * 3
    gamma: f32,
    exposure: f32,          // global multiplier, 1.0 = neutral (exact identity)
    _pad1: f32,
    _pad2: f32,
    // Per-layer gain ("layer exposure"), 10 used, packed as 3 vec4s.
    // 1.0 = neutral; applied to the FLOORED layer result.
    layer_gains: array<vec4<f32>, 3>,
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;

    if (x >= comp_params.width || y >= comp_params.height) {
        return;
    }

    let pixel_idx = y * comp_params.width + x;
    let base_offset = pixel_idx * 3u;

    // Accumulate signed linear radiance per layer (zero-initialized).
    var accum: array<vec3<f32>, 10>;

    for (var i = 0u; i < comp_params.n_lights; i++) {
        let color = light_colors[i * 2u];
        // w component = visibility (0 or 1)
        if (color.w < 0.5) {
            continue;
        }
        let extra = light_colors[i * 2u + 1u];
        let s = extra.x;
        let layer = min(u32(extra.y), MAX_LAYERS - 1u);

        let light_offset = i * comp_params.pixels_per_light + base_offset;
        var lr = light_buffers[light_offset];
        var lg = light_buffers[light_offset + 1u];
        var lb = light_buffers[light_offset + 2u];

        // Caches can hold slightly NEGATIVE values (the MLP has no output
        // activation). A subtractive light must never turn that noise into
        // ADDED light (-x > 0), so negative lights clamp their cache reads at
        // 0: they can only remove light. Positive lights keep the raw values —
        // unchanged expressions (bitwise-identical single-layer output).
        if (s < 0.0) {
            lr = max(0.0, lr);
            lg = max(0.0, lg);
            lb = max(0.0, lb);
        }

        // Multiply by light color, then sign (sign=1.0 is an exact identity).
        accum[layer] += vec3<f32>(s * (lr * color.x), s * (lg * color.y), s * (lb * color.z));
    }

    // Per-layer floor at 0 (per-CHANNEL by design), gain, then sum layers.
    var rgb = vec3<f32>(0.0);
    for (var l = 0u; l < MAX_LAYERS; l++) {
        let gain = comp_params.layer_gains[l >> 2u][l & 3u];
        rgb += gain * max(vec3<f32>(0.0), accum[l]);
    }

    // Global exposure, then the single final clamp + gamma. exposure/gains of
    // exactly 1.0 are exact multiplies (output unchanged).
    let exposed = rgb * comp_params.exposure;
    let inv_gamma = 1.0 / comp_params.gamma;
    let r = pow(clamp(exposed.x, 0.0, 1.0), inv_gamma);
    let g = pow(clamp(exposed.y, 0.0, 1.0), inv_gamma);
    let b = pow(clamp(exposed.z, 0.0, 1.0), inv_gamma);

    // Pack to RGBA8 (u32)
    let ri = u32(r * 255.0);
    let gi = u32(g * 255.0);
    let bi = u32(b * 255.0);
    let ai = 255u;

    output_rgba[pixel_idx] = ri | (gi << 8u) | (bi << 16u) | (ai << 24u);
}
