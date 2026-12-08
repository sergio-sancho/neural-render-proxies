// Compositing shader — STORAGE-TEXTURE output variant (GPU-present path).
//
// Identical math to composite.wgsl (sum visible lights' linear radiance × color,
// gamma-correct), but writes the result into an rgba8unorm storage texture instead
// of a packed-u32 readback buffer. The present path then blits this texture onto the
// canvas (blit.wgsl) with NO GPU→CPU readback. composite.wgsl (buffer output) is kept
// for the 2D-canvas fallback and for PNG export readback.

@group(0) @binding(0) var<uniform> comp_params: CompositeParams;
@group(0) @binding(1) var<storage, read> light_buffers: array<f32>;       // N lights × (W*H*3) interleaved
@group(0) @binding(2) var<storage, read> light_colors: array<vec4<f32>>;  // 2 vec4 per light (color+vis, sign+layer)
@group(0) @binding(3) var out_tex: texture_storage_2d<rgba8unorm, write>;

const MAX_LAYERS: u32 = 10u;

struct CompositeParams {
    width: u32,
    height: u32,
    n_lights: u32,
    pixels_per_light: u32,  // width * height * 3
    gamma: f32,
    exposure: f32,          // global multiplier, 1.0 = neutral
    _pad1: f32,
    _pad2: f32,
    layer_gains: array<vec4<f32>, 3>,   // per-layer gain, 10 used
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

    // Signed per-layer accumulation + floor; see composite.wgsl for the full
    // layer semantics and the bitwise-compatibility argument.
    var accum: array<vec3<f32>, 10>;
    for (var i = 0u; i < comp_params.n_lights; i++) {
        let color = light_colors[i * 2u];
        if (color.w < 0.5) { continue; }
        let extra = light_colors[i * 2u + 1u];
        let s = extra.x;
        let layer = min(u32(extra.y), MAX_LAYERS - 1u);
        let light_offset = i * comp_params.pixels_per_light + base_offset;
        var lr = light_buffers[light_offset];
        var lg = light_buffers[light_offset + 1u];
        var lb = light_buffers[light_offset + 2u];
        // Negative lights clamp cache reads at 0 (see composite.wgsl).
        if (s < 0.0) {
            lr = max(0.0, lr);
            lg = max(0.0, lg);
            lb = max(0.0, lb);
        }
        accum[layer] += vec3<f32>(s * (lr * color.x), s * (lg * color.y), s * (lb * color.z));
    }
    var rgb = vec3<f32>(0.0);
    for (var l = 0u; l < MAX_LAYERS; l++) {
        let gain = comp_params.layer_gains[l >> 2u][l & 3u];
        rgb += gain * max(vec3<f32>(0.0), accum[l]);
    }

    let exposed = rgb * comp_params.exposure;
    let inv_gamma = 1.0 / comp_params.gamma;
    let r = pow(clamp(exposed.x, 0.0, 1.0), inv_gamma);
    let g = pow(clamp(exposed.y, 0.0, 1.0), inv_gamma);
    let b = pow(clamp(exposed.z, 0.0, 1.0), inv_gamma);

    textureStore(out_tex, vec2<i32>(i32(x), i32(y)), vec4<f32>(r, g, b, 1.0));
}
