// Upsample of a packed linear-radiance buffer (3 f32/pixel, row-major
// src_w×src_h) into a full-resolution buffer (dst_w×dst_h). Used by the
// downscale draft mode to keep the per-light radiance caches ALWAYS full-res:
// inference renders at reduced resolution, this pass upsamples into the light's
// cache, and compositing/recompositing then works at native resolution
// regardless of how the frame was rendered.
//
// FILTERS (params.filter_mode): 0 = box (nearest-sample replication),
// 1 = bilinear, 2 = bicubic (Catmull-Rom, a = -0.5). All three pass the true
// samples through EXACTLY at the source grid points (bilinear/bicubic weights
// degenerate to identity at fractional offset 0). Bilinear/bicubic are also
// centroid-correct between samples — no perceived shift, at any scale. Box
// replicates the NEAREST sample: at odd scale factors (3×) the kernel samples
// block centers, so replication is perfectly centered; at even scales (2×) the
// odd destination pixels are exactly equidistant between two samples and the
// tie must break one way (this rule breaks it toward the next sample → content
// reads shifted half a native pixel up-left) — inherent to replication at even
// scales, prefer bilinear/bicubic there when placement matters. Bicubic may
// over/undershoot between samples; the composite clamps to [0,1] exactly as it
// does for raw network output.
//
// ALIGNMENT: the inference kernel samples native pixel
//   roundEven((px + 0.5) * (dst/src) - 0.5)
// for render pixel px — and WGSL round() is half-to-even, so at exactly 2×
// downscale the sampled position is the TOP-LEFT pixel of each 2×2 block
// (2px), not the block center (2px + 0.5). The source grid therefore sits at
// native position a*k + b with a = dst/src and b = roundEven(0.5*a - 0.5),
// which the caller passes as off_x/off_y; we invert that mapping here:
//   u = (x - off_x) * src/dst.
// (A center-assumed mapping shifts the reconstruction down-right by half a
// native pixel.) Interpolation happens on LINEAR radiance (pre-gamma); taps
// are clamped to the source edges.

struct Params {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    off_x: f32,   // native position of source sample k=0, x axis
    off_y: f32,   // native position of source sample k=0, y axis
    filter_mode: u32,  // 0 = box, 1 = bilinear, 2 = bicubic
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;        // src_w*src_h*3
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;  // dst_w*dst_h*3

fn src_at(ix: i32, iy: i32, c: u32) -> f32 {
    let sx = u32(clamp(ix, 0, i32(params.src_w) - 1));
    let sy = u32(clamp(iy, 0, i32(params.src_h) - 1));
    return src[(sy * params.src_w + sx) * 3u + c];
}

// Catmull-Rom weights (a = -0.5) for taps at offsets -1, 0, +1, +2.
// At t = 0 this is exactly (0, 1, 0, 0) — identity at grid points.
fn cubic_w(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        -0.5 * t3 + t2 - 0.5 * t,
         1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
         0.5 * t3 - 0.5 * t2,
    );
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= params.dst_w || y >= params.dst_h) { return; }

    let u = (f32(x) - params.off_x) * f32(params.src_w) / f32(params.dst_w);
    let v = (f32(y) - params.off_y) * f32(params.src_h) / f32(params.dst_h);
    var x0 = i32(floor(u));
    var y0 = i32(floor(v));
    var fx = u - f32(x0);
    var fy = v - f32(y0);
    // Snap to the grid when within 5e-4 of a sample: fast-math may reassociate
    // u's computation into a multiply by the rounded ratio src/dst (exact for
    // power-of-two scales, ~1e-5 residue otherwise, e.g. 1/3), which would
    // otherwise break the exact sample pass-through at grid points. 5e-4 is
    // far above the worst f32 residue (~2e-4 at 4K-wide) and far below any
    // visible fraction of a texel.
    if (fx < 5e-4) { fx = 0.0; } else if (fx > 1.0 - 5e-4) { x0 += 1; fx = 0.0; }
    if (fy < 5e-4) { fy = 0.0; } else if (fy > 1.0 - 5e-4) { y0 += 1; fy = 0.0; }
    let o = (y * params.dst_w + x) * 3u;

    if (params.filter_mode == 0u) {
        // box: nearest source sample (centered blocks at odd scales; ties at
        // even scales break toward the next sample — see header)
        let xn = i32(floor(u + 0.5));
        let yn = i32(floor(v + 0.5));
        for (var c = 0u; c < 3u; c++) {
            dst[o + c] = src_at(xn, yn, c);
        }
    } else if (params.filter_mode == 1u) {
        for (var c = 0u; c < 3u; c++) {
            let top = mix(src_at(x0, y0, c),      src_at(x0 + 1, y0, c),      fx);
            let bot = mix(src_at(x0, y0 + 1, c),  src_at(x0 + 1, y0 + 1, c),  fx);
            dst[o + c] = mix(top, bot, fy);
        }
    } else {
        let wu = cubic_w(fx);
        let wv = cubic_w(fy);
        for (var c = 0u; c < 3u; c++) {
            var acc = 0.0;
            for (var j = 0; j < 4; j++) {
                var row = 0.0;
                for (var i = 0; i < 4; i++) {
                    row += wu[i] * src_at(x0 - 1 + i, y0 - 1 + j, c);
                }
                acc += wv[j] * row;
            }
            dst[o + c] = acc;
        }
    }
}
