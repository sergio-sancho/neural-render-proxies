enable f16;
// Packed-pixel f16 MLP kernel: two pixels per vec2<f16> lane, laid out to
// minimise operand-movement instructions:
//
//  P=32 pixels per workgroup (16 pairs), thread t = 4 NEURONS × 4 PAIRS:
//    jg = t%64 → neurons 4jg..4jg+3;  ph = t/64 → pairs 4ph..4ph+3.
//  Each shared-memory activation load feeds FOUR vec2-FMAs (one per neuron),
//  each 16-byte weight fetch (2× vec2<u32>) covers 4 neurons × 2 k-steps, and
//  unpack_w decodes both lanes of a u32 (bit-identical to bitcast<vec2<f16>>,
//  which Firefox's Naga can't parse). The output layer spreads across 48 threads
//  instead of idling 253 of 256. Roughly 1.3-1.5× faster than a one-neuron-per-
//  thread layout on Apple GPUs.
//
// Weights: K-PAIR-major u32 layout (u32[(k/2)*stride + j] = pack(W[k,j], W[k+1,j]),
// see _uploadKPairWeights), bound as array<vec2<u32>>. Shared memory:
// hidden2 = 256 neurons × 16 pairs × 4B = 16KB, net_input2 = 48×16×4B = 3KB.

const N_NEURONS: u32 = 256u;
// Grid dims injected per-scene from the bundle (applyGridDims). The 16-level grid
// gives NETWORK_INPUT_PADDED=48 / N_STATIC_DIMS=39; the 19-level high-res grid gives
// 64 / 45. N_HASH_DIMS / N_STATIC_DIMS / the gather dim-boundaries all derive from
// these so the input layout follows the bundle. Defaults below = the 16-level grid.
const NETWORK_INPUT_PADDED: u32 = 48u;
const N_HASH_LEVELS: u32 = 16u;
const N_FEATURES_PER_LEVEL: u32 = 2u;
const N_AOV_DIMS: u32 = 7u;
const N_HASH_DIMS: u32 = N_HASH_LEVELS * N_FEATURES_PER_LEVEL;  // hash output dims
const N_FRAME_DIMS: u32 = 4u;                                   // light pos(3) + radius(1)
// Frequency (Fourier) encoding on the first N_FREQ_DIMS frame dims (light position).
// Injected per-bundle; 0 for sphere/quad bundles -> gather folds to plain Identity.
// tcnn layout: outer axis, inner freq, [sin,cos]; angle = 2^k * pi * x (optionally normalized).
const N_FREQ_DIMS: u32 = 0u;
const N_FREQ_FREQUENCIES: u32 = 0u;
const NORMALIZE_POS: u32 = 0u;
const PI: f32 = 3.14159265358979;
const N_FREQ_OUT: u32 = N_FREQ_DIMS * N_FREQ_FREQUENCIES * 2u;
// SphericalHarmonics on direction frame dims (dirsh: SH on normal + up). 0 for other bundles
// -> frame gather folds to current form. SH region follows SH_HEAD identity frame dims.
const N_SH_BLOCKS: u32 = 0u;     // dirsh: 2 (normal, up)
const SH_OUT_PER: u32 = 0u;      // dirsh: 16 (degree 4)
const SH_HEAD: u32 = 0u;         // identity frame dims before SH (dirsh: 3 = position)
const SH_ENC: u32 = N_SH_BLOCKS * SH_OUT_PER;
const N_HIDDEN_LAYERS: u32 = 7u;
const N_OUTPUT_DIMS: u32 = 3u;
const P: u32 = 32u;        // pixels per workgroup (injected per-bundle: 16 for large-input freq/SH)
const PAIRS: u32 = 16u;    // P / 2
// Pairs handled per thread. 256 threads = 64 neuron-groups (4 neurons each) × 4
// pair-groups, so PPT = PAIRS/4 (=4 at P=32, =2 at P=16). All the pair-strided
// indices below are written in terms of PPT (4u/8u/12u strides at P=32); per-pixel
// output is identical for any P. Shrinking P halves
// the workgroup memory (hidden2 + net_input2): P=16 → ~11.5KB vs P=32 → 23KB at
// padded_in 112 — which is what keeps f16 viable on mobile GPUs that otherwise
// collapse the wider kernel to black.
const PPT: u32 = PAIRS / 4u;

@group(0) @binding(0) var<storage, read> encoding_cache: array<f32>;  // 39 f32/pixel
@group(0) @binding(1) var<storage, read> mlp_weights: array<vec2<u32>>; // K-PAIR-major f16 pairs (see header)
@group(0) @binding(2) var<storage, read> first_hit_valid: array<u32>;

@group(1) @binding(0) var<uniform> params: FrameParams;
@group(1) @binding(1) var<storage, read_write> output_buffer: array<f32>;

struct FrameParams {
    light_position: vec3<f32>,
    light_radius: f32,
    image_width: u32,
    image_height: u32,
    render_width: u32,
    render_height: u32,
    positions_min: vec3<f32>,
    _pad0: f32,
    positions_max: vec3<f32>,
    frame_parity: u32,
    // Generic light parameters (the N_FRAME_DIMS frame dims). Appended AFTER the
    // fixed fields above. Sphere fills [0..3]=pos.xyz,radius; quad fills [0..10]=
    // pos.xyz, normal.xyz, up.xyz, width, height. Read by index in gather_pixel.
    light_params: array<vec4<f32>, 3>,
}

const N_STATIC_DIMS: u32 = N_HASH_DIMS + N_AOV_DIMS;
// Encoded frame width: N_FREQ_OUT sin/cos dims replace N_FREQ_DIMS raw position dims; the
// rest of the frame stays Identity. Folds to N_FRAME_DIMS when no frequency encoding.
const N_FRAME_ENC: u32 = N_FREQ_OUT + SH_ENC + (N_FRAME_DIMS - N_FREQ_DIMS - N_SH_BLOCKS * 3u);

// One Fourier feature for local index j in [0, N_FREQ_OUT). Only called when N_FREQ_OUT > 0;
// max() keeps the divisor nonzero so the unused fn still compiles for non-freq bundles.
fn freq_feature(j: u32) -> f32 {
    let per_axis = max(N_FREQ_FREQUENCIES * 2u, 1u);
    let axis = j / per_axis;
    let r = j % per_axis;
    var px = params.light_params[axis >> 2u][axis & 3u];
    if (NORMALIZE_POS == 1u) {
        px = (px - params.positions_min[axis]) / (params.positions_max[axis] - params.positions_min[axis]);
    }
    let angle = pow(2.0, f32(r >> 1u)) * PI * px;
    return select(sin(angle), cos(angle), (r & 1u) == 1u);
}

// Degree-4 real SH, component i (0..15), for UNIT direction (x,y,z). Verified vs tcnn (fp16).
fn sh_component(i: u32, x: f32, y: f32, z: f32) -> f32 {
    let xx = x*x; let yy = y*y; let zz = z*z;
    switch i {
        case 0u:  { return 0.28209479177387814; }
        case 1u:  { return -0.48860251190291987 * y; }
        case 2u:  { return 0.48860251190291987 * z; }
        case 3u:  { return -0.48860251190291987 * x; }
        case 4u:  { return 1.0925484305920792 * x * y; }
        case 5u:  { return -1.0925484305920792 * y * z; }
        case 6u:  { return 0.94617469575755997 * zz - 0.31539156525251999; }
        case 7u:  { return -1.0925484305920792 * x * z; }
        case 8u:  { return 0.5462742152960396 * (xx - yy); }
        case 9u:  { return -0.5900435899266435 * y * (3.0*xx - yy); }
        case 10u: { return 2.890611442640554 * x * y * z; }
        case 11u: { return -0.4570457994644658 * y * (5.0*zz - 1.0); }
        case 12u: { return 0.3731763325901154 * z * (5.0*zz - 3.0); }
        case 13u: { return -0.4570457994644658 * x * (5.0*zz - 1.0); }
        case 14u: { return 1.445305721320277 * z * (xx - yy); }
        default:  { return -0.5900435899266435 * x * (xx - 3.0*yy); }
    }
}

// Encoded-frame value for index e (after any leading Frequency block): SH_HEAD identity dims,
// then N_SH_BLOCKS SH blocks (3-dim unit directions), then identity tail. Folds to plain
// Identity (light_params[N_FREQ_DIMS+e]) when N_SH_BLOCKS = SH_ENC = SH_HEAD = 0.
fn frame_feature(e: u32) -> f32 {
    if (e < SH_HEAD) {
        let fi = N_FREQ_DIMS + e;
        return params.light_params[fi >> 2u][fi & 3u];
    }
    let es = e - SH_HEAD;
    if (es < SH_ENC) {
        let per = max(SH_OUT_PER, 1u);
        let b = es / per;
        let base = N_FREQ_DIMS + SH_HEAD + b * 3u;
        let i1 = base + 1u; let i2 = base + 2u;
        return sh_component(es % per,
            params.light_params[base >> 2u][base & 3u],
            params.light_params[i1 >> 2u][i1 & 3u],
            params.light_params[i2 >> 2u][i2 & 3u]);
    }
    let fi = N_FREQ_DIMS + SH_HEAD + N_SH_BLOCKS * 3u + (es - SH_ENC);
    return params.light_params[fi >> 2u][fi & 3u];
}

// Decode a packed f16 pair from one u32. Semantically bitcast<vec2<f16>>(w), but
// Firefox's Naga mis-types width-changing bitcasts (scalar u32 → vec2<f16>) as
// scalar, so use unpack2x16float + f16 conversion instead — bit-identical for all
// finite values (f16→f32 is exact, f32→f16 of an exactly-representable value is
// exact) and the f16→f32→f16 round-trip folds away in downstream compilers.
fn unpack_w(w: u32) -> vec2<f16> {
    return vec2<f16>(unpack2x16float(w));
}

var<workgroup> net_input2: array<vec2<f16>, NETWORK_INPUT_PADDED * PAIRS>;    // 48*16=768 (16-level) / 64*16=1024 (19-level)
var<workgroup> hidden2: array<vec2<f16>, N_NEURONS * PAIRS>;   // 256*16=4096 (P=32) / 256*8=2048 (P=16)

fn is_pixel_valid(pixel_idx: u32) -> bool {
    let byte_idx = pixel_idx / 4u;
    let bit_offset = (pixel_idx % 4u) * 8u;
    return ((first_hit_valid[byte_idx] >> bit_offset) & 0xFFu) != 0u;
}

// --- checkerboard/quarter remap: same semantics as the f32 kernel (P differs) ---
fn get_pixel_x(wg_x: u32, batch_idx: u32, pixel_y: u32) -> u32 {
    let sequential_idx = wg_x * P + batch_idx;
    if (params.frame_parity >= 4u) {
        if (params.frame_parity >= 8u) { return sequential_idx; }
        let phase = params.frame_parity - 4u;
        let x_phase = array<u32, 4>(0u, 1u, 1u, 0u)[phase];
        return sequential_idx * 2u + x_phase;
    }
    let row_offset = (pixel_y + params.frame_parity) % 2u;
    return sequential_idx * 2u + row_offset;
}
fn get_pixel_y(wg_y: u32) -> u32 {
    if (params.frame_parity >= 4u) {
        if (params.frame_parity >= 8u) { return wg_y; }
        let phase = params.frame_parity - 4u;
        let y_phase = array<u32, 4>(0u, 1u, 0u, 1u)[phase];
        return wg_y * 2u + y_phase;
    }
    return wg_y;
}

fn gather_pixel(pixel_x: u32, pixel_y: u32, dim: u32) -> f32 {
    if (pixel_x >= params.render_width) { return 0.0; }
    let scale_x = f32(params.image_width) / f32(params.render_width);
    let scale_y = f32(params.image_height) / f32(params.render_height);
    let native_xi = u32(clamp(i32(round((f32(pixel_x) + 0.5) * scale_x - 0.5)), 0, i32(params.image_width) - 1));
    let native_yi = u32(clamp(i32(round((f32(pixel_y) + 0.5) * scale_y - 0.5)), 0, i32(params.image_height) - 1));
    let pixel_idx = native_yi * params.image_width + native_xi;
    if (!is_pixel_valid(pixel_idx)) { return 0.0; }
    if (dim < N_HASH_DIMS) { return encoding_cache[pixel_idx * N_STATIC_DIMS + dim]; }
    else if (dim < N_HASH_DIMS + N_FREQ_OUT) { return freq_feature(dim - N_HASH_DIMS); }
    else if (dim < N_HASH_DIMS + N_FRAME_ENC) { return frame_feature(dim - N_HASH_DIMS - N_FREQ_OUT); }
    else if (dim < N_HASH_DIMS + N_FRAME_ENC + N_AOV_DIMS) { return encoding_cache[pixel_idx * N_STATIC_DIMS + dim - N_FRAME_ENC]; }
    return 1.0;  // padding past the AOV dims up to NETWORK_INPUT_PADDED
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {

    let pixel_y = get_pixel_y(wg.y);
    if (pixel_y >= params.render_height) { return; }

    // === Encoding/gather: NETWORK_INPUT_PADDED dims × PAIRS → ceil(/256) passes of 256 ===
    // (48*16=768 → 3 passes for the 16-level grid; 64*16=1024 → 4 for the 19-level grid)
    for (var pass_idx = 0u; pass_idx < (NETWORK_INPUT_PADDED * PAIRS + 255u) / 256u; pass_idx++) {
        let flat = pass_idx * 256u + lid;
        if (flat < NETWORK_INPUT_PADDED * PAIRS) {
            let dim = flat / PAIRS;
            let pair = flat % PAIRS;
            let p0 = pair * 2u;
            let xa = get_pixel_x(wg.x, p0, pixel_y);
            let xb = get_pixel_x(wg.x, p0 + 1u, pixel_y);
            net_input2[dim * PAIRS + pair] = vec2<f16>(
                f16(gather_pixel(xa, pixel_y, dim)),
                f16(gather_pixel(xb, pixel_y, dim)));
        }
    }
    workgroupBarrier();

    // thread → (4 neurons, 4 pairs)
    let jg = lid % 64u;         // neuron group: neurons 4jg .. 4jg+3
    let j0 = jg * 4u;
    let ph = lid / 64u;         // pair group: pairs PPT*ph .. PPT*ph+PPT-1
    let pb = ph * PPT;

    // === Input layer: net_input(48) → hidden(256) ===
    {
        var acc: array<vec2<f16>, 4u * PPT>;   // [nj*PPT + np]: nj=neuron 0..3, np=pair 0..PPT-1
        for (var i = 0u; i < 4u * PPT; i++) { acc[i] = vec2<f16>(0.0, 0.0); }
        for (var pk = 0u; pk < NETWORK_INPUT_PADDED / 2u; pk++) {
            let wv0 = mlp_weights[pk * 128u + jg * 2u];        // neurons j0, j0+1
            let wv1 = mlp_weights[pk * 128u + jg * 2u + 1u];   // neurons j0+2, j0+3
            let wa = unpack_w(wv0.x);   // (W[k0,j0],   W[k0+1,j0])
            let wb = unpack_w(wv0.y);
            let wc = unpack_w(wv1.x);
            let wd = unpack_w(wv1.y);
            let k0 = pk * 2u;
            for (var np = 0u; np < PPT; np++) {
                let h0 = net_input2[k0 * PAIRS + pb + np];
                acc[np]            += vec2<f16>(wa.x) * h0;
                acc[PPT + np]      += vec2<f16>(wb.x) * h0;
                acc[2u * PPT + np] += vec2<f16>(wc.x) * h0;
                acc[3u * PPT + np] += vec2<f16>(wd.x) * h0;
            }
            for (var np = 0u; np < PPT; np++) {
                let h1 = net_input2[(k0 + 1u) * PAIRS + pb + np];
                acc[np]            += vec2<f16>(wa.y) * h1;
                acc[PPT + np]      += vec2<f16>(wb.y) * h1;
                acc[2u * PPT + np] += vec2<f16>(wc.y) * h1;
                acc[3u * PPT + np] += vec2<f16>(wd.y) * h1;
            }
        }
        for (var np = 0u; np < PPT; np++) {
            hidden2[j0 * PAIRS + pb + np]        = max(acc[np],            vec2<f16>(0.0, 0.0));
            hidden2[(j0 + 1u) * PAIRS + pb + np] = max(acc[PPT + np],      vec2<f16>(0.0, 0.0));
            hidden2[(j0 + 2u) * PAIRS + pb + np] = max(acc[2u * PPT + np], vec2<f16>(0.0, 0.0));
            hidden2[(j0 + 3u) * PAIRS + pb + np] = max(acc[3u * PPT + np], vec2<f16>(0.0, 0.0));
        }
    }
    workgroupBarrier();

    // === Hidden layers 1-7 (256→256) ===
    var layer_v2_off = (NETWORK_INPUT_PADDED / 2u) * (N_NEURONS / 2u);
    for (var layer = 0u; layer < N_HIDDEN_LAYERS; layer++) {
        var acc: array<vec2<f16>, 4u * PPT>;
        for (var i = 0u; i < 4u * PPT; i++) { acc[i] = vec2<f16>(0.0, 0.0); }
        for (var pk = 0u; pk < N_NEURONS / 2u; pk++) {
            let wv0 = mlp_weights[layer_v2_off + pk * 128u + jg * 2u];
            let wv1 = mlp_weights[layer_v2_off + pk * 128u + jg * 2u + 1u];
            let wa = unpack_w(wv0.x);
            let wb = unpack_w(wv0.y);
            let wc = unpack_w(wv1.x);
            let wd = unpack_w(wv1.y);
            let k0 = pk * 2u;
            for (var np = 0u; np < PPT; np++) {
                let h0 = hidden2[k0 * PAIRS + pb + np];
                acc[np]            += vec2<f16>(wa.x) * h0;
                acc[PPT + np]      += vec2<f16>(wb.x) * h0;
                acc[2u * PPT + np] += vec2<f16>(wc.x) * h0;
                acc[3u * PPT + np] += vec2<f16>(wd.x) * h0;
            }
            for (var np = 0u; np < PPT; np++) {
                let h1 = hidden2[(k0 + 1u) * PAIRS + pb + np];
                acc[np]            += vec2<f16>(wa.y) * h1;
                acc[PPT + np]      += vec2<f16>(wb.y) * h1;
                acc[2u * PPT + np] += vec2<f16>(wc.y) * h1;
                acc[3u * PPT + np] += vec2<f16>(wd.y) * h1;
            }
        }
        workgroupBarrier();
        for (var np = 0u; np < PPT; np++) {
            hidden2[j0 * PAIRS + pb + np]        = max(acc[np],            vec2<f16>(0.0, 0.0));
            hidden2[(j0 + 1u) * PAIRS + pb + np] = max(acc[PPT + np],      vec2<f16>(0.0, 0.0));
            hidden2[(j0 + 2u) * PAIRS + pb + np] = max(acc[2u * PPT + np], vec2<f16>(0.0, 0.0));
            hidden2[(j0 + 3u) * PAIRS + pb + np] = max(acc[3u * PPT + np], vec2<f16>(0.0, 0.0));
        }
        workgroupBarrier();
        layer_v2_off += (N_NEURONS / 2u) * (N_NEURONS / 2u);
    }

    // === Output layer (256→3), SPREAD: thread t<48 = (dim = t/16, pair = t%16) ===
    let out_u32_off = layer_v2_off * 2u;
    if (lid < N_OUTPUT_DIMS * PAIRS) {
        let dim = lid / PAIRS;
        let pair = lid % PAIRS;
        var acc = vec2<f16>(0.0, 0.0);
        for (var pk = 0u; pk < N_NEURONS / 2u; pk++) {
            let o = out_u32_off + pk * N_OUTPUT_DIMS + dim;
            let wv = mlp_weights[o >> 1u];
            let w2 = unpack_w(select(wv.x, wv.y, (o & 1u) == 1u));
            let k0 = pk * 2u;
            acc += vec2<f16>(w2.x) * hidden2[k0 * PAIRS + pair];
            acc += vec2<f16>(w2.y) * hidden2[(k0 + 1u) * PAIRS + pair];
        }
        let xa = get_pixel_x(wg.x, pair * 2u, pixel_y);
        let xb = get_pixel_x(wg.x, pair * 2u + 1u, pixel_y);
        if (xa < params.render_width) {
            output_buffer[(pixel_y * params.render_width + xa) * 3u + dim] = f32(acc.x);
        }
        if (xb < params.render_width) {
            output_buffer[(pixel_y * params.render_width + xb) * 3u + dim] = f32(acc.y);
        }
    }
}
