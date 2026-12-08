// Fully-fused f32 MLP kernel (256 threads = 256 neurons, BATCH_SIZE=8 pixels per
// workgroup, activations in shared memory, col-pair-major weights).
//
//  OUTPUT-LAYER SPREAD: thread t < 24 computes one (dim = t/8, batch = t%8)
//  output element with its own sequential k loop, instead of leaving 253 of 256
//  threads idle while threads 0-2 loop over all batch pixels.

const N_NEURONS: u32 = 256u;
// Grid dims injected per-scene from the bundle (applyGridDims). 16-level grid:
// NETWORK_INPUT_PADDED=48 / N_STATIC_DIMS=39; 19-level high-res: 64 / 45. The gather
// dim-boundaries derive from N_HASH_DIMS so the input layout follows the bundle.
const NETWORK_INPUT_PADDED: u32 = 48u;
const N_HASH_LEVELS: u32 = 16u;
const N_FEATURES_PER_LEVEL: u32 = 2u;
const N_AOV_DIMS: u32 = 7u;
const N_HASH_DIMS: u32 = N_HASH_LEVELS * N_FEATURES_PER_LEVEL;  // hash output dims
const N_FRAME_DIMS: u32 = 4u;                                   // light pos(3) + radius(1)
// Frequency (Fourier) encoding on the first N_FREQ_DIMS frame dims (the light position).
// Injected per-bundle (applyGridDims); 0 for every sphere/quad bundle so the gather below
// folds to plain Identity. tcnn layout: outer axis, inner freq, [sin,cos];
// angle = 2^k * pi * x (x = position, optionally min-max normalized).
const N_FREQ_DIMS: u32 = 0u;
const N_FREQ_FREQUENCIES: u32 = 0u;
const NORMALIZE_POS: u32 = 0u;
const PI: f32 = 3.14159265358979;
const N_FREQ_OUT: u32 = N_FREQ_DIMS * N_FREQ_FREQUENCIES * 2u;
// SphericalHarmonics on direction frame dims (dirsh config: SH on normal + up). Injected
// per-bundle; 0 for all other bundles so the frame gather folds to its current form.
// SH region sits AFTER SH_HEAD identity frame dims (the position); each block consumes 3
// raw dims (a unit direction) and emits SH_OUT_PER = degree^2 coefficients.
const N_SH_BLOCKS: u32 = 0u;     // dirsh: 2 (normal, up)
const SH_OUT_PER: u32 = 0u;      // dirsh: 16 (degree 4)
const SH_HEAD: u32 = 0u;         // identity frame dims before the SH region (dirsh: 3 = position)
const SH_ENC: u32 = N_SH_BLOCKS * SH_OUT_PER;
const N_HIDDEN_LAYERS: u32 = 7u;
const N_OUTPUT_DIMS: u32 = 3u;
const BATCH_SIZE: u32 = 8u;

@group(0) @binding(0) var<storage, read> encoding_cache: array<f32>;  // precomputed: 39 f32/pixel (hash+AOV)
@group(0) @binding(1) var<storage, read> mlp_weights: array<u32>;     // transposed fp16 pairs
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
    // pos.xyz, normal.xyz, up.xyz, width, height. Read by index in the gather.
    light_params: array<vec4<f32>, 3>,
}

const N_STATIC_DIMS: u32 = N_HASH_DIMS + N_AOV_DIMS;
// Encoded frame width: N_FREQ_OUT sin/cos dims replace the N_FREQ_DIMS raw position dims;
// the remaining (N_FRAME_DIMS - N_FREQ_DIMS) frame dims stay Identity. Folds to
// N_FRAME_DIMS when no frequency encoding (N_FREQ_DIMS = N_FREQ_OUT = 0).
const N_FRAME_ENC: u32 = N_FREQ_OUT + SH_ENC + (N_FRAME_DIMS - N_FREQ_DIMS - N_SH_BLOCKS * 3u);

// One Fourier feature for local index j in the [0, N_FREQ_OUT) frequency block. Only ever
// called when N_FREQ_OUT > 0 (gather branch is dead otherwise); max() keeps the divisor
// nonzero so the unused function still compiles for N_FREQ_FREQUENCIES = 0 bundles.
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

// Degree-4 real SphericalHarmonics, component i (0..15), for a UNIT direction (x,y,z).
// Coefficients/ordering verified bit-for-bit (fp16) against tcnn SphericalHarmonics. tcnn
// maps its [0,1] input via 2x-1, and the cache trained with directions mapped (d+1)/2, so
// the round-trip cancels -> we evaluate SH of the raw unit direction here.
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

// Value for encoded-frame index e (after any leading Frequency block). Handles the dirsh
// layout: SH_HEAD identity dims (position), then N_SH_BLOCKS SH blocks (each on a 3-dim unit
// direction), then identity tail (w,h). Folds to plain Identity (light_params[N_FREQ_DIMS+e])
// when N_SH_BLOCKS = SH_ENC = SH_HEAD = 0.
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

var<workgroup> hidden: array<f32, 2048>;    // BATCH_SIZE(8) * 256
var<workgroup> net_input: array<f32, NETWORK_INPUT_PADDED * BATCH_SIZE>;  // 48*8=384 (16-level) / 64*8=512 (19-level)

fn is_pixel_valid(pixel_idx: u32) -> bool {
    let byte_idx = pixel_idx / 4u;
    let bit_offset = (pixel_idx % 4u) * 8u;
    let val = (first_hit_valid[byte_idx] >> bit_offset) & 0xFFu;
    return val != 0u;
}

fn read_weight_coalesced(layer_u32_offset: u32, k: u32, j: u32, out_dim: u32) -> vec2<f32> {
    return unpack2x16float(mlp_weights[layer_u32_offset + k * out_dim + j]);
}

fn get_pixel_x(wg_x: u32, batch_idx: u32, pixel_y: u32) -> u32 {
    let sequential_idx = wg_x * BATCH_SIZE + batch_idx;

    if (params.frame_parity >= 4u) {
        if (params.frame_parity >= 8u) {
            return sequential_idx;
        }
        let phase = params.frame_parity - 4u;
        let x_phase = array<u32, 4>(0u, 1u, 1u, 0u)[phase];
        return sequential_idx * 2u + x_phase;
    }
    let row_offset = (pixel_y + params.frame_parity) % 2u;
    return sequential_idx * 2u + row_offset;
}

fn get_pixel_y(wg_y: u32) -> u32 {
    if (params.frame_parity >= 4u) {
        if (params.frame_parity >= 8u) {
            return wg_y;
        }
        let phase = params.frame_parity - 4u;
        let y_phase = array<u32, 4>(0u, 1u, 0u, 1u)[phase];
        return wg_y * 2u + y_phase;
    }
    return wg_y;
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {

    let pixel_y = get_pixel_y(wg.y);
    if (pixel_y >= params.render_height) { return; }

    // === Encoding phase (pass count derives from the input width) ===
    for (var pass_idx = 0u; pass_idx < (BATCH_SIZE * NETWORK_INPUT_PADDED + 255u) / 256u; pass_idx++) {
        let flat_idx = pass_idx * 256u + lid;
        if (flat_idx < BATCH_SIZE * NETWORK_INPUT_PADDED) {
            let batch_idx = flat_idx / NETWORK_INPUT_PADDED;
            let dim = flat_idx % NETWORK_INPUT_PADDED;
            let pixel_x = get_pixel_x(wg.x, batch_idx, pixel_y);

            var val = 0.0;
            if (pixel_x < params.render_width) {
                let scale_x = f32(params.image_width) / f32(params.render_width);
                let scale_y = f32(params.image_height) / f32(params.render_height);
                let native_x = (f32(pixel_x) + 0.5) * scale_x - 0.5;
                let native_y = (f32(pixel_y) + 0.5) * scale_y - 0.5;
                let native_xi = u32(clamp(i32(round(native_x)), 0, i32(params.image_width) - 1));
                let native_yi = u32(clamp(i32(round(native_y)), 0, i32(params.image_height) - 1));
                let pixel_idx = native_yi * params.image_width + native_xi;

                if (is_pixel_valid(pixel_idx)) {
                    if (dim < N_HASH_DIMS) {
                        val = encoding_cache[pixel_idx * N_STATIC_DIMS + dim];
                    } else if (dim < N_HASH_DIMS + N_FREQ_OUT) {
                        val = freq_feature(dim - N_HASH_DIMS);
                    } else if (dim < N_HASH_DIMS + N_FRAME_ENC) {
                        val = frame_feature(dim - N_HASH_DIMS - N_FREQ_OUT);
                    } else if (dim < N_HASH_DIMS + N_FRAME_ENC + N_AOV_DIMS) {
                        val = encoding_cache[pixel_idx * N_STATIC_DIMS + dim - N_FRAME_ENC];
                    } else {
                        val = 1.0;  // padding past the AOV dims up to NETWORK_INPUT_PADDED
                    }
                }
            }
            net_input[flat_idx] = val;
        }
    }
    workgroupBarrier();

    // === Input layer ===
    {
        let in_pairs = NETWORK_INPUT_PADDED / 2u;
        var sums: array<f32, 8>;
        for (var b = 0u; b < BATCH_SIZE; b++) { sums[b] = 0.0; }

        for (var k = 0u; k < in_pairs; k++) {
            let pair = read_weight_coalesced(0u, k, lid, N_NEURONS);
            let idx = 2u * k;
            for (var b = 0u; b < BATCH_SIZE; b++) {
                sums[b] += pair.x * net_input[b * NETWORK_INPUT_PADDED + idx]
                         + pair.y * net_input[b * NETWORK_INPUT_PADDED + idx + 1u];
            }
        }
        for (var b = 0u; b < BATCH_SIZE; b++) {
            hidden[b * N_NEURONS + lid] = max(sums[b], 0.0);
        }
    }
    workgroupBarrier();

    // === Hidden layers 1-7 ===
    var layer_u32_offset = (NETWORK_INPUT_PADDED / 2u) * N_NEURONS;

    for (var layer = 0u; layer < N_HIDDEN_LAYERS; layer++) {
        var sums: array<f32, 8>;
        for (var b = 0u; b < BATCH_SIZE; b++) { sums[b] = 0.0; }

        let n_pairs = N_NEURONS / 2u;
        for (var k = 0u; k < n_pairs; k++) {
            let pair = read_weight_coalesced(layer_u32_offset, k, lid, N_NEURONS);
            let idx = 2u * k;
            for (var b = 0u; b < BATCH_SIZE; b++) {
                sums[b] += pair.x * hidden[b * N_NEURONS + idx]
                         + pair.y * hidden[b * N_NEURONS + idx + 1u];
            }
        }
        workgroupBarrier();
        for (var b = 0u; b < BATCH_SIZE; b++) {
            hidden[b * N_NEURONS + lid] = max(sums[b], 0.0);
        }
        workgroupBarrier();
        layer_u32_offset += n_pairs * N_NEURONS;
    }

    // === Output layer, SPREAD: thread t<24 = (dim = t/8, batch = t%8) ===
    if (lid < N_OUTPUT_DIMS * BATCH_SIZE) {
        let dim = lid / BATCH_SIZE;
        let b = lid % BATCH_SIZE;
        let pixel_x = get_pixel_x(wg.x, b, pixel_y);
        if (pixel_x < params.render_width) {
            let n_pairs = N_NEURONS / 2u;
            var sum = 0.0;
            for (var k = 0u; k < n_pairs; k++) {
                let pair = read_weight_coalesced(layer_u32_offset, k, dim, 16u);
                let idx = 2u * k;
                sum += pair.x * hidden[b * N_NEURONS + idx]
                     + pair.y * hidden[b * N_NEURONS + idx + 1u];
            }
            let out_pixel = pixel_y * params.render_width + pixel_x;
            output_buffer[out_pixel * 3u + dim] = sum;
        }
    }
}
