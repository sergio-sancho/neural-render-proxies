// One-time precompute: hash grid encoding (32 dims) + AOVs (7 dims) per pixel.
// Output: 39 f32 per pixel in pixel-major layout: cache[pixel_idx * 39 + dim]
// These are all the network input dimensions that don't change per frame.
// Per-frame, the inference shader only fills in position(3) + radius(1) + padding(5) = 9 dims.
//
// Dispatch: workgroups(ceil(width/8), ceil(height/8), 1)

// Grid dims are injected per-scene from the bundle (applyGridDims): n_levels/log2
// hashmap differ between the low-res grid (16 levels) and the high-res grid (19).
// N_HASH_DIMS / N_STATIC_DIMS derive from them, so the cache layout follows the
// bundle. Defaults below = the 16-level grid (byte-identical when injected with 16).
const N_HASH_LEVELS: u32 = 16u;
const N_FEATURES_PER_LEVEL: u32 = 2u;
const N_AOV_DIMS: u32 = 7u;
const N_HASH_DIMS: u32 = N_HASH_LEVELS * N_FEATURES_PER_LEVEL;
const N_STATIC_DIMS: u32 = N_HASH_DIMS + N_AOV_DIMS;  // hash + AOV

@group(0) @binding(0) var<storage, read> hash_grid: array<u32>;
@group(0) @binding(1) var<storage, read> hash_levels: array<HashLevelInfo>;
@group(0) @binding(2) var<storage, read> aovs: array<u32>;
@group(0) @binding(3) var<storage, read> first_hit_valid: array<u32>;

@group(1) @binding(0) var<uniform> params: PrecomputeParams;
@group(1) @binding(1) var<storage, read_write> encoding_cache: array<f32>;

struct PrecomputeParams {
    image_width: u32,
    image_height: u32,
}

struct HashLevelInfo {
    resolution: u32,
    table_size: u32,
    table_offset: u32,
    scale_bits: u32,
}

fn read_fp16(index: u32) -> f32 {
    let packed = hash_grid[index >> 1u];
    let pair = unpack2x16float(packed);
    return select(pair.x, pair.y, (index & 1u) == 1u);
}

fn read_aov_fp16(pixel_idx: u32, channel: u32, n_channels: u32) -> f32 {
    let flat_idx = pixel_idx * n_channels + channel;
    let packed = aovs[flat_idx >> 1u];
    let pair = unpack2x16float(packed);
    return select(pair.x, pair.y, (flat_idx & 1u) == 1u);
}

fn is_pixel_valid(pixel_idx: u32) -> bool {
    let byte_idx = pixel_idx / 4u;
    let bit_offset = (pixel_idx % 4u) * 8u;
    let val = (first_hit_valid[byte_idx] >> bit_offset) & 0xFFu;
    return val != 0u;
}

fn grid_index_2d(x: u32, y: u32, resolution: u32, table_size: u32) -> u32 {
    let n_vertices = resolution * resolution;
    if (n_vertices <= table_size) {
        return (x + y * resolution) % table_size;
    }
    let h = x ^ (y * 2654435761u);
    return h % table_size;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;

    if (px >= params.image_width || py >= params.image_height) { return; }

    let pixel_idx = py * params.image_width + px;
    let out_base = pixel_idx * N_STATIC_DIMS;

    if (!is_pixel_valid(pixel_idx)) {
        for (var i = 0u; i < N_STATIC_DIMS; i++) {
            encoding_cache[out_base + i] = 0.0;
        }
        return;
    }

    // Pixel coordinates [0, 1] for hash grid
    let pixel_coords = vec2<f32>(
        f32(py) / f32(params.image_height - 1u),
        f32(px) / f32(params.image_width - 1u),
    );

    // Hash grid encoding: 16 levels × 2 features = 32 dims
    for (var level = 0u; level < N_HASH_LEVELS; level++) {
        let info = hash_levels[level];
        let scale = bitcast<f32>(info.scale_bits);
        let scaled = pixel_coords * scale + 0.5;

        let x0 = u32(floor(scaled.x));
        let y0 = u32(floor(scaled.y));
        let x1 = min(x0 + 1u, info.resolution - 1u);
        let y1 = min(y0 + 1u, info.resolution - 1u);

        let fx = scaled.x - floor(scaled.x);
        let fy = scaled.y - floor(scaled.y);

        let idx00 = grid_index_2d(x0, y0, info.resolution, info.table_size);
        let idx01 = grid_index_2d(x1, y0, info.resolution, info.table_size);
        let idx10 = grid_index_2d(x0, y1, info.resolution, info.table_size);
        let idx11 = grid_index_2d(x1, y1, info.resolution, info.table_size);

        let base = info.table_offset;

        for (var f = 0u; f < N_FEATURES_PER_LEVEL; f++) {
            let v00 = read_fp16(base + idx00 * N_FEATURES_PER_LEVEL + f);
            let v01 = read_fp16(base + idx01 * N_FEATURES_PER_LEVEL + f);
            let v10 = read_fp16(base + idx10 * N_FEATURES_PER_LEVEL + f);
            let v11 = read_fp16(base + idx11 * N_FEATURES_PER_LEVEL + f);

            let v0 = v00 * (1.0 - fx) + v01 * fx;
            let v1 = v10 * (1.0 - fx) + v11 * fx;
            encoding_cache[out_base + level * N_FEATURES_PER_LEVEL + f] = v0 * (1.0 - fy) + v1 * fy;
        }
    }

    // AOVs: N_AOV_DIMS dims, packed right after the hash features.
    for (var c = 0u; c < N_AOV_DIMS; c++) {
        encoding_cache[out_base + N_HASH_DIMS + c] = read_aov_fp16(pixel_idx, c, N_AOV_DIMS);
    }
}
