/**
 * RelightPipelineFusedCoalesced — fully-fused MLP inference with weights laid out
 * for coalesced reads, plus caching, compositing and presentation.
 *
 * With row-major weights, the 256 threads of the fused kernel (shared-memory
 * activations) would each read a different weight row → scattered L2 accesses.
 * Weights are therefore transposed to column-pair-major layout at init time:
 *   row-major:      weights[j * in_dim/2 + k] = pack(W[j,2k], W[j,2k+1])
 *   col-pair-major: weights[k * out_dim + j] = pack(W[j,2k], W[j,2k+1])
 *
 * Thread j reads weights[k * out_dim + j], so adjacent threads read adjacent
 * addresses: a SIMD group of 32 threads reads 32 consecutive u32 = 1 cache line.
 */

const MAX_LIGHTS = 10;
const COMPOSITE_WG_SIZE = 16;  // matches composite.wgsl @workgroup_size(16, 16)

let _shaderCache = {};

// Encode a JS number as an IEEE-754 half-float (uint16). Used to upload the SDR
// albedo "before" image into an rgba16float present texture in HDR mode.
const _f16buf = new DataView(new ArrayBuffer(4));
function f32ToF16(v) {
    _f16buf.setFloat32(0, v, true);
    const x = _f16buf.getUint32(0, true);
    const sign = (x >> 16) & 0x8000;
    let exp = ((x >> 23) & 0xff) - 127 + 15;
    let mant = x & 0x7fffff;
    if (exp <= 0) return sign;                      // underflow → ±0 (albedo is ≥0, small)
    if (exp >= 31) return sign | 0x7c00;            // overflow → ±inf (unused for [0,1])
    return sign | (exp << 10) | (mant >> 13);
}

async function loadShader(name) {
    if (_shaderCache[name]) return _shaderCache[name];
    const baseUrl = new URL('.', import.meta.url).href;
    const resp = await fetch(`${baseUrl}shaders/${name}`);
    if (!resp.ok) throw new Error(`Failed to load shader ${name}: ${resp.status}`);
    const code = await resp.text();
    _shaderCache[name] = code;
    return code;
}

// fp16 encoding-cache transform. When enabled, the encoding cache is
// stored as PACKED fp16 (2 halves per u32) instead of f32 — halving its VRAM and
// per-frame read bandwidth (the cache's sources are already fp16, so f32 stored
// precision that never existed). Rather than fork the kernels, rewrite the loaded
// WGSL at load time: the cache decl `array<f32>` -> `array<u32>`, and every
// uniform access `encoding_cache[pixel_idx*N_STATIC_DIMS + E]` (reads) /
// `encoding_cache[out_base + E] = V` (precompute writes) -> a pack/unpack helper.
// Each pixel occupies 40 fp16 halves (39 dims + 1 pad so the count is even) = 20
// u32, so per-pixel u32 slots are exclusive — the one-thread-per-pixel precompute
// writes (read-modify-write of a u32) stay race-free. The transform COUNTS its
// replacements and throws on mismatch, so a future kernel edit that changes the
// access pattern fails loudly rather than silently miscompiling.
export const FP16_CACHE_HALVES_PER_PIXEL = 40;
export const FP16_CACHE_U32_PER_PIXEL = FP16_CACHE_HALVES_PER_PIXEL / 2;   // 20
const _FP16_XFORM_EXPECTED = {
    'precompute_encoding.wgsl': 4,        // decl + 3 writes
    'mlp_fused_batched_v2.wgsl': 3,       // decl + 2 reads
    'mlp_fused_pixpack_f16_v4.wgsl': 3,   // decl + 2 reads
};

// Per-scene hash-grid dims. Low-resolution scenes use a 16-level grid (the shader
// defaults); high-resolution bundles use a 19-level grid (n_levels=19,
// log2_hashmap=19). The kernels express their dim boundaries via the injected base
// consts below, so injecting the bundle's values makes the encoding/MLP layout
// follow the bundle. Injecting the 16-level values reproduces the shader source
// unchanged. `dims` = { nLevels, nFeatures, nAov, networkInputPadded }.
export function applyGridDims(code, dims) {
    const setConst = (c, name, val) =>
        c.replace(new RegExp(`const ${name}: u32 = \\d+u;`), `const ${name}: u32 = ${val}u;`);
    code = setConst(code, 'N_HASH_LEVELS', dims.nLevels);
    code = setConst(code, 'N_FEATURES_PER_LEVEL', dims.nFeatures);
    code = setConst(code, 'N_AOV_DIMS', dims.nAov);
    code = setConst(code, 'NETWORK_INPUT_PADDED', dims.networkInputPadded);
    code = setConst(code, 'N_FRAME_DIMS', dims.nFrameDims);   // 4 (sphere: pos+radius) / 11 (quad)
    // Frequency encoding on the leading position dims (0 for sphere/quad bundles -> folds to
    // the plain gather). nFreqDims=3, nFreqFreq=6 for the posfreq bundle.
    code = setConst(code, 'N_FREQ_DIMS', dims.nFreqDims ?? 0);
    code = setConst(code, 'N_FREQ_FREQUENCIES', dims.nFreqFreq ?? 0);
    code = setConst(code, 'NORMALIZE_POS', dims.normalizePos ?? 0);
    // SphericalHarmonics on direction frame dims (dirsh bundle). 0 elsewhere -> folds.
    code = setConst(code, 'N_SH_BLOCKS', dims.nShBlocks ?? 0);
    code = setConst(code, 'SH_OUT_PER', dims.shOutPer ?? 0);
    code = setConst(code, 'SH_HEAD', dims.shHead ?? 0);
    return code;
}

export function applyFp16CacheTransform(code, name, halvesPerPixel = FP16_CACHE_HALVES_PER_PIXEL) {
    let n = 0;
    const isWriter = /var<storage, read_write> encoding_cache/.test(code);
    const readHelper = `
fn f16cacheGet(p: u32, dim: u32) -> f32 {
    let h = p * ${halvesPerPixel}u + dim;
    let pair = unpack2x16float(encoding_cache[h >> 1u]);
    return select(pair.x, pair.y, (h & 1u) == 1u);
}`;
    const writeHelper = `
fn f16cacheSet(p: u32, dim: u32, val: f32) {
    let h = p * ${halvesPerPixel}u + dim;
    let u = h >> 1u;
    let pair = unpack2x16float(encoding_cache[u]);
    if ((h & 1u) == 0u) { encoding_cache[u] = pack2x16float(vec2<f32>(val, pair.y)); }
    else { encoding_cache[u] = pack2x16float(vec2<f32>(pair.x, val)); }
}`;
    code = code.replace(/(var<storage, (?:read|read_write)> encoding_cache: )array<f32>(;)/,
        (m, pre, post) => { n++; return pre + 'array<u32>' + post + (isWriter ? writeHelper : readHelper); });
    if (isWriter) {
        code = code.replace(/encoding_cache\[out_base \+ ([^\]]+)\] = ([^;]+);/g,
            (m, expr, val) => { n++; return `f16cacheSet(pixel_idx, ${expr}, ${val});`; });
    } else {
        code = code.replace(/encoding_cache\[pixel_idx \* N_STATIC_DIMS \+ ([^\]]+)\]/g,
            (m, expr) => { n++; return `f16cacheGet(pixel_idx, ${expr})`; });
    }
    const expected = _FP16_XFORM_EXPECTED[name];
    if (expected !== undefined && n !== expected) {
        throw new Error(`fp16-cache transform: ${name} made ${n} replacements, expected ${expected} ` +
            `(kernel drift — re-check the encoding_cache access pattern).`);
    }
    return code;
}

// createShaderModule never rejects on WGSL errors — they only surface later as
// uncaptured errors that silently invalidate every downstream pipeline (e.g. a
// shader construct Firefox's Naga rejects). Check compilation info eagerly and
// throw a tagged, readable error so
// callers can fall back (f16 kernel, present path) or fail loud (everything else).
async function createCheckedShaderModule(device, name, code) {
    const module = device.createShaderModule({ code, label: name });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter(m => m.type === 'error');
    if (errors.length > 0) {
        const detail = errors.map(m => `${name}:${m.lineNum}:${m.linePos} ${m.message}`).join('\n');
        const err = new Error(`This browser's WebGPU compiler rejected shader '${name}':\n${detail}`);
        err.wgslCompile = true;
        throw err;
    }
    return module;
}

/**
 * Transpose weights from row-major to column-pair-major for one layer.
 * Input: row-major packed fp16 — W[j, i] at u32 index (j * in_dim + i) >> 1
 *   i.e. u32[j * (in_dim/2) + k] = pack(W[j, 2k], W[j, 2k+1])
 * Output: col-pair-major — u32[k * out_dim + j] = pack(W[j, 2k], W[j, 2k+1])
 *
 * This is NOT a data transformation on the fp16 values — each u32 still holds the
 * same pair {W[j,2k], W[j,2k+1]}. We're just rearranging where that u32 lives in memory.
 */
function transposeLayerWeights(src, srcU32Offset, inDim, outDim) {
    const inPairs = inDim / 2;
    const result = new Uint32Array(inPairs * outDim);
    for (let j = 0; j < outDim; j++) {
        for (let k = 0; k < inPairs; k++) {
            // Row-major source: u32 at srcOffset + j * inPairs + k
            const srcIdx = srcU32Offset + j * inPairs + k;
            // Col-pair-major dest: u32 at k * outDim + j
            const dstIdx = k * outDim + j;
            result[dstIdx] = src[srcIdx];
        }
    }
    return result;
}

export class RelightPipelineFusedCoalesced {
    // DUAL-RESIDENT: holds BOTH the f32 kernel (col-pair-major K-packed weights,
    // mlp_fused_batched_v2.wgsl, P=8) and the f16 kernel (K-pair-major weights,
    // mlp_fused_pixpack_f16_v4.wgsl, P=32, ~2.5-3×) in one instance. The encoding cache,
    // composite pipeline, and all scene/output buffers are SHARED, so picking
    // precision is a per-frame choice (renderLight/renderCacheComposite take a
    // `precision` arg) with zero switch cost — enabling f16-draft / f32-final.
    // Extra cost vs single-kernel: one extra ~950KB weight buffer + one shader compile.
    constructor() {
        this.device = null;
        this.metadata = null;
        this.imageWidth = 0;
        this.imageHeight = 0;

        // Optional sink for guard/degradation warnings (set by the owner; the
        // app surfaces them as toasts). console.warn stays the full record.
        this.onWarning = null;

        // Composite tuning, kept in sync by the owner (RelightLocalInference's
        // _syncCompositeTuning): global exposure + per-layer gains. Defaults
        // (1.0 everywhere) are exact identities (output unchanged).
        this.exposure = 1;
        this.layerGains = null;   // array of ≤10 floats, or null = all 1

        this.hashGridBuffer = null;
        this.mlpWeightsBuffer = null;     // f32 kernel: col-pair-major weights
        this.mlpWeightsBufferF16 = null;  // f16 kernel: K-major weights
        this.aovsBuffer = null;
        this.validMaskBuffer = null;
        this.hashLevelsBuffer = null;
        this.paramsBuffer = null;
        this.outputBuffer = null;
        this.readbackBuffer = null;

        this.inferencePipelineF32 = null;
        this.inferencePipelineF16 = null;
        this.compositePipeline = null;
        this.modelBindGroupF32 = null;
        this.modelBindGroupF16 = null;

        this.lightBuffers = [];
        this.lightColorsBuffer = null;
        this.compParamsBuffer = null;
        this.compositeOutputBuffer = null;
        this.compositeReadbackBuffer = null;

        // Reconstruction filter used when a downscaled draft frame is upsampled
        // into a light's full-res cache: 'box' | 'bilinear' | 'bicubic'.
        this.downscaleFilter = 'bilinear';
    }

    async init(device, bundleArrayBuffer, metadata) {
        this.device = device;
        this.metadata = metadata;
        this.imageWidth = metadata.image_size[1];
        this.imageHeight = metadata.image_size[0];

        // The f16 kernel needs the shader-f16 device feature (its WGSL has `enable f16`).
        // If the device wasn't created with it, build only the f32 kernel and fall back.
        this.hasF16 = device.features.has('shader-f16');

        const offsets = metadata.offsets;
        const maxPixels = this.imageWidth * this.imageHeight;

        // Upload hash grid
        const hashGridBytes = new Uint8Array(bundleArrayBuffer, offsets.hash_grid[0], offsets.hash_grid[1]);
        this.hashGridBuffer = device.createBuffer({
            size: Math.ceil(hashGridBytes.byteLength / 4) * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(this.hashGridBuffer, 0, hashGridBytes);

        // Upload weight layout(s): col-pair-major for the f32 kernel always; K-major for
        // the f16 kernel only when shader-f16 is available (dual-resident). ~950KB each.
        this._uploadTransposedWeights(bundleArrayBuffer, offsets);   // → this.mlpWeightsBuffer (f32 kernel)
        if (this.hasF16) this._uploadKPairWeights(bundleArrayBuffer, offsets);  // → this.mlpWeightsBufferF16

        // Upload validity mask
        const validBytes = new Uint8Array(bundleArrayBuffer, offsets.first_hit_valid[0], offsets.first_hit_valid[1]);
        this.validMaskBuffer = device.createBuffer({
            size: Math.ceil(validBytes.byteLength / 4) * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(this.validMaskBuffer, 0, validBytes);

        // Upload AOVs
        if (offsets.aovs) {
            const aovBytes = new Uint8Array(bundleArrayBuffer, offsets.aovs[0], offsets.aovs[1]);
            this.aovsBuffer = device.createBuffer({
                size: Math.ceil(aovBytes.byteLength / 4) * 4,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            device.queue.writeBuffer(this.aovsBuffer, 0, aovBytes);
        } else {
            this.aovsBuffer = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE });
        }

        this._createHashLevelsBuffer();

        this.paramsBuffer = device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        // COPY_DST: seedOutputFromCache copies a light's cache INTO this buffer
        // before a sparse refine ladder.
        this.outputBuffer = device.createBuffer({ size: maxPixels * 3 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        this.readbackBuffer = device.createBuffer({ size: maxPixels * 3 * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

        // 2 vec4 per light: color+visibility, sign+layer (see composite.wgsl).
        this.lightColorsBuffer = device.createBuffer({ size: MAX_LIGHTS * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        // 32B scalars + 48B layer_gains array (3×vec4, 10 gains used).
        this.compParamsBuffer = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.compositeOutputBuffer = device.createBuffer({ size: maxPixels * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        this.compositeReadbackBuffer = device.createBuffer({ size: maxPixels * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

        await this._createPipelines();
    }

    _uploadTransposedWeights(bundleArrayBuffer, offsets) {
        const layers = this.metadata.model.network.layers;
        const mlpBytes = new Uint8Array(bundleArrayBuffer, offsets.mlp_weights[0], offsets.mlp_weights[1]);
        const srcU32 = new Uint32Array(mlpBytes.buffer, mlpBytes.byteOffset, mlpBytes.byteLength / 4);

        // Compute total transposed size (same as the source layout)
        let totalU32 = 0;
        for (const layer of layers) {
            const inPairs = layer.padded_in / 2;
            const outDim = layer.type === 'output' ? (layer.padded_out || 16) : layer.out_features;
            totalU32 += inPairs * outDim;
        }

        const transposed = new Uint32Array(totalU32);
        let dstOffset = 0;

        for (const layer of layers) {
            const inDim = layer.padded_in;
            const outDim = layer.type === 'output' ? (layer.padded_out || 16) : layer.out_features;
            const inPairs = inDim / 2;
            const srcLayerOffset = layer.weight_offset / 2;  // weight_offset is in fp16, divide by 2 for u32

            const layerTransposed = transposeLayerWeights(srcU32, srcLayerOffset, inDim, outDim);
            transposed.set(layerTransposed, dstOffset);
            dstOffset += layerTransposed.length;
        }

        this.mlpWeightsBuffer = this.device.createBuffer({
            size: transposed.byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(this.mlpWeightsBuffer, 0, transposed);
    }

    // K-PAIR-major weight layout for the packed-pixel f16 shader
    // (mlp_fused_pixpack_f16_v4.wgsl): u32[(k/2)*stride + j] = pack(W[k,j], W[k+1,j])
    // with j=neuron, k=input index, stride=256 (input/hidden) or 3 (output).
    // One u32 load (bitcast<vec2<f16>>) yields the weights for two consecutive
    // k-steps of one neuron — both lanes used, reads coalesced across neuron-threads.
    // Pure u16 reorder of the bundle's out-major fp16 W[weight_offset + out*padded_in + in];
    // per-element accumulation order in the shader is unchanged → bit-identical output.
    _uploadKPairWeights(bundleArrayBuffer, offsets) {
        const layers = this.metadata.model.network.layers;
        const srcU16 = new Uint16Array(bundleArrayBuffer, offsets.mlp_weights[0], offsets.mlp_weights[1] / 2);
        const strideOf = (layer) => layer.type === 'output' ? 3 : layer.out_features;  // shader's stride
        let totalU32 = 0;
        for (const layer of layers) totalU32 += (layer.padded_in / 2) * strideOf(layer);
        const dst = new Uint32Array(totalU32);
        let dstOff = 0;
        for (const layer of layers) {
            const K = layer.padded_in;            // input index range (48 or 256), always even
            const stride = strideOf(layer);       // output range used by shader (256 or 3)
            const srcBase = layer.weight_offset;  // f16 element offset into bundle
            const srcPaddedIn = layer.padded_in;  // bundle row stride = padded_in
            for (let pk = 0; pk < K / 2; pk++) {
                for (let j = 0; j < stride; j++) {
                    const lo = srcU16[srcBase + j * srcPaddedIn + 2 * pk];
                    const hi = srcU16[srcBase + j * srcPaddedIn + 2 * pk + 1];
                    dst[dstOff + pk * stride + j] = (lo | (hi << 16)) >>> 0;
                }
            }
            dstOff += (K / 2) * stride;
        }
        this.mlpWeightsBufferF16 = this.device.createBuffer({
            size: dst.byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(this.mlpWeightsBufferF16, 0, dst);
    }

    _createHashLevelsBuffer() {
        const levels = this.metadata.model.hash_grid.levels;
        const hashGrid = this.metadata.model.hash_grid;
        const data = new Uint32Array(levels.length * 4);
        const floatView = new Float32Array(data.buffer);
        for (let i = 0; i < levels.length; i++) {
            data[i * 4] = levels[i].resolution;
            data[i * 4 + 1] = levels[i].table_size;
            data[i * 4 + 2] = levels[i].offset;
            const scale = Math.pow(2, i * Math.log2(hashGrid.per_level_scale)) * hashGrid.base_resolution - 1.0;
            floatView[i * 4 + 3] = scale;
        }
        this.hashLevelsBuffer = this.device.createBuffer({
            size: data.byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(this.hashLevelsBuffer, 0, data);
    }

    async _createPipelines() {
        const device = this.device;
        const maxPixels = this.imageWidth * this.imageHeight;

        // Per-scene hash-grid dims (16-level low-res vs 19-level high-res). These drive
        // the encoding-cache layout and the kernels' input boundaries via applyGridDims.
        // For a 16-level bundle they resolve to the shaders' literal defaults (39/48/40)
        // -> byte-identical compiled kernels.
        const hg = this.metadata.model.hash_grid;
        const nAov = this.metadata.scene?.aov_channels ?? 7;
        // Frame dims = total model inputs minus the 2 hashed pixel-uv dims and the AOV
        // dims. Sphere: 13-2-7=4 (pos.xyz, radius). Quad: 20-2-7=11 (pos.xyz, normal.xyz,
        // up.xyz, width, height). Drives N_FRAME_DIMS injection + the per-frame upload.
        const nFrameDims = (this.metadata.model.n_input_dims ?? 13) - 2 - nAov;
        // Frequency (Fourier) encoding on the light position. The posfreq bundle's encoding
        // is Composite[Grid(pixel), Frequency(pos), Identity(rest)] — the Frequency block
        // encodes the LEADING nFreqDims frame dims (the position), which is what the shader's
        // gather assumes. Absent for sphere/quad bundles -> all 0 -> gather folds to plain Identity.
        const nested = this.metadata.model.encoding?.nested ?? [];
        const freqBlock = nested.find(b => (b.otype ?? b.type) === 'Frequency');
        const nFreqDims = freqBlock ? (freqBlock.n_dims_to_encode ?? 0) : 0;
        const nFreqFreq = freqBlock ? (freqBlock.n_frequencies ?? 0) : 0;
        const normalizePos = this.metadata.scene?.normalize_positions ? 1 : 0;
        // SphericalHarmonics on direction frame dims (dirsh: SH on normal + up, degree 4).
        // shHead = identity frame dims before the first SH block (the position); only walked
        // when SH is present (0 otherwise -> the frame gather folds to plain Identity).
        const shBlocks = nested.filter(b => (b.otype ?? b.type) === 'SphericalHarmonics');
        const nShBlocks = shBlocks.length;
        const shOutPer = nShBlocks ? (shBlocks[0].degree ?? 0) ** 2 : 0;
        // Grid (hashed pixel) and Frequency (leading position block) are consumed BEFORE
        // frame_feature, so they don't count toward shHead — only plain Identity frame dims
        // before the first SH block do (0 for the freq+SH mix; 3 = position for dir-only SH).
        let shHead = 0;
        if (nShBlocks) {
            for (const b of nested) {
                const ot = b.otype ?? b.type;
                if (ot === 'Grid' || ot === 'Hash' || ot === 'HashGrid' || ot === 'Frequency') continue;
                if (ot === 'SphericalHarmonics') break;
                shHead += (b.n_dims_to_encode ?? 0);
            }
        }
        this._gridDims = {
            nLevels: hg.n_levels,
            nFeatures: hg.n_features_per_level,
            nAov,
            networkInputPadded: this.metadata.model.network.layers[0].padded_in,
            nFrameDims,
            nFreqDims,
            nFreqFreq,
            normalizePos,
            nShBlocks,
            shOutPer,
            shHead,
        };
        this._nFrameDims = nFrameDims;
        this.lightType = this.metadata.model.light_type ?? (nFrameDims >= 11 ? 'quad' : 'sphere');
        // Quad light state (orthonormalized normal/up + size). Defaults: normal toward
        // -Z, up +Y, size from the bundle's trained mean. Set live via setQuadLight().
        this._quad = {
            normal: [0, 0, 1], up: [0, 1, 0],
            width: this.metadata.model.light_width ?? 1.0,
            height: this.metadata.model.light_height ?? 1.0,
        };
        this._cacheStaticDims = hg.n_levels * hg.n_features_per_level + nAov;   // 39 or 45
        this._cacheHalves = this._cacheStaticDims + (this._cacheStaticDims % 2); // 40 or 46 (even)
        this._cacheU32PerPixel = this._cacheHalves / 2;                          // 20 or 23

        // f32 kernel (always) + f16 kernel (when shader-f16 is available) + shared passes.
        const [f32Code, f16Code, precomputeCode, compositeCode, upsampleCode] = await Promise.all([
            loadShader('mlp_fused_batched_v2.wgsl'),
            this.hasF16 ? loadShader('mlp_fused_pixpack_f16_v4.wgsl') : Promise.resolve(null),
            loadShader('precompute_encoding.wgsl'),
            loadShader('composite.wgsl'),
            loadShader('upsample_radiance.wgsl'),
        ]);

        // Encoding cache: 39 f32 per pixel (32 hash + 7 AOV), or packed fp16 when
        // fp16Cache is on (40 halves = 20 u32/pixel — half the bytes). Both
        // ends agree: the cache decl/access in all 3 kernels are transformed the
        // same way (applyFp16CacheTransform) iff this buffer is the packed size.
        this.encodingCacheBuffer = device.createBuffer({
            size: maxPixels * (this.fp16Cache ? this._cacheU32PerPixel : this._cacheStaticDims) * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });

        // Inject per-scene grid dims into all three encoding/MLP kernels, then (if on)
        // the fp16-cache packing — order matters: grid dims first set N_STATIC_DIMS etc.
        const withDims = (code) => applyGridDims(code, this._gridDims);
        const precomputeSrc = withDims(precomputeCode);
        const f32Src = withDims(f32Code);
        let f16Src = f16Code ? withDims(f16Code) : null;

        // f16 pixel-batch P. The wide-input freq/SH bundles (padded_in > 64) overflow
        // some mobile GPUs' f16 occupancy/workgroup budget and render BLACK at P=32;
        // the runtime self-test catches it regardless. P=16 halves the f16 workgroup
        // memory (hidden2 + net_input2: 23KB → ~11.5KB at padded 112) and is per-pixel
        // BIT-IDENTICAL (each pixel's MLP is independent of how many pixels share a
        // workgroup — P only changes the dispatch width). So auto-select P=16 for the
        // freq/SH bundles and keep P=32 for the identity sphere(48)/quad(64)/
        // high-res(64) bundles. ?f16batch=8|16|32 overrides.
        this._f16P = this._gridDims.networkInputPadded > 64 ? 16 : 32;
        if ([8, 16, 32].includes(this.f16BatchOverride)) this._f16P = this.f16BatchOverride;
        if (f16Src && this._f16P !== 32) {
            f16Src = f16Src
                .replace(/const P: u32 = \d+u;/, `const P: u32 = ${this._f16P}u;`)
                .replace(/const PAIRS: u32 = \d+u;/, `const PAIRS: u32 = ${this._f16P / 2}u;`);
        }

        // --- Precompute pipeline (runs once at init) ---
        const precomputeModule = await createCheckedShaderModule(device, 'precompute_encoding.wgsl',
            this.fp16Cache ? applyFp16CacheTransform(precomputeSrc, 'precompute_encoding.wgsl', this._cacheHalves) : precomputeSrc);
        const precomputePipeline = device.createComputePipeline({
            layout: 'auto',
            compute: { module: precomputeModule, entryPoint: 'main' },
        });

        const preParamsBuffer = device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(preParamsBuffer, 0, new Uint32Array([this.imageWidth, this.imageHeight]));

        const preBG0 = device.createBindGroup({
            layout: precomputePipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.hashGridBuffer } },
                { binding: 1, resource: { buffer: this.hashLevelsBuffer } },
                { binding: 2, resource: { buffer: this.aovsBuffer } },
                { binding: 3, resource: { buffer: this.validMaskBuffer } },
            ],
        });
        const preBG1 = device.createBindGroup({
            layout: precomputePipeline.getBindGroupLayout(1),
            entries: [
                { binding: 0, resource: { buffer: preParamsBuffer } },
                { binding: 1, resource: { buffer: this.encodingCacheBuffer } },
            ],
        });

        // Run precompute
        const preEnc = device.createCommandEncoder();
        const prePass = preEnc.beginComputePass();
        prePass.setPipeline(precomputePipeline);
        prePass.setBindGroup(0, preBG0);
        prePass.setBindGroup(1, preBG1);
        prePass.dispatchWorkgroups(Math.ceil(this.imageWidth / 8), Math.ceil(this.imageHeight / 8));
        prePass.end();
        device.queue.submit([preEnc.finish()]);
        await device.queue.onSubmittedWorkDone();
        preParamsBuffer.destroy();

        // Release buffers no longer needed per-frame
        this.hashGridBuffer.destroy(); this.hashGridBuffer = null;
        this.hashLevelsBuffer.destroy(); this.hashLevelsBuffer = null;
        this.aovsBuffer.destroy(); this.aovsBuffer = null;

        // --- Inference pipeline (per-frame) ---
        const modelBGL = device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            ],
        });
        const frameBGL = device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            ],
        });

        const layout = device.createPipelineLayout({ bindGroupLayouts: [modelBGL, frameBGL] });

        // f32 kernel always; f16 kernel only when shader-f16 is available. Selected per
        // frame by `precision` (see _kernel, which falls back to f32 when f16 is absent).
        this.inferencePipelineF32 = device.createComputePipeline({
            layout, compute: { module: await createCheckedShaderModule(device, 'mlp_fused_batched_v2.wgsl',
                this.fp16Cache ? applyFp16CacheTransform(f32Src, 'mlp_fused_batched_v2.wgsl', this._cacheHalves) : f32Src), entryPoint: 'main' },
        });
        // f16 workgroup storage the v4 kernel needs (must track its var<workgroup> decls,
        // both of which scale with PAIRS = P/2):
        //   hidden2    = N_NEURONS(256) * PAIRS * sizeof(vec2<f16>=4)
        //   net_input2 = NETWORK_INPUT_PADDED * PAIRS * 4
        // At P=32 (PAIRS=16): 16384 + padded*64 → 21-23.5KB for freq/SH (padded 80-112),
        // ≤20KB for identity/sphere (≤64). At P=16 (PAIRS=8) that HALVES → ~11.5KB, which
        // is why P=16 keeps the wide bundles under tight mobile budgets.
        const f16WorkgroupBytes = (256 + this._gridDims.networkInputPadded) * (this._f16P / 2) * 4;
        const wgLimit = device.limits.maxComputeWorkgroupStorageSize;
        console.debug(`[RelightPipeline] f16 workgroup storage need=${f16WorkgroupBytes}B ` +
            `(padded_in=${this._gridDims.networkInputPadded}), device limit=${wgLimit}B, ` +
            `hasF16=${this.hasF16}`);

        if (this.hasF16 && f16WorkgroupBytes > wgLimit) {
            // PROACTIVE gate: many mobile drivers (Adreno/Mali) do NOT report exceeding
            // maxComputeWorkgroupStorageSize as a WebGPU validation error — they create the
            // pipeline and then silently run with corrupted/zero workgroup memory → BLACK
            // output during drag drafts and the refine ladder's f16 phases. So check the
            // budget ourselves rather than relying on createComputePipeline to flag it.
            // RelightLocalInference reads our hasF16 and clears _hasF16/dragF16 → drafts AND
            // refine fall back to f32 → never black (f32 stays well under the limit).
            console.warn(`[RelightPipeline] f16 kernel needs ${f16WorkgroupBytes}B workgroup ` +
                `storage > device limit ${wgLimit}B (padded_in=${this._gridDims.networkInputPadded}); ` +
                `falling back to f32 for all frames (slower but correct). Fix: adaptive pixel-batch.`);
            this.hasF16 = false;
            this.f16FallbackError = `f16 workgroup ${f16WorkgroupBytes}B > limit ${wgLimit}B`;
            if (this.mlpWeightsBufferF16) { this.mlpWeightsBufferF16.destroy(); this.mlpWeightsBufferF16 = null; }
        }

        if (this.hasF16) {
            // Secondary guard: if the compiler rejects it (thrown) OR a strict driver flags
            // the pipeline on the error scope (async), also drop to f32-everywhere.
            try {
                const f16Module = await createCheckedShaderModule(device, 'mlp_fused_pixpack_f16_v4.wgsl',
                    this.fp16Cache ? applyFp16CacheTransform(f16Src, 'mlp_fused_pixpack_f16_v4.wgsl', this._cacheHalves) : f16Src);
                device.pushErrorScope('validation');
                this.inferencePipelineF16 = device.createComputePipeline({
                    layout, compute: { module: f16Module, entryPoint: 'main' },
                });
                const vErr = await device.popErrorScope();
                if (vErr) throw Object.assign(new Error(vErr.message), { f16PipelineInvalid: true });
            } catch (e) {
                if (!e.wgslCompile && !e.f16PipelineInvalid) throw e;
                const why = e.f16PipelineInvalid
                    ? 'f16 pipeline exceeds a device limit (e.g. workgroup storage for this large-input bundle)'
                    : 'f16 kernel failed to compile';
                console.warn(`[RelightPipeline] ${why}; falling back to f32 for all frames.\n`, e.message);
                this.hasF16 = false;
                this.f16FallbackError = e.message;
                this.inferencePipelineF16 = null;
                if (this.mlpWeightsBufferF16) { this.mlpWeightsBufferF16.destroy(); this.mlpWeightsBufferF16 = null; }
            }
        }
        // Diagnostic summary: f16 workgroup budget vs the device limit and the verdict.
        this.f16Diag = `f16 wg ${(f16WorkgroupBytes/1024).toFixed(1)}KB / dev ${(wgLimit/1024).toFixed(1)}KB` +
            ` (pad ${this._gridDims.networkInputPadded}, P=${this._f16P}) → ${this.hasF16 ? 'f16 ACTIVE' : 'f32 fallback'}`;

        const compositeModule = await createCheckedShaderModule(device, 'composite.wgsl', compositeCode);
        this.compositePipeline = device.createComputePipeline({
            layout: 'auto',
            compute: { module: compositeModule, entryPoint: 'main' },
        });

        // Upsample pass for the downscale draft mode: inference renders at reduced
        // resolution, this pass bilinearly expands it into the light's FULL-RES cache
        // buffer so the cache layout contract (always imageWidth×imageHeight packed)
        // holds for every downstream composite/recomposite.
        this._upsamplePipeline = device.createComputePipeline({
            layout: 'auto',
            compute: { module: await createCheckedShaderModule(device, 'upsample_radiance.wgsl', upsampleCode), entryPoint: 'main' },
        });
        this._upsampleParamsBuffer = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

        // One model bind group per kernel — same layout, different weight buffer.
        this.modelBindGroupF32 = device.createBindGroup({
            layout: modelBGL,
            entries: [
                { binding: 0, resource: { buffer: this.encodingCacheBuffer } },
                { binding: 1, resource: { buffer: this.mlpWeightsBuffer } },
                { binding: 2, resource: { buffer: this.validMaskBuffer } },
            ],
        });
        if (this.hasF16) {
            this.modelBindGroupF16 = device.createBindGroup({
                layout: modelBGL,
                entries: [
                    { binding: 0, resource: { buffer: this.encodingCacheBuffer } },
                    { binding: 1, resource: { buffer: this.mlpWeightsBufferF16 } },
                    { binding: 2, resource: { buffer: this.validMaskBuffer } },
                ],
            });
        }

        // Pre-create frame bind group (reused every frame — buffers don't change)
        this.frameBindGroup = device.createBindGroup({
            layout: frameBGL,
            entries: [
                { binding: 0, resource: { buffer: this.paramsBuffer } },
                { binding: 1, resource: { buffer: this.outputBuffer } },
            ],
        });
    }

    // Select kernel objects for a precision ('f16' | 'f32') — used per frame.
    // Falls back to f32 if f16 was requested but the device lacks shader-f16.
    // batch = pixels per workgroup (P in the f16 v4 shader, BATCH_SIZE in f32).
    _kernel(precision) {
        if (precision === 'f16' && this.hasF16) {
            // batch MUST equal the shader's P (get_pixel_x maps wg.x*P+i) — _f16P is
            // 32 normally, 16 for the wide freq/SH bundles. _dispatchDims uses it to
            // size the X workgroup count.
            return { pipe: this.inferencePipelineF16, bg: this.modelBindGroupF16, batch: this._f16P };
        }
        return { pipe: this.inferencePipelineF32, bg: this.modelBindGroupF32, batch: 8 };
    }

    // Write the 80-byte FrameParams uniform. Reuses a persistent scratch buffer
    // to avoid a per-frame allocation in the hot loop.
    // Set the quad light's orientation (orthonormalized normal/up) + size. No-op for
    // sphere bundles. Caller supplies a unit normal and an up vector; up is
    // Gram-Schmidt'd against normal to match the training-time preprocess_vectors.
    setQuadLight({ normal, up, width, height } = {}) {
        const q = this._quad;
        if (width != null) q.width = width;
        if (height != null) q.height = height;
        if (normal) {
            const nl = Math.hypot(normal[0], normal[1], normal[2]) || 1;
            q.normal = [normal[0] / nl, normal[1] / nl, normal[2] / nl];
        }
        if (up || normal) {
            const u = up || q.up, n = q.normal;
            const d = u[0] * n[0] + u[1] * n[1] + u[2] * n[2];
            let up2 = [u[0] - d * n[0], u[1] - d * n[1], u[2] - d * n[2]];
            const ul = Math.hypot(up2[0], up2[1], up2[2]) || 1;
            q.up = [up2[0] / ul, up2[1] / ul, up2[2] / ul];
        }
    }

    // Fill the 112-byte FrameParams scratch: fixed fields [0..63] + the generic
    // light_params array at byte offset 64 (float index 16). Sphere -> [pos.xyz, radius]; quad ->
    // [pos.xyz, normal.xyz, up.xyz, width, height].
    _packFrameParams(f32, u32, position, radius, renderWidth, renderHeight, frameParity) {
        const posMin = this.metadata.scene.positions_min;
        const posMax = this.metadata.scene.positions_max;
        f32[0] = position[0]; f32[1] = position[1]; f32[2] = position[2];
        f32[3] = radius;
        u32[4] = this.imageWidth; u32[5] = this.imageHeight;
        u32[6] = renderWidth; u32[7] = renderHeight;
        f32[8] = posMin[0]; f32[9] = posMin[1]; f32[10] = posMin[2]; f32[11] = 0;
        f32[12] = posMax[0]; f32[13] = posMax[1]; f32[14] = posMax[2];
        u32[15] = frameParity;
        // light_params (float index 16 = byte 64). [0..11] available; fill per type.
        if (this._nFrameDims >= 11) {
            const q = this._quad;
            f32[16] = position[0]; f32[17] = position[1]; f32[18] = position[2];
            f32[19] = q.normal[0]; f32[20] = q.normal[1]; f32[21] = q.normal[2];
            f32[22] = q.up[0]; f32[23] = q.up[1]; f32[24] = q.up[2];
            f32[25] = q.width; f32[26] = q.height; f32[27] = 0;
        } else {
            f32[16] = position[0]; f32[17] = position[1]; f32[18] = position[2];
            f32[19] = radius;
        }
    }

    _writeFrameParams(position, radius, renderWidth, renderHeight, frameParity) {
        if (!this._paramScratch) {
            this._paramScratch = new ArrayBuffer(112);
            this._paramF32 = new Float32Array(this._paramScratch);
            this._paramU32 = new Uint32Array(this._paramScratch);
        }
        this._packFrameParams(this._paramF32, this._paramU32, position, radius, renderWidth, renderHeight, frameParity);
        this.device.queue.writeBuffer(this.paramsBuffer, 0, this._paramScratch);
    }

    // Inference dispatch dimensions for a given quality/parity.
    // f16 packed-pixel kernel processes P=16 pixels/workgroup; f32 processes 8.
    _dispatchDims(renderWidth, renderHeight, frameParity, batch) {
        const BATCH = batch;
        let pixelsPerRow, rowsToDispatch;
        if (frameParity < 2) {
            pixelsPerRow = Math.ceil(renderWidth / 2);
            rowsToDispatch = renderHeight;
        } else if (frameParity >= 4 && frameParity <= 7) {
            pixelsPerRow = Math.ceil(renderWidth / 2);
            rowsToDispatch = Math.ceil(renderHeight / 2);
        } else {
            pixelsPerRow = renderWidth;
            rowsToDispatch = renderHeight;
        }
        return { workgroupsX: Math.ceil(pixelsPerRow / BATCH), rowsToDispatch };
    }

    // === Output-buffer layout tracking (defensive guard) ===
    // The output buffer's content layout (packed row stride) follows the LAST
    // render's dimensions. Sparse-parity frames only partially overwrite, so
    // they are valid only on top of same-resolution content; the cache step's
    // copy/upsample must match the actual layout. Track the layout and let
    // _encodeCacheStep refuse to encode mismatched data (stale-but-clean beats
    // corrupted) while logging the offending sequence for diagnosis.
    _trackOutputWrite(renderWidth, renderHeight, frameParity) {
        const fullCoverage = frameParity >= 8;
        if (fullCoverage) {
            this._outputW = renderWidth; this._outputH = renderHeight; this._outputValid = true;
            return;
        }
        if (!this._outputValid || this._outputW !== renderWidth || this._outputH !== renderHeight) {
            console.warn(`[RelightPipeline] PRIMING HOLE: sparse render (parity ${frameParity}) at ` +
                `${renderWidth}×${renderHeight} over ${this._outputValid ? `${this._outputW}×${this._outputH}` : 'invalid'} ` +
                `output content — please report this sequence`);
            this.onWarning?.('Renderer guard: priming hole detected (see console) — please report');
            this._outputW = renderWidth; this._outputH = renderHeight; this._outputValid = false;
        }
    }

    renderLight(position, radius, renderWidth, renderHeight, frameParity = 8, precision = 'f16') {
        const device = this.device;
        const k = this._kernel(precision);
        this._trackOutputWrite(renderWidth, renderHeight, frameParity);
        this._writeFrameParams(position, radius, renderWidth, renderHeight, frameParity);
        const { workgroupsX, rowsToDispatch } = this._dispatchDims(renderWidth, renderHeight, frameParity, k.batch);

        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(k.pipe);
        pass.setBindGroup(0, k.bg);
        pass.setBindGroup(1, this.frameBindGroup);
        pass.dispatchWorkgroups(workgroupsX, rowsToDispatch);
        pass.end();
        device.queue.submit([encoder.finish()]);
        return this.outputBuffer;
    }

    /**
     * Fused hot path: inference → cache to per-light buffer → composite all
     * visible lights → readback, ALL in one command encoder / one submit / one
     * mapAsync. WebGPU's automatic hazard tracking inserts the necessary barriers
     * between the passes/copies in submission order. Replaces 3 separate submits
     * (renderLight + cacheLightResult + composite) with 1.
     *
     * @param cacheIndex  per-light buffer index to cache this inference into (or null)
     * @param lights      [{bufferIndex, color, visible}] visible lights to composite
     * @returns Uint8Array RGBA8 (width*height*4)
     */
    async renderCacheComposite(position, radius, renderWidth, renderHeight, frameParity, cacheIndex, lights, precision = 'f16') {
        const device = this.device;
        const k = this._kernel(precision);
        this._trackOutputWrite(renderWidth, renderHeight, frameParity);
        this._writeFrameParams(position, radius, renderWidth, renderHeight, frameParity);
        const { workgroupsX, rowsToDispatch } = this._dispatchDims(renderWidth, renderHeight, frameParity, k.batch);

        // Inference runs at renderWidth×renderHeight (may be downscaled); the cache
        // step expands it to full-res, so compositing + readback are ALWAYS native
        // resolution (light caches are uniformly full-res packed — see _encodeCacheStep).
        const outW = this.imageWidth, outH = this.imageHeight;
        const { nLights, pixelsPerLight } = this._writeCompositeParams(lights, outW, outH);

        const lightBytes = pixelsPerLight * 4;
        const concatBuffer = this._ensureConcatBuffer(Math.max(nLights * lightBytes, 4));
        const compBG = device.createBindGroup({
            layout: this.compositePipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.compParamsBuffer } },
                { binding: 1, resource: { buffer: concatBuffer } },
                { binding: 2, resource: { buffer: this.lightColorsBuffer } },
                { binding: 3, resource: { buffer: this.compositeOutputBuffer } },
            ],
        });

        const encoder = device.createCommandEncoder();
        // 1. inference → outputBuffer (renderWidth×renderHeight packed)
        const ipass = encoder.beginComputePass();
        ipass.setPipeline(k.pipe);
        ipass.setBindGroup(0, k.bg);
        ipass.setBindGroup(1, this.frameBindGroup);
        ipass.dispatchWorkgroups(workgroupsX, rowsToDispatch);
        ipass.end();
        // 2. cache outputBuffer → this light's FULL-RES buffer (copy or upsample)
        if (cacheIndex != null) {
            this._encodeCacheStep(encoder, this.getLightBuffer(cacheIndex), renderWidth, renderHeight);
        }
        // 3. concat visible light buffers → concatBuffer (the just-cached one is included)
        for (let i = 0; i < nLights; i++) {
            const lb = this.lightBuffers[lights[i].bufferIndex];
            if (lb) encoder.copyBufferToBuffer(lb, 0, concatBuffer, i * lightBytes, lightBytes);
        }
        // 4. composite → compositeOutputBuffer (RGBA8, full-res)
        const cpass = encoder.beginComputePass();
        cpass.setPipeline(this.compositePipeline);
        cpass.setBindGroup(0, compBG);
        cpass.dispatchWorkgroups(Math.ceil(outW/COMPOSITE_WG_SIZE), Math.ceil(outH/COMPOSITE_WG_SIZE));
        cpass.end();
        // 5. readback
        const readSize = outW * outH * 4;
        encoder.copyBufferToBuffer(this.compositeOutputBuffer, 0, this.compositeReadbackBuffer, 0, readSize);
        device.queue.submit([encoder.finish()]);

        await this.compositeReadbackBuffer.mapAsync(GPUMapMode.READ);
        const result = new Uint8Array(this.compositeReadbackBuffer.getMappedRange(0, readSize)).slice();
        this.compositeReadbackBuffer.unmap();
        return result;
    }

    // Render one FULL-COVERAGE frame at `precision` (no caching/composite) and
    // read back the raw per-pixel RGB float output. Used by the controller's f16
    // self-test to compare the f16 and f32 kernels numerically at scene load — so
    // it deliberately runs the EXACT production renderLight path, not a bespoke
    // dispatch. Returns Float32Array(renderWidth*renderHeight*3).
    async probeReadback(position, radius, renderWidth, renderHeight, precision) {
        const device = this.device;
        // renderLight selects the kernel for `precision` (f16 falls back to f32
        // if hasF16 is false), dispatches into outputBuffer, and submits.
        this.renderLight(position, radius, renderWidth, renderHeight, 8, precision);
        const size = renderWidth * renderHeight * 3 * 4;
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(this.outputBuffer, 0, this.readbackBuffer, 0, size);
        device.queue.submit([encoder.finish()]);
        await this.readbackBuffer.mapAsync(GPUMapMode.READ);
        const result = new Float32Array(this.readbackBuffer.getMappedRange(0, size)).slice();
        this.readbackBuffer.unmap();
        return result;
    }

    getLightBuffer(lightIndex) {
        while (this.lightBuffers.length <= lightIndex) {
            this.lightBuffers.push(this.device.createBuffer({
                size: this.imageWidth * this.imageHeight * 3 * 4,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
            }));
        }
        // A slot may have been freed (set to null) by a prior light removal; recreate it.
        if (!this.lightBuffers[lightIndex]) {
            this.lightBuffers[lightIndex] = this.device.createBuffer({
                size: this.imageWidth * this.imageHeight * 3 * 4,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
            });
        }
        return this.lightBuffers[lightIndex];
    }

    // Read back one light's full-res f32 radiance cache (LINEAR, pre-clamp,
    // pre-gamma) — the EXR export sums these × light color on the CPU.
    async readLightCache(lightIndex) {
        const size = this.imageWidth * this.imageHeight * 3 * 4;
        const encoder = this.device.createCommandEncoder();
        encoder.copyBufferToBuffer(this.getLightBuffer(lightIndex), 0, this.readbackBuffer, 0, size);
        this.device.queue.submit([encoder.finish()]);
        await this.readbackBuffer.mapAsync(GPUMapMode.READ);
        const result = new Float32Array(this.readbackBuffer.getMappedRange(0, size)).slice();
        this.readbackBuffer.unmap();
        return result;
    }

    // Free a per-light buffer when its light is removed (prevents unbounded VRAM
    // growth across many add/remove cycles). The slot is nulled and reusable.
    freeLightBuffer(lightIndex) {
        const buf = this.lightBuffers[lightIndex];
        if (buf) { buf.destroy(); this.lightBuffers[lightIndex] = null; }
    }

    // Encode the "cache inference result into a light buffer" step. The light
    // caches are ALWAYS full-res packed (imageWidth×imageHeight×3 f32): a
    // native-res render is a plain buffer copy; a downscale render is bilinearly
    // upsampled into the cache (upsample_radiance.wgsl). This keeps every
    // downstream composite/recomposite valid regardless of how a frame was
    // rendered (a reduced-res rw×rh frame is never read with a full-res stride).
    _encodeCacheStep(encoder, lightBuf, renderWidth, renderHeight) {
        // Layout guard: refuse to cache if the output buffer's actual content
        // layout doesn't match what the caller assumes (see _trackOutputWrite).
        // A skipped cache leaves the light's previous (valid) radiance on
        // screen for one frame instead of compositing mis-strided garbage.
        if (!this._outputValid || this._outputW !== renderWidth || this._outputH !== renderHeight) {
            console.warn(`[RelightPipeline] CACHE STEP SKIPPED: output holds ` +
                `${this._outputValid ? `${this._outputW}×${this._outputH}` : 'invalid content'}, caller assumed ` +
                `${renderWidth}×${renderHeight} — please report this sequence`);
            this.onWarning?.('Renderer guard: cache step skipped (see console) — please report');
            return;
        }
        if (renderWidth === this.imageWidth && renderHeight === this.imageHeight) {
            encoder.copyBufferToBuffer(this.outputBuffer, 0, lightBuf, 0, this.imageWidth * this.imageHeight * 3 * 4);
            return;
        }
        // Native position of the FIRST source sample per axis: the inference kernel
        // samples roundEven((k+0.5)*scale - 0.5) (WGSL round() is half-to-even), so at
        // exact 2× the source grid sits at 2k+0, NOT block centers 2k+0.5. Passing the
        // true grid origin keeps the upsampled image alignment-exact (no half-pixel
        // down-right shift). roundHalfEven replicates the WGSL rounding.
        const roundHalfEven = (v) => {
            const f = Math.floor(v), d = v - f;
            if (d !== 0.5) return Math.round(v);
            return (f % 2 === 0) ? f : f + 1;
        };
        const offX = roundHalfEven(0.5 * this.imageWidth / renderWidth - 0.5);
        const offY = roundHalfEven(0.5 * this.imageHeight / renderHeight - 0.5);
        // Reconstruction filter for the upsample (set per frame from the draft
        // mode): 0 = box, 1 = bilinear (default), 2 = bicubic.
        const filterCode = { box: 0, bilinear: 1, bicubic: 2 }[this.downscaleFilter] ?? 1;
        // writeBuffer is ordered before the encoder's later submit. Only one
        // upsample is ever encoded per submit (the single actively-edited light).
        const up = new ArrayBuffer(32);
        new Uint32Array(up, 0, 4).set([renderWidth, renderHeight, this.imageWidth, this.imageHeight]);
        new Float32Array(up, 16, 2).set([offX, offY]);
        new Uint32Array(up, 24, 1).set([filterCode]);
        this.device.queue.writeBuffer(this._upsampleParamsBuffer, 0, up);
        const bg = this.device.createBindGroup({
            layout: this._upsamplePipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this._upsampleParamsBuffer } },
                { binding: 1, resource: { buffer: this.outputBuffer } },
                { binding: 2, resource: { buffer: lightBuf } },
            ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(this._upsamplePipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(this.imageWidth / 16), Math.ceil(this.imageHeight / 16));
        pass.end();
    }

    cacheLightResult(lightIndex, renderWidth, renderHeight) {
        const lightBuf = this.getLightBuffer(lightIndex);
        const encoder = this.device.createCommandEncoder();
        this._encodeCacheStep(encoder, lightBuf, renderWidth, renderHeight);
        this.device.queue.submit([encoder.finish()]);
        return lightBuf;
    }

    // Copy a light's full-res cache INTO the inference output buffer. Used at
    // the start of a progressive (sparse-parity) refinement ladder: the chunks
    // only write their parity's pixels, so the rest of the output buffer must
    // hold this light's current radiance (it may instead hold another light's
    // render or reduced-res packed data from a downscale draft).
    seedOutputFromCache(lightIndex) {
        const lightBuf = this.lightBuffers[lightIndex];
        if (!lightBuf) return;
        const encoder = this.device.createCommandEncoder();
        encoder.copyBufferToBuffer(lightBuf, 0, this.outputBuffer, 0, this.imageWidth * this.imageHeight * 3 * 4);
        this.device.queue.submit([encoder.finish()]);
        // caches are always full-res packed → output now holds full-res content
        this._outputW = this.imageWidth; this._outputH = this.imageHeight; this._outputValid = true;
    }

    _ensureConcatBuffer(requiredSize) {
        if (!this._concatBuffer || this._concatBufferSize < requiredSize) {
            if (this._concatBuffer) this._concatBuffer.destroy();
            this._concatBuffer = this.device.createBuffer({
                size: requiredSize,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            this._concatBufferSize = requiredSize;
        }
        return this._concatBuffer;
    }

    // Shared param fill for all composite variants: per-light 2×vec4
    // (color+visibility, sign+layer) plus comp_params.
    _writeCompositeParams(lights, width, height) {
        const device = this.device;
        const nLights = Math.min(lights.length, MAX_LIGHTS);
        const pixelsPerLight = width * height * 3;
        const colorData = new Float32Array(MAX_LIGHTS * 8);
        for (let i = 0; i < nLights; i++) {
            const l = lights[i];
            colorData[i*8]   = l.color[0]; colorData[i*8+1] = l.color[1];
            colorData[i*8+2] = l.color[2]; colorData[i*8+3] = l.visible ? 1.0 : 0.0;
            colorData[i*8+4] = l.sign ?? 1.0;
            colorData[i*8+5] = Math.min(9, Math.max(0, l.layer ?? 0));
        }
        device.queue.writeBuffer(this.lightColorsBuffer, 0, colorData);
        const compData = new Uint32Array(20);
        const compF32 = new Float32Array(compData.buffer);
        compData[0] = width; compData[1] = height; compData[2] = nLights; compData[3] = pixelsPerLight;
        compF32[4] = 2.2;                       // gamma
        compF32[5] = this.exposure ?? 1;        // global exposure
        for (let l = 0; l < 10; l++) compF32[8 + l] = this.layerGains?.[l] ?? 1;
        device.queue.writeBuffer(this.compParamsBuffer, 0, compData);
        return { nLights, pixelsPerLight };
    }

    async composite(lights, width, height) {
        const device = this.device;
        const { nLights, pixelsPerLight } = this._writeCompositeParams(lights, width, height);

        const totalSize = Math.max(nLights * pixelsPerLight * 4, 4);
        const concatBuffer = this._ensureConcatBuffer(totalSize);
        const encoder = device.createCommandEncoder();
        for (let i = 0; i < nLights; i++) {
            const lb = this.lightBuffers[lights[i].bufferIndex];
            if (lb) encoder.copyBufferToBuffer(lb, 0, concatBuffer, i * pixelsPerLight * 4, pixelsPerLight * 4);
        }
        const compBG = device.createBindGroup({
            layout: this.compositePipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.compParamsBuffer } },
                { binding: 1, resource: { buffer: concatBuffer } },
                { binding: 2, resource: { buffer: this.lightColorsBuffer } },
                { binding: 3, resource: { buffer: this.compositeOutputBuffer } },
            ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.compositePipeline); pass.setBindGroup(0, compBG);
        pass.dispatchWorkgroups(Math.ceil(width/COMPOSITE_WG_SIZE), Math.ceil(height/COMPOSITE_WG_SIZE));
        pass.end();
        const readSize = width * height * 4;
        encoder.copyBufferToBuffer(this.compositeOutputBuffer, 0, this.compositeReadbackBuffer, 0, readSize);
        device.queue.submit([encoder.finish()]);
        await this.compositeReadbackBuffer.mapAsync(GPUMapMode.READ);
        const resultData = new Uint8Array(this.compositeReadbackBuffer.getMappedRange(0, readSize)).slice();
        this.compositeReadbackBuffer.unmap();
        return resultData;
    }

    /**
     * Enable the GPU-present path (no per-frame readback). Sets up the composite_tex
     * compute pipeline (writes an rgba8unorm storage texture) + a blit render pipeline
     * that samples that texture onto the canvas. Call ONCE after init, passing the
     * already-configured GPUCanvasContext and its preferred format. Returns true on
     * success; on any failure returns false and leaves the readback path (composite())
     * usable as a fallback. Idempotent.
     */
    async enablePresent(canvasContext, canvasFormat, hdr = false) {
        if (this._presentReady) return true;
        try {
            const device = this.device;
            const W = this.imageWidth, H = this.imageHeight;
            let [compTexCode, blitCode] = await Promise.all([
                loadShader('composite_tex.wgsl'),
                loadShader('blit.wgsl'),
            ]);

            // HDR: write the composite into a FLOAT storage texture and drop the
            // [0,1] clamp so highlights exceed 1.0 into the canvas's HDR headroom.
            // The pow(,1/gamma) encoding is kept, so the SDR [0,1] sub-range is
            // pixel-identical to the 8-bit path. (blit.wgsl bridges any format.)
            const presentFormat = hdr ? 'rgba16float' : 'rgba8unorm';
            if (hdr) {
                // Like the FP16 transform above, COUNT the rewrites and throw on a
                // mismatch — a silent no-op (e.g. composite_tex.wgsl reformatted)
                // would make HDR mode clamp like SDR with no error, undetectable by
                // the parse-check and easy to miss on-device.
                const fmtBefore = compTexCode;
                compTexCode = compTexCode.replace('texture_storage_2d<rgba8unorm, write>', 'texture_storage_2d<rgba16float, write>');
                if (compTexCode === fmtBefore) throw new Error('HDR rewrite: out_tex rgba8unorm storage decl not found in composite_tex.wgsl');
                let clampHits = 0;
                compTexCode = compTexCode.replace(/clamp\((exposed\.[xyz]), 0\.0, 1\.0\)/g, (_m, g) => { clampHits++; return `max(${g}, 0.0)`; });
                if (clampHits !== 3) throw new Error(`HDR rewrite: expected 3 clamp() sites in composite_tex.wgsl, found ${clampHits}`);
            }

            this._presentTex = device.createTexture({
                size: [W, H],
                format: presentFormat,
                // COPY_DST: presentRGBA writeTextures CPU images (albedo base view).
                usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING |
                       GPUTextureUsage.COPY_DST,
            });
            this._presentTexView = this._presentTex.createView();

            this._compositeTexPipeline = device.createComputePipeline({
                layout: 'auto',
                compute: { module: await createCheckedShaderModule(device, 'composite_tex.wgsl', compTexCode), entryPoint: 'main' },
            });
            this._presentHDR = hdr;

            const blitModule = await createCheckedShaderModule(device, 'blit.wgsl', blitCode);
            this._blitPipeline = device.createRenderPipeline({
                layout: 'auto',
                vertex: { module: blitModule, entryPoint: 'vs' },
                fragment: { module: blitModule, entryPoint: 'fs', targets: [{ format: canvasFormat }] },
                primitive: { topology: 'triangle-list' },
            });
            this._blitSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
            this._blitBindGroup = device.createBindGroup({
                layout: this._blitPipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: this._presentTexView },
                    { binding: 1, resource: this._blitSampler },
                ],
            });

            this._canvasContext = canvasContext;
            this._presentReady = true;
            return true;
        } catch (e) {
            console.warn('[RelightPipeline] GPU-present path unavailable, using readback:', e.message);
            this.onWarning?.('GPU present path unavailable — using slower readback display');
            this._presentReady = false;
            return false;
        }
    }

    /**
     * Composite all visible lights and present directly to the canvas — NO GPU→CPU
     * readback. inference → cache (done by caller) → composite_tex → blit to the
     * canvas's current texture, all in one submit. Requires enablePresent() to have
     * succeeded. Returns nothing (pixels stay on the GPU).
     */
    compositeAndPresent(lights, width, height) {
        const device = this.device;
        const { nLights, pixelsPerLight } = this._writeCompositeParams(lights, width, height);

        const totalSize = Math.max(nLights * pixelsPerLight * 4, 4);
        const concatBuffer = this._ensureConcatBuffer(totalSize);
        const encoder = device.createCommandEncoder();
        for (let i = 0; i < nLights; i++) {
            const lb = this.lightBuffers[lights[i].bufferIndex];
            if (lb) encoder.copyBufferToBuffer(lb, 0, concatBuffer, i * pixelsPerLight * 4, pixelsPerLight * 4);
        }
        // composite → storage texture
        const compBG = device.createBindGroup({
            layout: this._compositeTexPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.compParamsBuffer } },
                { binding: 1, resource: { buffer: concatBuffer } },
                { binding: 2, resource: { buffer: this.lightColorsBuffer } },
                { binding: 3, resource: this._presentTexView },
            ],
        });
        const cpass = encoder.beginComputePass();
        cpass.setPipeline(this._compositeTexPipeline); cpass.setBindGroup(0, compBG);
        cpass.dispatchWorkgroups(Math.ceil(width/COMPOSITE_WG_SIZE), Math.ceil(height/COMPOSITE_WG_SIZE));
        cpass.end();
        // blit storage texture → canvas
        const view = this._canvasContext.getCurrentTexture().createView();
        const rpass = encoder.beginRenderPass({
            colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: { r:0, g:0, b:0, a:1 } }],
        });
        rpass.setPipeline(this._blitPipeline);
        rpass.setBindGroup(0, this._blitBindGroup);
        rpass.draw(3);
        rpass.end();
        device.queue.submit([encoder.finish()]);
    }

    // Present a CPU RGBA8 image (e.g. the albedo "before" view) through the
    // existing present texture + blit — no composite work involved.
    presentRGBA(rgba, width, height) {
        if (!this._presentReady) return false;
        const device = this.device;
        // In HDR mode the present texture is rgba16float, so the sRGB-byte albedo
        // image must be expanded to half-floats (the before-view is SDR, so values
        // stay in [0,1] and read identically; this runs only on a "before" toggle).
        let data = rgba, bytesPerRow = width * 4;
        if (this._presentHDR) {
            const n = width * height * 4;
            const half = new Uint16Array(n);
            for (let i = 0; i < n; i++) half[i] = f32ToF16(rgba[i] / 255);
            data = half; bytesPerRow = width * 8;
        }
        device.queue.writeTexture(
            { texture: this._presentTex },
            data,
            { bytesPerRow, rowsPerImage: height },
            { width, height },
        );
        const encoder = device.createCommandEncoder();
        const view = this._canvasContext.getCurrentTexture().createView();
        const rpass = encoder.beginRenderPass({
            colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
        });
        rpass.setPipeline(this._blitPipeline);
        rpass.setBindGroup(0, this._blitBindGroup);
        rpass.draw(3);
        rpass.end();
        device.queue.submit([encoder.finish()]);
        return true;
    }

    get presentReady() { return !!this._presentReady; }

    dispose() {
        const buffers = [this.encodingCacheBuffer, this.mlpWeightsBuffer, this.mlpWeightsBufferF16,
            this.validMaskBuffer, this.paramsBuffer,
            this.outputBuffer, this.readbackBuffer, this.lightColorsBuffer,
            this.compParamsBuffer, this.compositeOutputBuffer, this.compositeReadbackBuffer,
            this._concatBuffer, ...this.lightBuffers];
        for (const buf of buffers) { if (buf) buf.destroy(); }
        if (this._presentTex) { this._presentTex.destroy(); this._presentTex = null; }
        this.lightBuffers = [];
    }
}
