/**
 * RelightLocalInference — Client-side WebGPU inference for relighting.
 *
 * Runs inference locally via WebGPU compute shaders on the main thread.
 * (Web Workers have severe GPU scheduling issues on macOS Chrome.)
 *
 * Loads scene_webgpu.json / .bin as static files from a scene base URL.
 */

import { RelightPipelineFusedCoalesced } from './webgpu/RelightPipelineFusedCoalesced.js'
import { makeDensityGrid, clampValidDepth } from './densityGrid.js'
import { evaluateF16Probe } from './f16SelfTest.js'

// Precomputed gamma LUT (linear float [0,1] → sRGB u8)
const GAMMA_LUT = new Uint8Array(4096)
for (let i = 0; i < 4096; i++) {
    GAMMA_LUT[i] = Math.min(255, Math.pow(i / 4095, 1.0 / 2.2) * 255) | 0
}

// Auto draft-quality ladder (draftMode 'auto'), best → worst. The controller
// picks the best rung that holds AUTO_BUDGET_MS during dragging. Per-frame
// cost scales ~linearly with the fraction of full-res pixels inferred
// (AUTO_RATIO), which is how costs of untried rungs are estimated. ⅓-res
// rungs use the box filter (exactly centered at 3×) and the sparse parities
// work identically in reduced-res render space.
const AUTO_RUNGS = [
    { name: 'full',               scale: 1,     sparse: 'none' },
    { name: 'checkerboard',       scale: 1,     sparse: 'checkerboard' },
    { name: 'quarter',            scale: 1,     sparse: 'quarter' },
    { name: 'third',              scale: 1 / 3, sparse: 'none' },
    { name: 'third+checkerboard', scale: 1 / 3, sparse: 'checkerboard' },
    { name: 'third+quarter',      scale: 1 / 3, sparse: 'quarter' },
]
const AUTO_RATIO = [1, 1 / 2, 1 / 4, 1 / 9, 1 / 18, 1 / 36]
const AUTO_BUDGET_MS = 1000 / 30   // target ≥30 fps during dragging
const AUTO_OVERHEAD_MS = 3         // est. per-frame non-inference cost (cache/composite/present)
// After a draft (active interaction), hold off background refinement this long so a
// slow full-res refine phase can't be dispatched between drafts and stall input. Just
// over the ~30fps draft cadence, so continuous interaction keeps it paused.
const REFINE_PAUSE_MS = 150

// Memory-constrained (mobile/UMA) GPUs — Adreno/Mali/Immortalis/Xclipse —
// ADVERTISE generous storage limits but fail allocation LATER under system
// memory pressure (advertised ≠ allocatable). Gate the largest scenes off them
// BEFORE creating the device, into the clean "try a lower-resolution scene"
// path, instead of losing the device mid-render. The encoding cache is only the
// dominant fixed allocation (per-light caches, the concat buffer, presentation
// and driver overhead come on top), so the limit is set well below what the
// device advertises: 100 MiB of encoding cache (format-aware, see cacheBytes)
// passes every bundled scene in either cache format. Desktop and Apple Silicon
// GPUs are not gated.
export const MOBILE_CACHE_LIMIT_BYTES = 100 * 1024 * 1024
export function isMemoryConstrainedAdapter(adapterInfo, isMobileUA = false) {
    const v = `${adapterInfo?.vendor || ''} ${adapterInfo?.architecture || ''}`.toLowerCase()
    return /adreno|mali|immortalis|xclipse/.test(v) || isMobileUA === true
}

// Resolve the fp16-cache request. Read ?fp16cache / #fp16cache (1=on,
// 0=off) — checking the hash too because the app goes fullscreen on mobile,
// hiding the address bar — and PERSIST any explicit value to localStorage so it
// sticks across reloads / PWA launches (and so an in-app toggle works). With no
// explicit value (URL/hash/stored), fall back to `defaultOn`.
// Exported (string args) for unit testing.
export function fp16CacheRequested(search, hash, storage, defaultOn = false) {
    const fromStr = (s) => {
        try { return new URLSearchParams(String(s || '').replace(/^[#?]/, '')).get('fp16cache') }
        catch (_) { return null }
    }
    const p = fromStr(search) ?? fromStr(hash)
    if (p === '1' || p === '0') { try { storage?.setItem('relight_fp16cache', p) } catch (_) { /* private mode */ } }
    let stored = null
    try { stored = storage?.getItem('relight_fp16cache') } catch (_) { /* private mode */ }
    const explicit = p ?? stored                 // '1' | '0' | null
    if (explicit === '1') return true
    if (explicit === '0') return false
    return defaultOn                             // no explicit choice → adapter-driven default
}

// f16 pixel-batch override: ?f16batch=16|32 (or #f16batch=). null = auto (the
// pipeline picks 16 for padded_in>64 freq/SH bundles, 32 otherwise — see
// RelightPipelineFusedCoalesced._createPipelines). Exported for unit testing.
export function f16BatchRequested(search, hash) {
    const fromStr = (s) => {
        try { return new URLSearchParams(String(s || '').replace(/^[#?]/, '')).get('f16batch') }
        catch (_) { return null }
    }
    const v = fromStr(search) ?? fromStr(hash)
    return (v === '8' || v === '16' || v === '32') ? parseInt(v, 10) : null
}

export class RelightLocalInference {
    constructor() {
        this.pipeline = null
        // Inference is always the dual-resident fully-fused kernel (f16 + f32 co-resident,
        // see RelightPipelineFusedCoalesced). Precision is chosen PER FRAME:
        //   - final quality → always f32 (noise-free)
        //   - draft/interactive → f16 if dragF16 (default), else f32
        // dragF16 is the "f16 during dragging" UI checkbox. If shader-f16 is unavailable,
        // _hasF16=false forces f32 everywhere.
        // Defaults OFF so every frame (draft + final) is f32: the f16 draft path can leave
        // isolated speck/black pixels on some scenes that persist through the checkerboard
        // refine; f32 everywhere is slightly slower to drag but artifact-free.
        this.dragF16 = false
        // Set during initialize() when the browser compiles WebGPU but rejects an
        // optional shader (f16 kernel) — app.js shows it as a non-fatal banner.
        this.compatWarning = null
        // Which adapter to request. Starts at 'high-performance'; downgraded to
        // 'low-power' when that adapter cannot allocate device memory (seen on
        // dual-GPU Linux with the NVIDIA card as the non-display GPU: every
        // device-local vkAllocateMemory fails with OUT_OF_DEVICE_MEMORY despite
        // free VRAM). Sticky across device-loss recoveries.
        this._adapterPref = 'high-performance'
        this.pendingFrame = false
        this.queuedRequest = null
        this.fps = 0
        this.latency = 0

        this._onFrame = null
        this._onError = null
        // Optional UI sinks (set directly by the app): non-fatal warnings
        // (pipeline guards, recovery status) and cache-quality transitions
        // that happen WITHOUT a frame (end of a refine ladder emits no frame,
        // so frameData.quality alone would leave the UI stuck on 'refining').
        this.onWarning = null
        this.onQuality = null
        this._previewFilter = null   // composite preview: light id | 'none' | null (see previewComposite)
        this._ready = false
        this._metadata = null
        this._lastFrameTime = 0
        this._nextLightId = 1
        this._lights = []
        // Layers are first-class: name/visible/locked/gain apply to all member
        // lights (light.layer indexes this array). Max 10 = shader MAX_LAYERS.
        this._layers = [{ name: 'Layer 1', visible: true, locked: false, gain: 1 }]
        this._exposure = 1   // global composite exposure (1 = neutral)
        this._autoBudgetMs = AUTO_BUDGET_MS   // battery-aware (see setAutoBudget)
        this._hidden = false                  // hidden tab parks background work
        this._selectedLightId = null
        this._lightBufferMap = new Map()
        this._nextBufferIndex = 0
        this._freeBufferIndices = []  // reuse slots from removed lights (avoid VRAM leak)

        // Checkerboard/quarter state
        this._frameParity = 0
        this._checkerboardPrimed = false
        this._cycleFramesRendered = 0
        this.draftMode = 'checkerboard'

        // Progressive final ("refine ladder"): a 'final' request renders as a
        // sequence of quarter-parity chunks instead of one monolithic full-res
        // f32 frame, so a resumed drag preempts within ~1/4 of a frame's cost
        // instead of stalling for the whole frame. The end state is
        // pixel-identical to a monolithic full-res f32 final (the four quarter
        // parities cover every pixel with the same f32 kernel).
        this._refine = null              // { lightId, phases: [{parity, precision}] }
        this._dirtyLights = new Set()    // lights whose cache is draft-quality (not yet refined to f32)
        this._interactingUntil = 0       // perf.now() ts: pause background refine until then (set by each draft)

        // Auto draft-quality controller state (draftMode 'auto').
        // primed: the output buffer holds full coverage at the current rung's
        // resolution for lastLightId — required before sparse alternation
        // (rung/light switches and refine ladders invalidate it).
        this._auto = {
            rungIdx: 2,                                       // until calibration: 'quarter'
            ema: new Array(AUTO_RUNGS.length).fill(null),     // measured ms per rung (draft alternation frames)
            framesSinceSwitch: 0,
            primed: false,
            lastLightId: null,
            estFullMs: null,                                  // calibration: estimated full-res f16 draft cost
        }
    }

    // draftMode is a property WITH A SIDE EFFECT: any mode change invalidates
    // the sparse-frame priming state (manual AND auto), because the output
    // buffer's content layout may no longer match the new mode's frame
    // geometry. Without this, e.g. checkerboard (primed) → downscale ⅓ drafts
    // (output now ⅓-packed) → back to checkerboard would render SPARSE full-res
    // frames over ⅓-packed content, and the full-res cache copy would snapshot
    // that mismatched data.
    get draftMode() { return this._draftMode }
    set draftMode(v) {
        if (v === this._draftMode) return
        this._draftMode = v
        this._checkerboardPrimed = false
        if (this._auto) this._auto.primed = false
    }

    static isAvailable() {
        return !!navigator.gpu
    }

    /**
     * @param {string} sceneBaseUrl URL of the scene directory containing
     *   scene_webgpu.json and scene_webgpu.bin (no trailing slash required).
     */
    async initialize(sceneBaseUrl) {
        // While true, the device.lost handler must NOT start recovery: init-time
        // failures surface as a throw from _initGPU (via its OOM scope), and the
        // caller — first load or _attemptRecovery — owns the retry.
        this._initializing = true
        try {
            await this._initialize(sceneBaseUrl)
        } finally {
            this._initializing = false
        }
    }

    async _initialize(sceneBaseUrl) {
        this._sceneBaseUrl = sceneBaseUrl   // kept for device-loss recovery
        const base = sceneBaseUrl.replace(/\/$/, '')
        const metadataUrl = `${base}/scene_webgpu.json`
        const bundleUrl = `${base}/scene_webgpu.bin`

        // Fetch metadata and bundle
        const [metaResp, bundleResp] = await Promise.all([fetch(metadataUrl), fetch(bundleUrl)])
        if (!metaResp.ok) throw new Error(`Failed to load ${metadataUrl}: ${metaResp.status}`)
        if (!bundleResp.ok) throw new Error(`Failed to load ${bundleUrl}: ${bundleResp.status}`)
        this._bundleMetadata = await metaResp.json()
        const bundleBuffer = await bundleResp.arrayBuffer()
        this._bundleBytes = bundleBuffer.byteLength   // for the Health report (buffer released below)

        // Extract first_vertex_positions (fp16) for CPU-side position lookup.
        // .slice() COPIES the fvp bytes out of the bundle rather than keeping a
        // view: _fvp lives for the whole session, and a view would pin the entire
        // ~35 MB bundleBuffer in the JS heap long after its one-time GPU upload.
        // The copy is ~9 MB; the density grid already copies its slice and the
        // AOV/weight views are dropped after upload, so once the copy is made
        // bundleBuffer is unreferenced when _initialize returns and can be GC'd —
        // ~25 MB back per scene, the same system-memory pool that OOM-kills the
        // GPU process on UMA phones.
        const fvpOff = this._bundleMetadata.offsets.first_vertex_positions
        const fvpBytes = new Uint16Array(bundleBuffer, fvpOff[0], fvpOff[1] / 2).slice()
        const [H, W] = this._bundleMetadata.image_size
        this._fvp = { data: fvpBytes, H, W }

        // Density-grid validity for the free-mode clamp (null if the bundle has none).
        this._density = makeDensityGrid(bundleBuffer, this._bundleMetadata)

        // Albedo AOV (interleaved f16, channels 0–2) → display-ready sRGB RGBA8:
        // the hold-B "before relighting" base view.
        const aovOff = this._bundleMetadata.offsets.aovs
        const nCh = this._bundleMetadata.scene?.aov_channels ?? 7
        this._albedoRGBA = this._buildAlbedoRGBA(
            new Uint16Array(bundleBuffer, aovOff[0], aovOff[1] / 2), W, H, nCh)

        // Initialize WebGPU. If the high-performance adapter cannot allocate
        // device memory, retry once on the low-power adapter — a working slow
        // GPU beats a dead fast one. (Dual-GPU Linux case above.)
        try {
            await this._initGPU(bundleBuffer)
        } catch (e) {
            if (!e.gpuInitFailure || this._adapterPref !== 'high-performance') throw e
            console.warn(`[LocalInference] ${e.message} — retrying on the low-power adapter`)
            if (this.pipeline) { this.pipeline.dispose(); this.pipeline = null }
            try { if (this._device) this._device.destroy() } catch (_) { /* already lost */ }
            this._device = null
            this._adapterPref = 'low-power'
            await this._initGPU(bundleBuffer)
            this.compatWarning = (this.compatWarning ? this.compatWarning + ' Also: ' : '') +
                'The high-performance GPU failed to allocate memory — running on the ' +
                'secondary (low-power) GPU instead. Expect reduced performance.'
        }
        this._ready = true
    }

    // Adapter → device → pipeline → calibration. The whole device lifetime is
    // wrapped in an out-of-memory error scope: WebGPU allocation failures never
    // throw (they only emit uncaptured errors), so without the scope a machine
    // that cannot allocate VRAM "initializes" into a dead device and fails
    // frame-by-frame forever. Failures throw Error{gpuInitFailure: true} so the
    // caller can fall back to another adapter.
    async _initGPU(bundleBuffer) {
        const [H, W] = this._bundleMetadata.image_size
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: this._adapterPref })
        if (!adapter) throw new Error('No WebGPU adapter found')
        const ai = adapter.info || {}
        this._adapterInfo = ai   // calibration-persistence key (per scene+device)
        console.debug(`[LocalInference] adapter (${this._adapterPref}): ` +
            `vendor=${ai.vendor || '?'} architecture=${ai.architecture || '?'}`)
        // Capability snapshot for the in-app Health report (read-only — avoids a
        // second adapter request later; the full ADAPTER feature list isn't
        // otherwise retained, since the device only gets the features we request).
        this._caps = {
            features: [...adapter.features].sort(),
            limits: Object.fromEntries(['maxBufferSize', 'maxStorageBufferBindingSize',
                'maxComputeWorkgroupStorageSize', 'maxComputeInvocationsPerWorkgroup',
                'maxComputeWorkgroupsPerDimension', 'maxStorageBuffersPerShaderStage']
                .map(k => [k, adapter.limits[k]])),
        }

        // Capability guard: the largest single storage binding this scene needs is the
        // encoding cache (W*H*39 f32). If it exceeds the device's limit, fail with a
        // clear message instead of a cryptic createBuffer/bindGroup validation error.
        // (A high-resolution scene can need ~230 MiB > the 128 MiB spec default.)
        const maxBinding = adapter.limits.maxStorageBufferBindingSize
        // fp16 encoding cache: packed fp16 halves the cache's VRAM + read
        // bandwidth (sources are already fp16). Defaults OFF on every adapter (full
        // f32 cache); ?fp16cache=1/0 (or the Advanced-settings toggle) overrides.
        // Works with or without shader-f16 (pack/unpack are core WGSL). cacheBytes
        // below feeds BOTH the size guards and requiredLimits, so it is format-aware.
        const isMobileUA = typeof navigator !== 'undefined' && navigator.userAgentData?.mobile === true
        const fp16DefaultOn = false
        this._fp16Cache = (typeof location !== 'undefined')
            ? fp16CacheRequested(location.search, location.hash, (typeof localStorage !== 'undefined' ? localStorage : null), fp16DefaultOn)
            : fp16DefaultOn
        const fmt = this._fp16Cache ? 'fp16' : 'f32'   // shown in the messages so the mode is obvious
        // Encoding-cache size is scene-dependent: a 16-level grid packs 39 static dims
        // (32 hash + 7 AOV) = 230 MiB at 804×1920; the 19-level high-res grid packs 45
        // = 265 MiB, which exceeds the 256 MiB default maxBufferSize. Derive it from the
        // bundle so the limits requested below cover the buffer the pipeline allocates.
        const _hg = this._bundleMetadata.model?.hash_grid
        const _staticDims = _hg ? _hg.n_levels * _hg.n_features_per_level + (this._bundleMetadata.scene?.aov_channels ?? 7) : 39
        const _cacheSlotsPerPixel = this._fp16Cache ? (_staticDims + (_staticDims % 2)) / 2 : _staticDims  // fp16: 2 dims/u32
        const cacheBytes = W * H * _cacheSlotsPerPixel * 4
        if (cacheBytes > maxBinding) {
            const err = new Error(
                `Scene too large for this GPU: needs a ${(cacheBytes/1048576).toFixed(0)} MiB ${fmt} storage buffer ` +
                `but the device limit is ${(maxBinding/1048576).toFixed(0)} MiB. Try a lower-resolution scene.`)
            err.sceneTooLarge = true   // deterministic → app must not retry
            throw err
        }
        // Mobile/UMA gate: the limit check above passes on Adreno/Mali/Xclipse
        // (they advertise generous limits) but the allocation fails later under
        // memory pressure — so reject the largest scenes HERE, before creating
        // the device, into the same clean error path (see MOBILE_CACHE_LIMIT_BYTES).
        if (isMemoryConstrainedAdapter(ai, isMobileUA) && cacheBytes > MOBILE_CACHE_LIMIT_BYTES) {
            const err = new Error(
                `Scene too large for this mobile GPU (~${(cacheBytes/1048576).toFixed(0)} MiB ${fmt} cache) — ` +
                `try a lower-resolution scene${this._fp16Cache ? '' : ' (or enable fp16 cache in Advanced settings)'}.`)
            err.sceneTooLarge = true   // deterministic → app must not retry
            throw err
        }

        // Request shader-f16 when available — the dual-resident fused pipeline needs it
        // for the f16 kernel. If unavailable, the pipeline still works (f32 only).
        const hasF16 = adapter.features.has('shader-f16')
        // Request only the limits THIS SCENE needs, not the adapter maximum.
        // (A 4090 reports multi-GiB maxBufferSize; requesting it is pointless for
        // our ~60-240 MiB working set and exercised a Vulkan OOM path on at least
        // one Linux/NVIDIA machine — vkAllocateMemory VK_ERROR_OUT_OF_DEVICE_MEMORY
        // at the first full-res frame despite 24 GB of VRAM.)
        // Largest binding/buffer: the encoding cache (cacheBytes) or the composite
        // concat buffer (MAX_LIGHTS=10 × W*H*3 f32) — whichever is bigger.
        const concatBytes = 10 * W * H * 3 * 4
        const neededBytes = Math.max(cacheBytes, concatBytes)
        const device = await adapter.requestDevice({
            requiredFeatures: hasF16 ? ['shader-f16'] : [],
            requiredLimits: {
                maxStorageBufferBindingSize: Math.min(Math.max(neededBytes, 134217728), maxBinding),
                maxBufferSize: Math.min(Math.max(neededBytes, 268435456), adapter.limits.maxBufferSize),
                maxComputeWorkgroupStorageSize: Math.min(32768, adapter.limits.maxComputeWorkgroupStorageSize),
            },
        })

        // Surface a lost device (GPU reset, TDR, tab backgrounding, driver update)
        // as a clean error state instead of an infinite loop of failing frames,
        // then attempt ONE automatic recovery (fresh device + pipeline + caches).
        // 'destroyed' reason = our own dispose(), which is not an error.
        this._deviceLost = false
        device.lost.then((info) => {
            if (info.reason === 'destroyed') return
            this._ready = false
            this._deviceLost = true
            this._lastLoss = { reason: info.reason || 'unknown', message: info.message || '' }
            console.error(`[LocalInference] WebGPU device lost [${info.reason || 'unknown'}]:`, info.message)
            // During init, _initGPU's OOM scope surfaces the failure as a throw
            // and the caller owns the retry — recovery here would race it.
            if (!this._initializing) this._attemptRecovery(info.message, info.reason)
        })

        this._device = device
        this._hasF16 = hasF16
        // Catch allocation failures from everything below (pipeline buffers,
        // bundle upload, calibration dispatches) — see method comment.
        device.pushErrorScope('out-of-memory')
        if (!hasF16) {
            this.dragF16 = false  // no f16 support → f32 everywhere
            console.warn('[LocalInference] shader-f16 unavailable; using fused-f32 for all frames.')
        }

        // Single dual-resident fully-fused pipeline (f16 + f32 co-resident).
        this.pipeline = new RelightPipelineFusedCoalesced()
        this.pipeline.fp16Cache = this._fp16Cache   // packed-fp16 encoding cache
        // f16 pixel-batch override (?f16batch=16|32); null → pipeline auto-picks per bundle.
        this.pipeline.f16BatchOverride = (typeof location !== 'undefined')
            ? f16BatchRequested(location.search, location.hash) : null
        // Re-wired on every (re)init — recovery creates a fresh pipeline.
        this.pipeline.onWarning = (msg) => { if (this.onWarning) this.onWarning(msg) }
        this._syncCompositeTuning()   // exposure/gains survive recovery
        await this.pipeline.init(device, bundleBuffer, this._bundleMetadata)
        // The pipeline drops its f16 kernel if the browser's WGSL compiler rejects
        // it (e.g. Firefox's Naga vs constructs Chrome's Tint accepts). Mirror that
        // here so per-frame precision selection stays f32, and surface a warning
        // the app can show (compatWarning is read by app.js after initialize()).
        if (hasF16 && !this.pipeline.hasF16) {
            this._hasF16 = false
            this.dragF16 = false
            this.compatWarning = 'This browser’s WebGPU shader compiler rejected the fast f16 kernel — ' +
                'running in slower f32 mode. For full performance use Chrome or Edge.'
        }
        console.debug(`[LocalInference] fused dual-resident pipeline ready (shader-f16: ${this._hasF16})`)
        // Runtime f16 correctness self-test: on some devices the f16 pipeline is valid
        // (passes the workgroup-budget gate) yet renders black for large-input bundles.
        // Verify f16 against f32 here and disable it if broken BEFORE any frame — runs
        // every load (incl. restored calibration). May flip this._hasF16 / pipeline.hasF16.
        await this._selfTestF16()
        this._metadata = this._bundleMetadata
        await this._calibrateAuto()

        // Settle the OOM scope. popErrorScope rejects if the device was lost
        // mid-init — treat that the same as a captured OOM.
        let oom = null
        try { oom = await device.popErrorScope() } catch (_) {
            oom = { message: 'device lost before initialization completed' }
        }
        if (oom || this._deviceLost) {
            const err = new Error(`GPU failed during initialization on the ${this._adapterPref} ` +
                `adapter: ${oom ? oom.message : 'device lost'}`)
            err.gpuInitFailure = true
            throw err
        }
    }

    // One-shot calibration for the auto draft controller: time a single ⅓-res
    // full-coverage draft dispatch (~1/9 of a full frame, hidden in scene load;
    // one warmup first so PSO compilation isn't measured). Costs of all rungs
    // follow from AUTO_RATIO, giving the right starting rung per scene/device
    // without any manual tuning. Live drag measurements correct it afterwards
    // (clocks vary with power/thermals).
    // Per-(scene, device) calibration persistence: the probe result and the
    // last rung the controller settled on. A restored start skips the probe
    // dispatches entirely; a wrong guess self-heals because live drag
    // measurements keep correcting the rung.
    _calibKey() {
        const ai = this._adapterInfo || {}
        return `relight_calib_${this._sceneBaseUrl}|${ai.vendor || '?'}/${ai.architecture || '?'}`
    }

    _loadCalib() {
        try {
            const saved = JSON.parse(localStorage.getItem(this._calibKey()))
            if (!saved) return null
            if (saved.hasF16 !== this._hasF16) return null            // browser capability changed
            if (Date.now() - (saved.ts || 0) > 30 * 864e5) return null // stale (driver updates etc.)
            return saved
        } catch (_) {
            return null
        }
    }

    _saveCalib(patch) {
        try {
            const cur = this._loadCalib() || {}
            localStorage.setItem(this._calibKey(), JSON.stringify({
                ...cur, ...patch, hasF16: this._hasF16, ts: Date.now(),
            }))
        } catch (_) { /* private mode / quota */ }
    }

    async _calibrateAuto() {
        // Restored calibration: start on the historically right rung, no probe.
        const saved = this._loadCalib()
        if (saved && typeof saved.rungIdx === 'number' && typeof saved.estFullMs === 'number') {
            this._auto.estFullMs = saved.estFullMs
            this._auto.rungIdx = Math.min(AUTO_RUNGS.length - 1, Math.max(0, saved.rungIdx))
            if (saved.f16Slower) this.dragF16 = false   // measured fact, not a preference
            this._auto.calibRestored = true
            this._auto.primed = false
            this._checkerboardPrimed = false
            console.debug(`[LocalInference] auto-draft calibration restored ` +
                `(est. full ${Math.round(saved.estFullMs)}ms → rung '${AUTO_RUNGS[this._auto.rungIdx].name}')`)
            return
        }
        try {
            const W = this._metadata.image_size[1], H = this._metadata.image_size[0]
            const pMin = this._metadata.scene.positions_min, pMax = this._metadata.scene.positions_max
            const pos = [0, 1, 2].map(i => (pMin[i] + pMax[i]) / 2)
            const radius = 0.2 * Math.hypot(pMax[0] - pMin[0], pMax[1] - pMin[1], pMax[2] - pMin[2])
            const rw3 = Math.round(W / 3), rh3 = Math.round(H / 3)
            const timeOne = async (prec) => {
                this.pipeline.renderLight(pos, radius, rw3, rh3, 8, prec)   // warmup (PSO compile)
                await this._device.queue.onSubmittedWorkDone()
                const t0 = performance.now()
                this.pipeline.renderLight(pos, radius, rw3, rh3, 8, prec)
                await this._device.queue.onSubmittedWorkDone()
                return performance.now() - t0
            }
            // Time f32 always (its PSO is needed for 'final' frames anyway), and f16
            // when it would be the draft kernel — then let drafts use whichever is
            // actually faster HERE. "f16 is faster" is a Chrome/Tint/Metal fact, not
            // a WebGPU fact: Firefox's Naga currently runs this f16 kernel ~40%
            // SLOWER than f32, so honoring the toggle blindly would worsen every drag.
            // (1.15× guard so single-sample noise can't flip a near-tie.)
            const f32Ms = await timeOne('f32')
            let thirdMs = f32Ms
            if (this._framePrecision('draft') === 'f16') {
                const f16Ms = await timeOne('f16')
                if (f16Ms > f32Ms * 1.15) {
                    this.dragF16 = false
                    console.warn(`[LocalInference] f16 kernel is slower than f32 on this browser/GPU ` +
                        `(⅓ frame ${f16Ms.toFixed(1)}ms vs ${f32Ms.toFixed(1)}ms) — using f32 for drafts.`)
                } else {
                    thirdMs = f16Ms
                }
            }
            const estFull = thirdMs * 9
            this._auto.estFullMs = estFull
            let idx = AUTO_RUNGS.length - 1
            for (let i = 0; i < AUTO_RUNGS.length; i++) {
                if (estFull * AUTO_RATIO[i] + AUTO_OVERHEAD_MS < this._autoBudgetMs * 0.8) { idx = i; break }
            }
            this._auto.rungIdx = idx
            console.debug(`[LocalInference] auto-draft calibration: ⅓ frame ${thirdMs.toFixed(1)}ms → est. full ${estFull.toFixed(0)}ms → start rung '${AUTO_RUNGS[idx].name}'`)
            this._saveCalib({ estFullMs: estFull, rungIdx: idx, f16Slower: !this.dragF16 && this._hasF16 })
        } catch (e) {
            console.warn('[LocalInference] auto-draft calibration failed; starting at quarter:', e.message)
            this._auto.rungIdx = 2
        }
        // Calibration leaves the output buffer ⅓-packed — make sure no stale
        // priming state survives (matters on re-init via device-loss recovery).
        this._auto.primed = false
        this._checkerboardPrimed = false
    }

    // Probe light params for the f16 self-test: place the light on a REAL surface
    // point so it reliably illuminates geometry (scene-center can sit in empty
    // space → an unlit probe → an inconclusive, useless test). Sample the fvp
    // height-field on a coarse grid, keep finite in-bbox samples, and take the
    // componentwise median (robust to background/straggler vertices). Falls back
    // to the scene-bbox center if fvp is missing or yields too few samples.
    _probeLightParams() {
        const md = this._bundleMetadata
        const pMin = md.scene.positions_min, pMax = md.scene.positions_max
        const diag = Math.hypot(pMax[0] - pMin[0], pMax[1] - pMin[1], pMax[2] - pMin[2])
        let pos = [0, 1, 2].map(i => (pMin[i] + pMax[i]) / 2)
        if (this._fvp) {
            const { data, H, W } = this._fvp
            const xs = [], ys = [], zs = []
            const step = Math.max(1, Math.floor(Math.min(H, W) / 32))
            const slack = diag + 1e-6   // tolerate fvp fp16 rounding past the exact bbox
            for (let row = 0; row < H; row += step) {
                for (let col = 0; col < W; col += step) {
                    const idx = (row * W + col) * 3
                    const x = this._fp16ToFloat(data[idx])
                    const y = this._fp16ToFloat(data[idx + 1])
                    const z = this._fp16ToFloat(data[idx + 2])
                    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue
                    // Reject background/cleared vertices well outside the scene bbox.
                    if (x < pMin[0] - slack || x > pMax[0] + slack ||
                        y < pMin[1] - slack || y > pMax[1] + slack ||
                        z < pMin[2] - slack || z > pMax[2] + slack) continue
                    xs.push(x); ys.push(y); zs.push(z)
                }
            }
            if (xs.length >= 16) {
                const med = a => { a.sort((p, q) => p - q); return a[a.length >> 1] }
                pos = [med(xs), med(ys), med(zs)]
            }
        }
        return { pos, radius: 0.15 * diag }
    }

    // Runtime f16 correctness self-test. Renders one
    // tiny ⅓-res probe frame in f32 (reference) and f16 (under test) with the SAME
    // light params and compares: if f16 is ~black / non-finite where f32 is lit,
    // disable f16. The classifier (evaluateF16Probe) is conservative — it needs a
    // genuinely-lit reference and a MAJORITY of lit pixels black/NaN in f16, so a
    // healthy device (f16≈f32) never falls back. Never throws into scene load.
    async _selfTestF16() {
        if (!this._hasF16 || !this.pipeline?.hasF16) return
        try {
            const md = this._bundleMetadata
            const W = md.image_size[1], H = md.image_size[0]
            const rw = Math.max(8, Math.round(W / 3)), rh = Math.max(8, Math.round(H / 3))
            const { pos, radius } = this._probeLightParams()
            // Same light params for both kernels; f32 is the known-correct reference.
            const f32 = await this.pipeline.probeReadback(pos, radius, rw, rh, 'f32')
            const f16 = await this.pipeline.probeReadback(pos, radius, rw, rh, 'f16')
            const v = evaluateF16Probe(f32, f16)
            // Full breakdown to the console (zero-vs-NaN split + sample pixels).
            const pct = x => `${(x * 100).toFixed(0)}%`
            const samples = (v.samples || []).map(s =>
                `f32=${s.l32.toExponential(2)}→f16=${Number.isFinite(s.l16) ? s.l16.toExponential(2) : String(s.l16)}`).join('  ')
            console.debug(`[LocalInference] f16 self-test: conclusive=${v.conclusive} broken=${v.broken} ` +
                `lit=${v.lit} bad=${pct(v.badFrac)} (zero=${pct(v.zeroFrac)} NaN=${pct(v.nanFrac)}) ` +
                `f16max=${(v.f16MaxOnLit ?? 0).toExponential(2)} refMax=${(v.maxL ?? 0).toExponential(2)}  ${samples}`)
            // Concise breakdown, appended to pipeline.f16Diag.
            const detail = v.conclusive
                ? `zero ${pct(v.zeroFrac)} / NaN ${pct(v.nanFrac)}, f16max ${(v.f16MaxOnLit ?? 0).toExponential(1)}`
                : `unlit (refMax ${(v.maxL ?? 0).toExponential(1)})`
            if (v.broken) {
                this._disableF16(`f16 black/NaN on ${pct(v.badFrac)} of ${v.lit} lit probe px (${detail})`,
                    `${detail}, ${v.lit} lit`)
            } else if (!v.conclusive) {
                // Couldn't light the probe → can't verify f16. Leave it ON (don't
                // penalize healthy devices) but record the unverified state.
                this._f16SelfTest = 'inconclusive'
                this._appendF16Diag(`self-test INCONCLUSIVE (${detail}) — f16 ON, unverified`)
            } else {
                this._f16SelfTest = 'ok'
                this._appendF16Diag(`self-test OK (${detail})`)
            }
        } catch (e) {
            // A self-test failure must never break scene load — keep whatever
            // precision survived (the pipeline is still usable on f32 at minimum).
            console.warn('[LocalInference] f16 self-test errored; leaving f16 as-is:', e.message)
        }
    }

    _appendF16Diag(s) {
        if (this.pipeline) {
            this.pipeline.f16Diag = (this.pipeline.f16Diag ? this.pipeline.f16Diag + ' | ' : '') + s
        }
    }

    // Disable the f16 path everywhere (drafts AND the refine ladder) and fall back
    // to f32 — correct but slower. Mirrors the same hasF16 propagation the existing
    // workgroup-budget gate uses (pipeline.hasF16=false → _kernel('f16') returns the
    // f32 kernel; this._hasF16=false → _framePrecision / _buildRefinePhases avoid f16).
    _disableF16(reason, toastDetail) {
        this._hasF16 = false
        this.dragF16 = false
        this._f16SelfTest = 'broken'
        if (this.pipeline) {
            this.pipeline.hasF16 = false
            this.pipeline.f16FallbackError = reason
        }
        // Record the zero-vs-NaN breakdown in the diagnostic summary.
        this._appendF16Diag(`self-test: f16 BROKEN${toastDetail ? ` [${toastDetail}]` : ''} → f32 fallback`)
        console.warn(`[LocalInference] f16 self-test failed (${reason}) → using f32 for all frames (correct but slower).`)
    }

    // Precision for a frame: 'final' quality is always f32 (noise-free); draft uses
    // f16 when the drag-f16 toggle is on (and the device supports it), else f32.
    _framePrecision(quality) {
        if (quality === 'final') return 'f32'
        return (this.dragF16 && this._hasF16) ? 'f16' : 'f32'
    }

    isReady() {
        return this._ready
    }

    attachFrameHandler(onFrame, onError) {
        this._onFrame = onFrame
        this._onError = onError
    }

    getDevice() { return this._device }

    // Read-only device / capability / footprint / calibration snapshot for the
    // in-app Health dialog — surfaces what is already known, with NO second
    // adapter/device or extra dispatch. Safe to call any time a scene is loaded.
    healthReport() {
        const ai = this._adapterInfo || {}
        const md = this._bundleMetadata
        const H = md?.image_size?.[0] || 0, W = md?.image_size?.[1] || 0
        let calibration = null
        try { calibration = JSON.parse(localStorage.getItem(this._calibKey())) } catch (_) { /* private mode */ }
        return {
            ready: this.isReady?.() ?? !!this._ready,
            adapterPref: this._adapterPref,
            adapter: {
                vendor: ai.vendor || '?', architecture: ai.architecture || '?',
                device: ai.device || '?', description: ai.description || '?',
            },
            shaderF16: !!this._hasF16,
            fp16Cache: !!this._fp16Cache,
            features: this._caps?.features || [],
            limits: this._caps?.limits || {},
            footprint: (W && H) ? {
                width: W, height: H, megapixels: +((W * H) / 1e6).toFixed(2),
                // Format-aware: fp16-cache halves the encoding cache. Per-pixel slot count
                // is scene-dependent (16-level grid: 39 f32 / 20 u32; 19-level: 45 / 23).
                encodingCacheMiB: +((W * H * (this._fp16Cache ? (this.pipeline?._cacheU32PerPixel ?? 20) : (this.pipeline?._cacheStaticDims ?? 39)) * 4) / 1048576).toFixed(1),
                cacheFormat: this._fp16Cache ? 'fp16' : 'f32',
                concatBufferMiB: +((10 * W * H * 3 * 4) / 1048576).toFixed(1),
                bundleMiB: this._bundleBytes ? +(this._bundleBytes / 1048576).toFixed(1) : null,
            } : null,
            calibration,                          // {estFullMs, rungIdx, f16Slower, hasF16, ts} | null
            calibKey: this._calibKey(),
            autoRung: this.autoRungName,
            latencyMs: this.latency,
            recoveryAttempts: this._recoveryAttempts || 0,
            lastLoss: this._lastLoss || null,     // {reason, message} | null
            compatWarning: this.compatWarning || null,
        }
    }

    /**
     * Enable the GPU-present path: composite writes straight to the canvas (no
     * per-frame GPU→CPU readback / putImageData). Pass the already-configured
     * GPUCanvasContext + format (from RelightCanvas.configureWebGPU using getDevice()).
     * Falls back silently to the readback path if the pipeline can't set it up.
     */
    async enablePresent(canvasContext, canvasFormat, hdr = false) {
        if (!this.pipeline) return false
        const ok = await this.pipeline.enablePresent(canvasContext, canvasFormat, hdr)
        this._presentEnabled = ok
        this.presentHDR = ok && hdr
        // Kept so device-loss recovery can reconfigure the same canvas context
        // against the replacement device and rebuild the present pipeline.
        this._presentCtx = canvasContext
        this._presentFormat = canvasFormat
        this._presentHDR = hdr
        return ok
    }

    // One-shot automatic recovery from an unexpected device loss: recreate the
    // device + pipeline (initialize re-runs everything including calibration;
    // the light list and buffer-slot map survive on the JS side), re-enable the
    // present path on the same canvas context, and re-render all lights into
    // fresh caches. Capped at 2 attempts per session so a hard driver fault
    // degrades to a clear error instead of a loss/recover loop.
    async _attemptRecovery(lossMessage, lossReason) {
        this._recoveryAttempts = (this._recoveryAttempts || 0) + 1
        // Surface BOTH the reason and the browser's message on-screen — the
        // message often names the cause (OOM, AHardwareBuffer failure, TDR).
        const lossInfo = `[${lossReason || 'unknown'}] ${lossMessage || 'no detail'}`
        if (this._recovering || this._recoveryAttempts > 2 || !this._sceneBaseUrl) {
            if (this._onError) this._onError(`GPU device lost ${lossInfo}. Reload to recover.`)
            return
        }
        this._recovering = true
        if (this._onError) this._onError('GPU device lost — attempting automatic recovery…')
        try {
            this.pendingFrame = false
            this.queuedRequest = null
            this._refine = null
            if (this.pipeline) { this.pipeline.dispose(); this.pipeline = null }
            // Explicitly release the lost device: Dawn frees its allocations on
            // destroy(), not on GC — without this each recovery re-uploads
            // everything while the dead device may still hold its memory.
            try { if (this._device) this._device.destroy() } catch (_) { /* already lost */ }
            this._device = null
            // A second loss on the high-performance adapter means it is not
            // recoverable here (e.g. the broken dual-GPU cross-adapter path) —
            // move to the low-power adapter instead of dying the same way again.
            if (this._recoveryAttempts >= 2 && this._adapterPref === 'high-performance') {
                this._adapterPref = 'low-power'
                console.warn('[LocalInference] repeated device loss on the high-performance ' +
                    'adapter — switching to the low-power adapter.')
            }
            await this.initialize(this._sceneBaseUrl)
            if (this._presentCtx && this._presentFormat) {
                const cfg = { device: this._device, format: this._presentFormat, alphaMode: 'opaque' }
                if (this._presentHDR) cfg.toneMapping = { mode: 'extended' }
                this._presentCtx.configure(cfg)
                this._presentEnabled = await this.pipeline.enablePresent(this._presentCtx, this._presentFormat, this._presentHDR)
                this.presentHDR = this._presentEnabled && this._presentHDR
            }
            await this._renderAllLightsAndComposite()
            console.warn(`[LocalInference] recovered from device loss (attempt ${this._recoveryAttempts})`)
            if (this.onWarning) this.onWarning('Recovered from GPU device loss — caches rebuilt')
        } catch (e) {
            console.error('[LocalInference] device-loss recovery failed:', e)
            if (this._onError) this._onError(`GPU device lost ${lossInfo}; recovery failed (${e.message}). Reload the page.`)
        } finally {
            this._recovering = false
        }
    }

    detachHandlers() {
        this._onFrame = null
        this._onError = null
    }

    /** Live-update the clamp validity threshold (Wall-threshold slider). */
    setDensityThreshold(threshold) {
        if (this._density) this._density.threshold = threshold
    }

    _resolvePosition(pixel) {
        if (!this._fvp) return [0, 0, 0]
        const [px, py] = pixel
        const { data, H, W } = this._fvp
        const col = Math.min(Math.max(Math.round(px), 0), W - 1)
        const row = Math.min(Math.max(Math.round(py), 0), H - 1)
        const idx = (row * W + col) * 3
        const x = this._fp16ToFloat(data[idx])
        const y = this._fp16ToFloat(data[idx + 1])
        const z = this._fp16ToFloat(data[idx + 2])
        return [x, y, z]
    }

    _resolvePositionAtDepth(pixel, depth) {
        if (!this._camera) return this._resolvePosition(pixel)
        const [px, py] = pixel
        const cam = this._camera
        const dx = (px - cam.cx) / cam.fx
        const dy = (py - cam.cy) / cam.fy
        // ray = forward + dx * right - dy * up
        const rx = cam.forward[0] + dx * cam.right[0] - dy * cam.up[0]
        const ry = cam.forward[1] + dx * cam.right[1] - dy * cam.up[1]
        const rz = cam.forward[2] + dx * cam.right[2] - dy * cam.up[2]
        const len = Math.sqrt(rx * rx + ry * ry + rz * rz)
        return [
            cam.origin[0] + depth * rx / len,
            cam.origin[1] + depth * ry / len,
            cam.origin[2] + depth * rz / len
        ]
    }

    /** Surface point at a pixel with the first-hit DEPTH averaged over a (2r+1)²
     * window, then reconstructed on the center pixel's ray. Smooths the flickery
     * depth from semi-transparent fog (e.g. a fog-heavy scene), where neighbouring pixels' first
     * hit jumps between fog and surface. Background samples (all-zero fvp) are skipped;
     * falls back to the exact per-pixel resolve when the window has no valid depth. */
    _resolvePositionSmooth(pixel, r = 1) {
        if (!this._fvp || !this._camera) return this._resolvePosition(pixel)
        const [px, py] = pixel
        const { data, H, W } = this._fvp
        const cam = this._camera
        let sum = 0, n = 0
        for (let dy = -r; dy <= r; dy++) {
            for (let dx = -r; dx <= r; dx++) {
                const col = Math.min(Math.max(Math.round(px) + dx, 0), W - 1)
                const row = Math.min(Math.max(Math.round(py) + dy, 0), H - 1)
                const idx = (row * W + col) * 3
                const x = this._fp16ToFloat(data[idx]), y = this._fp16ToFloat(data[idx + 1]), z = this._fp16ToFloat(data[idx + 2])
                if (x === 0 && y === 0 && z === 0) continue   // background / no hit
                const d = (x - cam.origin[0]) * cam.forward[0] + (y - cam.origin[1]) * cam.forward[1] + (z - cam.origin[2]) * cam.forward[2]
                if (d > 0) { sum += d; n++ }
            }
        }
        return n > 0 ? this._resolvePositionAtDepth(pixel, sum / n) : this._resolvePosition(pixel)
    }

    /** Unit camera-ray direction for a pixel (position = depth * unit_ray_dir).
     * Used by the slide-along-boundary depth clamp. */
    _rayUnit(pixel) {
        if (!this._camera) return [0, 0, 1]
        const [px, py] = pixel
        const cam = this._camera
        const dx = (px - cam.cx) / cam.fx
        const dy = (py - cam.cy) / cam.fy
        const rx = cam.forward[0] + dx * cam.right[0] - dy * cam.up[0]
        const ry = cam.forward[1] + dx * cam.right[1] - dy * cam.up[1]
        const rz = cam.forward[2] + dx * cam.right[2] - dy * cam.up[2]
        const len = Math.sqrt(rx * rx + ry * ry + rz * rz) || 1
        return [rx / len, ry / len, rz / len]
    }

    _fp16ToFloat(h) {
        const sign = (h >> 15) & 1
        const exp = (h >> 10) & 0x1f
        const mant = h & 0x3ff
        if (exp === 0) {
            return (sign ? -1 : 1) * (mant / 1024) * Math.pow(2, -14)
        } else if (exp === 31) {
            return mant ? NaN : (sign ? -Infinity : Infinity)
        }
        return (sign ? -1 : 1) * Math.pow(2, exp - 15) * (1 + mant / 1024)
    }

    _getSelectedDepth() {
        const light = this._lights.find(l => l.id === this._selectedLightId)
        return light ? (light.depth ?? -1) : -1
    }

    async _renderFrame(position, radius, color, renderWidth, renderHeight, frameParity, precision = 'f16', lightId = this._selectedLightId, tag = null) {
        const startTime = performance.now()

        // Per-light orientation: apply before renderLight so background refines for
        // other lights don't inherit the globally-last-set gizmo orientation.
        if (this.pipeline._nFrameDims >= 11) {
            const l = this._lights.find(x => x.id === lightId)
            if (l?.orientation) this.pipeline.setQuadLight(l.orientation)
        }

        const cacheIndex = this._lightBufferMap.get(lightId) ?? null

        // Cache-quality bookkeeping: a light's cache may transiently hold draft
        // (f16 / partial / downscaled) data — tracked in _dirtyLights and refined
        // back to full-res f32 by the refine ladder (on 'final', or in the
        // background once the queue is idle for non-selected lights).

        // Visible lights to composite. The active light's freshly-cached result is
        // included via cacheIndex (renderCacheComposite caches then composites in
        // one encoder, so the new radiance is what gets composited).
        const visibleLights = this._lights
            .filter(l => this._effectiveVisible(l) && this._lightBufferMap.has(l.id))
            .map(l => this._compositeEntry(l))

        // Inference may render at reduced resolution (downscale draft mode), but the
        // light caches are upsampled to full-res by the cache step, and compositing
        // and the displayed frame are ALWAYS native resolution.
        const fullW = this._metadata.image_size[1]
        const fullH = this._metadata.image_size[0]

        if (this._presentEnabled) {
            // GPU-present path: inference → cache → composite → blit to canvas, NO readback.
            // Composite runs even with zero visible lights (presents black) so the
            // canvas never freezes on a stale frame.
            this.pipeline.renderLight(position, radius, renderWidth, renderHeight, frameParity, precision)
            if (cacheIndex != null) this.pipeline.cacheLightResult(cacheIndex, renderWidth, renderHeight)
            this.pipeline.compositeAndPresent(visibleLights, fullW, fullH)
            // Wait for GPU completion so fps/latency timing and frame pacing are real.
            await this.pipeline.device.queue.onSubmittedWorkDone()
            const renderTimeMs = performance.now() - startTime
            return { presented: true, width: fullW, height: fullH, renderTimeMs, tag }
        }

        let rgba
        if (visibleLights.length > 0) {
            // Readback path: inference → cache → composite → readback in ONE submit.
            rgba = await this.pipeline.renderCacheComposite(
                position, radius, renderWidth, renderHeight, frameParity, cacheIndex, visibleLights, precision)
        } else {
            // No visible lights: still run+cache inference so a later recomposite works.
            this.pipeline.renderLight(position, radius, renderWidth, renderHeight, frameParity, precision)
            if (cacheIndex != null) this.pipeline.cacheLightResult(cacheIndex, renderWidth, renderHeight)
            rgba = new Uint8Array(fullW * fullH * 4)
        }

        const renderTimeMs = performance.now() - startTime
        return { rgba, width: fullW, height: fullH, renderTimeMs, tag }
    }

    _handleFrame(data) {
        // REENTRANCY: pendingFrame stays TRUE until after the onFrame handler
        // has run. The app drains its queued drag position inside onFrame and
        // calls emitRender synchronously — with pendingFrame already cleared,
        // that render would dispatch IMMEDIATELY while the refine/cycle
        // continuation below dispatches ANOTHER frame: two interleaved frame
        // state machines writing the output buffer at different resolutions.
        // Keeping the flag set forces such renders onto the queuedRequest path,
        // which then cleanly preempts the ladder right below.
        const now = performance.now()
        if (this._lastFrameTime) {
            this.fps = 1000 / (now - this._lastFrameTime)
        }
        this._lastFrameTime = now
        this.latency = data.renderTimeMs || 0
        if (data.tag) this._autoUpdate(data.tag, data.renderTimeMs || 0)

        const frameData = {
            // GPU-present frames already painted the canvas (presented:true, no pixels);
            // readback frames carry RGBA bytes for the 2D-canvas path.
            img: data.presented ? null : data.rgba,
            presented: !!data.presented,
            mime: 'image/raw_rgba',
            width: data.width,
            height: data.height,
            lights: this._lights.map(l => ({ ...l })),
            selected: this._selectedLightId,
            layers: this._layers.map(L => ({ ...L })),
            depth: this._getSelectedDepth(),
            tag: data.tag || null,
            quality: this._qualityState(),
        }

        try {
            if (this._onFrame) this._onFrame(frameData)
        } catch (e) {
            console.error('[LocalInference] onFrame handler threw:', e)
        }
        this.pendingFrame = false

        // If there's a queued request (new position), process it immediately.
        // This PREEMPTS an in-progress refine ladder at a chunk boundary — the
        // light stays in _dirtyLights and is refined again on the next settle.
        if (this.queuedRequest) {
            this._refine = null
            this._drainQueue()
            return
        }

        // Hidden tab: park BACKGROUND work (ladder continuation, cycle
        // completion, idle refinement) — saves power and shrinks background
        // device-loss exposure. State stays intact; setHidden(false) resumes.
        // Input-queued requests above still drain (correctness over thrift).
        if (this._hidden) return

        // Continue an in-progress refine ladder
        if (this._refine) {
            if (this._refine.phases.length > 0) {
                this._continueRefine()
                return
            }
            // Ladder complete: this light's cache is now full-res f32.
            const light = this._lights.find(l => l.id === this._refine.lightId)
            if (light) light._downscaled = false
            this._dirtyLights.delete(this._refine.lightId)
            this._refine = null
            if (this._refineNextDirty()) return
            this._notifyQuality()   // ladder done, nothing dirty: no further frame will say so
            return
        }

        // Otherwise, if cycle is incomplete, continue rendering remaining phases
        if (this._needsCycleCompletion()) {
            this._continueRenderCycle()
            return
        }

        // Still actively interacting (a draft landed within the last REFINE_PAUSE_MS):
        // don't start a slow full-res background refine that would block the next draft.
        // It resumes automatically once interaction goes quiet.
        if (performance.now() < this._interactingUntil) { this._notifyQuality(); return }

        // Idle: refine any non-selected dirty light in the background (e.g. a
        // light whose settle was cancelled by grabbing another light).
        if (!this._refineNextDirty()) this._notifyQuality()
    }

    // 'refining' = ladder running; 'draft' = some cache not yet full-res f32;
    // 'final' = what's on screen is the converged full-quality composite.
    _qualityState() {
        if (this._refine) return 'refining'
        return this._dirtyLights.size > 0 ? 'draft' : 'final'
    }

    _notifyQuality() {
        if (this.onQuality) this.onQuality(this._qualityState())
    }

    // === Auto draft-quality controller (draftMode 'auto') ===

    // Frame config for the current rung: render dims, parity (with priming),
    // and a tag the controller uses to attribute the measured frame time.
    // Priming: the first sparse frame after a rung/light switch (or after a
    // refine ladder rewrote the output buffer) renders FULL coverage at the
    // rung's resolution so alternation never blends into stale data.
    _autoDraftConfig(lightId, light) {
        const a = this._auto
        const rung = AUTO_RUNGS[a.rungIdx]
        const fullW = this._metadata.image_size[1]
        const fullH = this._metadata.image_size[0]
        const rw = rung.scale === 1 ? fullW : Math.round(fullW / 3)
        const rh = rung.scale === 1 ? fullH : Math.round(fullH / 3)
        if (rung.scale !== 1) this.pipeline.downscaleFilter = 'box'
        light._downscaled = rung.scale !== 1
        let parity
        if (rung.sparse === 'none') {
            parity = 8
        } else if (!a.primed || a.lastLightId !== lightId) {
            parity = 8
            a.primed = true
            this._frameParity = 0
        } else if (rung.sparse === 'checkerboard') {
            parity = this._frameParity
            this._frameParity = 1 - this._frameParity
        } else {
            parity = 4 + this._frameParity
            this._frameParity = (this._frameParity + 1) % 4
        }
        a.lastLightId = lightId
        return { rw, rh, parity, tag: { rungIdx: a.rungIdx, parity, prime: parity === 8 && rung.sparse !== 'none' } }
    }

    // Feed a measured draft frame time into the controller and step the rung.
    // Hysteresis: immediate step-down on a badly blown frame; otherwise EMA-
    // based decisions with a minimum dwell, and a wider margin (and longer
    // dwell) for stepping UP so the rung doesn't ping-pong.
    _autoUpdate(tag, ms) {
        const a = this._auto
        if (this.draftMode !== 'auto' || tag.rungIdx !== a.rungIdx) return
        a.framesSinceSwitch++
        if (tag.prime) return   // full-coverage prime ≠ alternation cost
        const i = tag.rungIdx
        a.ema[i] = a.ema[i] == null ? ms : a.ema[i] * 0.7 + ms * 0.3
        const worst = AUTO_RUNGS.length - 1
        if (ms > this._autoBudgetMs * 1.6 && i < worst) return this._autoSwitch(i + 1)
        if (a.framesSinceSwitch < 4) return
        if (a.ema[i] > this._autoBudgetMs * 1.05 && i < worst) return this._autoSwitch(i + 1)
        if (i > 0 && a.framesSinceSwitch >= 8) {
            const inferMs = Math.max(a.ema[i] - AUTO_OVERHEAD_MS, 0.1)
            const est = inferMs * (AUTO_RATIO[i - 1] / AUTO_RATIO[i]) + AUTO_OVERHEAD_MS
            if (est < this._autoBudgetMs * 0.7) this._autoSwitch(i - 1)
        }
    }

    _autoSwitch(idx) {
        const a = this._auto
        a.rungIdx = idx
        a.framesSinceSwitch = 0
        a.primed = false
        console.debug(`[LocalInference] auto-draft → '${AUTO_RUNGS[idx].name}'`)
        // Remember the rung the controller settled on → next session starts here.
        this._saveCalib({ rungIdx: idx })
    }

    get autoRungName() { return this.draftMode === 'auto' ? AUTO_RUNGS[this._auto.rungIdx].name : null }

    // === Progressive final (refine ladder) ===

    // Phase plan: when the light was last drafted at reduced resolution (and
    // f16 is available), de-blur quickly with four f16 quarter-parity chunks
    // first; then four f32 quarter-parity chunks make every pixel final-f32.
    _buildRefinePhases(light) {
        const phases = []
        if (this._hasF16 && light._downscaled) {
            for (const p of [4, 5, 6, 7]) phases.push({ parity: p, precision: 'f16' })
        }
        for (const p of [4, 5, 6, 7]) phases.push({ parity: p, precision: 'f32' })
        return phases
    }

    // Begin a refine ladder for a light. Returns false if the light can't be
    // refined (caller falls back to a monolithic final frame).
    _startRefine(lightId) {
        const light = this._lights.find(l => l.id === lightId)
        const cacheIndex = this._lightBufferMap.get(lightId)
        if (!light || cacheIndex == null) return false
        // Sparse chunks only write their parity's pixels — seed the output
        // buffer with this light's current cache so the rest is valid data.
        // (getLightBuffer ensures the buffer exists — a queued add-light final
        // can reach here before the light has ever been cached.)
        this.pipeline.getLightBuffer(cacheIndex)
        this.pipeline.seedOutputFromCache(cacheIndex)
        // The ladder rewrites the output buffer at full res → the auto draft
        // controller must re-prime before its next sparse alternation.
        this._auto.primed = false
        this._refine = { lightId, phases: this._buildRefinePhases(light) }
        this._continueRefine()
        return true
    }

    _continueRefine() {
        const r = this._refine
        const light = this._lights.find(l => l.id === r.lightId)
        if (!light) { this._refine = null; return }
        const phase = r.phases.shift()
        const renderWidth = this._metadata.image_size[1]
        const renderHeight = this._metadata.image_size[0]
        this.pendingFrame = true
        this._renderFrame(
            light.position || [0, 0, 0],
            light.radius,
            light.color,
            renderWidth, renderHeight, phase.parity, phase.precision, r.lightId
        ).then(data => this._handleFrame(data))
         .catch(err => {
             this.pendingFrame = false
             this._refine = null
             if (this._onError) this._onError(err.message)
             this._drainQueue()
         })
    }

    // Refine the next dirty NON-selected light (the selected light only refines
    // on an explicit 'final' so drag pauses stay cheap). Returns true if a
    // ladder was started.
    _refineNextDirty() {
        for (const id of this._dirtyLights) {
            if (id === this._selectedLightId) continue
            if (this._lights.some(l => l.id === id) && this._lightBufferMap.has(id)) {
                if (this._startRefine(id)) return true
            }
            this._dirtyLights.delete(id)  // stale entry (light removed)
        }
        return false
    }

    emitRender(payload) {
        if (!this._ready || !this.pipeline) {
            // throttled: during device loss/recovery every mousemove lands here
            if (!this._notReadyLogTs || performance.now() - this._notReadyLogTs > 2000) {
                this._notReadyLogTs = performance.now()
                console.log('[LocalInference] emitRender: not ready', { ready: this._ready, pipeline: !!this.pipeline })
            }
            return
        }

        // Any DRAFT render means interaction is in progress (drag / slider /
        // depth / rotate). Abort the in-progress refine ladder immediately and pause
        // background refinement for a short window, so slow full-res refine phases
        // (~1 s each at high res) never block the next draft. A FINAL (settle, =
        // interaction went quiet) lets refinement resume. Composite-only edits
        // (color / intensity) go through emitColorUpdate, never here.
        if ((payload.quality || 'draft') === 'draft') {
            this._refine = null
            this._interactingUntil = performance.now() + REFINE_PAUSE_MS
        }

        if (this.pendingFrame) {
            this.queuedRequest = payload
            return
        }

        const lightId = payload.light_id ?? this._selectedLightId
        const light = this._lights.find(l => l.id === lightId)
        if (!light) return
        this._selectedLightId = lightId

        // Locked light: position/depth/radius/color are frozen. Strip the mutating
        // fields but still render — re-render paths (resize, settle, f16 toggle,
        // drained queuedRequests) come through here passing current values, and
        // enforcing at this single choke point covers every caller.
        if (this._effectiveLocked(light)) {
            payload = { ...payload, pixel: null, depth: null, radius: null, color: null, position: null }
        }

        if (payload.position) {
            // Explicit world position: AUTHORITATIVE — skip pixel resolution entirely.
            // pixel/depth become advisory (may be null). The renderer reads
            // light.position in EVERY mode, so the image is correct regardless of mode —
            // the pixel/depth fields are input bookkeeping.
            light.position_mode = 'free'
            light.position = payload.position
            light.clamped = false
            if ('pixel' in payload) light.pixel = payload.pixel   // advisory; may be null
            if ('depth' in payload) light.depth = payload.depth   // advisory
        } else if (payload.pixel) {
            // Pixel mode (2D placement): position is DERIVED from pixel/depth. A 2D click is
            // a clean overwrite of any prior free state (mode → pixel, position recomputed).
            light.position_mode = 'pixel'
            light.pixel = payload.pixel
            if (payload.depth != null) {
                // Free-depth mode: continuity slide-along-boundary clamp. Clamp into the
                // valid interval the light CURRENTLY occupies (anchor = its previous
                // position reprojected onto this ray), so it slides along a curved
                // boundary and stops at that interval's edge instead of teleporting across
                // a void. If the light slid off the end of its pocket -> freeze. clamped /
                // clampedInner flag hitting the far / near boundary so the UI blocks further
                // outward / inward scroll respectively (symmetric wall guard).
                light.clamped = false
                light.clampedInner = false
                let d = payload.depth
                let frozen = false
                if (this._density) {
                    const ru = this._rayUnit(payload.pixel)
                    const org = this._camera ? this._camera.origin : [0, 0, 0]
                    // prevDepth = distance FROM THE CAMERA along the ray (matches payload.depth
                    // and _resolvePositionAtDepth), i.e. project the camera→light vector onto ru.
                    const prevDepth = light.position
                        ? (light.position[0] - org[0]) * ru[0] + (light.position[1] - org[1]) * ru[1] + (light.position[2] - org[2]) * ru[2]
                        : null
                    const [clamped, interval] = clampValidDepth(
                        this._density, ru, payload.depth, prevDepth, light._clampInterval || null, org)
                    if (clamped == null) {
                        light.clamped = true
                        frozen = !!light.position
                    } else {
                        // Radius standoff: the light is a SPHERE, so stopping its centre at the
                        // density boundary buries half of it in the wall. Hold the centre one
                        // radius short of the far edge so the sphere just touches the wall.
                        // Only pulls in the far/deep side; guarded against pockets thinner
                        // than the radius (collapse to the near edge rather than invert).
                        let dEff = clamped
                        if (interval) dEff = Math.min(dEff, Math.max(interval[0], interval[1] - (light.radius || 0)))
                        if (dEff < payload.depth - 1e-6) light.clamped = true       // hit far boundary (+ standoff)
                        if (dEff > payload.depth + 1e-6) light.clampedInner = true   // hit near boundary
                        d = dEff
                        light._clampInterval = interval
                    }
                }
                if (!frozen) {
                    light.depth = d
                    light.position = this._resolvePositionAtDepth(payload.pixel, d)
                }
            } else {
                // Surface mode: first-hit sampled point — left unclamped. Clear the
                // advisory depth so `light.depth == null` cleanly means "on surface"
                // (free-depth sets it above) — the UI keys the snap-to-surface state
                // on this, and a stale depth would otherwise read as free.
                light.position = this._resolvePosition(payload.pixel)
                light.depth = null
                light.clamped = false
            }
        }
        if (payload.radius != null) light.radius = payload.radius
        if (payload.color != null) light.color = payload.color

        // Quad bundle: maintain per-light orientation so background refines for OTHER
        // lights always use their own saved state, not whatever the gizmo last set globally.
        // Only snapshot the global scratch onto a light that has NO orientation yet — a
        // plain re-render (e.g. a position move, which carries no orientation) must
        // PRESERVE the light's existing orientation, not clobber it with the global.
        if (this.pipeline._nFrameDims >= 11) {
            if (payload.orientation) {
                light.orientation = payload.orientation
            } else if (!light.orientation) {
                const pq = this.pipeline._quad
                light.orientation = { normal: pq.normal.slice(), up: pq.up.slice(), width: pq.width, height: pq.height }
            }
        }

        const renderWidth = this._metadata.image_size[1]
        const renderHeight = this._metadata.image_size[0]

        const quality = payload.quality || 'draft'
        let rw, rh, frameParity, autoTag = null

        // New position: reset cycle counter (this frame = first of new cycle)
        this._cycleFramesRendered = 1

        if (quality === 'final') {
            this._checkerboardPrimed = false
            this._cycleFramesRendered = 99  // no cycle needed
            // Progressive final: refine ladder of quarter-parity chunks (preemptible
            // between chunks, end state pixel-identical to a monolithic final).
            if (this._startRefine(lightId)) return  // first chunk dispatched (pendingFrame set)
            // Fallback (light has no cache buffer): monolithic full-res f32 frame.
            rw = renderWidth
            rh = renderHeight
            frameParity = 8  // full mode
        } else if (this.draftMode === 'checkerboard') {
            this._dirtyLights.add(lightId)
            light._downscaled = false
            rw = renderWidth
            rh = renderHeight
            if (!this._checkerboardPrimed) {
                frameParity = 8  // first frame: render all
                this._checkerboardPrimed = true
            } else {
                frameParity = this._frameParity
                this._frameParity = 1 - this._frameParity
            }
        } else if (this.draftMode === 'quarter') {
            this._dirtyLights.add(lightId)
            light._downscaled = false
            rw = renderWidth
            rh = renderHeight
            if (!this._checkerboardPrimed) {
                frameParity = 8  // first frame: render all
                this._checkerboardPrimed = true
            } else {
                frameParity = 4 + this._frameParity  // cycles 4,5,6,7
                this._frameParity = (this._frameParity + 1) % 4
            }
        } else if (this.draftMode === 'auto') {
            // Adaptive draft: the controller picks the cheapest-acceptable rung
            // (see AUTO_RUNGS); config handles priming and parity alternation.
            this._dirtyLights.add(lightId)
            const cfg = this._autoDraftConfig(lightId, light)
            rw = cfg.rw; rh = cfg.rh; frameParity = cfg.parity; autoTag = cfg.tag
        } else {
            // Downscale draft: render at reduced res; the cache step upsamples
            // to full res with the selected reconstruction filter. Mode values:
            // 'downscale[3]-(box|bilinear|bicubic)' — no '3' = ½ res, '3' = ⅓
            // res (~1/9 the inference work; at exact 3× the kernel samples
            // block CENTERS, so even box reconstruction is shift-free).
            // Plain 'downscale' = ½ bilinear.
            this._dirtyLights.add(lightId)
            light._downscaled = true  // refine ladder adds an f16 de-blur stage
            const m = /^downscale(3)?-(box|bilinear|bicubic)$/.exec(this.draftMode)
            const scale = (m && m[1]) ? 1 / 3 : 0.5
            this.pipeline.downscaleFilter = m ? m[2] : 'bilinear'
            rw = Math.round(renderWidth * scale)
            rh = Math.round(renderHeight * scale)
            frameParity = 8
        }

        this.pendingFrame = true
        this._renderFrame(
            light.position || [0, 0, 0],
            light.radius,
            light.color,
            rw, rh, frameParity, this._framePrecision(quality), lightId, autoTag
        ).then(data => this._handleFrame(data))
         .catch(err => {
             this.pendingFrame = false
             if (this._onError) this._onError(err.message)
             this._drainQueue()
         })
    }

    emitAddLight(payload) {
        if (!this._ready || !this.pipeline) {
            console.log('[LocalInference] emitAddLight: not ready', { ready: this._ready, pipeline: !!this.pipeline })
            return
        }

        const id = payload._forceId ?? this._nextLightId++
        if (id >= this._nextLightId) this._nextLightId = id + 1
        // Reuse a freed buffer slot if available; otherwise allocate a new one.
        const bufferIndex = this._freeBufferIndices.length > 0
            ? this._freeBufferIndices.pop()
            : this._nextBufferIndex++

        const position = payload.position || this._resolvePosition(payload.pixel)

        const light = {
            id,
            pixel: payload.pixel,
            radius: payload.radius ?? 0.2,
            depth: payload.depth ?? null,
            color: payload.color || [1, 1, 1],
            visible: true,
            locked: false,
            subtract: payload.subtract ?? false,   // negative light: cancels within its layer
            layer: Math.min(Math.max(0, payload.layer ?? 0), this._layers.length - 1),
            name: `Light ${id}`,
            position,
            position_mode: payload.position_mode ?? 'pixel',   // 'free' = raw position authoritative
            orientation: payload.orientation ?? null,
        }

        // Quad bundle: snapshot current global orientation so background refines
        // for this light never accidentally inherit another light's gizmo state.
        if (!light.orientation && this.pipeline?._nFrameDims >= 11) {
            const pq = this.pipeline._quad
            light.orientation = { normal: pq.normal.slice(), up: pq.up.slice(), width: pq.width, height: pq.height }
        }

        this._lights.push(light)
        this._selectedLightId = id
        this._lightBufferMap.set(id, bufferIndex)

        // Skip render when bulk-transferring lights during mode switch
        if (payload._skipRender) return

        // A frame is in flight: don't dispatch concurrently (double-dispatch =
        // two interleaved frame state machines). The light is already in the
        // state; queue a 'final' for it — rendered as soon as the current
        // frame completes (latest-wins is correct: it IS the latest intent).
        if (this.pendingFrame) {
            this.queuedRequest = { light_id: id, quality: 'final' }
            return
        }

        const renderWidth = this._metadata.image_size[1]
        const renderHeight = this._metadata.image_size[0]

        this._cycleFramesRendered = 99
        this._auto.primed = false   // full-res render below invalidates sparse alternation state
        this.pendingFrame = true
        // A newly added light renders at final f32 quality so it looks correct immediately.
        this._renderFrame(
            light.position,
            light.radius,
            light.color,
            renderWidth, renderHeight, 8, this._framePrecision('final')
        ).then(data => this._handleFrame(data))
         .catch(err => {
             this.pendingFrame = false
             if (this._onError) this._onError(err.message)
         })
    }

    emitRemoveLight(payload) {
        const lightId = payload.light_id
        // Locked lights can't be removed — unlock first (the panel hides ✕ too).
        { const lr = this._lights.find(l => l.id === lightId); if (lr && this._effectiveLocked(lr)) return }
        this._lights = this._lights.filter(l => l.id !== lightId)
        this._dirtyLights.delete(lightId)
        if (this._refine && this._refine.lightId === lightId) this._refine = null

        // Free the GPU buffer and recycle its slot index (prevents VRAM leak across
        // repeated add/remove cycles).
        const bufferIndex = this._lightBufferMap.get(lightId)
        if (bufferIndex != null) {
            this.pipeline?.freeLightBuffer(bufferIndex)
            this._freeBufferIndices.push(bufferIndex)
        }
        this._lightBufferMap.delete(lightId)

        if (this._selectedLightId === lightId) {
            this._selectedLightId = this._lights.length > 0 ? this._lights[0].id : null
        }
        this._recomposite()
    }

    emitToggleVisibility(payload) {
        const light = this._lights.find(l => l.id === payload.light_id)
        if (light) {
            light.visible = !light.visible
            this._recomposite()
        }
    }

    // Current lights in the same form frames carry (shallow copies). For UI
    // refresh after frame-less mutations (rename/lock), which would otherwise
    // only become visible on the next rendered frame.
    lightsSnapshot() {
        return this._lights.map(l => ({ ...l }))
    }

    // Bulk-restore a complete light set (undo/redo, saved sessions, EXR
    // import). This is state RESTORATION, not user editing: it bypasses the
    // lock guard, clears all current lights (locked or not), re-adds with
    // forced ids via the _skipRender path, then rebuilds every cache at full
    // f32 and recomposites.
    async restoreLights(lights, selectedId = null, layers = null, exposure = 1) {
        if (!this._ready || !this.pipeline) return
        this.queuedRequest = null
        this._refine = null
        this._dirtyLights.clear()
        for (const l of this._lights) {
            const bufferIndex = this._lightBufferMap.get(l.id)
            if (bufferIndex != null) {
                this.pipeline.freeLightBuffer(bufferIndex)
                this._freeBufferIndices.push(bufferIndex)
            }
        }
        this._lightBufferMap.clear()
        this._lights = []
        // Rebuild layers; older snapshots/sessions have no layers array —
        // synthesize defaults covering every referenced layer index.
        this._layers = (Array.isArray(layers) ? layers.slice(0, 10) : []).map((L, i) => ({
            name: L.name ?? `Layer ${i + 1}`,
            visible: L.visible !== false,
            locked: !!L.locked,
            gain: L.gain ?? 1,
        }))
        const maxLayer = Math.min(9, Math.max(0, ...lights.map(l => l.layer ?? 0)))
        while (this._layers.length <= maxLayer) {
            this._layers.push({ name: `Layer ${this._layers.length + 1}`, visible: true, locked: false, gain: 1 })
        }
        this._exposure = Math.min(8, Math.max(0.05, exposure ?? 1))
        this._syncCompositeTuning()
        for (const l of lights) {
            this.emitAddLight({
                _forceId: l.id,
                _skipRender: true,
                pixel: l.pixel,
                radius: l.radius,
                color: l.color,
                depth: l.depth,
                subtract: l.subtract,
                layer: l.layer,
                position: l.position,   // saved position wins (free-mode lights
                                        // would otherwise re-resolve to the surface)
                orientation: l.orientation ?? null,
            })
            const added = this._lights.find(x => x.id === l.id)
            if (added) {
                if (l.name != null) added.name = l.name
                added.visible = l.visible !== false
                added.locked = !!l.locked
            }
        }
        this._selectedLightId = selectedId != null && this._lights.some(l => l.id === selectedId)
            ? selectedId
            : (this._lights[0]?.id ?? null)
        await this._renderAllLightsAndComposite()
        this._notifyQuality()
    }

    // Name is panel metadata only — no GPU state touched, no recomposite needed.
    // Renaming is allowed on locked lights (lock freezes the look, not the label).
    emitRenameLight(payload) {
        const light = this._lights.find(l => l.id === payload.light_id)
        if (light && payload.name) light.name = payload.name
    }

    // Lock freezes position/depth/radius/color (enforced in emitRender /
    // emitColorUpdate / emitRemoveLight); visibility toggling stays allowed.
    emitToggleLock(payload) {
        const light = this._lights.find(l => l.id === payload.light_id)
        if (light) light.locked = !light.locked
    }

    // === Power handling (set by the app) ===

    // Hidden tab parks background GPU work (see _handleFrame); on return,
    // resume whatever was parked mid-flight.
    setHidden(hidden) {
        this._hidden = !!hidden
        if (!this._hidden && this._ready && !this.pendingFrame) {
            if (this._refine) this._continueRefine()
            else this._refineNextDirty()
        }
    }

    // Battery-aware drag budget: ~30 fps on mains, lower (24) on battery.
    // Only affects the auto controller's rung choices; self-corrects live.
    setAutoBudget(fps) {
        this._autoBudgetMs = 1000 / Math.max(1, fps)
    }

    // === Composite tuning: global exposure + per-layer gain ===

    // Push exposure/gains into the pipeline (which holds them for ALL
    // composite variants). Must be re-called after anything that reorders
    // layers (add/remove) and after (re)initialize — pipelines are recreated.
    _syncCompositeTuning() {
        if (!this.pipeline) return
        this.pipeline.exposure = this._exposure
        this.pipeline.layerGains = this._layers.map(L => L.gain ?? 1)
    }

    get exposure() { return this._exposure }

    setExposure(value) {
        this._exposure = Math.min(8, Math.max(0.05, value))
        this._syncCompositeTuning()
        return this._recomposite()
    }

    emitSetLayerGain(index, gain) {
        const layer = this._layers[index]
        if (!layer || layer.locked) return false
        layer.gain = Math.min(4, Math.max(0, gain))
        this._syncCompositeTuning()
        this._recomposite()
        return true
    }

    // === Layer operations (layers are first-class: name/visible/locked/gain) ===

    emitAddLayer() {
        if (this._layers.length >= 10) return null   // shader MAX_LAYERS
        this._layers.push({ name: `Layer ${this._layers.length + 1}`, visible: true, locked: false, gain: 1 })
        this._syncCompositeTuning()
        return this._layers.length - 1
    }

    // Deletes the layer AND its lights, renumbering layers above. Blocked for
    // the last remaining layer and while the layer or any member is locked.
    emitRemoveLayer(index) {
        const layer = this._layers[index]
        if (!layer || this._layers.length <= 1 || layer.locked) return false
        const members = this._lights.filter(l => (l.layer ?? 0) === index)
        if (members.some(l => l.locked)) return false
        for (const l of members) {
            const bufferIndex = this._lightBufferMap.get(l.id)
            if (bufferIndex != null) {
                this.pipeline?.freeLightBuffer(bufferIndex)
                this._freeBufferIndices.push(bufferIndex)
            }
            this._lightBufferMap.delete(l.id)
            this._dirtyLights.delete(l.id)
            if (this._refine && this._refine.lightId === l.id) this._refine = null
        }
        this._lights = this._lights.filter(l => (l.layer ?? 0) !== index)
        for (const l of this._lights) if ((l.layer ?? 0) > index) l.layer = (l.layer ?? 0) - 1
        this._layers.splice(index, 1)
        if (!this._lights.some(l => l.id === this._selectedLightId)) {
            this._selectedLightId = this._lights[0]?.id ?? null
        }
        this._syncCompositeTuning()   // gains shifted with the renumbering
        this._recomposite()
        return true
    }

    emitRenameLayer(index, name) {
        const layer = this._layers[index]
        if (layer && name) layer.name = name
    }

    emitToggleLayerVisibility(index) {
        const layer = this._layers[index]
        if (layer) {
            layer.visible = !layer.visible
            this._recomposite()
        }
    }

    emitToggleLayerLock(index) {
        const layer = this._layers[index]
        if (layer) layer.locked = !layer.locked
    }

    emitMoveLightToLayer(lightId, layerIndex) {
        const light = this._lights.find(l => l.id === lightId)
        if (!light || !this._layers[layerIndex]) return false
        if (this._effectiveLocked(light) || this._layers[layerIndex].locked) return false
        light.layer = layerIndex
        this._recomposite()
        return true
    }

    /**
     * Color/intensity-only update. Color and intensity are applied entirely in
     * the composite pass (composite.wgsl multiplies cached linear radiance by the
     * light color), so they do NOT require re-running inference. Re-composite from
     * the cached per-light buffers instead — ~1.5ms vs a full inference frame.
     * (Radius DOES require re-inference — it's a network input — so callers must
     * route radius changes through emitRender, not here.)
     */
    emitColorUpdate(payload) {
        const lightId = payload.light_id ?? this._selectedLightId
        const light = this._lights.find(l => l.id === lightId)
        if (!light) return
        if (this._effectiveLocked(light)) return   // color/intensity/subtract/layer frozen while locked
        if (payload.color != null) light.color = payload.color
        if (payload.subtract != null) light.subtract = payload.subtract
        if (payload.layer != null) light.layer = payload.layer
        // Composite-only edit — no re-inference. But during a refine the cheap
        // recomposite would otherwise queue behind slow refine phases. Abort the
        // in-flight ladder + pause background refine so the
        // recomposite runs now; it composites current radiance (NOT a draft
        // re-inference) and the refine resumes once interaction goes quiet. If
        // refinement was already done this is a no-op and the recomposite is instant.
        this._refine = null
        this._interactingUntil = performance.now() + REFINE_PAUSE_MS
        // Only valid as a fast path if this light already has a cached inference
        // result. If not (e.g. never rendered), fall back to a full render.
        if (!this._lightBufferMap.has(lightId)) {
            this.emitRender({ light_id: lightId, color: payload.color, quality: 'final' })
            return
        }
        this._recomposite()
    }

    async _renderAllLightsAndComposite() {
        if (!this._ready || !this.pipeline) return

        const renderWidth = this._metadata.image_size[1]
        const renderHeight = this._metadata.image_size[0]

        // Render each light sequentially into its cache buffer
        for (const light of this._lights) {
            const bufferIndex = this._lightBufferMap.get(light.id)
            if (bufferIndex == null) continue
            if (this.pipeline._nFrameDims >= 11 && light.orientation) this.pipeline.setQuadLight(light.orientation)
            this.pipeline.renderLight(
                light.position || [0, 0, 0],
                light.radius,
                renderWidth, renderHeight, 8, 'f32'
            )
            this.pipeline.cacheLightResult(bufferIndex, renderWidth, renderHeight)
            this._dirtyLights.delete(light.id)
            light._downscaled = false
        }

        // Composite all visible
        await this._recomposite()
    }

    // Full-resolution readback of the current composite (same shader + gamma
    // as display) for PNG export. Works regardless of the GPU-present path.
    // Callers wanting full quality must drain the refine machinery first.
    async captureFrame() {
        if (!this._ready || !this.pipeline || !this._metadata) return null
        const renderWidth = this._metadata.image_size[1]
        const renderHeight = this._metadata.image_size[0]
        const visibleLights = this._lights
            .filter(l => this._effectiveVisible(l) && this._lightBufferMap.has(l.id))
            .map(l => this._compositeEntry(l))
        let rgba
        if (visibleLights.length > 0) {
            rgba = await this.pipeline.composite(visibleLights, renderWidth, renderHeight)
        } else {
            // No lights → black, but opaque (a fresh buffer would be alpha 0).
            rgba = new Uint8Array(renderWidth * renderHeight * 4)
            for (let i = 3; i < rgba.length; i += 4) rgba[i] = 255
        }
        return { rgba, width: renderWidth, height: renderHeight }
    }

    // LINEAR composite for EXR export, with NO final clamp and NO gamma (those
    // are display ops — exactly what HDR formats must not bake in). Layer
    // semantics match the display composite: signed per-layer accumulation,
    // per-layer floor at 0, then sum. Callers must drain refine first.
    async captureLinear() {
        if (!this._ready || !this.pipeline || !this._metadata) return null
        const width = this._metadata.image_size[1]
        const height = this._metadata.image_size[0]
        const n = width * height * 3

        // Group visible lights by layer; accumulate one layer at a time so peak
        // memory stays at out + one layer buffer.
        const byLayer = new Map()
        for (const l of this._lights) {
            if (!l.visible || !this._lightBufferMap.has(l.id)) continue
            const key = Math.min(9, Math.max(0, l.layer ?? 0))
            if (!byLayer.has(key)) byLayer.set(key, [])
            byLayer.get(key).push(l)
        }

        const rgb = new Float32Array(n)
        for (const [layerIdx, lights] of byLayer.entries()) {
            const layerSum = new Float32Array(n)
            for (const l of lights) {
                const cache = await this.pipeline.readLightCache(this._lightBufferMap.get(l.id))
                const s = l.subtract ? -1 : 1
                const [cr, cg, cb] = l.color
                for (let i = 0; i < n; i += 3) {
                    // Negative lights clamp cache reads at 0 (see composite.wgsl).
                    const r = s < 0 ? Math.max(0, cache[i]) : cache[i]
                    const g = s < 0 ? Math.max(0, cache[i + 1]) : cache[i + 1]
                    const b = s < 0 ? Math.max(0, cache[i + 2]) : cache[i + 2]
                    layerSum[i] += s * (r * cr)
                    layerSum[i + 1] += s * (g * cg)
                    layerSum[i + 2] += s * (b * cb)
                }
            }
            const gain = this._layers[layerIdx]?.gain ?? 1
            for (let i = 0; i < n; i++) rgb[i] += gain * Math.max(0, layerSum[i])
        }
        // Global exposure is part of "what you see" — include it (no clamp/gamma).
        if (this._exposure !== 1) {
            for (let i = 0; i < n; i++) rgb[i] *= this._exposure
        }
        return { rgb, width, height }
    }

    // Effective state: a light inherits its layer's visibility and lock.
    _effectiveVisible(l) {
        return l.visible && (this._layers[l.layer ?? 0]?.visible !== false)
    }

    _effectiveLocked(l) {
        return !!(l.locked || this._layers[l.layer ?? 0]?.locked)
    }

    layersSnapshot() {
        return this._layers.map(l => ({ ...l }))
    }

    // Composite-light entry for the pipeline. SINGLE source of truth for every
    // composite call site (frame path, recomposite, captureFrame), so sign/layer
    // are applied consistently everywhere.
    _compositeEntry(l) {
        return {
            bufferIndex: this._lightBufferMap.get(l.id),
            color: l.color,
            visible: true,
            sign: l.subtract ? -1 : 1,
            layer: l.layer ?? 0,
        }
    }

    // Momentary composite preview (no light state touched): a light id = solo
    // that light (even if hidden), 'base' = the unlit albedo ("before" view),
    // 'none' = zero lights (black), null = restore the normal composite.
    previewComposite(filter) {
        this._previewFilter = filter ?? null
        if (filter === 'base') return this._presentBase()
        return this._recomposite()
    }

    _buildAlbedoRGBA(aovsF16, W, H, nChannels) {
        const out = new Uint8Array(W * H * 4)
        const f16 = (u) => {
            const s = u & 0x8000 ? -1 : 1, e = (u >> 10) & 0x1f, m = u & 0x3ff
            if (e === 0) return s * m * 2 ** -24
            if (e === 31) return m ? NaN : s * Infinity
            return s * (1 + m / 1024) * 2 ** (e - 15)
        }
        for (let p = 0; p < W * H; p++) {
            const base = p * nChannels
            for (let c = 0; c < 3; c++) {
                const v = Math.max(0, Math.min(1, f16(aovsF16[base + c]) || 0))
                out[p * 4 + c] = GAMMA_LUT[(v * 4095) | 0]
            }
            out[p * 4 + 3] = 255
        }
        return out
    }

    // The "before relighting" view: scene albedo, same gamma as the composite.
    _presentBase() {
        if (!this._ready || !this.pipeline || !this._albedoRGBA) return
        const renderWidth = this._metadata.image_size[1]
        const renderHeight = this._metadata.image_size[0]
        if (this._presentEnabled && this.pipeline.presentRGBA(this._albedoRGBA, renderWidth, renderHeight)) return
        // Readback/2D-canvas fallback: hand the bytes to the app as a frame.
        if (this._onFrame) {
            this._onFrame({
                img: this._albedoRGBA,
                mime: 'image/raw_rgba',
                width: renderWidth,
                height: renderHeight,
                lights: this._lights.map(l => ({ ...l })),
                selected: this._selectedLightId,
                layers: this._layers.map(L => ({ ...L })),
                depth: this._getSelectedDepth(),
            })
        }
    }

    // Serialized: concurrent recomposites would double-map the composite
    // readback buffer on the non-present path (rapid color/visibility events).
    // The present path never maps, but serializing costs nothing there.
    _recomposite() {
        this._recompositeChain = (this._recompositeChain ?? Promise.resolve())
            .then(() => this._recompositeInner())
            .catch((e) => console.error('[LocalInference] recomposite failed:', e))
        return this._recompositeChain
    }

    async _recompositeInner() {
        if (!this._ready || !this.pipeline) return

        const renderWidth = this._metadata.image_size[1]
        const renderHeight = this._metadata.image_size[0]

        let pool = this._lights.filter(l => this._lightBufferMap.has(l.id))
        if (this._previewFilter === 'none') pool = []
        else if (typeof this._previewFilter === 'object' && this._previewFilter !== null && this._previewFilter.layer != null) {
            // Layer focus: that layer's lights alone (per-light visibility kept,
            // the LAYER's own visibility ignored so a disabled layer previews).
            pool = pool.filter(l => (l.layer ?? 0) === this._previewFilter.layer && l.visible)
        }
        else if (this._previewFilter != null) pool = pool.filter(l => l.id === this._previewFilter)
        else pool = pool.filter(l => this._effectiveVisible(l))

        const visibleLights = pool.map(l => this._compositeEntry(l))

        if (this._presentEnabled) {
            // Composite unconditionally: with zero visible lights this presents
            // BLACK (the shader sums nothing), instead of leaving the previous
            // frame frozen on the canvas after the last light is removed/hidden.
            this.pipeline.compositeAndPresent(visibleLights, renderWidth, renderHeight)
            if (this._onFrame) {
                this._onFrame({
                    img: null, presented: true,
                    width: renderWidth, height: renderHeight,
                    lights: this._lights.map(l => ({ ...l })),
                    selected: this._selectedLightId,
                    layers: this._layers.map(L => ({ ...L })),
                    depth: this._getSelectedDepth(),
                })
            }
            return
        }

        let rgba
        if (visibleLights.length > 0) {
            rgba = await this.pipeline.composite(visibleLights, renderWidth, renderHeight)
        } else {
            rgba = new Uint8Array(renderWidth * renderHeight * 4)
        }

        if (this._onFrame) {
            this._onFrame({
                img: rgba,
                mime: 'image/raw_rgba',
                width: renderWidth,
                height: renderHeight,
                lights: this._lights.map(l => ({ ...l })),
                selected: this._selectedLightId,
                layers: this._layers.map(L => ({ ...L })),
                depth: this._getSelectedDepth(),
            })
        }
    }

    emitSelectLight(payload) {
        this._selectedLightId = payload.light_id
        if (this._onFrame) {
            this._onFrame({
                img: null,
                lights: this._lights.map(l => ({ ...l })),
                selected: this._selectedLightId,
                layers: this._layers.map(L => ({ ...L })),
                depth: this._getSelectedDepth(),
            })
        }
    }

    _drainQueue() {
        if (this.queuedRequest) {
            const req = this.queuedRequest
            this.queuedRequest = null
            this.emitRender(req)
        }
    }

    _needsCycleCompletion() {
        if (this.pendingFrame) return false
        if (this.draftMode === 'checkerboard') {
            return this._cycleFramesRendered < 2
        }
        if (this.draftMode === 'quarter') {
            return this._cycleFramesRendered < 4
        }
        if (this.draftMode === 'auto') {
            const rung = AUTO_RUNGS[this._auto.rungIdx]
            const target = rung.sparse === 'checkerboard' ? 2 : rung.sparse === 'quarter' ? 4 : 1
            return this._cycleFramesRendered < target
        }
        return false
    }

    _continueRenderCycle() {
        const light = this._lights.find(l => l.id === this._selectedLightId)
        if (!light) return

        let renderWidth = this._metadata.image_size[1]
        let renderHeight = this._metadata.image_size[0]
        let frameParity, autoTag = null

        if (this.draftMode === 'auto') {
            const cfg = this._autoDraftConfig(this._selectedLightId, light)
            renderWidth = cfg.rw; renderHeight = cfg.rh; frameParity = cfg.parity; autoTag = cfg.tag
        } else if (this.draftMode === 'checkerboard') {
            frameParity = this._frameParity
            this._frameParity = 1 - this._frameParity
        } else {
            frameParity = 4 + this._frameParity
            this._frameParity = (this._frameParity + 1) % 4
        }

        this._cycleFramesRendered++
        this.pendingFrame = true
        // Cycle-completion frames are draft-quality continuations → draft precision.
        this._renderFrame(
            light.position || [0, 0, 0],
            light.radius,
            light.color,
            renderWidth, renderHeight, frameParity, this._framePrecision('draft'),
            this._selectedLightId, autoTag
        ).then(data => this._handleFrame(data))
         .catch(err => {
             this.pendingFrame = false
             if (this._onError) this._onError(err.message)
         })
    }

    dispose() {
        if (this.pipeline) {
            this.pipeline.dispose()
            this.pipeline = null
        }
        // Release the GPU device (a new scene load creates a fresh instance + device).
        // reason 'destroyed' is ignored by the device.lost handler.
        if (this._device) { this._device.destroy(); this._device = null }
        this._bundleBuffer = null
        this._ready = false
        this._lights = []
        this._lightBufferMap.clear()
        this._freeBufferIndices = []
        this._nextBufferIndex = 0
        this._refine = null
        this._dirtyLights.clear()
    }
}
