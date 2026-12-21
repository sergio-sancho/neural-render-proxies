/**
 * app.js — orchestrator for the WebGPU relighting viewer.
 *
 * Wires the scene picker, canvas input, light/layer panel and controls to
 * RelightLocalInference, which runs the neural relighting entirely in the
 * browser. No server component.
 */

import { RelightCanvas } from './RelightCanvas.js'
import { RelightLocalInference, isMemoryConstrainedAdapter, MOBILE_CACHE_LIMIT_BYTES, fp16CacheRequested } from './RelightLocalInference.js'
import { RelightOverlay } from './RelightOverlay.js'
import { SphereOverlayRenderer } from './SphereOverlayRenderer.js'
import { LightListPanel } from './LightListPanel.js'
import { QuickControlPanel } from './QuickControlPanel.js'
import { ColorWheel, rgbToHsv } from './ColorWheel.js'
import { encodeEXR, parseEXRConfig } from './exr.js'

const SCENES_MANIFEST = 'scenes/scenes.json'
const DEFAULT_SCENE = 'bedroom'   // pre-selected + auto-loaded if present
// Quick-control button bar (js/QuickControlPanel.js). On by default; disable
// per-session with ?quickbar=0, or flip this to false to remove it entirely.
const QUICKBAR_DEFAULT = true

// How long the wheel must be quiet before we emit the settle (full-quality,
// full-coverage) render. Long enough not to fire mid-scroll, short enough to
// feel immediate when scrolling stops.
const WHEEL_SETTLE_MS = 150
// Same idea for mouseup: a fraction-of-a-second pause between drags should NOT
// start a final render (the refine ladder is preemptible, but not starting it
// at all is cheaper). Cancelled by the next mousedown/wheel.
const DRAG_SETTLE_MS = 200
// Undo history depth (snapshots are small JSON — a few hundred bytes each).
const HISTORY_MAX = 50

export class RelightApp {
    constructor() {
        this.canvas = new RelightCanvas()
        this.overlay = new RelightOverlay()
        this.sphereOverlay = new SphereOverlayRenderer()
        this.inference = null
        this.lightPanel = null
        this.colorWheel = null

        this.sceneBaseUrl = null
        this.imageSize = null        // [H, W]
        this.camera = null
        this.depthMax = 1.0

        this._lights = []
        this._layers = []             // layer metadata snapshot ({name, visible, locked})
        this._selectedLightId = null
        this._depth = null
        this._mode = 'surface'        // 'surface' | 'free'
        this._quality = 'final'       // cache-quality chip state ('draft'|'refining'|'final')
        this._toasts = new Map()      // toast text → {el, timer} (dedupes repeats)
        this._history = []            // undo stack: JSON snapshots of light state
        this._histIdx = -1
        this._restoring = false       // suppress history pushes while applying a snapshot
        this.currentLightPos = null   // [px, py]
        this._lastFrame = null
        this._wasDraggingCanvas = false
        this._wheelSettleTimer = null
        this._resizeObserver = null
        this._gizmoDragActive = false
        this._addLightMode = false    // add-light placement: the next canvas click deposits a new light on the surface
        this._quadAimMode = false     // quad look-at: a click aims the quad's normal at the clicked surface point
        this._aimDragActive = false   // an aim gesture is in flight (live drag-aim, commit on release)
        this._selectOnlyGesture = false  // a press that clicked-to-select another light: consume the rest (no move/rotate)
        this._gizmoSyncRaf = null         // rAF handle coalescing the gizmo-drag overlay/slider update
        this._gizmoSyncOrient = null      // latest orientation awaiting that coalesced update
        this._gizmoStartNormal = null
        this._gizmoStartUp = null
        this._gizmoRotAxis = null
        this._gizmoCircleU = null
        this._gizmoCircleV = null
        this._gizmoStartAngle = null
        this._gizmoLastAngle = null
        this._gizmoAccumAngle = 0

        // DOM
        this.els = {}
    }

    async start() {
        this._cacheEls()

        if (!RelightLocalInference.isAvailable()) {
            this.els.webgpuError.classList.remove('hidden')
            this._setStatus('WebGPU not available')
            return
        }

        this.els.compatWarningClose.addEventListener('click', () => {
            this.els.compatWarning.classList.add('hidden')
        })

        this.canvas.bind(this.els.renderCanvas, this.els.overlayCanvas)
        this.canvas.attachListeners({
            onMouseDown: (e) => this._handleMouseDown(e),
            onMouseMove: (e) => this._handleMouseMove(e),
            onMouseUp: () => this._handleMouseUp(),
            onWheel: (e) => this._handleWheel(e),
            onKeyDown: (action) => this._handleKeyAction(action),
        }, this.els.canvasArea)

        this.lightPanel = new LightListPanel({
            onAdd: () => this._setAddLightMode(!this._addLightMode),
            onRemove: (id) => this._removeLight(id),
            onSelect: (id) => this._selectLight(id),
            onToggleVisibility: (id) => this._toggleLightVisibility(id),
            onRename: (id, name) => this._renameLight(id, name),
            onToggleLock: (id) => this._toggleLightLock(id),
            onSoloHold: (id, down) => this.inference?.previewComposite(down ? id : null),
            onAddLayer: () => this._addLayer(),
            onRemoveLayer: (idx) => this._removeLayer(idx),
            onRenameLayer: (idx, name) => this._renameLayer(idx, name),
            onToggleLayerVisibility: (idx) => this._toggleLayerVisibility(idx),
            onToggleLayerLock: (idx) => this._toggleLayerLock(idx),
            onLayerSoloHold: (idx, down) => this.inference?.previewComposite(down ? { layer: idx } : null),
            onMoveToLayer: (id, idx) => this._moveLightToLayer(id, idx),
            onLayerGain: (idx, value, commit) => this._setLayerGain(idx, value, commit),
            onReset: () => this._resetScene(),
        })
        this.lightPanel.mount(this.els.lightPanelHost)

        this.colorWheel = new ColorWheel(this.els.colorWheel, () => {
            this._updateColorReadout()
            this._updateSelectedColor()
        })

        this._setupControlListeners()
        this._setupMobileLayout()
        this._setupPowerHandling()

        // Re-fit canvas on container resize
        this._resizeObserver = new ResizeObserver(() => {
            requestAnimationFrame(() => this._handleResize())
        })
        this._resizeObserver.observe(this.els.canvasArea)

        await this._populateScenes()

        this.els.loadSceneBtn.addEventListener('click', () => this._loadSelectedScene())

        // Drag-dropping an exported EXR restores the light setup from its header.
        this.els.canvasArea.addEventListener('dragover', (e) => e.preventDefault())
        this.els.canvasArea.addEventListener('drop', (e) => {
            e.preventDefault()
            const file = e.dataTransfer?.files?.[0]
            if (file && /\.exr$/i.test(file.name)) this._importEXR(file)
        })

        // A shared #s=… link overrides the auto-loaded scene + saved session:
        // it repoints the picker and stashes a config for the post-init restore.
        this._consumeHashOnStartup()

        // Auto-load first scene
        if (this.els.sceneSelect.options.length > 0) {
            await this._loadSelectedScene()
        }
    }

    _cacheEls() {
        this.els = {
            renderCanvas: document.getElementById('render-canvas'),
            overlayCanvas: document.getElementById('overlay-canvas'),
            canvasArea: document.getElementById('canvas-area'),
            webgpuError: document.getElementById('webgpu-error'),
            compatWarning: document.getElementById('compat-warning'),
            compatWarningText: document.getElementById('compat-warning-text'),
            compatWarningClose: document.getElementById('compat-warning-close'),
            sceneSelect: document.getElementById('scene-select'),
            loadSceneBtn: document.getElementById('load-scene-btn'),
            colorWheel: document.getElementById('color-wheel'),
            lightColorHex: document.getElementById('light-color-hex'),
            lightSubtract: document.getElementById('light-subtract'),
            lightSection: document.getElementById('light-section'),
            selectedLightLock: document.getElementById('selected-light-lock'),
            intensity: document.getElementById('intensity'),
            intensityVal: document.getElementById('intensity-val'),
            radius: document.getElementById('radius'),
            radiusVal: document.getElementById('radius-val'),
            quadControls: document.getElementById('quad-controls'),
            quadYaw: document.getElementById('quad-yaw'),
            quadYawVal: document.getElementById('quad-yaw-val'),
            quadPitch: document.getElementById('quad-pitch'),
            quadPitchVal: document.getElementById('quad-pitch-val'),
            quadWidth: document.getElementById('quad-width'),
            quadWidthVal: document.getElementById('quad-width-val'),
            quadHeight: document.getElementById('quad-height'),
            quadHeightVal: document.getElementById('quad-height-val'),
            draftMode: document.getElementById('draft-mode'),
            dragF16: document.getElementById('drag-f16'),
            fp16Cache: document.getElementById('fp16-cache'),
            densityThr: document.getElementById('density-thr'),
            densityThrVal: document.getElementById('density-thr-val'),
            densityThrGroup: document.getElementById('density-thr-group'),
            depthSpeed: document.getElementById('depth-speed'),
            depthSpeedVal: document.getElementById('depth-speed-val'),
            showSpheres: document.getElementById('show-spheres'),
            exposure: document.getElementById('exposure'),
            exposureVal: document.getElementById('exposure-val'),
            exportPng: document.getElementById('export-png'),
            exportExr: document.getElementById('export-exr'),
            copyLink: document.getElementById('copy-link'),
            healthBtn: document.getElementById('health-btn'),
            preserveLights: document.getElementById('preserve-lights'),
            toastContainer: document.getElementById('toast-container'),
            lightPanelHost: document.getElementById('light-panel-host'),
            sheetHandle: document.getElementById('sheet-handle'),
            sheetHelpBtn: document.getElementById('sheet-help-btn'),
            sheetSceneHost: document.getElementById('sheet-scene-host'),
            selectedLightName: document.getElementById('selected-light-name'),
            perfModeBadge: document.getElementById('perf-mode-badge'),
            statusText: document.getElementById('status-text'),
        }

        // Snapshot the HTML slider defaults BEFORE any scene mutates them. Scenes that
        // ship radius_range/scroll_speed override these; scenes that don't must fall
        // back to exactly these values, otherwise the sliders stay stuck on the
        // previous scene's range (a tiny radius range from a small-scale scene would
        // make a large scene, which needs radius ~7–25, unusable).
        this._sliderDefaults = {
            radiusMin: this.els.radius.min,
            radiusMax: this.els.radius.max,
            radiusStep: this.els.radius.step,
            radiusValue: this.els.radius.value,
            scrollSpeed: this.els.depthSpeed.value,
        }
    }

    // === Scene manifest ===

    async _populateScenes() {
        try {
            const resp = await fetch(SCENES_MANIFEST)
            if (!resp.ok) throw new Error(`${resp.status}`)
            const manifest = await resp.json()
            const scenes = manifest.scenes || []
            this.els.sceneSelect.innerHTML = ''
            for (const s of scenes) {
                const opt = document.createElement('option')
                opt.value = s.path || s.name
                opt.textContent = s.label || s.name
                this.els.sceneSelect.appendChild(opt)
            }
            // Pre-select the default scene if it's in the manifest, so it's both
            // the visible selection and what gets auto-loaded on startup.
            if (scenes.some(s => (s.path || s.name) === DEFAULT_SCENE)) {
                this.els.sceneSelect.value = DEFAULT_SCENE
            }
            if (scenes.length === 0) this._setStatus('No scenes in manifest')
        } catch (e) {
            this._setStatus(`Failed to load scene manifest: ${e.message}`)
        }
    }

    _capturePreservedLightState() {
        if (!this.els.preserveLights?.checked || !this.inference) return null
        return {
            lights: this.inference.lightsSnapshot(),
            selected: this._selectedLightId,
            layers: this.inference.layersSnapshot(),
            exposure: this.inference.exposure,
        }
    }

    async _loadSelectedScene() {
        const name = this.els.sceneSelect.value
        if (!name) return
        this.els.loadSceneBtn.disabled = true

        // Captured before the retry loop: inference is disposed on the first attempt's
        // teardown, so retries would see null if captured inside _loadSceneAttempt.
        const preservedState = this._capturePreservedLightState()

        // Retry the whole load: the first fetch on a cold connection (or a cold
        // GPU process) can fail transiently with "Failed to fetch". A couple of
        // retries make it self-heal instead of requiring a manual reload.
        const MAX_ATTEMPTS = 3
        let lastErr = null
        for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
            try {
                if (attempt > 1) this._setStatus(`Loading scene "${name}"… (retry ${attempt - 1})`)
                else this._setStatus(`Loading scene "${name}"…`)
                await this._loadSceneAttempt(name, preservedState)
                this._loadedScene = name
                this.els.loadSceneBtn.disabled = false
                return
            } catch (e) {
                lastErr = e
                console.error(`[Relight] load scene failed (attempt ${attempt}/${MAX_ATTEMPTS})`, e)
                // Deterministic failures — retrying can't help.
                if (e.wgslCompile || e.sceneTooLarge) break
                if (attempt < MAX_ATTEMPTS) {
                    await new Promise(r => setTimeout(r, 400 * attempt))  // 400ms, 800ms backoff
                }
            }
        }
        if (lastErr?.wgslCompile) {
            // A required shader doesn't compile in this browser's WebGPU
            // implementation — the app cannot render at all. Full-overlay error
            // with browser instructions (details stay in the console).
            this.els.webgpuError.textContent =
                'This browser’s WebGPU implementation rejected a required shader, ' +
                'so rendering is unavailable.\n' +
                'Please use Chrome or Edge 113+ (Firefox’s WebGPU support is still incomplete).'
            this.els.webgpuError.classList.remove('hidden')
            this._setStatus('WebGPU shader compilation failed')
        } else if (lastErr?.sceneTooLarge && this._loadedScene && this.inference) {
            // Pre-flight rejected the pick BEFORE teardown: the previous scene is
            // still loaded and working. Revert the picker to it and toast why,
            // instead of leaving a stale frame of the old scene with a dead UI.
            this._showError(lastErr.message)
            this.els.sceneSelect.value = this._loadedScene
        } else {
            this._showError(`Failed to load scene: ${lastErr?.message || lastErr}`)
        }
        this.els.loadSceneBtn.disabled = false
        // Load failed — don't leave the canvas hidden forever.
        this._revealCanvas()
    }

    async _loadSceneAttempt(name, preservedState = null) {
        const base = `scenes/${name}`
        {
            // Fetch camera + depth metadata
            const camResp = await fetch(`${base}/camera.json`, { cache: 'no-store' })
            if (!camResp.ok) throw new Error(`camera.json: ${camResp.status}`)
            const cam = await camResp.json()

            const [H, W] = cam.image_size

            // Pre-flight the mobile memory gate BEFORE mutating any state or
            // tearing down the current scene: a too-large pick (e.g. a
            // high-resolution scene on a phone) is rejected here, so the working scene + its lights stay
            // intact instead of being disposed for a load that can't succeed
            // (which would leave a stale frame of the old scene with a dead UI).
            // The authoritative gate is RelightLocalInference._initGPU (covers the
            // first/direct load, where there's no prior scene to preserve); this
            // just avoids the teardown when the live adapter already says it fails.
            const curAdapter = this.inference?._adapterInfo
            if (curAdapter) {
                // Format-aware: an fp16 cache halves the footprint, so an
                // fp16-enabled pick that fits at half size is NOT rejected.
                // An explicit fp16-cache setting (URL / stored toggle) wins.
                const isMobileUA = typeof navigator !== 'undefined' && navigator.userAgentData?.mobile === true
                const constrained = isMemoryConstrainedAdapter(curAdapter, isMobileUA)
                const fp16 = fp16CacheRequested(location.search, location.hash,
                    (typeof localStorage !== 'undefined' ? localStorage : null), constrained)
                const cacheBytes = W * H * (fp16 ? 20 : 39) * 4
                if (constrained && cacheBytes > MOBILE_CACHE_LIMIT_BYTES) {
                    const err = new Error(
                        `Scene too large for this mobile GPU (~${(cacheBytes / 1048576).toFixed(0)} MiB ${fp16 ? 'fp16' : 'f32'} cache) — ` +
                        `try a lower-resolution scene${fp16 ? '' : ' (or enable fp16 cache in Advanced settings)'}.`)
                    err.sceneTooLarge = true
                    throw err
                }
            }

            this.imageSize = [H, W]
            this.depthMax = cam.depth_max ?? 1.0
            this.camera = {
                fx: cam.fx, fy: cam.fy, cx: cam.cx, cy: cam.cy,
                origin: cam.origin, forward: cam.forward, right: cam.right, up: cam.up,
            }

            // Apply scene-dependent UI controls (radius slider range + scroll speed)
            // before the first light is placed, so the default light renders with an
            // in-distribution radius. Falls back to global slider defaults if camera.json
            // omits these (older bundles).
            this._applySceneControls(cam)

            // Dispose any previous inference + reset light state
            if (this.inference) { this.inference.dispose(); this.inference = null }
            // Cancel a pending wheel settle so it can't fire against the new scene.
            if (this._wheelSettleTimer != null) { clearTimeout(this._wheelSettleTimer); this._wheelSettleTimer = null }
            this._lights = []
            this._selectedLightId = null
            this._depth = null
            this._mode = 'surface'
            this.currentLightPos = null
            this._renderLightPanel()

            // Hide the canvas before reshaping it to the new aspect ratio — otherwise
            // the OLD scene's pixels get stretched into the new-aspect box for a few
            // frames until the first new frame paints. Revealed in _handleFrame.
            this._lastFrame = null
            this.els.renderCanvas.style.visibility = 'hidden'

            // Size canvas to native resolution, fit to container
            this.canvas.resize(W, H, this.els.canvasArea, this._canvasMargin())

            // Init WebGPU inference (always the dual-resident fused kernel).
            this.inference = new RelightLocalInference()
            // f16-during-dragging toggle (default on); read before initialize().
            this.inference.dragF16 = this.els.dragF16 ? this.els.dragF16.checked : true
            this.inference.attachFrameHandler(
                (data) => this._handleFrame(data),
                // Show in both channels: status line (desktop) + toast (visible on
                // mobile, where the statusbar is hidden).
                (err) => this._showError(`${err}`),
            )
            // Pipeline guard warnings + recovery status → visible toasts.
            this.inference.onWarning = (msg) => this._showToast(msg)
            // Frame-less quality transitions (end of a refine ladder) → HUD chip.
            // Reaching 'final' is also the natural COMMIT point for undo history:
            // every editing gesture (drag, wheel, nudge, radius) ends in one.
            this.inference.onQuality = (q) => {
                this._quality = q
                this._renderOverlay()
                if (q === 'final') this._pushHistory()
            }
            await this.inference.initialize(base)
            this.inference.draftMode = this.els.draftMode.value
            this.inference._camera = this.camera
            this._applyPowerState()

            // Quad bundles: reveal the orientation sliders + push the default orientation
            // to the pipeline. Sphere bundles hide them.
            const isQuad = this.inference?.pipeline?.lightType === 'quad'
            if (this.els.quadControls) this.els.quadControls.style.display = isQuad ? '' : 'none'
            if (isQuad) {
                this.els.quadYaw.value = '0'; this.els.quadPitch.value = '0'
                this.els.quadYawVal.textContent = '0°'; this.els.quadPitchVal.textContent = '0°'
                // Seed width/height sliders from the bundle's trained default; range spans
                // ~[0.4x, 1.6x] of it (≈ the trained band, e.g. 16 -> ~[7,25]).
                const q = this.inference.pipeline._quad || { width: 16, height: 16 }
                for (const [sl, vl, def] of [[this.els.quadWidth, this.els.quadWidthVal, q.width],
                                             [this.els.quadHeight, this.els.quadHeightVal, q.height]]) {
                    if (!sl) continue
                    const d = def || 16
                    sl.min = String(+(d * 0.4).toFixed(2)); sl.max = String(+(d * 1.6).toFixed(2))
                    sl.step = String(+(d / 100).toFixed(3)); sl.value = String(d)
                    vl.textContent = String(+d.toFixed(2))
                }
                this.inference.pipeline.setQuadLight({ normal: [0, 0, 1], up: [0, 1, 0], width: q.width, height: q.height })
            }

            // Wall-threshold slider: seed from the scene's baked default;
            // disabled when the scene has no density grid (clamp is fail-open).
            // Baked thresholds span orders of magnitude across scenes (~0.02 to
            // ~3) → the range adapts per scene.
            const density = this.inference._density
            this.els.densityThr.disabled = !density
            this.els.densityThrGroup.classList.toggle('disabled-group', !density)
            if (density) {
                const thr = density.threshold
                const max = Math.max(0.2, thr * 3)
                this.els.densityThr.min = 0
                this.els.densityThr.max = max
                this.els.densityThr.step = max / 200
                this.els.densityThr.value = thr
                this.els.densityThrVal.textContent = thr.toFixed(3)
            } else {
                this.els.densityThrVal.textContent = '–'
            }

            // Browser compiled WebGPU but rejected an optional shader (seen with
            // Firefox's WGSL compiler) → app runs degraded; show a notice.
            if (this.inference.compatWarning) {
                this.els.compatWarningText.textContent = this.inference.compatWarning
                this.els.compatWarning.classList.remove('hidden')
            }
            // initialize() may have turned f16 drafts off (no shader-f16, kernel
            // rejected, or measured slower than f32) — reflect that in the checkbox.
            // The change listener stays live, so it can still be forced back on.
            if (this.els.dragF16) this.els.dragF16.checked = this.inference.dragF16
            if (this.els.fp16Cache) this.els.fp16Cache.checked = !!this.inference._fp16Cache

            // GPU-present path: configure the canvas for direct WebGPU presentation
            // (no per-frame readback/putImageData). Falls back to the 2D draw path if
            // the canvas can't take a WebGPU context (e.g. it was already 2D, or the
            // browser/GPU rejects the storage-texture present pipeline).
            // HDR output: opt-in. `?hdr=1` forces it; `?hdr=0` forces it off; with
            // neither, auto-engage only on a display that reports HDR headroom. The
            // de-clamped composite needs a float canvas + extended tone-mapping, both
            // of which only Blink ships today — configureWebGPU verifies and degrades.
            const hdrParam = new URLSearchParams(location.search).get('hdr')
            const wantHDR = hdrParam === '1' ||
                (hdrParam !== '0' && window.matchMedia?.('(dynamic-range: high)')?.matches)
            let gpu = this.canvas.configureWebGPU(this.inference.getDevice(), wantHDR)
            if (gpu) {
                let ok = await this.inference.enablePresent(gpu.context, gpu.format, gpu.hdr)
                // If the HDR present pipeline failed to build, fall back to an SDR
                // canvas + present so the viewer still works (no float, no headroom).
                if (!ok && gpu.hdr) {
                    console.warn('[Relight] HDR present unavailable → retrying SDR')
                    gpu = this.canvas.configureWebGPU(this.inference.getDevice(), false)
                    if (gpu) ok = await this.inference.enablePresent(gpu.context, gpu.format, false)
                }
                const hdrTag = this.inference.presentHDR ? ' · HDR' : (wantHDR ? ' · HDR requested, SDR active' : '')
                console.debug(`[Relight] GPU-present path: ${ok ? 'enabled' : 'unavailable → readback'}${hdrTag}`)
                // Also surface the decision in the status line.
                this._presentTag = ok
                    ? (this.inference.presentHDR ? 'GPU·HDR' : (wantHDR ? 'GPU·SDR (HDR fell back)' : 'GPU·SDR'))
                    : 'readback·SDR'
            } else {
                this._presentTag = 'readback·SDR (no WebGPU canvas)'
            }

            // Sphere overlay + depth map
            this.sphereOverlay.init(this.els.overlayCanvas)
            // The SDR overlay sits over the HDR render canvas — boost gizmo opacity
            // so the bright scene doesn't bleed through and desaturate the strokes.
            this.sphereOverlay.setHDR(!!this.inference.presentHDR)
            this.sphereOverlay.setCamera(this.camera, this.depthMax, W, H)
            await this._loadDepthMap(`${base}/depth_map.png`, W, H)

            // Fresh scene → fresh undo history.
            this._history = []
            this._histIdx = -1

            // Restore precedence: a shared link (#s=…, consumed once) > this
            // scene's autosaved session > a fresh default light at image center.
            // The shared link wins so it opens the exact setup; then the hash is
            // cleared, handing persistence back to localStorage for later edits.
            const hashCfg = this._pendingHashConfig
            this._pendingHashConfig = null
            if (hashCfg && Array.isArray(hashCfg.lights) && hashCfg.lights.length > 0 &&
                (!hashCfg.scene || hashCfg.scene === name)) {
                await this._restoreState(hashCfg.lights, hashCfg.selected ?? null, hashCfg.layers ?? null, hashCfg.exposure ?? 1)
                this._pushHistory()
                this._clearHash()
                this._setStatus(`Scene "${name}" ready · ${W}×${H} · opened from shared link (${hashCfg.lights.length} light${hashCfg.lights.length !== 1 ? 's' : ''})`)
            } else if (preservedState && preservedState.lights.length > 0) {
                // Quad orientation/size rides per-light in the snapshot and is re-applied by
                // restoreLights (per-light) + _syncUIFromLight (selected → global/sliders), so
                // no pre-seed of the global quad is needed here.
                await this._restoreState(preservedState.lights, preservedState.selected, preservedState.layers, preservedState.exposure)
                this._pushHistory()
                const nLights = preservedState.lights.length
                this._setStatus(`Scene "${name}" ready · ${W}×${H} · ${nLights} light${nLights !== 1 ? 's' : ''} preserved`)
            } else {
                const saved = this._loadSavedSession()
                if (saved) {
                    await this._restoreState(saved.lights, saved.selected, saved.layers, saved.exposure)
                    this._pushHistory()   // baseline history entry
                    this._setStatus(`Scene "${name}" ready · ${W}×${H} · session restored (${saved.lights.length} light${saved.lights.length !== 1 ? 's' : ''})`)
                } else {
                    this.currentLightPos = [Math.floor(W / 2), Math.floor(H / 2)]
                    this._addNewLight()
                    this._setStatus(`Scene "${name}" ready · ${W}×${H}`)
                }
            }
        }
    }

    // Configure scene-dependent UI controls from camera.json. The relight MLP is
    // trained on a specific light-radius range; a radius far outside it (e.g. the
    // 33.34 global default vs a Mitsuba scene trained on 0.05–0.3) is out-of-
    // distribution and renders as garbage. So clamp the radius slider to the scene's
    // trained range and default to its midpoint, and set the free-mode scroll speed
    // to the scene-derived value. Both fields are optional: older bundles without
    // them keep the global slider defaults from index.html.
    _applySceneControls(cam) {
        const r = cam.radius_range
        if (Array.isArray(r) && r.length === 2 && r[1] > r[0]) {
            const [rmin, rmax] = r
            const mid = (rmin + rmax) / 2
            // Give the slider a little headroom beyond the trained max to allow
            // slightly larger lights, but keep the default at the trained mid.
            const sliderMax = rmax * 1.5
            // step ≈ 1% of the range, rounded to something sane for the value readout.
            const step = Math.max(0.001, (sliderMax - rmin) / 100)
            this.els.radius.min = String(rmin)
            this.els.radius.max = String(sliderMax)
            this.els.radius.step = String(step)
            this.els.radius.value = String(mid)
            this.els.radiusVal.textContent = mid.toFixed(this._radiusDecimals(step))
        } else {
            // No trained range for this scene → restore the HTML defaults. Without this,
            // switching from a small-scale scene (radius ~0.05–0.3) to a large scene
            // (radius ~7–25) would leave the slider capped far below the usable range.
            const d = this._sliderDefaults
            this.els.radius.min = d.radiusMin
            this.els.radius.max = d.radiusMax
            this.els.radius.step = d.radiusStep
            this.els.radius.value = d.radiusValue
            this.els.radiusVal.textContent = parseFloat(d.radiusValue).toFixed(2)
        }

        if (typeof cam.scroll_speed === 'number' && isFinite(cam.scroll_speed)) {
            // Clamp into the scroll-speed slider's [0.01, 0.5] range.
            const sp = Math.min(0.5, Math.max(0.01, cam.scroll_speed))
            this.els.depthSpeed.value = String(sp)
            this.els.depthSpeedVal.textContent = sp.toFixed(2)
        } else {
            // No scene-derived scroll speed → restore the HTML default.
            this.els.depthSpeed.value = this._sliderDefaults.scrollSpeed
            this.els.depthSpeedVal.textContent = parseFloat(this._sliderDefaults.scrollSpeed).toFixed(2)
        }
    }

    // Decimal places for the radius readout, scaled to the slider step so small-radius
    // scenes don't show "0.00" for every value.
    _radiusDecimals(step) {
        if (step >= 0.1) return 2
        if (step >= 0.01) return 3
        return 4
    }

    _loadDepthMap(url, W, H) {
        return new Promise((resolve) => {
            const img = new Image()
            img.onload = () => {
                const tmp = document.createElement('canvas')
                tmp.width = W
                tmp.height = H
                const ctx = tmp.getContext('2d')
                ctx.drawImage(img, 0, 0, W, H)
                const pixels = ctx.getImageData(0, 0, W, H).data
                // R channel: 255 = sky/infinity, [0..254] → [0..depthMax]
                const depthFloat = new Float32Array(W * H)
                for (let i = 0; i < W * H; i++) {
                    const v = pixels[i * 4]
                    depthFloat[i] = v >= 255 ? Infinity : (v / 254.0) * this.depthMax
                }
                this.sphereOverlay.setDepthMap(depthFloat)
                this._renderOverlay()
                resolve()
            }
            img.onerror = () => {
                console.warn('[Relight] depth_map.png failed to load — spheres will not depth-test')
                resolve()
            }
            img.src = url
        })
    }

    // Mobile overlay layout: coarse pointer (or the ?mobile URL parameter)
    // turns the side panel into a collapsible bottom sheet over a
    // full-viewport canvas; the scene picker MOVES from the (hidden) topbar
    // into the sheet — node relocation, not duplication, so ids stay unique.
    _setupMobileLayout() {
        const coarse = window.matchMedia('(pointer: coarse)')
        const forced = new URLSearchParams(location.search).has('mobile')
        const sceneControls = document.querySelector('.scene-controls')
        const apply = () => {
            const mobile = coarse.matches || forced
            document.body.classList.toggle('mobile', mobile)
            if (mobile) this.els.sheetSceneHost.appendChild(sceneControls)
            else document.getElementById('topbar').appendChild(sceneControls)
            // Sheet starts collapsed whenever the mode flips
            document.body.classList.remove('sheet-open')
        }
        apply()
        coarse.addEventListener('change', apply)
        this.els.sheetHandle.addEventListener('click', () => {
            document.body.classList.toggle('sheet-open')
        })
        // The ? at the start of the handle opens the gesture-help overlay instead
        // of toggling the sheet (stopPropagation keeps the handle's click off).
        this.els.sheetHelpBtn?.addEventListener('click', (e) => {
            e.stopPropagation()
            this._openGestureHelp()
        })

        // Quick-control button bar in the collapsed handle strip. On by default;
        // ?quickbar=0 disables it (see QUICKBAR_DEFAULT). Fully self-contained — it
        // builds its own DOM/CSS and talks to the app only through this adapter;
        // refreshed from _renderLightPanel via this.quickbar?.refresh().
        const qbParam = new URLSearchParams(location.search).get('quickbar')
        const quickbarOn = qbParam != null ? qbParam !== '0' : QUICKBAR_DEFAULT
        if (quickbarOn) {
            this.quickbar = new QuickControlPanel({
                handle: this.els.sheetHandle,
                mount: document.body,
                api: {
                    addLight: () => this._setAddLightMode(!this._addLightMode),
                    removeLight: () => this._handleKeyAction({ type: 'remove' }),
                    toggleLock: () => { if (this._selectedLightId != null) this._toggleLightLock(this._selectedLightId) },
                    toggleVisibility: () => { if (this._selectedLightId != null) this._toggleLightVisibility(this._selectedLightId) },
                    toggleOverlays: () => {
                        // Drive the existing "show spheres" checkbox (its change handler
                        // re-renders the overlay). While off, lights are unselectable (below).
                        const el = this.els.showSpheres
                        el.checked = !el.checked
                        el.dispatchEvent(new Event('change', { bubbles: true }))
                        this.quickbar?.refresh()
                    },
                    snapSurface: () => this._handleKeyAction({ type: 'toggle_mode' }),
                    toggleQuadAim: () => this._setQuadAimMode(!this._quadAimMode),
                    getState: () => ({
                        hasLights: this._lights.length > 0,
                        hasSelection: this._selectedLightId != null,
                        locked: this._selectedLightLocked(),
                        hidden: this._selectedLightId != null && this._lights.find(l => l.id === this._selectedLightId)?.visible === false,
                        lightType: this.inference?.pipeline?.lightType || 'sphere',
                        addMode: this._addLightMode,
                        surfaceMode: this._selectedLightId != null && this._mode === 'surface',
                        quadAim: this._quadAimMode,
                        overlaysHidden: !this.els.showSpheres.checked,
                    }),
                    color: {
                        getHS: () => [this.colorWheel.hue, this.colorWheel.saturation],
                        setHS: (h, s) => { this.colorWheel.setHS(h, s); this._updateSelectedColor() },
                    },
                    radiusEl: this.els.radius,
                    intensityEl: this.els.intensity,
                    exposureEl: this.els.exposure,   // global exposure (always available)
                    quad: { widthEl: this.els.quadWidth, heightEl: this.els.quadHeight },
                    // Depth has no DOM slider; drive the free-mode depth render path.
                    depth: {
                        get: () => {
                            const d = this._currentLightDepth()
                            return (d != null && d > 0) ? d : (this._depth > 0 ? this._depth : 1)
                        },
                        set: (d) => {
                            if (this._selectedLightId == null || !this.currentLightPos || this._selectedLightLocked()) return
                            this._setMode('free')   // adjusting depth disables snap-to-surface
                            this._depth = Math.max(0.01, d)
                            const [px, py] = this.currentLightPos
                            this._emitRender(px, py)   // draft; inference clamps to the valid interval
                        },
                        commit: () => { this._scheduleSettle(DRAG_SETTLE_MS); this._pushHistory() },
                    },
                },
            })
            // Quick bar present → quads drag to move and the rotation arcs stay
            // hidden (orientation is set via the aim/look-at control instead).
            this.sphereOverlay.setQuadModeControlled(true)
        }
    }

    // Phones have no room to spare around the image.
    _canvasMargin() {
        return document.body.classList.contains('mobile') ? 8 : 40
    }

    // Mobile gesture-controls help: slide in a semi-transparent panel
    // (body.help-open) INSTEAD of the menu; any subsequent tap dismisses it. A
    // click rather than a pointerdown, so the card can be scrolled on small
    // screens; the full-screen overlay keeps the tap from reaching the scene.
    _openGestureHelp() {
        document.body.classList.remove('sheet-open')   // help replaces the menu
        document.body.classList.add('help-open')
        document.getElementById('gesture-help').addEventListener('click', () => {
            document.body.classList.remove('help-open')
        }, { once: true })
    }

    // Power handling: hidden tab parks the inference's background work;
    // on battery the auto controller budgets 24 fps instead of 30. Listeners
    // target this.inference dynamically (it's recreated per scene), and
    // _applyPowerState re-applies after each scene init.
    _setupPowerHandling() {
        document.addEventListener('visibilitychange', () => {
            this.inference?.setHidden(document.hidden)
        })
        this._batteryFps = 30
        navigator.getBattery?.().then((battery) => {
            const update = () => {
                this._batteryFps = battery.charging ? 30 : 24
                this.inference?.setAutoBudget(this._batteryFps)
            }
            update()
            battery.addEventListener('chargingchange', update)
        }).catch(() => { /* API unavailable — stay at 30 */ })
    }

    _applyPowerState() {
        if (!this.inference) return
        this.inference.setAutoBudget(this._batteryFps ?? 30)
        this.inference.setHidden(document.hidden)
    }

    // === Canvas interaction ===

    _handleMouseDown(e) {
        if (!this.inference) return
        // Mobile: the FIRST canvas interaction requests fullscreen (needs a
        // user gesture). Once per session — exiting fullscreen afterwards is
        // respected (no re-request on every tap).
        if (!this._fsRequested && document.body.classList.contains('mobile') &&
            !document.fullscreenElement && document.documentElement.requestFullscreen) {
            this._fsRequested = true
            document.documentElement.requestFullscreen().catch(() => { /* denied is fine */ })
        }
        // Mobile: a canvas tap while the sheet is open just dismisses the sheet
        // (it must not also place/move a light).
        if (document.body.classList.contains('mobile') &&
            document.body.classList.contains('sheet-open')) {
            document.body.classList.remove('sheet-open')
            return
        }
        // Overlays/gizmos hidden = clean view: no canvas light interaction at all
        // (lights are invisible, so select/move/rotate/aim are disabled).
        if (!this.els.showSpheres.checked) return
        // A click/drag will settle itself on mouseup — cancel any pending settle
        // (wheel or previous mouseup) so it can't fire a final mid-drag.
        if (this._wheelSettleTimer != null) { clearTimeout(this._wheelSettleTimer); this._wheelSettleTimer = null }
        // Belt-and-braces: a stale queued position from a previous drag must
        // never be drained into this one (mouseup adopts it, but make sure).
        this.canvas.queuedPosition = null
        const [px, py] = this.canvas.getPixelCoordinates(e)

        // Add-light placement mode: the next click deposits a NEW light on the
        // surface under the cursor (inheriting the last-selected light's params;
        // emitAddLight resets visibility/lock and selects it), then exits the mode.
        // The gesture is fully consumed so the placement click can't also move a
        // light; a background / off-surface click is ignored and the mode stays armed.
        if (this._addLightMode) {
            if (this._addNewLight([px, py])) this._setAddLightMode(false)
            this._selectOnlyGesture = true
            return
        }

        // Quad AIM (look-at) mode: a click aims the selected quad's normal at the 3D
        // surface point under the cursor. Fully overrides select/move/rotate (you can't
        // select another light while aiming). Live drag-aim; commit final on release.
        if (this._quadAimMode && this.inference?.pipeline?.lightType === 'quad' && this._selectedLightId != null) {
            this._aimDragActive = true
            this._aimQuadAt(px, py, 'draft')
            return
        }

        // Quad gizmo intercept (drag-to-rotate via the arcs). With the quick bar
        // present, quads always drag to MOVE and orientation is set via the aim
        // control, so this block is skipped entirely. It survives only for the
        // ?quickbar=0 desktop opt-out, which has no aim button: pick on the arcs
        // (tolerance), falling through to a move if the cursor isn't on an arc.
        const quadModeControlled = !!this.quickbar
        const isQuadSel = this.inference?.pipeline?.lightType === 'quad' && this._selectedLightId != null
        if (isQuadSel && !quadModeControlled) {
            const sel = this._lights.find(l => l.id === this._selectedLightId)
            if (sel?.visible && sel?.position && this.imageSize) {
                const [H, W] = this.imageSize
                const dw = this.els.overlayCanvas.width, dh = this.els.overlayCanvas.height
                const dispX = px * dw / W, dispY = py * dh / H
                const pick = this.sphereOverlay.pickGizmoAxis(dispX, dispY, sel, dw, dh, false)
                if (pick) {
                    const q = sel.orientation || this.inference.pipeline._quad
                    this._gizmoDragActive = true
                    this._gizmoCircleU = pick.circleU
                    this._gizmoCircleV = pick.circleV
                    this._gizmoStartAngle = pick.angle
                    this._gizmoLastAngle = pick.angle
                    this._gizmoAccumAngle = 0
                    this._gizmoStartNormal = q.normal.slice()
                    this._gizmoStartUp = (q.up || [0, 1, 0]).slice()
                    if (pick.axis === 'pitch') {
                        // rotation axis = right = normalize(up × n), matching _quadBasis
                        const upIn = q.up || [0, 1, 0], ni = q.normal
                        let r = [upIn[1]*ni[2]-upIn[2]*ni[1], upIn[2]*ni[0]-upIn[0]*ni[2], upIn[0]*ni[1]-upIn[1]*ni[0]]
                        if (Math.hypot(r[0], r[1], r[2]) < 1e-6) r = [0, -ni[2], ni[1]]  // cross([1,0,0], n)
                        const rl = Math.hypot(r[0], r[1], r[2]) || 1
                        this._gizmoRotAxis = [r[0]/rl, r[1]/rl, r[2]/rl]
                    } else if (pick.axis === 'yaw') {
                        this._gizmoRotAxis = [0, 1, 0]
                    } else {
                        const nl = Math.hypot(q.normal[0], q.normal[1], q.normal[2]) || 1
                        this._gizmoRotAxis = [q.normal[0]/nl, q.normal[1]/nl, q.normal[2]/nl]
                    }
                    if (this._wheelSettleTimer != null) { clearTimeout(this._wheelSettleTimer); this._wheelSettleTimer = null }
                    return
                }
            }
        }

        // Click-to-select: a press landing on a DIFFERENT light's on-screen sphere selects
        // that light instead of moving the current one onto it (to move it there, DRAG it).
        // Empty space still places/moves the selected light below. Placed before the lock
        // guard so you can always switch away from a locked light by tapping another.
        {
            const hit = this._pickLightAt(px, py)
            if (hit != null && hit !== this._selectedLightId) {
                this._selectLight(hit)
                const sp = this._lightPixel(this._lights.find(l => l.id === hit)?.position)
                if (sp) this.currentLightPos = [Math.round(sp[0]), Math.round(sp[1])]
                // CONSUME the rest of this gesture: selecting another light must NOT also
                // move it (a tap's jitter would nudge it to the cursor) or rotate it. To
                // move/rotate the now-selected light, lift and start a fresh drag.
                this._selectOnlyGesture = true
                return
            }
        }
        // Locked selected light: block click-to-move/drag before any state changes.
        // (The inference layer also strips mutations — this guard just avoids
        // pointless renders and gives feedback.) Clicking with no lights still adds.
        if (this._lights.length > 0 && this._selectedLightLocked()) {
            this._setStatus('Light is locked — unlock it in the panel to move it')
            return
        }
        if (this._mode === 'surface') this._depth = null
        this._wasDraggingCanvas = true

        if (this._lights.length === 0) {
            this.currentLightPos = [px, py]
            this._addNewLight()
            return
        }
        if (this._selectedLightId != null) this._emitRender(px, py)
    }

    _handleMouseMove(e) {
        // This gesture only selected another light — ignore drag so it can't move/rotate it.
        if (this._selectOnlyGesture) return
        // Aim mode: live drag-aim — keep re-aiming at the surface point under the cursor.
        if (this._aimDragActive) {
            const [ax, ay] = this.canvas.getPixelCoordinates(e)
            this._aimQuadAt(ax, ay, 'draft')
            return
        }
        const [px, py] = this.canvas.getPixelCoordinates(e)

        // Gizmo drag: rotate the quad light orientation
        if (this._gizmoDragActive) {
            if (this.inference) this._handleGizmoDrag(px, py)
            return
        }

        if (this._selectedLightId == null || !this.inference) return
        if (this._selectedLightLocked()) return
        if (this._mode === 'surface') this._depth = null
        // A real drag must settle on release even when it began by click-selecting a light
        // (that path returns from _handleMouseDown without arming the flag). onMouseMove only
        // fires while dragging, so marking it here is safe.
        this._wasDraggingCanvas = true

        if (this.inference.pendingFrame) {
            this.canvas.queuedPosition = [px, py]
        } else {
            this._emitRender(px, py)
        }
    }

    // Quaternion [x,y,z,w] for a rotation of `theta` about unit axis `k`.
    _quatFromAxisAngle(k, theta) {
        const h = theta / 2, s = Math.sin(h)
        return [k[0]*s, k[1]*s, k[2]*s, Math.cos(h)]
    }

    // Rotate vector v by quaternion qr ([x,y,z,w]): v + 2·qv × (qv × v + w·v).
    _quatRotate(qr, v) {
        const qx = qr[0], qy = qr[1], qz = qr[2], qw = qr[3]
        const tx = 2 * (qy*v[2] - qz*v[1])
        const ty = 2 * (qz*v[0] - qx*v[2])
        const tz = 2 * (qx*v[1] - qy*v[0])
        return [
            v[0] + qw*tx + (qy*tz - qz*ty),
            v[1] + qw*ty + (qz*tx - qx*tz),
            v[2] + qw*tz + (qx*ty - qy*tx),
        ]
    }

    // Compute angle on a gizmo circle (in the plane defined by rotAxis) from a native pixel.
    _computeGizmoAngle(nativePx, nativePy, rotAxis, circleU, circleV, pos) {
        const cam = this.camera
        const rdx = (nativePx - cam.cx) / cam.fx * cam.right[0] + (nativePy - cam.cy) / cam.fy * (-cam.up[0]) + cam.forward[0]
        const rdy = (nativePx - cam.cx) / cam.fx * cam.right[1] + (nativePy - cam.cy) / cam.fy * (-cam.up[1]) + cam.forward[1]
        const rdz = (nativePx - cam.cx) / cam.fx * cam.right[2] + (nativePy - cam.cy) / cam.fy * (-cam.up[2]) + cam.forward[2]
        const ddn = rdx*rotAxis[0] + rdy*rotAxis[1] + rdz*rotAxis[2]
        if (Math.abs(ddn) < 1e-6) return null
        const origToPlane = rotAxis[0]*(pos[0]-cam.origin[0]) + rotAxis[1]*(pos[1]-cam.origin[1]) + rotAxis[2]*(pos[2]-cam.origin[2])
        const t = origToPlane / ddn
        if (t <= 0) return null
        const hx = cam.origin[0] + t*rdx - pos[0]
        const hy = cam.origin[1] + t*rdy - pos[1]
        const hz = cam.origin[2] + t*rdz - pos[2]
        return Math.atan2(hx*circleV[0]+hy*circleV[1]+hz*circleV[2], hx*circleU[0]+hy*circleU[1]+hz*circleU[2])
    }

    _handleGizmoDrag(nativePx, nativePy) {
        const sel = this._lights.find(l => l.id === this._selectedLightId)
        const q = sel?.orientation || this.inference?.pipeline?._quad
        if (!q || !sel?.position) { this._gizmoDragActive = false; return }

        const angle1 = this._computeGizmoAngle(nativePx, nativePy,
            this._gizmoRotAxis, this._gizmoCircleU, this._gizmoCircleV, sel.position)
        if (angle1 == null) return

        // Accumulate angle with wrapping to handle >180° drags
        let rawDelta = angle1 - this._gizmoLastAngle
        while (rawDelta > Math.PI) rawDelta -= 2 * Math.PI
        while (rawDelta < -Math.PI) rawDelta += 2 * Math.PI
        this._gizmoAccumAngle += rawDelta
        this._gizmoLastAngle = angle1

        // Gimbal-free rotation: compose ONE axis-angle quaternion (picked world axis ·
        // accumulated drag angle) and rotate the WHOLE captured start basis — normal AND up
        // together. Because the start orientation is the rotation's anchor, roll is never
        // discarded: pitch/yaw drags carry the up vector along instead of snapping it back to
        // world-Y (an Euler formulation would lose roll and gimbal-lock at pitch ±90°).
        const dq = this._quatFromAxisAngle(this._gizmoRotAxis, this._gizmoAccumAngle)
        let newNormal = this._quatRotate(dq, this._gizmoStartNormal)
        let newUp = this._quatRotate(dq, this._gizmoStartUp)
        const nl = Math.hypot(newNormal[0], newNormal[1], newNormal[2]) || 1
        newNormal = [newNormal[0]/nl, newNormal[1]/nl, newNormal[2]/nl]
        const ul = Math.hypot(newUp[0], newUp[1], newUp[2]) || 1
        newUp = [newUp[0]/ul, newUp[1]/ul, newUp[2]/ul]

        const orient = { normal: newNormal, up: newUp, width: q.width, height: q.height }
        this.inference.pipeline.setQuadLight(orient)
        this._wasDraggingCanvas = true
        // Coalesce the heavy per-move work — the overlay arc re-raster + the slider DOM
        // writes (lossy Euler readback) — to ONE rAF. A 120Hz pencil fires far more
        // pointermoves than display frames, and a full overlay raster + style recalc on
        // each would drop the framerate (position-drag relies on the frame-completion
        // overlay render instead, which still runs here too).
        this._gizmoSyncOrient = orient
        if (this._gizmoSyncRaf == null) {
            this._gizmoSyncRaf = requestAnimationFrame(() => {
                this._gizmoSyncRaf = null
                if (!this._gizmoDragActive) return
                this._syncQuadControlsFromOrientation(this._gizmoSyncOrient)
                this._renderOverlay()
            })
        }
        // No pixel/depth: gizmo only rotates the quad, it does not move the light.
        // Passing pixel without depth would snap the light to the scene surface.
        // orientation is passed explicitly so emitRender stores it per-light (not snapshotted from global).
        this.inference.emitRender({ light_id: this._selectedLightId, quality: 'draft', orientation: orient })
    }

    _handleMouseUp() {
        // End of an aim gesture: commit the (already-applied) orientation at full
        // quality + push undo history.
        if (this._aimDragActive) {
            this._aimDragActive = false
            if (this.inference && this._selectedLightId != null) {
                this.inference.emitRender({ light_id: this._selectedLightId, quality: 'final' })
                this._pushHistory()
            }
            return
        }
        // End of a select-only gesture (clicked another light): nothing to settle.
        if (this._selectOnlyGesture) { this._selectOnlyGesture = false; return }
        if (this._gizmoDragActive) {
            this._gizmoDragActive = false
            // Flush the coalesced overlay/slider update to the final orientation (the
            // last rAF may not have fired, or bailed once _gizmoDragActive cleared).
            if (this._gizmoSyncRaf != null) { cancelAnimationFrame(this._gizmoSyncRaf); this._gizmoSyncRaf = null }
            if (this._gizmoSyncOrient) { this._syncQuadControlsFromOrientation(this._gizmoSyncOrient); this._renderOverlay() }
            // Final render without pixel: orientation-only change, position must not move.
            if (this.inference && this._selectedLightId != null) {
                this.inference.emitRender({ light_id: this._selectedLightId, quality: 'final' })
            }
            this._wasDraggingCanvas = false
            return
        }
        if (!this._wasDraggingCanvas) return
        this._wasDraggingCanvas = false
        if (!this.inference || this._selectedLightId == null) return
        // Adopt a still-queued drag position: isDragging is already false, so
        // the frame-completion drain would never emit it — it would sit stale
        // and leak into the NEXT drag (brief jump back to an old position),
        // and the settle would render one position behind the cursor.
        if (this.canvas.queuedPosition) {
            const [px, py] = this.canvas.queuedPosition
            this.canvas.queuedPosition = null
            this._emitRender(px, py)   // also updates currentLightPos
        }
        if (this.currentLightPos == null) return
        // Debounced final on mouse release: re-grabbing within DRAG_SETTLE_MS
        // (next mousedown cancels the timer) never starts a final at all, so a
        // quick pause mid-editing can't stall the next drag.
        this._scheduleSettle(DRAG_SETTLE_MS)
    }

    _handleWheel(e) {
        if (!this.inference || this.currentLightPos == null) return
        if (this._selectedLightLocked()) return   // depth/radius frozen while locked

        // Two-finger gesture ended (RelightCanvas signals settle:true): fire the one
        // deferred final refine now. During the gesture every step is `transient` —
        // it renders a draft but cancels any pending settle, so a pause mid-gesture
        // can't kick off a refine that stalls the next step.
        if (e.settle) { this._gestureRadius = null; this._scheduleSettle(DRAG_SETTLE_MS); return }

        // Shift+wheel: adjust RADIUS instead of depth. Radius is a network
        // input (re-inference), so it rides the same draft + wheel-settle
        // machinery as depth; ±5% per tick (or the gesture's exact `scale`),
        // clamped to the slider's range.
        if (e.shiftKey) {
            const r = this.els.radius
            const dir = e.deltaY < 0 ? 1 : -1   // scroll up = grow
            // The slider rounds to its step, which would swallow a gesture's small
            // increments, so a gesture carries its own unrounded value.
            const current = (e.scale && this._gestureRadius) || parseFloat(r.value)
            const next = Math.min(parseFloat(r.max),
                Math.max(parseFloat(r.min), current * (e.scale ?? (1 + dir * 0.05))))
            if (e.scale) this._gestureRadius = next
            r.value = next
            this.els.radiusVal.textContent = next.toFixed(this._radiusDecimals(parseFloat(r.step)))
            const [px, py] = this.currentLightPos
            this._emitRender(px, py)   // draft frame with the new radius
            if (e.transient) this._cancelSettle()   // refine once the gesture ends
            else this._scheduleWheelSettle()
            return
        }
        // Scrolling/pinch enters free mode; seed depth from the current light.
        // Re-seed when depth is null OR non-positive, not just null: surface mode
        // caches the hit depth from each frame (see _handleFrame), which is ~0 for
        // a background pixel — and a cached 0 survives the Math.max(0.01,…) floor
        // below, starting free mode at the camera so the light would jump to
        // d≈0 on the first pinch. _currentLightDepth() is the light's true
        // camera-forward distance; if it's also unavailable, bail rather than
        // drive depth from a degenerate value.
        this._setMode('free')   // scrolling depth disables snap-to-surface
        if (this._depth == null || this._depth <= 0) this._depth = this._currentLightDepth()
        if (this._depth == null || this._depth <= 0) return
        const speed = parseFloat(this.els.depthSpeed.value) || 0.1
        const direction = e.deltaY < 0 ? -1 : 1  // -1 = inward, +1 = outward (deeper)
        // Wall guard: block scrolling further PAST a density limit (boolean flags only,
        // never overwrites this._depth -> no jitter). Symmetric: `clamped` = pinned at the
        // far/outer boundary (block deeper), `clampedInner` = pinned at the near/inner
        // boundary toward the camera (block closer). This stops this._depth from
        // accumulating past either edge, so reversing direction moves the light immediately
        // (no dead-zone) — without any per-tick depth sync that would fight the render.
        {
            const sel = this._lights.find(l => l.id === this._selectedLightId)
            if (sel && direction > 0 && sel.clamped) return
            if (sel && direction < 0 && sel.clampedInner) return
        }
        this._depth *= e.scale ?? (1 + direction * speed)
        this._depth = Math.max(0.01, this._depth)
        const [px, py] = this.currentLightPos
        this._emitRender(px, py)
        // Wheel has no terminal event like mouseup, so a scroll only ever emits
        // draft (f16 / partial-coverage) frames — the view never upgrades to full
        // quality and a checkerboard/quarter grid would stay half-filled until the
        // next click. Debounce a final render: once the wheel goes quiet, settle.
        if (e.transient) this._cancelSettle()   // refine once the gesture ends
        else this._scheduleWheelSettle()
    }

    // Emit one full-quality render after input goes quiet (wheel stop or
    // mouseup). The inference layer renders it as a preemptible refine ladder.
    _scheduleSettle(delayMs) {
        if (this._wheelSettleTimer != null) clearTimeout(this._wheelSettleTimer)
        this._wheelSettleTimer = setTimeout(() => {
            this._wheelSettleTimer = null
            if (!this.inference || this.currentLightPos == null || this._selectedLightId == null) return
            const [px, py] = this.currentLightPos
            this.inference.emitRender({
                light_id: this._selectedLightId,
                pixel: [px, py],
                radius: this._getRadius(),
                depth: this._mode === 'free' ? this._depth : null,
                color: this._getColorArray(),
                quality: 'final',
            })
        }, delayMs)
    }

    _scheduleWheelSettle() {
        this._scheduleSettle(WHEEL_SETTLE_MS)
    }

    // Cancel a pending settle without scheduling a new one. Two-finger gestures
    // render live drafts and must keep an already-armed settle from firing a
    // refine mid-gesture.
    _cancelSettle() {
        if (this._wheelSettleTimer != null) { clearTimeout(this._wheelSettleTimer); this._wheelSettleTimer = null }
    }

    // 'toggle_mode' ('s' key) flips surface ↔ free; 'snap_surface' (touch
    // double-tap) only ever goes free → surface, so an accidental double-tap
    // in surface mode can't dump the light into free mode.
    _handleKeyAction(action) {
        if (!this.inference) return
        switch (action.type) {
            case 'toggle_mode':
            case 'snap_surface':
                if (this._mode === 'free') {
                    this._setMode('surface')
                    if (this.currentLightPos && this._selectedLightId != null) {
                        this._depth = null
                        const [px, py] = this.currentLightPos
                        this._emitRender(px, py)
                    }
                } else if (action.type === 'toggle_mode') {
                    // Surface → free: the light keeps its current (surface) depth and
                    // becomes a free-depth light right there, ready to scroll/move.
                    this._setMode('free')
                    // Seed free-mode depth from the selected light's surface position
                    // so the first scroll has a positive depth to scale. Same
                    // degenerate-depth guard as _handleWheel: a cached surface depth
                    // of ~0 (background pixel) would otherwise enter free mode at d≈0.
                    if (this._depth == null || this._depth <= 0) this._depth = this._currentLightDepth()
                    // COMMIT the free-depth to the light (sets light.depth non-null at
                    // its current position) so toggling off persists: re-selecting it
                    // stays free, and a later edit won't re-snap it. Reconstructs the
                    // same world point, so the light doesn't visibly move.
                    if (this.currentLightPos && this._selectedLightId != null && this._depth > 0) {
                        const [px, py] = this.currentLightPos
                        this._emitRender(px, py)
                    }
                    this._renderOverlay()
                }
                break
            case 'nudge': {
                const step = action.big ? 10 : 1
                this._nudgeSelected(action.dx * step, action.dy * step)
                break
            }
            case 'remove':
                if (this._selectedLightLocked()) {
                    this._setStatus('Light is locked — unlock it in the panel to remove it')
                } else {
                    this._removeLight()
                }
                break
            case 'select': {
                const light = this._lights[action.index]
                if (light) this._selectLight(light.id)
                break
            }
            case 'compare':
                // Hold B: show the unlit albedo ("before relighting"); release restores.
                this.inference.previewComposite(action.down ? 'base' : null)
                break
            case 'exposure': {
                // r / Shift+R: ±5% per press (key repeat ramps). History commits
                // once the keys go quiet, not per press.
                const step = action.dir > 0 ? 1.05 : 1 / 1.05
                this._applyExposure(this.inference.exposure * step)
                clearTimeout(this._exposureCommitTimer)
                this._exposureCommitTimer = setTimeout(() => this._pushHistory(), 400)
                break
            }
            case 'undo':
                this._undo()
                break
            case 'redo':
                this._redo()
                break
        }
    }

    // Arrow-key nudge: a draft render per step (latest-wins queueing handles
    // key repeat), then the usual settle upgrades to final when keys go quiet.
    _nudgeSelected(dx, dy) {
        if (this._selectedLightId == null || !this.currentLightPos || !this.imageSize) return
        if (this._selectedLightLocked()) {
            this._setStatus('Light is locked — unlock it in the panel to move it')
            return
        }
        const [H, W] = this.imageSize
        const px = Math.max(0, Math.min(W - 1, this.currentLightPos[0] + dx))
        const py = Math.max(0, Math.min(H - 1, this.currentLightPos[1] + dy))
        this._emitRender(px, py)
        this._scheduleSettle(DRAG_SETTLE_MS)
    }

    /** Depth (along camera forward axis) of the selected light's 3D position. */
    _currentLightDepth() {
        if (!this.camera) return null
        const light = this._lights.find(l => l.id === this._selectedLightId)
        const pos = light?.position
        if (!pos) return null
        const o = this.camera.origin, f = this.camera.forward
        const d = (pos[0] - o[0]) * f[0] + (pos[1] - o[1]) * f[1] + (pos[2] - o[2]) * f[2]
        return d > 0 ? d : null
    }

    // Project a 3D world position to native pixel coords through the live camera (the
    // inverse of a click's pixel→ray; mirrors SphereOverlayRenderer's projection). Returns
    // null if the point is behind the camera.
    _lightPixel(pos) {
        const c = this.camera
        if (!c || !pos) return null
        const vx = pos[0] - c.origin[0], vy = pos[1] - c.origin[1], vz = pos[2] - c.origin[2]
        const depth = vx * c.forward[0] + vy * c.forward[1] + vz * c.forward[2]
        if (depth <= 0) return null
        const xCam = vx * c.right[0] + vy * c.right[1] + vz * c.right[2]
        const yCam = -(vx * c.up[0] + vy * c.up[1] + vz * c.up[2])
        return [c.fx * xCam / depth + c.cx, c.fy * yCam / depth + c.cy]
    }

    // Click-to-select pick: the id of the nearest
    // VISIBLE light whose on-screen sphere the point (native px) falls within — the sphere's
    // projected radius plus a floor so small / distant lights stay tappable — or null for empty
    // space. Used by _handleMouseDown to select a light instead of teleporting the current one.
    _pickLightAt(px, py) {
        const c = this.camera
        if (!c || !this.imageSize) return null
        if (!this.els.showSpheres.checked) return null   // overlays hidden → lights unselectable
        const floor = Math.max(12, 0.02 * Math.min(this.imageSize[0], this.imageSize[1]))
        const isQuad = this.inference?.pipeline?.lightType === 'quad'
        let best = null, bestD = Infinity
        for (const l of this._lights) {
            if (!l.position) continue   // hidden lights are drawn (greyed) and stay selectable
            const vx = l.position[0] - c.origin[0], vy = l.position[1] - c.origin[1], vz = l.position[2] - c.origin[2]
            const depth = vx * c.forward[0] + vy * c.forward[1] + vz * c.forward[2]
            if (depth <= 0) continue
            const sx = c.fx * (vx * c.right[0] + vy * c.right[1] + vz * c.right[2]) / depth + c.cx
            const sy = c.fy * (-(vx * c.up[0] + vy * c.up[1] + vz * c.up[2])) / depth + c.cy
            const d = Math.hypot(sx - px, sy - py)
            // World half-extent of the light's on-screen footprint: a quad uses HALF its
            // larger side (its radius field is unrelated to its size); a sphere uses its radius.
            let worldExtent = l.radius || 0.2
            if (isQuad) {
                const o = l.orientation || this.inference.pipeline._quad
                if (o) worldExtent = Math.max(o.width, o.height) / 2
            }
            const tol = Math.max(floor, Math.abs(c.fx * worldExtent / depth) * 1.1)
            if (d <= tol && d < bestD) { bestD = d; best = l.id }
        }
        return best
    }

    // === Inference emission ===

    _emitRender(px, py) {
        if (!this.inference || this._selectedLightId == null) return
        this.inference.emitRender({
            light_id: this._selectedLightId,
            pixel: [px, py],
            radius: this._getRadius(),
            depth: this._mode === 'free' ? this._depth : null,
            color: this._getColorArray(),
            quality: 'draft',
        })
        this.currentLightPos = [px, py]
        this.canvas.queuedPosition = null
    }

    // Add a light. With no arg it lands at the selected light's pixel (or image
    // centre). With `placePixel` (the add-placement mode),
    // it deposits the light on the SURFACE under that pixel; a background / off-
    // surface pixel returns false (caller keeps the mode armed). The new light
    // inherits the current radius/color (NOT depth — a placed light is a SURFACE
    // light, see below); emitAddLight resets its visibility/lock and selects it.
    // Returns true if a light was added.
    _addNewLight(placePixel = null) {
        if (!this.inference) return false
        let px, py, position = null
        // A placed light sits ON the surface, so it must NOT inherit the previously
        // selected light's free-depth — otherwise depth=that light's depth and the
        // first scroll/pinch teleports it there. Without placePixel the current mode is kept.
        let depth = this._mode === 'free' ? this._depth : null
        if (placePixel) {
            [px, py] = placePixel
            const p = this.inference._resolvePositionSmooth([px, py], 1)
            if (!p || (p[0] === 0 && p[1] === 0 && p[2] === 0)) return false   // background / no surface → ignore
            position = p
            depth = null   // surface light
        } else if (this.currentLightPos) {
            [px, py] = this.currentLightPos
        } else if (this.imageSize) {
            const [H, W] = this.imageSize
            px = Math.floor(W / 2); py = Math.floor(H / 2)
        } else return false

        // New lights join the selected layer (= layer of the selected light).
        const selectedLayer = this._lights.find(l => l.id === this._selectedLightId)?.layer ?? 0
        this.inference.emitAddLight({
            pixel: [px, py],
            ...(position ? { position } : {}),
            radius: this._getRadius(),
            color: this._getColorArray(),
            depth,
            layer: selectedLayer,
        })
        // Re-seat the 2D interaction state onto the NEW light. _handleFrame syncs the
        // light list + selection but NOT currentLightPos/_depth/_mode, so without this
        // a depth scroll would read the PREVIOUS light's pixel/depth and teleport the
        // new one. A placed light is on the surface → surface mode, depth re-derived.
        if (placePixel) {
            this._selectedLightId = this.inference._selectedLightId
            this.currentLightPos = [px, py]
            this._depth = null
            this._setMode('surface')
        }
        this._pushHistory()
        return true
    }

    // Single chokepoint for the surface↔free interaction mode, so the "S" (snap to
    // surface) button can reflect it: yellow in 'surface', grey in 'free'. Routing
    // every mode write through here means a depth scroll/drag (→ free) greys the
    // button automatically, and the manual toggle / selection sync update it too.
    _setMode(mode) {
        this._mode = mode
        this.quickbar?.refresh()
    }

    // Add-light placement mode: latched on the quick-bar "+" (yellow while armed).
    // The next canvas click places a new light on the surface (see _handleMouseDown).
    // Mutually exclusive with quad aim — both are latched canvas-click overrides.
    _setAddLightMode(on) {
        this._addLightMode = on
        if (on && this._quadAimMode) this._setQuadAimMode(false)
        this._setStatus(on ? 'Add light: click a point on the surface to place it — tap + to cancel' : '')
        this.lightPanel?.setAddArmed(on)
        this.quickbar?.refresh()
    }

    _removeLight(id = this._selectedLightId) {
        if (!this.inference || id == null) return
        this.inference.emitRemoveLight({ light_id: id })
        this._pushHistory()
    }

    _selectLight(id) {
        if (!this.inference) return
        this.inference.emitSelectLight({ light_id: id })
        this._selectedLightId = id
        this._syncUIFromLight(id)
        this._renderLightPanel()
    }

    _toggleLightVisibility(id) {
        if (!this.inference) return
        this.inference.emitToggleVisibility({ light_id: id })
        this._pushHistory()
    }

    // Rename/lock don't produce a frame, and frames carry copies — so re-snapshot
    // the lights from the inference state or the panel would render stale objects
    // until the next rendered frame.
    _renameLight(id, name) {
        if (!this.inference) return
        this.inference.emitRenameLight({ light_id: id, name })
        this._lights = this.inference.lightsSnapshot()
        this._renderLightPanel()
        this._pushHistory()
    }

    _toggleLightLock(id) {
        if (!this.inference) return
        this.inference.emitToggleLock({ light_id: id })
        this._lights = this.inference.lightsSnapshot()
        this._renderLightPanel()
        this._pushHistory()
    }

    _selectedLightLocked() {
        const light = this._lights.find(l => l.id === this._selectedLightId)
        return !!(light && (light.locked || this._layers[light.layer ?? 0]?.locked))
    }

    // Single place that repaints the light list AND the "Light · <name>" section
    // header, so the two can't drift apart across the three update paths
    // (scene reset, selection, frame-carried light state).
    _renderLightPanel() {
        this.lightPanel.render(this._lights, this._layers, this._selectedLightId)
        const light = this._lights.find(l => l.id === this._selectedLightId)
        const locked = !!(light && (light.locked || this._layers[light.layer ?? 0]?.locked))
        this.els.selectedLightName.textContent = light ? `· ${light.name}` : '· none'
        this.els.selectedLightLock.classList.toggle('hidden', !locked)
        // Locked light (own lock OR layer lock): dim + disable the frozen controls.
        this.els.lightSection.classList.toggle('locked', locked)
        // Optional quick bar: re-sync its enabled/greyed state + lock glyph. Inert
        // (optional chaining) when the bar is disabled.
        this.quickbar?.refresh()
    }

    // Quad look-at mode: while on, a click aims the selected quad's normal at the 3D
    // surface point under the cursor. The rotation arcs are hidden while aiming.
    _setQuadAimMode(on) {
        this._quadAimMode = on
        this._aimDragActive = false
        if (on && this._addLightMode) this._setAddLightMode(false)
        this.sphereOverlay.setQuadAimMode(on)
        this._setStatus(on ? 'Quad aim: click a point to aim the light at it — tap 🎯 to exit'
                           : 'Quad: drag to move the light')
        this._renderOverlay()
        this.quickbar?.refresh()
    }

    // Aim the selected quad's normal at the 3D surface point under pixel (px,py).
    // Reuses the same pixel→world surface lookup as light placement (_resolvePosition,
    // the per-pixel first-visible-position buffer). Ignored for a background pixel or
    // when the target coincides with the light (degenerate direction).
    _aimQuadAt(px, py, quality) {
        if (!this.inference || this._selectedLightId == null || this._selectedLightLocked()) return
        const sel = this._lights.find(l => l.id === this._selectedLightId)
        if (!sel?.position || this.inference.pipeline?.lightType !== 'quad') return
        // 3×3 depth-averaged surface point: smooths the flickery first-hit depth
        // through fog so the aim direction doesn't jitter while dragging.
        const aim = this.inference._resolvePositionSmooth([px, py], 1)
        if (!aim) return
        let nx = aim[0] - sel.position[0], ny = aim[1] - sel.position[1], nz = aim[2] - sel.position[2]
        const len = Math.hypot(nx, ny, nz)
        if (!(len > 1e-4) || !Number.isFinite(len)) return   // background / degenerate → ignore
        nx /= len; ny /= len; nz /= len
        const q = sel.orientation || this.inference.pipeline._quad || { width: 16, height: 16 }
        const orient = { normal: [nx, ny, nz], up: [0, 1, 0], width: q.width, height: q.height }
        this.inference.pipeline.setQuadLight(orient)
        this._syncQuadControlsFromOrientation(orient)
        this.inference.emitRender({ light_id: this._selectedLightId, quality, orientation: orient })
    }

    // Re-snapshot lights + layers from the inference and repaint (for
    // frame-less mutations — rename/lock/layer ops produce no frame).
    _refreshPanelState() {
        if (!this.inference) return
        this._lights = this.inference.lightsSnapshot()
        this._layers = this.inference.layersSnapshot()
        this._selectedLightId = this.inference._selectedLightId
        this._renderLightPanel()
    }

    // === Layer operations ===

    _addLayer() {
        if (!this.inference) return
        if (this.inference.emitAddLayer() == null) {
            this._showToast('Layer limit reached (10)')
            return
        }
        this._refreshPanelState()
        this._pushHistory()
    }

    _removeLayer(idx) {
        if (!this.inference) return
        if (!this.inference.emitRemoveLayer(idx)) {
            this._setStatus('Cannot delete layer: locked, contains locked lights, or last layer')
            return
        }
        this._refreshPanelState()
        this._pushHistory()
    }

    _renameLayer(idx, name) {
        if (!this.inference) return
        this.inference.emitRenameLayer(idx, name)
        this._refreshPanelState()
        this._pushHistory()
    }

    _toggleLayerVisibility(idx) {
        if (!this.inference) return
        this.inference.emitToggleLayerVisibility(idx)
        this._refreshPanelState()
        this._pushHistory()
    }

    _toggleLayerLock(idx) {
        if (!this.inference) return
        this.inference.emitToggleLayerLock(idx)
        this._refreshPanelState()
        this._pushHistory()
    }

    _moveLightToLayer(id, idx) {
        if (!this.inference) return
        if (!this.inference.emitMoveLightToLayer(id, idx)) {
            this._setStatus('Cannot move: light or target layer is locked')
            return
        }
        this._refreshPanelState()
        this._pushHistory()
    }

    // Per-layer gain ("layer exposure"): live recomposite while dragging the
    // header slider; history commit + panel refresh on release only (a refresh
    // mid-drag would replace the slider DOM under the pointer).
    _setLayerGain(idx, value, commit) {
        if (!this.inference) return
        this.inference.emitSetLayerGain(idx, value)
        if (commit) {
            this._refreshPanelState()
            this._pushHistory()
        }
    }

    // Global exposure: sets the inference value (clamped there) and mirrors
    // the slider + readout. Used by the slider AND the r/Shift+R keys.
    _applyExposure(value) {
        if (!this.inference) return
        this.inference.setExposure(value)
        this._syncExposureUI()
    }

    _syncExposureUI() {
        if (!this.inference) return
        const e = this.inference.exposure
        this.els.exposure.value = e
        this.els.exposureVal.textContent = e.toFixed(2)
    }

    // Reset: clear this scene's saved session and start over with the default
    // center light (the same state a never-visited scene loads into). Goes
    // through the restore path, so even locked lights/layers are cleared —
    // and it lands on the undo stack, so Cmd+Z brings everything back.
    async _resetScene() {
        if (!this.inference || !this.imageSize) return
        try { localStorage.removeItem(this._sessionKey()) } catch (_) { /* private mode */ }
        await this._restoreState([], null, [{ name: 'Layer 1', visible: true, locked: false }])
        const [H, W] = this.imageSize
        this.currentLightPos = [Math.floor(W / 2), Math.floor(H / 2)]
        this._addNewLight()   // renders + pushes history (undoable reset)
        this._setStatus('Scene reset — Cmd+Z to undo')
    }

    // === Frame handling ===

    _handleFrame(data) {
        if (!data || typeof data !== 'object' || data.img === undefined) return

        if (data.quality) this._quality = data.quality
        if (data.layers) this._layers = data.layers
        if (data.depth >= 0 && this._mode === 'surface') this._depth = data.depth
        if (data.lights) {
            this._lights = data.lights
            this._selectedLightId = data.selected
            this._renderLightPanel()
            // NOTE: free mode deliberately does NOT write this._depth from the frame.
            // Frames are async + latest-wins-queued; a delayed frame echoing an older
            // depth could overwrite this._depth backward after a newer scroll, making the
            // light jitter. this._depth is owned by scroll input; the inference clamps each
            // render so the light still stops at the wall.
        }

        // GPU-present frame: the canvas was already painted on the GPU (no pixels to
        // draw). Still drain queued drag + refresh overlay, just skip the CPU blit.
        if (data.presented) {
            this._revealCanvas()  // first new-scene frame is now on the canvas
            if (this.canvas.queuedPosition && this.canvas.isDragging) {
                const [px, py] = this.canvas.queuedPosition
                this.canvas.queuedPosition = null
                this._emitRender(px, py)
            }
            this._renderOverlay()
            return
        }

        // Select-only update (no image): just refresh overlay
        if (data.img === null) {
            this._renderOverlay()
            return
        }

        // Drain queued drag position
        if (this.canvas.queuedPosition && this.canvas.isDragging) {
            const [px, py] = this.canvas.queuedPosition
            this.canvas.queuedPosition = null
            this._emitRender(px, py)
        }

        if (data.mime === 'image/raw_rgba' && data.width && data.height) {
            try {
                const imageData = new ImageData(
                    new Uint8ClampedArray(data.img.buffer || data.img),
                    data.width, data.height,
                )
                this.canvas.drawImageData(imageData)
                this._lastFrame = imageData
                this._revealCanvas()  // first new-scene frame is now on the canvas
            } catch (e) {
                console.error('[Relight] failed to render frame', e)
            }
        }
        this._renderOverlay()
    }

    // Reveal the render canvas once the first frame of a freshly-loaded scene has
    // painted (it's hidden during load so the old scene isn't shown stretched into
    // the new aspect-ratio box). Idempotent.
    _revealCanvas() {
        if (this.els.renderCanvas.style.visibility === 'hidden') {
            this.els.renderCanvas.style.visibility = 'visible'
        }
    }

    _renderOverlay() {
        const oc = this.els.overlayCanvas
        if (!oc) return
        const ctx = oc.getContext('2d')
        ctx.clearRect(0, 0, oc.width, oc.height)

        if (this.els.showSpheres.checked && this.sphereOverlay.ready) {
            // Quad bundles: draw the oriented-rectangle gizmo (global orientation/size from
            // the pipeline) instead of spheres. Null for sphere bundles → spheres as before.
            const p = this.inference?.pipeline
            this.sphereOverlay.setQuad(p && p.lightType === 'quad' ? p._quad : null)
            this.sphereOverlay.render(this._lights, this._selectedLightId)
        }
        if (this.inference) {
            // Bottom-right badge: the active draft strategy. In auto mode show
            // the live rung the controller picked; manual modes show their label.
            const opt = this.els.draftMode.selectedOptions[0]
            const draftLabel = this.els.draftMode.value === 'auto'
                ? (this.inference.autoRungName ? `auto · ${this.inference.autoRungName}` : 'auto')
                : (opt ? opt.textContent : this.els.draftMode.value)
            this.overlay.draw(ctx, oc.width, oc.height, {
                fps: this.inference.fps,
                latency: this.inference.latency,
                mode: this._mode,
                depth: this._depth,
                lightCount: this._lights.length,
                quality: this._quality,
                draftLabel,
                // Density-clamp wall cue: the selected light is pinned at the
                // valid-region boundary.
                clamped: !!this._lights.find(l => l.id === this._selectedLightId)?.clamped,
            })
        }
    }

    _handleResize() {
        if (!this.imageSize) return
        const [H, W] = this.imageSize
        this.canvas.resize(W, H, this.els.canvasArea, this._canvasMargin())
        if (this.canvas.usingWebGPU) {
            // WebGPU-present canvas: no cached ImageData; repaint via a fresh render.
            if (this._selectedLightId != null && this.currentLightPos) {
                const [px, py] = this.currentLightPos
                this.inference?.emitRender({ light_id: this._selectedLightId, pixel: [px, py], quality: 'final' })
            }
        } else if (this._lastFrame) {
            if (this._lastFrame instanceof ImageData) this.canvas.drawImageData(this._lastFrame)
            else this.canvas.drawImage(this._lastFrame)
        }
        this.sphereOverlay.init(this.els.overlayCanvas)
        this._renderOverlay()
    }

    // === Control panel ===

    _setupControlListeners() {
        const e = this.els
        e.intensity.addEventListener('input', () => {
            e.intensityVal.textContent = parseFloat(e.intensity.value).toFixed(2)
            this._updateSelectedColor()
        })
        e.radius.addEventListener('input', () => {
            e.radiusVal.textContent = parseFloat(e.radius.value).toFixed(2)
            this._updateSelectedLight()
        })
        // Quad-light orientation sliders (visible only for quad bundles). Yaw/pitch
        // define the quad normal; up is world-Y, Gram-Schmidt'd in setQuadLight. Changing
        // orientation invalidates the per-light radiance cache, so re-render like radius.
        const onQuadOrient = () => {
            const yaw = parseFloat(e.quadYaw.value) * Math.PI / 180
            const pitch = parseFloat(e.quadPitch.value) * Math.PI / 180
            const cp = Math.cos(pitch)
            const normal = [Math.sin(yaw) * cp, Math.sin(pitch), Math.cos(yaw) * cp]
            e.quadYawVal.textContent = `${e.quadYaw.value}°`
            e.quadPitchVal.textContent = `${e.quadPitch.value}°`
            this.inference?.pipeline?.setQuadLight?.({ normal, up: [0, 1, 0] })
            this._updateSelectedLight()
        }
        if (e.quadYaw) e.quadYaw.addEventListener('input', onQuadOrient)
        if (e.quadPitch) e.quadPitch.addEventListener('input', onQuadOrient)
        // Quad size sliders (width/height). Like orientation, this changes a frame param
        // baked into the per-light cache, so re-render via _updateSelectedLight().
        const onQuadSize = () => {
            const width = parseFloat(e.quadWidth.value), height = parseFloat(e.quadHeight.value)
            e.quadWidthVal.textContent = String(width)
            e.quadHeightVal.textContent = String(height)
            this.inference?.pipeline?.setQuadLight?.({ width, height })
            this._updateSelectedLight()
        }
        if (e.quadWidth) e.quadWidth.addEventListener('input', onQuadSize)
        if (e.quadHeight) e.quadHeight.addEventListener('input', onQuadSize)
        e.depthSpeed.addEventListener('input', () => {
            e.depthSpeedVal.textContent = parseFloat(e.depthSpeed.value).toFixed(2)
        })
        // "f16 during dragging" toggle. Both kernels are co-resident, so this is a free
        // per-frame flag — no reload. Final-quality frames are always f32 regardless.
        // Re-render the current view so toggling is immediately visible at rest.
        if (e.dragF16) {
            e.dragF16.addEventListener('change', () => {
                if (this.inference) this.inference.dragF16 = e.dragF16.checked
                if (this._selectedLightId != null && this.currentLightPos) {
                    const [px, py] = this.currentLightPos
                    this.inference.emitRender({ light_id: this._selectedLightId, pixel: [px, py], quality: 'final' })
                }
            })
        }
        if (e.fp16Cache) {
            e.fp16Cache.addEventListener('change', () => {
                // The cache format is fixed at pipeline init (buffer size + shader
                // transform), so changing it reloads the scene. Persist the choice
                // so it survives the reload + future launches (fp16CacheRequested
                // reads localStorage in _initGPU — the address bar is hidden in the
                // mobile fullscreen app, so a URL param isn't reachable there).
                try { localStorage.setItem('relight_fp16cache', e.fp16Cache.checked ? '1' : '0') } catch (_) { /* private mode */ }
                this._showToast(`fp16 cache ${e.fp16Cache.checked ? 'on' : 'off'} — reloading scene…`)
                this._loadSelectedScene()
            })
        }
        e.showSpheres.addEventListener('change', () => this._renderOverlay())
        // Global exposure: recomposite-only; history commit on release.
        e.exposure.addEventListener('input', () => this._applyExposure(parseFloat(e.exposure.value)))
        e.exposure.addEventListener('change', () => this._pushHistory())
        e.exportPng.addEventListener('click', () => this._exportPNG())
        e.exportExr.addEventListener('click', () => this._exportEXR())
        e.copyLink?.addEventListener('click', () => this._copyShareLink())
        e.healthBtn?.addEventListener('click', () => this._openHealthDialog())
        // Density wall threshold: live-tunes the free-mode movement clamp.
        // Deliberately NOT part of undo/session state — it's constraint tuning,
        // not lighting.
        e.densityThr.addEventListener('input', () => {
            const v = parseFloat(e.densityThr.value)
            e.densityThrVal.textContent = v.toFixed(3)
            this.inference?.setDensityThreshold(v)
        })
        // Undo-history commit points for recomposite-only edits ('change' fires
        // on slider release; the wheel commits on pointerup). Radius commits via
        // its final render reaching 'final' quality, but push here too (deduped).
        e.intensity.addEventListener('change', () => this._pushHistory())
        e.radius.addEventListener('change', () => this._pushHistory())
        e.colorWheel.addEventListener('pointerup', () => this._pushHistory())
        // Layer membership + subtract sign live in the composite multiply →
        // recomposite-only, same fast path as color.
        e.lightSubtract.addEventListener('change', () => {
            if (this._selectedLightId == null || this._selectedLightLocked()) return
            this.inference?.emitColorUpdate({ light_id: this._selectedLightId, subtract: e.lightSubtract.checked })
            this._lights = this.inference.lightsSnapshot()
            this._renderLightPanel()
            this._pushHistory()
        })
        // Collapsed-summary badge mirrors the draft mode (short label, no parenthetical).
        const updateModeBadge = () => {
            const opt = e.draftMode.selectedOptions[0]
            e.perfModeBadge.textContent = opt ? opt.textContent.split(' (')[0] : ''
        }
        updateModeBadge()
        e.draftMode.addEventListener('change', () => {
            if (this.inference) {
                this.inference.draftMode = e.draftMode.value
                this.inference._checkerboardPrimed = false
            }
            updateModeBadge()
            this._renderOverlay()   // bottom-right draft badge tracks the select
        })
    }

    // Radius changes the network input → must re-run inference.
    _updateSelectedLight() {
        if (!this.inference || this._selectedLightId == null || this._selectedLightLocked()) return
        // Slider 'input' fires continuously while dragging. Emit a coalesced DRAFT
        // per tick — NOT 'final': a full refine ladder every tick would make the
        // radius (and quad size/orientation) sliders sluggish — then upgrade to
        // final once the slider goes quiet (release/pause) via the shared
        // wheel-settle. Mirrors the wheel/pinch radius path; the 'change' listener
        // still pushes history on release.
        const payload = {
            light_id: this._selectedLightId,
            radius: this._getRadius(),
            color: this._getColorArray(),
            quality: 'draft',
        }
        // Quad bundle: carry the current orientation (normal/up/WIDTH/HEIGHT) so the
        // size & orientation sliders actually take effect. emitRender otherwise
        // PRESERVES the light's stored orientation (it won't clobber it with the
        // global _quad), so a width/height change to _quad alone would be ignored.
        // _quad is kept in sync with the selected
        // light (onQuadSize/onQuadOrient update it before this; _syncUIFromLight on
        // select), so writing it back is correct.
        const q = this.inference.pipeline?._quad
        if (this.inference.pipeline?.lightType === 'quad' && q) {
            payload.orientation = { normal: q.normal, up: q.up, width: q.width, height: q.height }
        }
        this.inference.emitRender(payload)
        this._scheduleWheelSettle()
    }

    // Color/intensity are applied in the composite pass only → skip inference,
    // just re-composite from cached per-light radiance (~1.5ms vs a full frame).
    _updateSelectedColor() {
        if (!this.inference || this._selectedLightId == null || this._selectedLightLocked()) return
        this.inference.emitColorUpdate({
            light_id: this._selectedLightId,
            color: this._getColorArray(),
        })
    }

    _syncUIFromLight(id) {
        const light = this._lights.find(l => l.id === id)
        if (!light) return
        this.els.radius.value = light.radius
        this.els.radiusVal.textContent = light.radius.toFixed(2)
        // Invert the color fold (stored = wheelRGB × intensity): split the
        // max-normalized base color (wheel, V=1) from the intensity scalar.
        const maxC = Math.max(light.color[0], light.color[1], light.color[2], 0.001)
        const [h, s] = rgbToHsv(light.color[0] / maxC, light.color[1] / maxC, light.color[2] / maxC)
        this.colorWheel.setHS(h, s)
        this._updateColorReadout()
        this.els.intensity.value = maxC
        this.els.intensityVal.textContent = maxC.toFixed(2)
        this.els.lightSubtract.checked = !!light.subtract
        this.currentLightPos = light.pixel
        this._depth = light.depth
        // Track the selected light's mode so the "S" button reflects IT: a light
        // with an authoritative position (position_mode 'free') OR an explicit depth is
        // free; a surface light (depth null) shows snap ON. emitRender keeps
        // light.depth null exactly when the light sits on the surface.
        this._setMode((light.position_mode === 'free' || light.depth != null) ? 'free' : 'surface')
        // Quad bundles: the SELECTED light's orientation is the single source of truth.
        // Mirror it into the global pipeline scratch (the overlay + gizmo hover read it)
        // and onto the sliders. Routing this through _syncUIFromLight means selection-change
        // AND every restore path (shared #s= link, session, undo/redo) land in a consistent
        // state, instead of leaving the global at the bundle default while the light carries
        // its own orientation.
        if (this.inference?.pipeline?.lightType === 'quad') {
            const q = light.orientation || this.inference.pipeline._quad
            if (q) {
                this.inference.pipeline.setQuadLight(q)
                this._syncQuadControlsFromOrientation(q)
            }
        }
    }

    // Push a quad orientation/size onto the yaw/pitch/width/height sliders. Yaw/pitch are a
    // lossy Euler readback of the normal (the gizmo is the gimbal-free control); width/height
    // clamp to the current bundle's slider range for display only (the light keeps its value).
    _syncQuadControlsFromOrientation(q) {
        const e = this.els
        if (e.quadYaw && e.quadPitch && Array.isArray(q.normal)) {
            const n = q.normal
            const pitchDeg = Math.round(Math.asin(Math.max(-1, Math.min(1, n[1]))) * 180 / Math.PI)
            const yawDeg = Math.round(Math.atan2(n[0], n[2]) * 180 / Math.PI)
            e.quadYaw.value = String(yawDeg); e.quadYawVal.textContent = `${yawDeg}°`
            e.quadPitch.value = String(pitchDeg); e.quadPitchVal.textContent = `${pitchDeg}°`
        }
        if (e.quadWidth && e.quadHeight && q.width != null && q.height != null) {
            const w = Math.min(parseFloat(e.quadWidth.max), Math.max(parseFloat(e.quadWidth.min), q.width))
            const h = Math.min(parseFloat(e.quadHeight.max), Math.max(parseFloat(e.quadHeight.min), q.height))
            e.quadWidth.value = String(w); e.quadWidthVal.textContent = String(+w.toFixed(2))
            e.quadHeight.value = String(h); e.quadHeightVal.textContent = String(+h.toFixed(2))
        }
    }

    _updateColorReadout() {
        const [r, g, b] = this.colorWheel.rgb()
        this.els.lightColorHex.textContent = '#' + [r, g, b]
            .map(c => Math.round(c * 255).toString(16).padStart(2, '0')).join('').toUpperCase()
    }

    // === Toasts (non-fatal warnings: pipeline guards, recovery, export errors) ===

    _showToast(msg, ttlMs = 6000) {
        const host = this.els.toastContainer
        if (!host) return
        const existing = this._toasts.get(msg)
        if (existing) {   // same message already showing: refresh its timer, don't stack
            clearTimeout(existing.timer)
            existing.timer = setTimeout(() => this._dismissToast(msg), ttlMs)
            return
        }
        const el = document.createElement('div')
        el.className = 'toast'
        el.textContent = msg
        el.addEventListener('click', () => this._dismissToast(msg))
        host.appendChild(el)
        const timer = setTimeout(() => this._dismissToast(msg), ttlMs)
        this._toasts.set(msg, { el, timer })
    }

    _dismissToast(msg) {
        const t = this._toasts.get(msg)
        if (!t) return
        this._toasts.delete(msg)
        clearTimeout(t.timer)
        t.el.classList.add('fade')
        setTimeout(() => t.el.remove(), 400)
    }

    // Show an error in BOTH channels: the status line (desktop) and a toast. The
    // mobile overlay hides #statusbar (style.css), so a status-only message would
    // be invisible on phones; #toast-container is positioned for mobile.
    _showError(msg, ttlMs = 10000) {
        this._setStatus(msg)
        this._showToast(msg, ttlMs)
    }

    // === Undo/redo + session persistence ===
    //
    // Light state is small JSON; snapshots are pushed at COMMIT points (final
    // render reached, add/remove, rename/lock/visibility, slider release) —
    // never per draft frame. Applying a snapshot rebuilds all caches via the
    // inference's bulk-restore path. Every push also autosaves to localStorage
    // (per scene), restored on the next load of the same scene.

    _lightStateSnapshot() {
        if (!this.inference) return null
        return {
            selected: this.inference._selectedLightId,
            exposure: this.inference.exposure,
            layers: this.inference.layersSnapshot(),
            lights: this.inference.lightsSnapshot().map(l => ({
                id: l.id, name: l.name, pixel: l.pixel, depth: l.depth,
                radius: l.radius, color: l.color, visible: l.visible,
                locked: l.locked, subtract: l.subtract, layer: l.layer,
                position: l.position,
                orientation: l.orientation ?? null,
            })),
        }
    }

    _pushHistory() {
        if (this._restoring || !this.inference) return
        const snap = JSON.stringify(this._lightStateSnapshot())
        if (this._history[this._histIdx] === snap) return
        this._history.length = this._histIdx + 1   // drop any redo tail
        this._history.push(snap)
        if (this._history.length > HISTORY_MAX) this._history.shift()
        this._histIdx = this._history.length - 1
        this._saveSession(snap)
    }

    _undo() {
        if (this._histIdx > 0) this._applyHistory(this._histIdx - 1)
    }

    _redo() {
        if (this._histIdx < this._history.length - 1) this._applyHistory(this._histIdx + 1)
    }

    async _applyHistory(idx) {
        if (!this.inference || idx < 0 || idx >= this._history.length) return
        this._histIdx = idx
        const s = JSON.parse(this._history[idx])
        await this._restoreState(s.lights, s.selected, s.layers, s.exposure)
        this._saveSession(this._history[idx])
    }

    // Shared restore: rebuild inference light+layer state + caches, re-sync UI.
    async _restoreState(lights, selected, layers = null, exposure = 1) {
        this._restoring = true
        try {
            await this.inference.restoreLights(lights, selected, layers, exposure)
        } finally {
            this._restoring = false
        }
        this._lights = this.inference.lightsSnapshot()
        this._layers = this.inference.layersSnapshot()
        this._selectedLightId = this.inference._selectedLightId
        this._renderLightPanel()
        this._syncExposureUI()
        if (this._selectedLightId != null) this._syncUIFromLight(this._selectedLightId)
        this._renderOverlay()
    }

    _sessionKey() {
        return `relight_session_${this.els.sceneSelect.value || 'scene'}`
    }

    _saveSession(snapJson) {
        try { localStorage.setItem(this._sessionKey(), snapJson) } catch (_) { /* quota/private mode */ }
    }

    _loadSavedSession() {
        try {
            const raw = localStorage.getItem(this._sessionKey())
            if (!raw) return null
            const s = JSON.parse(raw)
            return Array.isArray(s.lights) && s.lights.length > 0 ? s : null
        } catch (_) {
            return null
        }
    }

    // === URL-hash sharing: a link that reopens this scene + lighting setup ===
    //
    // A 4th consumer of the session schema (alongside undo / localStorage / EXR):
    // {scene, ..._lightStateSnapshot()} base64url-encoded into location.hash. On
    // startup a #s=… link points the picker at its scene and stashes the config
    // for the post-init restore (which then clears the hash, so localStorage owns
    // subsequent edits). "Copy link" writes the hash + copies the URL.

    _sessionConfig() {
        const snap = this._lightStateSnapshot()
        return snap ? { scene: this.els.sceneSelect.value, ...snap } : null
    }

    _encodeHashConfig(config) {
        const bytes = new TextEncoder().encode(JSON.stringify(config))
        let bin = ''
        for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i])
        // base64url so the hash needs no %-escaping when shared/pasted.
        return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
    }

    _decodeHashConfig(hash) {
        try {
            const m = /[#&]s=([^&]+)/.exec(hash || '')
            if (!m) return null
            let b64 = m[1].replace(/-/g, '+').replace(/_/g, '/')
            while (b64.length % 4) b64 += '='
            const json = new TextDecoder().decode(Uint8Array.from(atob(b64), c => c.charCodeAt(0)))
            const config = JSON.parse(json)
            return config && Array.isArray(config.lights) ? config : null
        } catch (_) {
            return null   // malformed/old link → ignore and fall back to localStorage
        }
    }

    _clearHash() {
        try { history.replaceState(null, '', location.pathname + location.search) } catch (_) { /* ignore */ }
    }

    // Startup: a shared #s=… link overrides the auto-loaded scene + saved session.
    // Point the picker at its scene and stash the config; the post-init restore in
    // _loadSceneAttempt consumes it. `hash` defaults to location.hash (overridable
    // for tests).
    _consumeHashOnStartup(hash = (typeof location !== 'undefined' ? location.hash : '')) {
        const config = this._decodeHashConfig(hash)
        if (!config) return
        if (config.scene) {
            const opt = [...this.els.sceneSelect.options].find(o => o.value === config.scene)
            if (!opt) { this._showToast(`Shared link's scene "${config.scene}" isn't available here`); return }
            this.els.sceneSelect.value = config.scene
        }
        this._pendingHashConfig = config
    }

    async _copyShareLink() {
        const config = this._sessionConfig()
        if (!config) { this._showToast('Load a scene first'); return }
        const hash = '#s=' + this._encodeHashConfig(config)
        try { history.replaceState(null, '', location.pathname + location.search + hash) }
        catch (_) { location.hash = hash }
        try {
            await navigator.clipboard.writeText(location.href)
            this._showToast('Share link copied — opens this scene + lighting')
        } catch (_) {
            this._showToast('Share link is in the address bar (clipboard unavailable)')
        }
    }

    // === Health / diagnostics dialog ===
    //
    // A read-only device report: capability + scene footprint + saved calibration
    // + live perf + last device-loss, gathered from what the app/inference already
    // know (no second adapter/device). Copy-to-clipboard for easy reporting.
    // _formatHealthReport is a pure function (takes `now` for testing).

    _collectHealth() {
        return {
            scene: this.els.sceneSelect?.value || '?',
            lightCount: this._lights?.length ?? 0,
            mode: this._mode,
            quality: this._quality || '?',
            inference: this.inference?.healthReport?.() || null,
        }
    }

    _formatHealthReport(h, now = Date.now()) {
        const L = ['WebGPU Relight — Health report', '']
        L.push(`App: scene "${h.scene}" · ${h.lightCount} light${h.lightCount === 1 ? '' : 's'} · mode ${h.mode} · quality ${h.quality}`)
        const r = h.inference
        if (!r) { L.push('', 'GPU: inference not initialized (no scene loaded or init failed).'); return L.join('\n') }
        L.push('')
        L.push(`GPU adapter (${r.adapterPref}): ${r.adapter.vendor} / ${r.adapter.architecture}` +
            (r.adapter.device !== '?' ? ` / ${r.adapter.device}` : ''))
        if (r.adapter.description && r.adapter.description !== '?') L.push(`  ${r.adapter.description}`)
        L.push(`  shader-f16: ${r.shaderF16 ? 'YES' : 'no (f32 path)'}    fp16-cache: ${r.fp16Cache ? 'ON' : 'off'}    ready: ${r.ready ? 'yes' : 'NO'}`)
        if (r.features?.length) L.push(`  features: ${r.features.join(', ')}`)
        if (r.limits && Object.keys(r.limits).length) {
            L.push('  limits: ' + Object.entries(r.limits).map(([k, v]) => `${k}=${v}`).join('  '))
        }
        if (r.footprint) {
            const f = r.footprint
            L.push('', `Scene footprint: ${f.width}×${f.height} (${f.megapixels} MP)`)
            L.push(`  encoding cache ${f.encodingCacheMiB} MiB (${f.cacheFormat}) · concat(10) ${f.concatBufferMiB} MiB` +
                (f.bundleMiB != null ? ` · bundle ${f.bundleMiB} MiB` : ''))
        }
        L.push('')
        if (r.calibration) {
            const c = r.calibration
            const age = c.ts ? `${Math.round((now - c.ts) / 60000)} min ago` : 'unknown age'
            L.push(`Calibration (${age}): est full ${c.estFullMs != null ? Math.round(c.estFullMs) + ' ms' : '?'}` +
                `${typeof c.rungIdx === 'number' ? ` · rung idx ${c.rungIdx}` : ''}${c.f16Slower ? ' · f16 slower → f32' : ''}`)
        } else {
            L.push('Calibration: none stored yet')
        }
        L.push(`  key: ${r.calibKey}`)
        L.push('')
        const lat = typeof r.latencyMs === 'number' ? r.latencyMs.toFixed(1) : r.latencyMs
        L.push(`Performance: latency ${lat} ms${r.autoRung ? ` · auto-rung ${r.autoRung}` : ''} · recovery attempts ${r.recoveryAttempts}`)
        L.push(`Device loss: ${r.lastLoss ? `[${r.lastLoss.reason}] ${r.lastLoss.message}` : 'none this session'}`)
        if (r.compatWarning) L.push(`Compatibility warning: ${r.compatWarning}`)
        return L.join('\n')
    }

    _openHealthDialog() {
        const text = this._formatHealthReport(this._collectHealth())
        const overlay = document.createElement('div')
        overlay.className = 'health-modal'
        overlay.innerHTML =
            '<div class="health-card"><div class="health-head"><span>Diagnostics</span>' +
            '<span class="health-actions"><button class="health-copy">Copy</button>' +
            '<button class="health-close">Close</button></span></div><pre class="health-body"></pre></div>'
        overlay.querySelector('.health-body').textContent = text   // textContent: no HTML injection
        const close = () => overlay.remove()
        overlay.querySelector('.health-close').addEventListener('click', close)
        overlay.addEventListener('click', (e) => { if (e.target === overlay) close() })   // click backdrop to dismiss
        overlay.querySelector('.health-copy').addEventListener('click', async () => {
            try { await navigator.clipboard.writeText(text); this._showToast('Health report copied') }
            catch (_) { this._showToast('Copy failed — select the text to copy manually') }
        })
        document.body.appendChild(overlay)
        return overlay
    }

    // Drag-dropped EXR: restore the session embedded in its header on export
    // (switching scenes first if the file came from a different one).
    async _importEXR(file) {
        try {
            const config = parseEXRConfig(await file.arrayBuffer())
            if (!config || !Array.isArray(config.lights)) throw new Error('no relight config in this EXR')
            if (config.scene && config.scene !== this.els.sceneSelect.value) {
                const opt = [...this.els.sceneSelect.options].find(o => o.value === config.scene)
                if (!opt) throw new Error(`scene "${config.scene}" not available here`)
                this.els.sceneSelect.value = config.scene
                await this._loadSelectedScene()
            }
            if (!this.inference) throw new Error('no scene loaded')
            await this._restoreState(config.lights, config.selected ?? null, config.layers ?? null, config.exposure ?? 1)
            this._pushHistory()
            this._setStatus(`Imported light setup from ${file.name}`)
        } catch (err) {
            this._showToast(`EXR import failed: ${err.message}`)
        }
    }

    // === Export (PNG = display image; EXR = linear unclamped HDR) ===

    _downloadBlob(blob, filename) {
        const a = document.createElement('a')
        a.href = URL.createObjectURL(blob)
        a.download = filename
        a.click()
        URL.revokeObjectURL(a.href)
    }

    _exportFilename(ext) {
        const scene = this.els.sceneSelect.value || 'scene'
        const ts = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')
        return `relight_${scene}_${ts}.${ext}`
    }

    // Busy-state wrapper shared by both export buttons.
    async _runExport(btn, fn) {
        if (!this.inference || !this.imageSize) return
        const oldLabel = btn.textContent
        btn.disabled = true
        btn.textContent = 'Exporting…'
        try {
            await this._waitForFinalQuality()
            await fn()
        } catch (e) {
            this._showToast(`Export failed: ${e.message}`)
        } finally {
            btn.disabled = false
            btn.textContent = oldLabel
        }
    }

    _exportPNG() {
        return this._runExport(this.els.exportPng, async () => {
            const frame = await this.inference.captureFrame()
            if (!frame) throw new Error('no frame available')
            const canvas = new OffscreenCanvas(frame.width, frame.height)
            const ctx = canvas.getContext('2d')
            const pixels = new Uint8ClampedArray(frame.rgba.buffer, frame.rgba.byteOffset, frame.rgba.byteLength)
            ctx.putImageData(new ImageData(pixels, frame.width, frame.height), 0, 0)
            const blob = await canvas.convertToBlob({ type: 'image/png' })
            const name = this._exportFilename('png')
            this._downloadBlob(blob, name)
            this._setStatus(`Exported ${name}`)
        })
    }

    // Linear HDR with the light setup embedded in the header.
    _exportEXR() {
        return this._runExport(this.els.exportExr, async () => {
            const frame = await this.inference.captureLinear()
            if (!frame) throw new Error('no frame available')
            const config = {
                version: 1,
                tool: 'relight-web',
                scene: this.els.sceneSelect.value || null,
                selected: this._selectedLightId,
                exposure: this.inference.exposure,
                layers: this._layers,
                lights: this._lights.map(l => ({
                    id: l.id, name: l.name, pixel: l.pixel, depth: l.depth,
                    radius: l.radius, color: l.color, visible: l.visible,
                    locked: l.locked, subtract: l.subtract, layer: l.layer,
                    position: l.position,
                })),
            }
            const bytes = encodeEXR(frame.width, frame.height, frame.rgb,
                { relightConfig: JSON.stringify(config) })
            const name = this._exportFilename('exr')
            this._downloadBlob(new Blob([bytes], { type: 'image/x-exr' }), name)
            this._setStatus(`Exported ${name} (linear HDR)`)
        })
    }

    // Exports must capture converged caches: if anything is draft, kick one
    // final render (the ladder then chains through ALL dirty lights via
    // _refineNextDirty) and wait for the machinery to drain.
    async _waitForFinalQuality(timeoutMs = 15000) {
        const inf = this.inference
        const busy = () => inf.pendingFrame || inf._refine || inf._dirtyLights.size > 0
        if (!inf.pendingFrame && !inf._refine && inf._dirtyLights.size > 0) {
            const id = this._selectedLightId ?? [...inf._dirtyLights][0]
            if (id != null) inf.emitRender({ light_id: id, quality: 'final' })
        }
        const t0 = performance.now()
        while (busy()) {
            if (performance.now() - t0 > timeoutMs) throw new Error('timed out waiting for full quality')
            await new Promise(r => setTimeout(r, 100))
        }
    }

    // Final composite color = wheel base (V=1) × intensity.
    _getColorArray() {
        const [r, g, b] = this.colorWheel.rgb()
        const intensity = parseFloat(this.els.intensity.value)
        const clampedIntensity = isNaN(intensity) ? 1.0 : intensity
        return [r * clampedIntensity, g * clampedIntensity, b * clampedIntensity]
    }

    _getRadius() {
        return parseFloat(this.els.radius.value) || 33.34
    }

    _setStatus(text) {
        // Append the resolved present-mode tag (GPU·HDR / GPU·SDR / readback) so
        // the active display path is visible on devices with no console (iPad).
        const tag = this._presentTag ? ` · ${this._presentTag}` : ''
        if (this.els.statusText) this.els.statusText.textContent = text + tag
    }
}

// Auto-boot only as the real page. index.html has #render-canvas; a headless
// unit test that imports this module for the class (Object.create) has no such
// element, so it gets the class without booting WebGPU / scene loading.
if (typeof document !== 'undefined' && document.getElementById('render-canvas')) {
    const app = new RelightApp()
    app.start()
}
