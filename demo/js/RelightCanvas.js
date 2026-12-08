/**
 * RelightCanvas — render canvas + overlay canvas management and input handling.
 *
 * The canvas, overlay canvas and their positioned wrapper are created in
 * index.html; bind() receives both elements and resize() sets dimensions.
 */

// Overlay supersampling: the overlay 2D canvas is drawn at SS× its CSS size, then scaled down
// by the browser, so the sphere/quad/gizmo/wireframe overlays are anti-aliased (and crisp on
// hi-DPI). Drawing code auto-detects the factor from canvas.width / canvas.clientWidth.
const OVERLAY_SS = 2

// Touch gesture tuning
const PINCH_GRACE_MS = 120       // wait for a possible 2nd finger before placing the light
const PINCH_STEP_PX = 12         // finger-distance change per step (depth OR radius, per the locked axis)
const TAP_SLOP_PX = 10           // max movement for a touch to still count as a tap
const TAP_MAX_MS = 300           // max press duration for a tap
const DOUBLE_TAP_MS = 300        // max delay between two taps
const DOUBLE_TAP_RADIUS_PX = 40  // max distance between the two taps
// Pen input is treated as a plain pointer (placement/drag); touch additionally
// supports pinch and double-tap-to-snap.

export class RelightCanvas {
    constructor() {
        this._canvas = null
        this._overlayCanvas = null
        this.isDragging = false
        this.queuedPosition = null
        this._onPointerDown = null
        this._onPointerMove = null
        this._onPointerUp = null
        this._onPointerCancel = null
        this._onWheel = null
        this._onKeyDown = null
        this._onKeyUp = null
        // Touch gesture state
        this._pointers = new Map()   // pointerId → {x, y, x0, y0, t0} of pressed pointers
        this._pendingTouch = null    // deferred touch-down ({event, timer}) — see attachListeners
        this._pinchDist = null       // last two-finger distance; non-null = pinch active
        this._pinchDebt = 0          // accumulated distance change not yet emitted as steps
        this._2fAxis = null          // axis for the current 2-finger gesture, locked at touch-down
                                     // from the finger-pair orientation: 'depth' (vertical pair)
                                     // or 'radius' (horizontal pair). Both driven by pinch-distance.
        this._lastTap = null         // {t, x, y, type} of the last tap, for double-tap detection
    }

    get element() {
        return this._canvas
    }

    get overlayCanvas() {
        return this._overlayCanvas
    }

    get width() {
        return this._canvas ? this._canvas.width : 0
    }

    get height() {
        return this._canvas ? this._canvas.height : 0
    }

    /**
     * @param {HTMLCanvasElement} canvasElement main render canvas
     * @param {HTMLCanvasElement} overlayElement pre-created overlay canvas
     */
    bind(canvasElement, overlayElement) {
        this._canvas = canvasElement
        this._overlayCanvas = overlayElement
    }

    getPixelCoordinates(event) {
        const rect = this._canvas.getBoundingClientRect()
        const scaleX = this._canvas.width / rect.width
        const scaleY = this._canvas.height / rect.height
        const x = Math.round((event.clientX - rect.left) * scaleX)
        const y = Math.round((event.clientY - rect.top) * scaleY)
        return [
            Math.max(0, Math.min(this._canvas.width - 1, x)),
            Math.max(0, Math.min(this._canvas.height - 1, y))
        ]
    }

    attachListeners(handlers) {
        if (!this._canvas) return
        const { onMouseDown, onMouseMove, onMouseUp, onWheel, onKeyDown } = handlers

        // Pointer events (not mouse events) so touch drags work: browsers only
        // synthesize compatibility mouse events for taps, never for finger
        // drags — those become scroll gestures unless the canvas opts out via
        // touch-action: none (set in style.css). Capturing the pointer keeps
        // move/up delivered to the canvas even outside its bounds.
        //
        // Touch gestures on top of the mouse-equivalent drag:
        //   - two-finger pinch  → depth OR radius, chosen by ORIENTATION at
        //     touch-down: a VERTICAL finger pair pinches DEPTH (spread = toward
        //     camera), a HORIZONTAL pair pinches RADIUS (spread = grow). Both are
        //     plain pinches (distance change), no rotation, and the axis is locked
        //     for the gesture.
        //   - quick double tap  → 'snap_surface' (back to surface mode)
        // A touch-down is deferred by PINCH_GRACE_MS because mousedown moves the
        // light immediately — if the down fired right away, every pinch would
        // first teleport the light to the first finger. Mouse/pen skip the
        // deferral, so desktop behavior is unchanged.

        const pointerDistance = () => {
            const [a, b] = [...this._pointers.values()]
            return Math.hypot(a.x - b.x, a.y - b.y)
        }

        const clearPendingTouch = () => {
            if (!this._pendingTouch) return
            clearTimeout(this._pendingTouch.timer)
            this._pendingTouch = null
        }

        // Deferred touch-down turns out to be a tap or one-finger drag: start
        // the drag for real (event coords stay valid after the event has passed).
        const commitTouchDrag = () => {
            if (!this._pendingTouch) return
            const e0 = this._pendingTouch.event
            clearPendingTouch()
            this.isDragging = true
            onMouseDown(e0)
        }

        this._onPointerDown = (e) => {
            if (e.button !== 0) return
            this._canvas.setPointerCapture(e.pointerId)
            this._pointers.set(e.pointerId, {
                x: e.clientX, y: e.clientY,
                x0: e.clientX, y0: e.clientY, t0: e.timeStamp,
            })

            if (e.pointerType === 'touch' && this._pointers.size === 2) {
                // Second finger → pinch. The light must not move to either finger:
                // drop a still-deferred first down, or end an already-started drag.
                clearPendingTouch()
                if (this.isDragging) {
                    this.isDragging = false
                    onMouseUp(e)
                }
                this._pinchDist = pointerDistance()
                this._pinchDebt = 0
                // Lock the axis from the finger-pair ORIENTATION: a more-horizontal
                // pair pinches RADIUS, otherwise (vertical or tie) DEPTH — depth is
                // the common axis, so ties go to it.
                const [pa, pb] = [...this._pointers.values()]
                this._2fAxis = Math.abs(pb.x - pa.x) > Math.abs(pb.y - pa.y) ? 'radius' : 'depth'
                return
            }
            if (this._pinchDist != null) return   // 3rd+ finger: ignore

            if (e.pointerType === 'touch') {
                this._pendingTouch = {
                    event: e,
                    timer: setTimeout(commitTouchDrag, PINCH_GRACE_MS),
                }
                return
            }

            this.isDragging = true
            onMouseDown(e)
        }

        this._onPointerMove = (e) => {
            const p = this._pointers.get(e.pointerId)
            if (p) { p.x = e.clientX; p.y = e.clientY }

            if (this._pinchDist != null) {
                if (this._pointers.size < 2) return
                const dist = pointerDistance()
                this._pinchDebt += dist - this._pinchDist
                this._pinchDist = dist
                // _2fAxis was locked at touch-down from the finger-pair orientation
                // (horizontal → radius, vertical → depth); pinch-distance drives it.
                // deltaY only contributes its sign: spread (debt > 0) → deltaY < 0
                // (depth: toward camera; radius: grow). Radius rides the Shift+wheel
                // path (shiftKey:true); both share the wall-clamp/settle machinery.
                const shift = this._2fAxis === 'radius'
                while (Math.abs(this._pinchDebt) >= PINCH_STEP_PX) {
                    const dir = this._pinchDebt > 0 ? -1 : 1
                    this._pinchDebt += dir * PINCH_STEP_PX
                    onWheel({ deltaY: dir, shiftKey: shift })
                }
                return
            }

            if (this._pendingTouch) {
                const e0 = this._pendingTouch.event
                // Moved past the tap slop before the grace timer: a one-finger drag.
                if (Math.hypot(e.clientX - e0.clientX, e.clientY - e0.clientY) <= TAP_SLOP_PX) return
                commitTouchDrag()
            }

            if (!this.isDragging) return
            onMouseMove(e)
        }

        // Touch double-tap → snap-to-surface. Shared by pointerUP and pointerCANCEL so
        // a quick stationary press the browser reclaims with pointercancel still counts
        // (instead of wiping the chain). Touch only — pen is a plain pointer.
        const detectDoubleTap = (e, p) => {
            if (e.pointerType !== 'touch') return
            const isTap = p && e.timeStamp - p.t0 < TAP_MAX_MS &&
                Math.hypot(e.clientX - p.x0, e.clientY - p.y0) <= TAP_SLOP_PX
            if (!isTap) { this._lastTap = null; return }   // a real drag breaks the chain
            const last = this._lastTap
            this._lastTap = { t: e.timeStamp, x: e.clientX, y: e.clientY, type: e.pointerType }
            if (last && last.type === e.pointerType && e.timeStamp - last.t < DOUBLE_TAP_MS &&
                Math.hypot(e.clientX - last.x, e.clientY - last.y) <= DOUBLE_TAP_RADIUS_PX) {
                this._lastTap = null
                onKeyDown({ type: 'snap_surface' })
            }
        }

        this._onPointerUp = (e) => {
            if (e.button !== 0) return
            const p = this._pointers.get(e.pointerId)
            this._pointers.delete(e.pointerId)

            if (this._pinchDist != null) {
                if (this._pointers.size >= 2) {
                    this._pinchDist = pointerDistance()   // re-anchor to the surviving pair (keep the locked axis)
                } else {
                    this._pinchDist = null
                    this._pinchDebt = 0
                    this._2fAxis = null
                }
                this._lastTap = null
                return
            }

            // A tap still deferred at release: place the light before releasing.
            if (this._pendingTouch) commitTouchDrag()

            const wasDragging = this.isDragging
            this.isDragging = false
            if (wasDragging) onMouseUp(e)

            detectDoubleTap(e, p)
        }

        // The browser can reclaim the pointer mid-gesture (palm rejection,
        // screen rotation, system gesture); unwind whatever was in flight or
        // isDragging/pinch state sticks. button is -1 here, so no button guard.
        this._onPointerCancel = (e) => {
            const p = this._pointers.get(e.pointerId)   // capture the down record before deleting
            const wasPinch = this._pinchDist != null
            this._pointers.delete(e.pointerId)
            clearPendingTouch()
            if (this._pointers.size < 2) {
                this._pinchDist = null
                this._pinchDebt = 0
                this._2fAxis = null
            }
            if (this.isDragging) {
                this.isDragging = false
                onMouseUp(e)
            }
            // A cancel that ended a pinch is NOT a tap; otherwise treat it like an up so
            // a quick stationary touch the browser reclaimed still advances the
            // double-tap (instead of wiping it). detectDoubleTap re-checks tolerances.
            if (wasPinch) this._lastTap = null
            else detectDoubleTap(e, p)
        }

        this._onWheel = (e) => {
            e.preventDefault()
            onWheel(e)
        }

        // Keyboard → structured actions. Never hijack keys while a text field or
        // form control has focus (rename field, sliders, selects).
        const ARROWS = {
            ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1],
        }
        this._onKeyDown = (e) => {
            const t = document.activeElement
            if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' ||
                      t.tagName === 'TEXTAREA' || t.tagName === 'BUTTON')) return
            if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
                e.preventDefault()
                onKeyDown({ type: e.shiftKey ? 'redo' : 'undo' })
                return
            }
            if (e.ctrlKey || e.metaKey || e.altKey) return
            if (e.key === 's') {
                onKeyDown({ type: 'toggle_mode' })
            } else if (ARROWS[e.key]) {
                e.preventDefault()
                const [dx, dy] = ARROWS[e.key]
                onKeyDown({ type: 'nudge', dx, dy, big: e.shiftKey })
            } else if (e.key === 'Delete' || e.key === 'Backspace') {
                e.preventDefault()   // Backspace must never trigger history navigation
                onKeyDown({ type: 'remove' })
            } else if (/^[1-9]$/.test(e.key)) {
                onKeyDown({ type: 'select', index: parseInt(e.key) - 1 })
            } else if (e.key === 'b' && !e.repeat) {
                onKeyDown({ type: 'compare', down: true })
            } else if (e.key === 'r' || e.key === 'R') {
                // Global exposure: r = up, Shift+R = down (repeat ramps).
                onKeyDown({ type: 'exposure', dir: e.shiftKey ? -1 : 1 })
            }
        }
        this._onKeyUp = (e) => {
            if (e.key === 'b') onKeyDown({ type: 'compare', down: false })
        }

        this._canvas.addEventListener('pointerdown', this._onPointerDown)
        this._canvas.addEventListener('pointermove', this._onPointerMove)
        this._canvas.addEventListener('pointerup', this._onPointerUp)
        this._canvas.addEventListener('pointercancel', this._onPointerCancel)
        this._canvas.addEventListener('wheel', this._onWheel, { passive: false })
        window.addEventListener('keydown', this._onKeyDown)
        window.addEventListener('keyup', this._onKeyUp)
    }

    detachListeners() {
        if (this._canvas && this._onPointerDown) this._canvas.removeEventListener('pointerdown', this._onPointerDown)
        if (this._canvas && this._onPointerMove) this._canvas.removeEventListener('pointermove', this._onPointerMove)
        if (this._canvas && this._onPointerUp) this._canvas.removeEventListener('pointerup', this._onPointerUp)
        if (this._canvas && this._onPointerCancel) this._canvas.removeEventListener('pointercancel', this._onPointerCancel)
        if (this._canvas && this._onWheel) this._canvas.removeEventListener('wheel', this._onWheel)
        if (this._onKeyDown) window.removeEventListener('keydown', this._onKeyDown)
        if (this._onKeyUp) window.removeEventListener('keyup', this._onKeyUp)

        this._onPointerDown = null
        this._onPointerMove = null
        this._onPointerUp = null
        this._onPointerCancel = null
        this._onWheel = null
        this._onKeyDown = null
        this._onKeyUp = null

        if (this._pendingTouch) {
            clearTimeout(this._pendingTouch.timer)
            this._pendingTouch = null
        }
        this._pointers.clear()
        this._pinchDist = null
        this._pinchDebt = 0
        this._2fAxis = null
        this._lastTap = null
    }

    /**
     * Set the native render resolution and scale the display to fit `container`,
     * preserving aspect ratio. The overlay canvas tracks the display size.
     */
    resize(width, height, container) {
        if (!this._canvas) return
        this._canvas.width = width
        this._canvas.height = height

        if (container) {
            const maxW = container.clientWidth - 40
            const maxH = container.clientHeight - 40
            const scale = Math.min(maxW / width, maxH / height)
            const displayW = Math.max(1, Math.round(width * scale))
            const displayH = Math.max(1, Math.round(height * scale))
            this._canvas.style.width = `${displayW}px`
            this._canvas.style.height = `${displayH}px`

            if (this._overlayCanvas) {
                // Backing store at SS× the CSS size → supersampled overlay (anti-aliasing).
                this._overlayCanvas.width = displayW * OVERLAY_SS
                this._overlayCanvas.height = displayH * OVERLAY_SS
                this._overlayCanvas.style.width = `${displayW}px`
                this._overlayCanvas.style.height = `${displayH}px`
            }
        }
    }

    /**
     * Configure this canvas for direct WebGPU presentation (GPU-present path).
     * A canvas can only ever have ONE context type, so this must be called before
     * any getContext('2d'). Returns { context, format } on success, or null if the
     * WebGPU context can't be obtained (caller then uses the 2D drawImageData path).
     */
    configureWebGPU(device, wantHDR = false) {
        if (!this._canvas || !navigator.gpu) return null
        try {
            const ctx = this._canvas.getContext('webgpu')
            if (!ctx) return null
            // HDR: an rgba16float canvas with extended tone-mapping lets the composite
            // output values >1.0 map into the display's HDR headroom. Verify via
            // getConfiguration() (when available); fall back to the SDR 8-bit format.
            if (wantHDR) {
                try {
                    ctx.configure({ device, format: 'rgba16float', toneMapping: { mode: 'extended' }, alphaMode: 'opaque' })
                    const cfg = ctx.getConfiguration?.()
                    const ok = cfg ? (cfg.format === 'rgba16float' && cfg.toneMapping?.mode === 'extended') : true
                    if (ok) {
                        this._gpuContext = ctx; this._gpuFormat = 'rgba16float'
                        return { context: ctx, format: 'rgba16float', hdr: true }
                    }
                } catch (e) {
                    console.warn('[RelightCanvas] HDR canvas config rejected, using SDR:', e.message)
                }
            }
            const format = navigator.gpu.getPreferredCanvasFormat()
            ctx.configure({ device, format, alphaMode: 'opaque' })
            this._gpuContext = ctx
            this._gpuFormat = format
            return { context: ctx, format, hdr: false }
        } catch (e) {
            console.warn('[RelightCanvas] WebGPU canvas context unavailable:', e.message)
            return null
        }
    }

    get usingWebGPU() { return !!this._gpuContext }

    drawImage(imageSource) {
        if (!this._canvas) return
        const ctx = this._canvas.getContext('2d')
        ctx.clearRect(0, 0, this._canvas.width, this._canvas.height)
        ctx.drawImage(imageSource, 0, 0, this._canvas.width, this._canvas.height)
    }

    drawImageData(imageData) {
        if (!this._canvas) return
        const ctx = this._canvas.getContext('2d')
        ctx.clearRect(0, 0, this._canvas.width, this._canvas.height)
        // If imageData dimensions differ from canvas, scale via a temp canvas
        if (imageData.width !== this._canvas.width || imageData.height !== this._canvas.height) {
            const tmp = new OffscreenCanvas(imageData.width, imageData.height)
            tmp.getContext('2d').putImageData(imageData, 0, 0)
            ctx.drawImage(tmp, 0, 0, this._canvas.width, this._canvas.height)
        } else {
            ctx.putImageData(imageData, 0, 0)
        }
    }
}
