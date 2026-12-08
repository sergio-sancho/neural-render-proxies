/**
 * ColorWheel — inline hue/saturation wheel picker (value fixed at 1).
 *
 * The app keeps base light color max-normalized (V=1 in HSV terms; brightness
 * lives in the intensity slider), so a 2D hue/saturation wheel IS the complete
 * picker — a value slider would be redundant with intensity.
 *
 * Also exports the HSV↔RGB helpers shared with app.js.
 */

export function hsvToRgb(h, s, v) {
    const c = v * s
    const hp = (((h % 360) + 360) % 360) / 60
    const x = c * (1 - Math.abs(hp % 2 - 1))
    let r = 0, g = 0, b = 0
    if (hp < 1) { r = c; g = x } else if (hp < 2) { r = x; g = c }
    else if (hp < 3) { g = c; b = x } else if (hp < 4) { g = x; b = c }
    else if (hp < 5) { r = x; b = c } else { r = c; b = x }
    const m = v - c
    return [r + m, g + m, b + m]
}

export function rgbToHsv(r, g, b) {
    const max = Math.max(r, g, b), min = Math.min(r, g, b)
    const d = max - min
    let h = 0
    if (d > 1e-9) {
        if (max === r) h = 60 * (((g - b) / d) % 6)
        else if (max === g) h = 60 * ((b - r) / d + 2)
        else h = 60 * ((r - g) / d + 4)
    }
    if (h < 0) h += 360
    const s = max <= 1e-9 ? 0 : d / max
    return [h, s, max]
}

export class ColorWheel {
    /**
     * @param {HTMLCanvasElement} canvas backing canvas (render at 2× CSS size
     *        via width/height attributes for crispness)
     * @param {(h: number, s: number) => void} onChange fired on user picks
     *        (not on programmatic setHS)
     */
    constructor(canvas, onChange) {
        this._canvas = canvas
        this._ctx = canvas.getContext('2d')
        this._onChange = onChange
        this._h = 0
        this._s = 0
        this._dragging = false
        this._cx = canvas.width / 2
        this._cy = canvas.height / 2
        this._r = Math.min(canvas.width, canvas.height) / 2 - 4
        this._base = this._renderBase()
        this._draw()

        canvas.addEventListener('pointerdown', (e) => {
            canvas.setPointerCapture(e.pointerId)
            this._dragging = true
            this._pick(e)
        })
        canvas.addEventListener('pointermove', (e) => { if (this._dragging) this._pick(e) })
        canvas.addEventListener('pointerup', () => { this._dragging = false })
    }

    get hue() { return this._h }
    get saturation() { return this._s }

    /** Programmatic update (e.g. selecting a light) — no onChange fire. */
    setHS(h, s) {
        this._h = h
        this._s = Math.min(1, Math.max(0, s))
        this._draw()
    }

    /** Current color at V=1, as [r, g, b] in 0..1. */
    rgb() { return hsvToRgb(this._h, this._s, 1) }

    _renderBase() {
        const { width: W, height: H } = this._canvas
        const img = this._ctx.createImageData(W, H)
        const d = img.data
        for (let y = 0; y < H; y++) {
            for (let x = 0; x < W; x++) {
                const dx = x - this._cx, dy = y - this._cy
                const dist = Math.hypot(dx, dy)
                if (dist > this._r + 1.5) continue
                const h = (Math.atan2(dy, dx) * 180 / Math.PI + 360) % 360
                const [r, g, b] = hsvToRgb(h, Math.min(1, dist / this._r), 1)
                const i = (y * W + x) * 4
                d[i] = r * 255; d[i + 1] = g * 255; d[i + 2] = b * 255
                d[i + 3] = Math.max(0, Math.min(1, this._r + 1.5 - dist)) * 255  // AA edge
            }
        }
        return img
    }

    _draw() {
        const ctx = this._ctx
        ctx.putImageData(this._base, 0, 0)  // overwrites the full canvas
        const a = this._h * Math.PI / 180
        const px = this._cx + Math.cos(a) * this._s * this._r
        const py = this._cy + Math.sin(a) * this._s * this._r
        ctx.beginPath()
        ctx.arc(px, py, 7, 0, Math.PI * 2)
        ctx.strokeStyle = 'rgba(0,0,0,0.8)'
        ctx.lineWidth = 3.5
        ctx.stroke()
        ctx.beginPath()
        ctx.arc(px, py, 7, 0, Math.PI * 2)
        ctx.strokeStyle = '#fff'
        ctx.lineWidth = 2
        ctx.stroke()
    }

    _pick(e) {
        const rect = this._canvas.getBoundingClientRect()
        const x = (e.clientX - rect.left) * (this._canvas.width / rect.width)
        const y = (e.clientY - rect.top) * (this._canvas.height / rect.height)
        const dx = x - this._cx, dy = y - this._cy
        this._h = (Math.atan2(dy, dx) * 180 / Math.PI + 360) % 360
        this._s = Math.min(1, Math.hypot(dx, dy) / this._r)
        this._draw()
        if (this._onChange) this._onChange(this._h, this._s)
    }
}
