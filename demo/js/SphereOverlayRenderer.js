/**
 * Light overlay renderer (sphere / quad outlines, rotation gizmo, off-screen arrows).
 * Renders at the canvas display resolution for crisp overlays,
 * using camera projection and depth testing against a native-res depth map.
 */

// Rotation-gizmo ring radii as multiples of the quad's max half-extent. The three
// great circles are nested (pitch innermost) rather than coincident so they never
// cross at the same screen point, which keeps axis picking unambiguous. Shared
// between _renderGizmo and pickGizmoAxis so the drawn rings and the pick targets stay
// identical.
const GIZMO_RING_SCALE = { pitch: 1.5, yaw: 1.77, roll: 2.04 }

export class SphereOverlayRenderer {
    constructor() {
        this._canvas = null
        this._camera = null       // {fx, fy, cx, cy, origin, forward, right, up}
        this._depthMap = null     // Float32Array at native resolution
        this._depthMax = 1.0      // scale factor to recover metric depth
        this._nativeW = 0
        this._nativeH = 0
        // Overlay caches: the per-pixel sphere/quad rasterization is expensive, but render() runs
        // every frame (the HUD badge ticks). Split into two offscreen layers so a drag only redraws
        // the one light that's moving:
        //   STATIC = every non-selected light, full-res, rebuilt only when those lights change.
        //   ACTIVE = the selected light + its gizmo, rebuilt when it changes (every frame mid-drag),
        //            and the ONLY layer that drops to half-res while dragging.
        // Each layer re-rasterizes only when its content signature changes; otherwise it's blitted.
        this._staticCache = null
        this._staticSig = null
        this._activeCache = null
        this._activeSig = null
        this._rasterCount = 0      // diagnostics: layer rebuilds vs blits
        this._blitCount = 0
    }

    init(overlayCanvas) {
        this._canvas = overlayCanvas
    }

    setCamera(camera, depthMax, nativeW, nativeH) {
        this._camera = camera
        this._depthMax = depthMax
        this._nativeW = nativeW
        this._nativeH = nativeH
    }

    // Quad-light gizmo: when set, lights are drawn as an oriented rectangle (the quad's
    // default orientation/size; per-light orientation takes precedence) instead of a
    // sphere. Pass null for sphere bundles. q = {normal:[3], up:[3], width, height}.
    setQuad(q) {
        this._quad = (q && Array.isArray(q.normal)) ? q : null
    }

    setDepthMap(float32Array) {
        this._depthMap = float32Array
    }

    // Quad lights: with the quick bar present, quads are oriented via the aim
    // control and the drag-rotate arcs are hidden; without it the arcs show.
    setQuadModeControlled(on) { this._quadModeControlled = !!on }
    // Look-at (aim) mode: hide the rotation arcs (a click aims instead of rotating).
    setQuadAimMode(on) { this._quadAimMode = !!on }

    // HDR present mode: the overlay is an SDR canvas stacked over an HDR (rgba16float)
    // render canvas, so semi-transparent gizmo strokes let the bright (>1.0) scene
    // bleed through and desaturate them (an opaque element — e.g. the centre dot —
    // renders correctly). Boosting alpha pushes the prominent front strokes to fully
    // opaque (no bleed, true colour) while faint back-hemisphere lines stay see-through.
    setHDR(on) { this._hdr = !!on }
    _ha(a) { return this._hdr ? Math.min(1, a * 1.7) : a }

    get ready() {
        return this._canvas && this._camera && this._depthMap
    }

    // Full overlay supersample factor (backing-store px per CSS px) — used by picking, which
    // always works against the full-res backing store.
    _canvasSS() {
        const c = this._canvas
        return (c && c.clientWidth) ? c.width / c.clientWidth : 1
    }

    // Content signature of a layer's lights + the shared projection state. Built from VALUES (not
    // call counts) so it's stable frame-to-frame at steady state — setQuad()/setCamera() are called
    // every frame with the same data, so a call-based key would never cache. `tag` separates the
    // layers; the light SET membership already shifts when the selection changes.
    _overlaySig(lights, dw, dh, tag) {
        const r = (n) => (typeof n === 'number' ? n.toFixed(3) : '')
        const arr = (a) => Array.isArray(a) ? a.map(r).join(',') : ''
        const cam = this._camera
        const q = this._quad
        let s = `${tag}|${dw}x${dh}|${this._nativeW}x${this._nativeH}|${this._quadAimMode ? 'aim' : ''}|`
            + (cam ? `c${arr(cam.origin)};${arr(cam.forward)}|` : '|')
            + (q ? `q${arr(q.normal)};${arr(q.up)};${r(q.width)};${r(q.height)}|` : 'sphere|')
        for (const l of lights) {
            const o = l.orientation
            s += `#${l.id}:${l.visible === false ? 'h' : 'v'}:${arr(l.position)}:${r(l.radius)}:${arr(l.color)}`
                + (o ? `:${arr(o.normal)};${arr(o.up)};${r(o.width)};${r(o.height)}` : '') + ';'
        }
        return s
    }

    // Rasterize `lights` into the named cache canvas (drawing the gizmo on the selected one),
    // reusing the cache on a signature hit. Returns the cache canvas to blit. Vector strokes are
    // cheap, so each layer renders at full backing resolution.
    _renderLayer(which, lights, selectedId, w, h) {
        const cacheKey = which === 'active' ? '_activeCache' : '_staticCache'
        const sigKey = which === 'active' ? '_activeSig' : '_staticSig'
        const sig = this._overlaySig(lights, w, h, which)
        let cache = this[cacheKey]
        if (cache && this[sigKey] === sig && cache.width === w && cache.height === h) {
            this._blitCount++
            return cache
        }
        if (!cache) cache = this[cacheKey] = document.createElement('canvas')
        if (cache.width !== w) cache.width = w
        if (cache.height !== h) cache.height = h
        const ctx = cache.getContext('2d')
        ctx.clearRect(0, 0, w, h)
        const rw = w, rh = h
        for (const light of lights) {
            const isSelected = (light.id === selectedId)
            // A light whose projected center is off-viewport (or behind the camera) gets
            // an edge ARROW pointing toward it instead of a sphere that can't be seen.
            if (this._isOffScreen(light, rw, rh)) this._renderEdgeArrow(ctx, light, isSelected, rw, rh)
            else if (this._quad) this._renderQuad(ctx, light, isSelected, rw, rh)
            else this._renderSphere(ctx, light, isSelected, rw, rh)
            // Rotation gizmo (arcs) on the selected, on-screen quad light. Only
            // shown without the quick bar (?quickbar=0), which has no aim button;
            // hidden whenever the quick bar / aim mode is in play.
            const showArcs = !this._quadAimMode && !this._quadModeControlled
            if (isSelected && this._quad && showArcs && !this._isOffScreen(light, rw, rh)) this._renderGizmo(ctx, light, rw, rh)
        }
        this[sigKey] = sig
        this._rasterCount++
        return cache
    }

    render(lights, selectedId) {
        if (!this._canvas) return
        const dw = this._canvas.width
        const dh = this._canvas.height
        if (!this._camera || !this._depthMap) return
        const outCtx = this._canvas.getContext('2d')

        // STATIC layer: every NON-selected light, cached. Hidden lights (visibility off)
        // are still drawn — the draw fns grey + dim them — so the overlay is retained.
        const staticLights = lights.filter(l => l.position && l.id !== selectedId)
        outCtx.drawImage(this._renderLayer('static', staticLights, selectedId, dw, dh), 0, 0)

        // ACTIVE layer: the selected light + its gizmo — the only thing re-rasterized during a drag
        // (cheap: vector strokes only). Drawn even when hidden.
        const sel = selectedId != null ? lights.find(l => l.id === selectedId && l.position) : null
        if (sel) outCtx.drawImage(this._renderLayer('active', [sel], selectedId, dw, dh), 0, 0)
        else this._activeSig = null   // nothing selected → drop the stale active cache
    }

    // True if the light's projected center lies outside the viewport rect, or it's behind the
    // camera (depth ≤ 0). Such lights are drawn as an edge arrow rather than a sphere.
    _isOffScreen(light, dw, dh) {
        const cam = this._camera
        if (!cam) return false
        const p = light.position
        const vx = p[0] - cam.origin[0], vy = p[1] - cam.origin[1], vz = p[2] - cam.origin[2]
        const depth = vx * cam.forward[0] + vy * cam.forward[1] + vz * cam.forward[2]
        if (depth <= 0) return true
        const xCam = vx * cam.right[0] + vy * cam.right[1] + vz * cam.right[2]
        const yCam = -(vx * cam.up[0] + vy * cam.up[1] + vz * cam.up[2])
        const px = (cam.fx * xCam / depth + cam.cx) * (dw / this._nativeW)
        const py = (cam.fy * yCam / depth + cam.cy) * (dh / this._nativeH)
        return px < 0 || py < 0 || px > dw || py > dh
    }

    // Arrow at the viewport edge pointing toward an off-screen light. Direction = the light's
    // on-screen bearing from viewport center, or — when behind the camera — its camera-space side.
    // Colored by the light (max-normalized, matching the sphere); brighter when selected.
    _renderEdgeArrow(ctx, light, isSelected, dw, dh) {
        const cam = this._camera
        if (!cam) return
        const ss = this._canvasSS()
        const p = light.position
        const vx = p[0] - cam.origin[0], vy = p[1] - cam.origin[1], vz = p[2] - cam.origin[2]
        const depth = vx * cam.forward[0] + vy * cam.forward[1] + vz * cam.forward[2]
        const xCam = vx * cam.right[0] + vy * cam.right[1] + vz * cam.right[2]
        const yCam = -(vx * cam.up[0] + vy * cam.up[1] + vz * cam.up[2])
        const ccx = dw / 2, ccy = dh / 2
        let dx, dy
        if (depth > 0) {
            const px = (cam.fx * xCam / depth + cam.cx) * (dw / this._nativeW)
            const py = (cam.fy * yCam / depth + cam.cy) * (dh / this._nativeH)
            dx = px - ccx; dy = py - ccy
        } else { dx = xCam; dy = yCam }   // behind: bearing toward its camera-space side
        const len = Math.hypot(dx, dy) || 1
        dx /= len; dy /= len
        const margin = Math.max(16 * ss, Math.min(dw, dh) * 0.05)
        const tx = dx !== 0 ? ((dx > 0 ? dw - margin : margin) - ccx) / dx : Infinity
        const ty = dy !== 0 ? ((dy > 0 ? dh - margin : margin) - ccy) / dy : Infinity
        const t = Math.max(0, Math.min(Math.abs(tx), Math.abs(ty)))
        const ex = ccx + dx * t, ey = ccy + dy * t
        const lc = light.color, mc = Math.max(lc[0], lc[1], lc[2], 0.001)
        const col = `rgb(${Math.round(lc[0] / mc * 255)},${Math.round(lc[1] / mc * 255)},${Math.round(lc[2] / mc * 255)})`
        const s = (isSelected ? 17 : 12) * ss
        ctx.save()
        ctx.translate(ex, ey); ctx.rotate(Math.atan2(dy, dx))
        ctx.globalAlpha = isSelected ? 0.7 : 0.45; ctx.strokeStyle = col; ctx.lineWidth = (isSelected ? 3 : 2) * ss
        ctx.beginPath(); ctx.moveTo(-s * 0.7, 0); ctx.lineTo(-s * 1.8, 0); ctx.stroke()   // stem
        ctx.globalAlpha = isSelected ? 0.95 : 0.7; ctx.fillStyle = col
        ctx.beginPath(); ctx.moveTo(s, 0); ctx.lineTo(-s * 0.7, s * 0.62); ctx.lineTo(-s * 0.7, -s * 0.62); ctx.closePath(); ctx.fill()   // head
        ctx.restore()
    }

    _cross(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]] }
    _norm(v) { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0]/l, v[1]/l, v[2]/l] }

    // Compute quad basis from _quad state: {n, right, up2}
    _quadBasis(q) {
        const n = this._norm(q.normal.slice())
        const upIn = Array.isArray(q.up) ? q.up : [0, 1, 0]
        let right = this._cross(upIn, n)
        if (Math.hypot(right[0], right[1], right[2]) < 1e-6) right = this._cross([1, 0, 0], n)
        right = this._norm(right)
        const up2 = this._norm(this._cross(n, right))
        return { n, right, up2 }
    }

    // Subdivide a world segment A→B into n+1 points (for per-segment depth occlusion of a line).
    _subdivide(A, B, n) {
        const out = []
        for (let i = 0; i <= n; i++) {
            const t = i / n
            out.push([A[0] + (B[0]-A[0])*t, A[1] + (B[1]-A[1])*t, A[2] + (B[2]-A[2])*t])
        }
        return out
    }

    // Stroke a world-space polyline at `alpha` with per-SEGMENT scene-depth occlusion: a segment
    // behind the scene depth is SKIPPED (so the overlay never shows through walls). `closed` wraps
    // last→first. Vector ctx strokes → natively anti-aliased and O(segments), not O(area).
    _strokeDepthTested(ctx, pts, closed, dw, dh, color, lineWidth, alpha) {
        const cam = this._camera
        const sx = dw / this._nativeW, sy = dh / this._nativeH
        ctx.save()
        ctx.lineWidth = lineWidth; ctx.lineCap = 'round'; ctx.strokeStyle = color; ctx.globalAlpha = alpha
        const len = pts.length, last = closed ? len : len - 1
        for (let i = 0; i < last; i++) {
            const w0 = pts[i], w1 = pts[(i + 1) % len]
            const p0 = this._projectToDisplay(w0, cam, sx, sy)
            const p1 = this._projectToDisplay(w1, cam, sx, sy)
            if (p0[0] < -900 || p1[0] < -900) continue
            const mvx = (w0[0]+w1[0])/2 - cam.origin[0], mvy = (w0[1]+w1[1])/2 - cam.origin[1], mvz = (w0[2]+w1[2])/2 - cam.origin[2]
            const mDepth = mvx*cam.forward[0] + mvy*cam.forward[1] + mvz*cam.forward[2]
            // Occluded by scene geometry → skip entirely (don't draw the light through walls).
            if (mDepth >= this._sampleDepth((p0[0]+p1[0])/(2*sx), (p0[1]+p1[1])/(2*sy))) continue
            ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke()
        }
        ctx.restore()
    }

    // Quad-light overlay (vector): the oriented rectangle's edges + diagonals + a normal arrow
    // (shine direction) as depth-occluded strokes, plus an always-visible centre dot.
    _renderQuad(ctx, light, isSelected, dw, dh) {
        const cam = this._camera, q = light.orientation || this._quad, pos = light.position
        const sx = dw / this._nativeW, sy = dh / this._nativeH
        const ss = this._canvasSS()
        const { n, right, up2 } = this._quadBasis(q)
        const hw = (q.width > 0 ? q.width : light.radius * 2) / 2
        const hh = (q.height > 0 ? q.height : light.radius * 2) / 2

        // Hidden light (visibility off): keep the overlay but desaturate to grey and
        // dim it; selected gets a 2× thicker border.
        const hidden = light.visible === false
        const dim = hidden ? 0.4 : 1
        const lc = light.color, mc = Math.max(lc[0], lc[1], lc[2], 0.001)
        const baseCol = hidden ? 'rgb(150,150,150)' : `rgb(${Math.round(lc[0]/mc*255)},${Math.round(lc[1]/mc*255)},${Math.round(lc[2]/mc*255)})`
        const edgeCol = hidden ? 'rgb(190,190,190)' : `rgb(${Math.round(lc[0]/mc*128+128)},${Math.round(lc[1]/mc*128+128)},${Math.round(lc[2]/mc*128+128)})`
        const frontA = this._ha((isSelected ? 0.95 : 0.7) * dim)
        const lineW = (isSelected ? 5 : 2) * ss   // thicker border on the selected light
        const SEG = 10   // segments per edge — enough for the depth occlusion to follow geometry

        const corner = (su, sv) => [
            pos[0] + right[0]*su*hw + up2[0]*sv*hh, pos[1] + right[1]*su*hw + up2[1]*sv*hh, pos[2] + right[2]*su*hw + up2[2]*sv*hh,
        ]
        const c00 = corner(-1,-1), c10 = corner(1,-1), c11 = corner(1,1), c01 = corner(-1,1)

        // Edges (closed perimeter) + diagonals.
        const edges = [...this._subdivide(c00, c10, SEG), ...this._subdivide(c10, c11, SEG),
                       ...this._subdivide(c11, c01, SEG), ...this._subdivide(c01, c00, SEG)]
        this._strokeDepthTested(ctx, edges, true, dw, dh, edgeCol, lineW, frontA)
        this._strokeDepthTested(ctx, this._subdivide(c00, c11, SEG*2), false, dw, dh, edgeCol, lineW*0.7, frontA*0.85)
        this._strokeDepthTested(ctx, this._subdivide(c10, c01, SEG*2), false, dw, dh, edgeCol, lineW*0.7, frontA*0.85)

        // Normal arrow: stub along +normal (the shine direction) + a screen-space arrowhead.
        const tip = [pos[0]+n[0]*hw, pos[1]+n[1]*hw, pos[2]+n[2]*hw]
        this._strokeDepthTested(ctx, this._subdivide(pos, tip, SEG), false, dw, dh, edgeCol, lineW, frontA)
        const pTip = this._projectToDisplay(tip, cam, sx, sy), pBase = this._projectToDisplay(pos, cam, sx, sy)
        if (pTip[0] > -900 && pBase[0] > -900) {
            const tDepth = (tip[0]-cam.origin[0])*cam.forward[0] + (tip[1]-cam.origin[1])*cam.forward[1] + (tip[2]-cam.origin[2])*cam.forward[2]
            if (tDepth < this._sampleDepth(pTip[0]/sx, pTip[1]/sy)) {
                const dvx = pTip[0]-pBase[0], dvy = pTip[1]-pBase[1], slen = Math.hypot(dvx, dvy)
                if (slen > 1) {
                    const ux = dvx/slen, uy = dvy/slen
                    const headLen = Math.min(14*ss, Math.max(6*ss, slen*0.3))
                    const c = Math.cos(0.5), s = Math.sin(0.5)   // ±~28.6° barbs swept back from the tip
                    ctx.save(); ctx.strokeStyle = edgeCol; ctx.lineWidth = lineW; ctx.lineCap = 'round'; ctx.globalAlpha = frontA
                    ctx.beginPath()
                    ctx.moveTo(pTip[0], pTip[1]); ctx.lineTo(pTip[0] + headLen*(-ux*c + uy*s), pTip[1] + headLen*(-ux*s - uy*c))
                    ctx.moveTo(pTip[0], pTip[1]); ctx.lineTo(pTip[0] + headLen*(-ux*c - uy*s), pTip[1] + headLen*(ux*s - uy*c))
                    ctx.stroke(); ctx.restore()
                }
            }
        }

        // Centre dot: always visible.
        const pCtr = this._projectToDisplay(pos, cam, sx, sy)
        if (pCtr[0] > -900) {
            ctx.save(); ctx.globalAlpha = this._ha(dim)
            ctx.beginPath(); ctx.arc(pCtr[0], pCtr[1], (isSelected ? 4 : 3) * ss, 0, 2 * Math.PI)
            ctx.fillStyle = baseCol; ctx.fill(); ctx.restore()
        }
    }

    // Rotation gizmo: 3 depth-tested circles (red=pitch, green=yaw, blue=roll).
    // Drawn on the selected quad light. Per-segment depth testing.
    _renderGizmo(ctx, light, dw, dh) {
        const cam = this._camera, q = light.orientation || this._quad, pos = light.position
        const sx = dw / this._nativeW, sy = dh / this._nativeH
        const { n, right, up2 } = this._quadBasis(q)
        const hw = (q.width > 0 ? q.width : light.radius * 2) / 2
        const hh = (q.height > 0 ? q.height : light.radius * 2) / 2
        const ext = Math.max(hw, hh)
        const ss = this._canvasSS()

        const N = 64
        const drawCircle = (axisU, axisV, axisName, r, g, b) => {
            const rad = ext * GIZMO_RING_SCALE[axisName]
            ctx.save()
            ctx.lineWidth = 2.5 * ss
            ctx.lineCap = 'round'
            for (let i = 0; i < N; i++) {
                const a0 = i * 2 * Math.PI / N, a1 = (i + 1) * 2 * Math.PI / N
                const p0w = [
                    pos[0] + (axisU[0]*Math.cos(a0) + axisV[0]*Math.sin(a0))*rad,
                    pos[1] + (axisU[1]*Math.cos(a0) + axisV[1]*Math.sin(a0))*rad,
                    pos[2] + (axisU[2]*Math.cos(a0) + axisV[2]*Math.sin(a0))*rad,
                ]
                const p1w = [
                    pos[0] + (axisU[0]*Math.cos(a1) + axisV[0]*Math.sin(a1))*rad,
                    pos[1] + (axisU[1]*Math.cos(a1) + axisV[1]*Math.sin(a1))*rad,
                    pos[2] + (axisU[2]*Math.cos(a1) + axisV[2]*Math.sin(a1))*rad,
                ]
                const p0d = this._projectToDisplay(p0w, cam, sx, sy)
                const p1d = this._projectToDisplay(p1w, cam, sx, sy)
                if (p0d[0] < -900 || p1d[0] < -900) continue
                const mw = [(p0w[0]+p1w[0])/2, (p0w[1]+p1w[1])/2, (p0w[2]+p1w[2])/2]
                const mvx = mw[0]-cam.origin[0], mvy = mw[1]-cam.origin[1], mvz = mw[2]-cam.origin[2]
                const mDepth = mvx*cam.forward[0] + mvy*cam.forward[1] + mvz*cam.forward[2]
                const mnx = (p0d[0]+p1d[0])/(2*sx), mny = (p0d[1]+p1d[1])/(2*sy)
                // Bright where the arc is in front of the scene, dim where occluded.
                ctx.globalAlpha = this._ha(mDepth < this._sampleDepth(mnx, mny) ? 0.9 : 0.15)
                ctx.strokeStyle = `rgb(${r},${g},${b})`
                ctx.beginPath(); ctx.moveTo(p0d[0], p0d[1]); ctx.lineTo(p1d[0], p1d[1]); ctx.stroke()
            }
            ctx.restore()
        }

        // Pitch (red): around right axis — circle in (up2, n) plane
        drawCircle(up2, n, 'pitch', 255, 80, 80)
        // Yaw (green): around world Y — circle in XZ plane
        const rxzLen = Math.hypot(right[0], right[2])
        const yawU = rxzLen > 1e-4 ? [right[0]/rxzLen, 0, right[2]/rxzLen] : [1, 0, 0]
        const yawV = [-yawU[2], 0, yawU[0]]
        drawCircle(yawU, yawV, 'yaw', 80, 200, 80)
        // Roll (blue): around normal — circle in (right, up2) plane
        drawCircle(right, up2, 'roll', 80, 120, 255)
    }

    // Pick the gizmo arc closest to the cursor. Returns {axis, angle, circleU, circleV} or null.
    // dispX/dispY are in overlay canvas display pixels. Uses exact ray-plane intersection
    // (not point sampling) so large gizmos are always pickable regardless of screen size.
    // `force`: ignore the grab-distance threshold and return the NEAREST axis anyway
    // (rotate mode — any drag on the selected quad rotates, never falls through to move).
    pickGizmoAxis(dispX, dispY, light, dw, dh, force = false) {
        const cam = this._camera, q = light.orientation || this._quad
        if (!cam || !q || !light.position) return null
        const sx = dw / this._nativeW, sy = dh / this._nativeH
        const pos = light.position
        const { n, right, up2 } = this._quadBasis(q)
        const hw = (q.width > 0 ? q.width : light.radius * 2) / 2
        const hh = (q.height > 0 ? q.height : light.radius * 2) / 2
        const ext = Math.max(hw, hh)
        const PICK_DISPLAY_PX = 16 * this._canvasSS()   // dispX/Y arrive in backing-store px → scale the CSS grab radius

        // Build the cursor ray (unnormalized) in world space from display coords
        const nativeX = dispX / sx, nativeY = dispY / sy
        const rdx = (nativeX - cam.cx) / cam.fx * cam.right[0] + (nativeY - cam.cy) / cam.fy * (-cam.up[0]) + cam.forward[0]
        const rdy = (nativeX - cam.cx) / cam.fx * cam.right[1] + (nativeY - cam.cy) / cam.fy * (-cam.up[1]) + cam.forward[1]
        const rdz = (nativeX - cam.cx) / cam.fx * cam.right[2] + (nativeY - cam.cy) / cam.fy * (-cam.up[2]) + cam.forward[2]

        const rxzLen = Math.hypot(right[0], right[2])
        const yawU = rxzLen > 1e-4 ? [right[0]/rxzLen, 0, right[2]/rxzLen] : [1, 0, 0]
        const yawV = [-yawU[2], 0, yawU[0]]

        const circles = [
            { axis: 'pitch', rotAxis: right,   circleU: up2,  circleV: n,    rad: ext * GIZMO_RING_SCALE.pitch },
            { axis: 'yaw',   rotAxis: [0,1,0], circleU: yawU, circleV: yawV, rad: ext * GIZMO_RING_SCALE.yaw },
            { axis: 'roll',  rotAxis: n,        circleU: right, circleV: up2, rad: ext * GIZMO_RING_SCALE.roll },
        ]

        let bestPx = Infinity, bestResult = null
        for (const c of circles) {
            const ax = c.rotAxis
            const ddn = rdx*ax[0] + rdy*ax[1] + rdz*ax[2]
            if (Math.abs(ddn) < 1e-6) continue  // ray parallel to circle plane

            const origToPlane = ax[0]*(pos[0]-cam.origin[0]) + ax[1]*(pos[1]-cam.origin[1]) + ax[2]*(pos[2]-cam.origin[2])
            const t = origToPlane / ddn
            if (t <= 0) continue  // behind camera

            // Hit point relative to circle center
            const hx = cam.origin[0] + t*rdx - pos[0]
            const hy = cam.origin[1] + t*rdy - pos[1]
            const hz = cam.origin[2] + t*rdz - pos[2]

            // World-space distance from the circle ring itself
            const hitR = Math.hypot(hx, hy, hz)
            const worldDelta = Math.abs(hitR - c.rad)

            // Convert to display pixels at this depth
            const depth = t * (rdx*cam.forward[0] + rdy*cam.forward[1] + rdz*cam.forward[2])
            if (depth <= 0) continue
            const dispPx = worldDelta * cam.fx * sx / depth

            if (dispPx < bestPx) {
                bestPx = dispPx
                const angle = Math.atan2(hx*c.circleV[0]+hy*c.circleV[1]+hz*c.circleV[2],
                                          hx*c.circleU[0]+hy*c.circleU[1]+hz*c.circleU[2])
                bestResult = { axis: c.axis, angle, circleU: c.circleU, circleV: c.circleV }
            }
        }
        return (force || bestPx <= PICK_DISPLAY_PX) ? bestResult : null
    }

    // Sphere-light overlay (vector): a silhouette outline + a wireframe globe (parallels +
    // meridians) drawn as depth-occluded strokes, plus an always-visible centre dot.
    _renderSphere(ctx, light, isSelected, dw, dh) {
        const cam = this._camera, pos = light.position, R = light.radius
        const sx = dw / this._nativeW, sy = dh / this._nativeH
        const ss = this._canvasSS()
        const vx = pos[0]-cam.origin[0], vy = pos[1]-cam.origin[1], vz = pos[2]-cam.origin[2]
        const centerDepth = vx*cam.forward[0] + vy*cam.forward[1] + vz*cam.forward[2]
        if (centerDepth <= R) return   // camera at/inside the sphere

        // Hidden light (visibility off): keep the overlay but desaturate to grey and
        // dim it; selected gets a 2× thicker border.
        const hidden = light.visible === false
        const dim = hidden ? 0.4 : 1
        const lc = light.color, mc = Math.max(lc[0], lc[1], lc[2], 0.001)
        const baseCol = hidden ? 'rgb(150,150,150)' : `rgb(${Math.round(lc[0]/mc*255)},${Math.round(lc[1]/mc*255)},${Math.round(lc[2]/mc*255)})`
        const lineCol = hidden ? 'rgb(180,180,180)' : `rgb(${Math.round(lc[0]/mc*128+128)},${Math.round(lc[1]/mc*128+128)},${Math.round(lc[2]/mc*128+128)})`
        const frontA = this._ha((isSelected ? 0.85 : 0.6) * dim), backA = this._ha(0.18 * dim)
        const lineW = (isSelected ? 4 : 1.5) * ss   // thicker border on the selected light

        const pc = this._projectToDisplay(pos, cam, sx, sy)
        const screenR = R * cam.fx * sx / centerDepth

        // Silhouette outline (the sphere's screen circle) — the bright defining edge, depth-tested
        // per arc-segment against the centre depth so it's hidden where the sphere is behind geometry.
        if (pc[0] > -900) {
            ctx.save(); ctx.strokeStyle = lineCol; ctx.lineWidth = lineW; ctx.globalAlpha = frontA; ctx.lineCap = 'round'
            const SEG = 48
            for (let i = 0; i < SEG; i++) {
                const a0 = i*2*Math.PI/SEG, a1 = (i+1)*2*Math.PI/SEG
                const x0 = pc[0]+Math.cos(a0)*screenR, y0 = pc[1]+Math.sin(a0)*screenR
                const x1 = pc[0]+Math.cos(a1)*screenR, y1 = pc[1]+Math.sin(a1)*screenR
                if (centerDepth >= this._sampleDepth((x0+x1)/(2*sx), (y0+y1)/(2*sy))) continue
                ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke()
            }
            ctx.restore()
        }

        // Wireframe globe: parallels + meridians, each segment occluded by the scene AND the
        // sphere's own back hemisphere (dimmed).
        for (const ring of this._sphereRings(pos, R)) {
            this._strokeSphereRing(ctx, ring, pos, dw, dh, lineCol, lineW * 0.8, frontA, backA)
        }

        // Centre dot: always visible.
        if (pc[0] > -900) {
            ctx.save(); ctx.globalAlpha = this._ha(dim)
            ctx.beginPath(); ctx.arc(pc[0], pc[1], Math.max(3 * ss, screenR * 0.04), 0, 2 * Math.PI)
            ctx.fillStyle = baseCol; ctx.fill(); ctx.restore()
        }
    }

    // World-space point loops for a wireframe sphere: latitude parallels + longitude meridians.
    _sphereRings(pos, R) {
        const N = 40, MER = 8, PAR = 7
        const pole = [0,1,0], equU = [1,0,0], equV = [0,0,1]
        const angles = []
        for (let i = 0; i < N; i++) angles.push(i * 2 * Math.PI / N)
        const rings = []
        for (let i = 1; i <= PAR; i++) {
            const lat = -Math.PI/2 + i * Math.PI/(PAR+1)
            const rr = R * Math.cos(lat), ry = R * Math.sin(lat)
            rings.push(angles.map(a => [
                pos[0] + ry*pole[0] + rr*(Math.cos(a)*equU[0] + Math.sin(a)*equV[0]),
                pos[1] + ry*pole[1] + rr*(Math.cos(a)*equU[1] + Math.sin(a)*equV[1]),
                pos[2] + ry*pole[2] + rr*(Math.cos(a)*equU[2] + Math.sin(a)*equV[2]),
            ]))
        }
        for (let i = 0; i < MER; i++) {
            const lon = i * Math.PI / MER
            const u = [Math.cos(lon)*equU[0]+Math.sin(lon)*equV[0], Math.cos(lon)*equU[1]+Math.sin(lon)*equV[1], Math.cos(lon)*equU[2]+Math.sin(lon)*equV[2]]
            rings.push(angles.map(a => [
                pos[0] + R*(Math.cos(a)*u[0] + Math.sin(a)*pole[0]),
                pos[1] + R*(Math.cos(a)*u[1] + Math.sin(a)*pole[1]),
                pos[2] + R*(Math.cos(a)*u[2] + Math.sin(a)*pole[2]),
            ]))
        }
        return rings
    }

    // Stroke a closed sphere wireframe ring: segments behind the scene depth are SKIPPED (hidden by
    // geometry); otherwise bright (frontA) on the camera-facing hemisphere, dim (backA) on the back.
    _strokeSphereRing(ctx, pts, center, dw, dh, color, lineWidth, frontA, backA) {
        const cam = this._camera
        const sx = dw / this._nativeW, sy = dh / this._nativeH
        ctx.save(); ctx.lineWidth = lineWidth; ctx.lineCap = 'round'; ctx.strokeStyle = color
        const n = pts.length
        for (let i = 0; i < n; i++) {
            const w0 = pts[i], w1 = pts[(i+1) % n]
            const p0 = this._projectToDisplay(w0, cam, sx, sy)
            const p1 = this._projectToDisplay(w1, cam, sx, sy)
            if (p0[0] < -900 || p1[0] < -900) continue
            const mid = [(w0[0]+w1[0])/2, (w0[1]+w1[1])/2, (w0[2]+w1[2])/2]
            const mDepth = (mid[0]-cam.origin[0])*cam.forward[0] + (mid[1]-cam.origin[1])*cam.forward[1] + (mid[2]-cam.origin[2])*cam.forward[2]
            // Occluded by scene geometry → skip (don't show through walls). The sphere's own
            // BACK hemisphere is kept but dimmed, so the wireframe globe reads as see-through.
            if (mDepth >= this._sampleDepth((p0[0]+p1[0])/(2*sx), (p0[1]+p1[1])/(2*sy))) continue
            ctx.globalAlpha = this._isFrontOfSphere(mid, center, cam) ? frontA : backA
            ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke()
        }
        ctx.restore()
    }

    _projectToDisplay(worldPt, cam, sx, sy) {
        const vx = worldPt[0] - cam.origin[0]
        const vy = worldPt[1] - cam.origin[1]
        const vz = worldPt[2] - cam.origin[2]

        const z = vx * cam.forward[0] + vy * cam.forward[1] + vz * cam.forward[2]
        if (z <= 0) return [-1000, -1000]

        const x_cam = vx * cam.right[0] + vy * cam.right[1] + vz * cam.right[2]
        const y_cam = -(vx * cam.up[0] + vy * cam.up[1] + vz * cam.up[2])

        const px = (cam.fx * x_cam / z + cam.cx) * sx
        const py = (cam.fy * y_cam / z + cam.cy) * sy
        return [px, py]
    }

    _isFrontOfSphere(worldPt, sphereCenter, cam) {
        // Is this point on the camera-facing hemisphere?
        const toPoint = [
            worldPt[0] - sphereCenter[0],
            worldPt[1] - sphereCenter[1],
            worldPt[2] - sphereCenter[2],
        ]
        const toCam = [
            cam.origin[0] - sphereCenter[0],
            cam.origin[1] - sphereCenter[1],
            cam.origin[2] - sphereCenter[2],
        ]
        const dot = toPoint[0]*toCam[0] + toPoint[1]*toCam[1] + toPoint[2]*toCam[2]
        return dot > 0
    }


    _sampleDepth(nativeX, nativeY) {
        const W = this._nativeW
        const H = this._nativeH
        const x = Math.min(Math.max(nativeX, 0), W - 1)
        const y = Math.min(Math.max(nativeY, 0), H - 1)
        const x0 = Math.floor(x)
        const y0 = Math.floor(y)
        const x1 = Math.min(x0 + 1, W - 1)
        const y1 = Math.min(y0 + 1, H - 1)
        const fx = x - x0
        const fy = y - y0
        return (
            this._depthMap[y0 * W + x0] * (1 - fx) * (1 - fy) +
            this._depthMap[y1 * W + x0] * (1 - fx) * fy +
            this._depthMap[y0 * W + x1] * fx * (1 - fy) +
            this._depthMap[y1 * W + x1] * fx * fy
        )
    }
}
