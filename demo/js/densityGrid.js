/**
 * densityGrid.js — world↔grid validity helper for the light-position clamp.
 *
 * The grid is the normalized segment-density field (density01 = counts / norm_ref)
 * baked offline into the scene bundle; a position is "valid" (well-sampled) when
 * density01(pos) >= threshold. The threshold is live-tunable from the UI.
 *
 * Used purely CPU-side (the candidate light position is resolved in JS), so there is
 * no shader involvement.
 */

// IEEE-754 half → float32 (matches RelightLocalInference._fp16ToFloat).
function fp16ToFloat(h) {
    const sign = (h >> 15) & 1
    const exp = (h >> 10) & 0x1f
    const mant = h & 0x3ff
    if (exp === 0) return (sign ? -1 : 1) * (mant / 1024) * Math.pow(2, -14)
    if (exp === 31) return mant ? NaN : (sign ? -Infinity : Infinity)
    return (sign ? -1 : 1) * Math.pow(2, exp - 15) * (1 + mant / 1024)
}

/**
 * Build the density-grid descriptor from a loaded bundle, or null if the bundle has
 * no density grid (older bundles → clamp fails open).
 * @param {ArrayBuffer} buffer  scene_webgpu.bin bytes
 * @param {object} meta  scene_webgpu.json metadata
 */
export function makeDensityGrid(buffer, meta) {
    const off = meta.offsets || {}
    const sc = meta.scene || {}
    if (!off.density_d01 || !sc.density_dims) return null

    const o = off.density_d01
    const raw = new Uint16Array(buffer, o[0], o[1] / 2)
    const d01 = new Float32Array(raw.length)
    for (let i = 0; i < raw.length; i++) d01[i] = fp16ToFloat(raw[i])

    return {
        d01,
        dims: sc.density_dims,                 // [gx,gy,gz]
        gridMin: sc.density_grid_min,          // [x,y,z]
        gridMax: sc.density_grid_max,          // [x,y,z]
        cellSize: sc.density_cell_size,
        // Default validity threshold = the value the EDF was baked at; UI can override.
        threshold: sc.density_count_threshold ?? 0.02,
    }
}

/**
 * Trilinear sample of density01 at world position p ([x,y,z]). Returns 0 OUTSIDE the
 * grid bbox (so a position past the scene isn't reported valid by edge-clamping); inside,
 * cell centers sit at integer indices. Flatten order i*(gy*gz)+j*gz+k matches the offline
 * bake.
 */
export function densityAt(grid, p) {
    if (!grid) return 0
    const [gx, gy, gz] = grid.dims
    const d = grid.d01, gm = grid.gridMin, cs = grid.cellSize
    // Outside the bbox -> invalid (0).
    const gM = grid.gridMax
    if (gM) {
        const eps = cs * 1e-3
        if (p[0] < gm[0] - eps || p[1] < gm[1] - eps || p[2] < gm[2] - eps ||
            p[0] > gM[0] + eps || p[1] > gM[1] + eps || p[2] > gM[2] + eps) return 0
    }
    const fx = (p[0] - gm[0]) / cs - 0.5
    const fy = (p[1] - gm[1]) / cs - 0.5
    const fz = (p[2] - gm[2]) / cs - 0.5
    const i0 = Math.floor(fx), j0 = Math.floor(fy), k0 = Math.floor(fz)
    const tx = fx - i0, ty = fy - j0, tz = fz - k0
    const at = (i, j, k) => {
        i = Math.min(Math.max(i, 0), gx - 1)
        j = Math.min(Math.max(j, 0), gy - 1)
        k = Math.min(Math.max(k, 0), gz - 1)
        return d[i * (gy * gz) + j * gz + k]
    }
    const c000 = at(i0, j0, k0),     c100 = at(i0 + 1, j0, k0)
    const c010 = at(i0, j0 + 1, k0), c110 = at(i0 + 1, j0 + 1, k0)
    const c001 = at(i0, j0, k0 + 1), c101 = at(i0 + 1, j0, k0 + 1)
    const c011 = at(i0, j0 + 1, k0 + 1), c111 = at(i0 + 1, j0 + 1, k0 + 1)
    const c00 = c000 * (1 - tx) + c100 * tx
    const c10 = c010 * (1 - tx) + c110 * tx
    const c01 = c001 * (1 - tx) + c101 * tx
    const c11 = c011 * (1 - tx) + c111 * tx
    const c0 = c00 * (1 - ty) + c10 * ty
    const c1 = c01 * (1 - ty) + c11 * ty
    return c0 * (1 - tz) + c1 * tz
}

/**
 * Cross-frame continuity depth clamp. Along the ray position(t) = t * rayUnit (camera
 * origin at 0, matching _resolvePositionAtDepth), clamp desiredDepth to the valid region,
 * sliding along a moving boundary but freezing rather than teleporting across a void.
 *
 * Returns [clampedDepth, interval] where interval is the (lo, hi) of the valid region the
 * light landed in (pass back as prevInterval next frame), or [null, null] to FREEZE.
 *
 * Continuity (prevDepth given):
 *   - anchor (prevDepth) still valid -> seed = anchor.
 *   - anchor invalid (wall moved): search a valid seed WITHIN prevInterval [lo,hi]±cell.
 *     Found (region shrank/shifted: wall recede, tunnel slide) -> SLIDE. Not found
 *     (region vanished; only a DIFFERENT region remains, outside prevInterval) -> FREEZE.
 *   - expand the contiguous interval around the seed, return clamp(desired, lo, hi).
 * Initial placement (prevDepth null): greedy deepest valid depth <= desired.
 */
export function clampValidDepth(grid, rayUnit, desiredDepth, prevDepth = null, prevInterval = null, origin = [0, 0, 0]) {
    if (!grid) return [null, null]
    const thr = grid.threshold, cs = grid.cellSize, step = cs * 0.5
    const [gx, gy, gz] = grid.dims
    // World-frame ray: position(t) = origin + t * rayUnit, with t = distance from the camera
    // (matching _resolvePositionAtDepth). `origin` defaults to [0,0,0] so origin-centred scenes
    // are unchanged; passing the real camera origin makes the clamp sample the world-space
    // density grid correctly for scenes whose camera isn't at the origin.
    const at = (t) => densityAt(grid, [origin[0] + rayUnit[0] * t, origin[1] + rayUnit[1] * t, origin[2] + rayUnit[2] * t]) >= thr
    const refine = (tValid, tInvalid) => {
        for (let i = 0; i < 20; i++) {
            const mid = 0.5 * (tValid + tInvalid)
            if (at(mid)) tValid = mid; else tInvalid = mid
        }
        return tValid
    }
    const expand = (seed) => {
        // Contiguous valid interval [lo, hi] around a valid seed (density is 0 outside
        // the grid bbox, so the marches terminate).
        const cap = seed + (gx + gy + gz) * cs
        let t = seed + step, lastUp = seed, hitUp = false
        while (t <= cap) { if (at(t)) { lastUp = t; t += step } else { hitUp = true; break } }
        const hi = hitUp ? refine(lastUp, t) : lastUp
        t = seed - step; let lastDown = seed, hitDown = false
        while (t > 0) { if (at(t)) { lastDown = t; t -= step } else { hitDown = true; break } }
        const lo = hitDown ? refine(lastDown, t) : lastDown
        return [lo, hi]
    }

    // Continuity mode.
    if (prevDepth != null && prevDepth > 0) {
        let seed = null
        if (at(prevDepth)) {
            seed = prevDepth
        } else if (prevInterval != null) {
            // Wall moved: nearest valid point within the previous interval (±half-cell).
            const plo = Math.max(step, prevInterval[0] - step)
            const phi = prevInterval[1] + step
            let best = null, bestDist = null
            for (let t = plo; t <= phi; t += step) {
                if (at(t)) {
                    const dist = Math.abs(t - prevDepth)
                    if (best === null || dist < bestDist) { best = t; bestDist = dist }
                }
            }
            seed = best                              // null -> region gone -> freeze
        }
        if (seed === null) return [null, null]
        const [lo, hi] = expand(seed)
        return [Math.min(Math.max(desiredDepth, lo), hi), [lo, hi]]
    }

    // Initial placement (no continuity): deepest valid depth <= desired.
    if (at(desiredDepth)) return [desiredDepth, expand(desiredDepth)]
    const big = Math.max(cs * 0.5, desiredDepth / 512)
    let lastValid = null
    for (let t = big; t <= desiredDepth; t += big) { if (at(t)) lastValid = t }
    if (lastValid === null) return [null, null]
    const hi0 = Math.min(lastValid + big, desiredDepth)
    const d = at(hi0) ? hi0 : refine(lastValid, hi0)
    return [d, expand(d)]
}
