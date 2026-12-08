// Runtime f16 correctness self-test.
//
// On some mobile GPUs the fused f16 MLP kernel renders black (or NaN) for
// large-input bundles (padded_in 80-112), a device-specific f16 codegen issue.
// Since it cannot be predicted offline, it is detected empirically: at scene
// load one tiny probe frame is rendered in BOTH f16 and f32 with identical
// light params and compared. If f16 is ~black / non-finite where f32 is clearly
// lit, f16 is disabled (drafts AND the refine ladder fall back to f32).
//
// This module holds only the pure comparison, so it can be tested with
// synthetic arrays without a GPU. The probe render and fallback wiring live in
// RelightLocalInference / RelightPipelineFusedCoalesced.

// Fraction of the reference frame's peak luminance above which a pixel counts
// as "clearly lit" (so the verdict ignores faint background and is scale-free).
const LIT_FRACTION = 0.25
// f16 below this fraction of the f32 value at a lit pixel = "black there". Far
// below any f16 rounding error (f16 has ~3 decimal digits), so precision noise
// on a healthy device can never trip the verdict — only gross near-zero
// output does.
const BLACK_FRACTION = 0.1
// Need at least this many lit reference pixels to judge; fewer = the probe
// failed to light the scene and we report inconclusive rather than guess.
const MIN_LIT_PIXELS = 16
// Majority of lit pixels black/NaN in f16 → broken. (One-or-two-pixel flukes,
// e.g. an HDR specular that f16 clamps, must not condemn the whole kernel.)
const BROKEN_FRACTION = 0.5

/**
 * Compare a reference f32 inference frame against the f16 frame for the SAME
 * light params and classify the f16 kernel on this device.
 *
 * @param {Float32Array|number[]} f32  packed RGB, length = nPixels*3 (reference, known-correct)
 * @param {Float32Array|number[]} f16  packed RGB, length = nPixels*3 (kernel under test)
 * @returns {{conclusive:boolean, broken:boolean, lit:number, badFrac:number,
 *            zeroFrac:number, nanFrac:number, f16MaxOnLit:number, maxL:number,
 *            samples:Array<{l32:number,l16:number}>}}
 *   conclusive=false → the reference probe wasn't lit enough to judge (leave f16 ON).
 *   broken=true      → among clearly-lit reference pixels, a MAJORITY are
 *                      ~black or non-finite in f16.
 *   The breakdown fields are for on-device diagnosis (NOT the verdict):
 *   zeroFrac/nanFrac split badFrac into "f16 went to ~zero" vs "f16 went non-
 *   finite" (the single most useful clue for WHY it fails); f16MaxOnLit is the
 *   brightest f16 got on any lit pixel (≈0 ⇒ fully black); samples carries a few
 *   (f32,f16) luminance pairs to eyeball.
 */
export function evaluateF16Probe(f32, f16) {
    const empty = {
        conclusive: false, broken: false, lit: 0, badFrac: 0,
        zeroFrac: 0, nanFrac: 0, f16MaxOnLit: 0, maxL: 0, samples: [],
    }
    const n = Math.floor((f32?.length ?? 0) / 3)
    if (n === 0 || !f16 || f16.length < n * 3) return empty

    // Peak reference luminance sets a scale-free "lit" threshold.
    let maxL = 0
    for (let i = 0; i < n; i++) {
        const l = f32[i * 3] + f32[i * 3 + 1] + f32[i * 3 + 2]
        if (l > maxL) maxL = l
    }
    // The reference path produced essentially no light at this probe position →
    // it tells us nothing about the f16 path. Inconclusive (don't false-disable
    // a healthy device on an unlucky probe).
    if (!(maxL > 1e-4)) return { ...empty, maxL }

    const litThresh = maxL * LIT_FRACTION
    let lit = 0, zero = 0, nan = 0, f16MaxOnLit = 0
    const samples = []
    for (let i = 0; i < n; i++) {
        const l32 = f32[i * 3] + f32[i * 3 + 1] + f32[i * 3 + 2]
        if (l32 <= litThresh) continue
        lit++
        const l16 = f16[i * 3] + f16[i * 3 + 1] + f16[i * 3 + 2]
        if (!Number.isFinite(l16)) nan++
        else {
            if (l16 > f16MaxOnLit) f16MaxOnLit = l16
            if (l16 < l32 * BLACK_FRACTION) zero++
        }
        if (samples.length < 4) samples.push({ l32, l16 })
    }
    if (lit < MIN_LIT_PIXELS) return { ...empty, lit, maxL }
    const badFrac = (zero + nan) / lit
    return {
        conclusive: true, broken: badFrac > BROKEN_FRACTION, lit, badFrac,
        zeroFrac: zero / lit, nanFrac: nan / lit, f16MaxOnLit, maxL, samples,
    }
}
