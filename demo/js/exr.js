/**
 * exr.js — minimal OpenEXR encoder, zero dependencies.
 *
 * Writes a single-part scanline EXR: HALF R/G/B channels, NO compression,
 * increasing-Y. That subset is a straightforward binary layout, so the whole
 * encoder is plain DataView code. Readable by OpenEXR, mitsuba, imageio,
 * Nuke, Blender, etc.
 *
 * Input is LINEAR radiance (no clamp, no gamma) — that's the point of EXR.
 * Custom string attributes (e.g. the light-setup JSON) go into the header.
 */

/**
 * Read back the `relightConfig` JSON we embed on export (header attributes
 * only — pixel data is never decoded). Returns the parsed config object, or
 * null if the buffer isn't an EXR or carries no config.
 */
export function parseEXRConfig(buffer) {
    const data = new Uint8Array(buffer)
    if (data.length < 9) return null
    const dv = new DataView(buffer)
    if (dv.getInt32(0, true) !== 20000630) return null
    const td = new TextDecoder()
    let o = 8
    while (o < data.length && data[o] !== 0) {
        let e = data.indexOf(0, o)
        if (e < 0) return null
        const name = td.decode(data.subarray(o, e)); o = e + 1
        e = data.indexOf(0, o)
        if (e < 0) return null
        const type = td.decode(data.subarray(o, e)); o = e + 1
        if (o + 4 > data.length) return null
        const size = dv.getInt32(o, true); o += 4
        if (size < 0 || o + size > data.length) return null
        if (name === 'relightConfig' && type === 'string') {
            try { return JSON.parse(td.decode(data.subarray(o, o + size))) } catch { return null }
        }
        o += size
    }
    return null
}

// IEEE 754 float32 → float16 bits (round-to-nearest-even via carry).
const _f32 = new Float32Array(1)
const _u32 = new Uint32Array(_f32.buffer)

function toHalf(f) {
    _f32[0] = f
    const x = _u32[0]
    const sign = (x >>> 16) & 0x8000
    const exp = (x >>> 23) & 0xff
    let mant = x & 0x7fffff
    if (exp === 255) return sign | 0x7c00 | (mant ? 0x200 : 0)   // inf / nan
    const e = exp - 127 + 15
    if (e >= 31) return sign | 0x7c00                            // overflow → inf
    if (e <= 0) {                                                // subnormal / zero
        if (e < -10) return sign
        mant |= 0x800000
        const shift = 14 - e
        let m = mant >>> shift
        if ((mant >>> (shift - 1)) & 1) m += 1                   // round
        return sign | m
    }
    let h = sign | (e << 10) | (mant >>> 13)
    if (mant & 0x1000) h += 1   // round; a carry correctly bumps the exponent
    return h
}

const _enc = new TextEncoder()

function cstr(s) {
    const b = _enc.encode(s)
    const out = new Uint8Array(b.length + 1)
    out.set(b, 0)
    return out
}

// One header attribute: name\0 type\0 int32(size) value
function attr(name, type, value) {
    const n = cstr(name), t = cstr(type)
    const out = new Uint8Array(n.length + t.length + 4 + value.length)
    let o = 0
    out.set(n, o); o += n.length
    out.set(t, o); o += t.length
    new DataView(out.buffer).setInt32(o, value.length, true); o += 4
    out.set(value, o)
    return out
}

function box2i(xMin, yMin, xMax, yMax) {
    const v = new Uint8Array(16)
    const dv = new DataView(v.buffer)
    dv.setInt32(0, xMin, true); dv.setInt32(4, yMin, true)
    dv.setInt32(8, xMax, true); dv.setInt32(12, yMax, true)
    return v
}

function f32bytes(...floats) {
    const v = new Uint8Array(floats.length * 4)
    const dv = new DataView(v.buffer)
    floats.forEach((f, i) => dv.setFloat32(i * 4, f, true))
    return v
}

// chlist: per channel name\0 int32(pixelType) uchar(pLinear)+3 reserved
// int32(xSampling) int32(ySampling); list ends with a lone \0.
// Channels MUST be alphabetical: B, G, R. pixelType 1 = HALF.
function chlistRGBHalf() {
    const one = (name) => {
        const n = cstr(name)
        const out = new Uint8Array(n.length + 16)
        out.set(n, 0)
        const dv = new DataView(out.buffer)
        dv.setInt32(n.length, 1, true)        // HALF
        dv.setInt32(n.length + 8, 1, true)    // xSampling
        dv.setInt32(n.length + 12, 1, true)   // ySampling
        return out
    }
    const chans = [one('B'), one('G'), one('R')]
    const total = chans.reduce((s, c) => s + c.length, 0) + 1
    const out = new Uint8Array(total)
    let o = 0
    for (const c of chans) { out.set(c, o); o += c.length }
    return out
}

/**
 * @param {number} width
 * @param {number} height
 * @param {Float32Array} rgb interleaved RGB, length width*height*3, linear
 * @param {Object<string,string>} stringAttrs extra header string attributes
 * @returns {Uint8Array} complete EXR file bytes
 */
export function encodeEXR(width, height, rgb, stringAttrs = {}) {
    const headerParts = [
        attr('channels', 'chlist', chlistRGBHalf()),
        attr('compression', 'compression', new Uint8Array([0])),   // NO_COMPRESSION
        attr('dataWindow', 'box2i', box2i(0, 0, width - 1, height - 1)),
        attr('displayWindow', 'box2i', box2i(0, 0, width - 1, height - 1)),
        attr('lineOrder', 'lineOrder', new Uint8Array([0])),        // INCREASING_Y
        attr('pixelAspectRatio', 'float', f32bytes(1)),
        attr('screenWindowCenter', 'v2f', f32bytes(0, 0)),
        attr('screenWindowWidth', 'float', f32bytes(1)),
    ]
    for (const [k, v] of Object.entries(stringAttrs)) {
        headerParts.push(attr(k, 'string', _enc.encode(v)))
    }

    const headerSize = headerParts.reduce((s, p) => s + p.length, 0)
    const headerEnd = 8 + headerSize + 1                 // magic+version, attrs, end-null
    const tableSize = height * 8                         // one uint64 offset per scanline
    const chunkSize = 8 + width * 3 * 2                  // y, dataSize, then B/G/R half rows
    const total = headerEnd + tableSize + height * chunkSize

    const out = new Uint8Array(total)
    const dv = new DataView(out.buffer)
    let o = 0

    dv.setInt32(o, 20000630, true); o += 4               // magic
    dv.setInt32(o, 2, true); o += 4                      // version 2, no flags
    for (const p of headerParts) { out.set(p, o); o += p.length }
    out[o++] = 0                                          // end of header

    // Scanline offset table (absolute file offsets, uint64 LE — fits in 32 bits
    // here, so the high word is always 0).
    for (let y = 0; y < height; y++) {
        dv.setUint32(o, headerEnd + tableSize + y * chunkSize, true)
        dv.setUint32(o + 4, 0, true)
        o += 8
    }

    // Scanline chunks: channels alphabetical (B, G, R), each a full row.
    for (let y = 0; y < height; y++) {
        dv.setInt32(o, y, true); o += 4
        dv.setInt32(o, width * 3 * 2, true); o += 4
        const row = y * width * 3
        for (const c of [2, 1, 0]) {                      // B, G, R from RGB interleave
            for (let x = 0; x < width; x++) {
                dv.setUint16(o, toHalf(rgb[row + x * 3 + c]), true)
                o += 2
            }
        }
    }
    return out
}
