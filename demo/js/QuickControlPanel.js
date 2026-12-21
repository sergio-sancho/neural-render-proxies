/**
 * QuickControlPanel — optional shortcut buttons in the collapsed sheet handle
 * (the always-visible edge of the panel: two rows along the bottom in portrait,
 * two columns on the right in landscape). A self-contained, drop-in module: it builds and injects its OWN DOM
 * and stylesheet, owns its popovers, and talks to the app ONLY through the `api`
 * object passed in. It is created from a single guarded init in app.js: on by
 * default, disabled with `?quickbar=0`.
 *
 * Buttons:
 *   +  add light   −  remove   🎨 color   💡 intensity   ☀ exposure   ⤢ size
 *   ⇕  depth   🎯 quad aim   S  snap-to-surface   eye  hide   🔒 lock   ⬚ overlays
 *
 * Reuse, not duplication:
 *   - +/−/snap/lock call existing app actions via `api`.
 *   - The size popover DRIVES the canonical slider element (sets .value +
 *     dispatches 'input'/'change'), so the real handler runs and the main panel
 *     stays in sync — zero new app logic.
 *   - The color popover hosts a second ColorWheel whose onChange drives the
 *     canonical color path (api.color.setHS).
 */

import { ColorWheel } from './ColorWheel.js'
import { EYE_OPEN, EYE_CLOSED } from './LightListPanel.js'   // reuse the exact main-menu visibility glyph

// Button glyphs, keyed by the button ids below.
const ICONS = {
    add: '+',
    remove: '−',        // −
    color: '\u{1F3A8}',      // 🎨
    intensity: '\u{1F4A1}',  // 💡
    exposure: '☀',      // global exposure (overall brightness)
    size: '⤢',          // ⤢ (two-sided resize)
    depth: '⇕',         // ⇕ (toward/away camera)
    quadaim: '\u{1F3AF}',    // 🎯 quad look-at (aim) mode
    snap: 'S',
    lock: '\u{1F512}',       // 🔒
    unlock: '\u{1F513}',     // 🔓
    overlays: '⬚',      // toggle all light overlays/gizmos (yellow = hidden / clean view)
}

const STYLESHEET_HREF = 'css/quickbar.css'

export class QuickControlPanel {
    /**
     * @param {object} opts
     * @param {HTMLElement} opts.handle  the #sheet-handle strip to inject into
     * @param {HTMLElement} opts.mount   top-level element to mount popovers on
     *        (NOT inside the strip — it is overflow:hidden and would clip them)
     * @param {object} opts.api          app adapter (see app.js init)
     */
    constructor({ handle, mount, api }) {
        this._api = api
        this._mount = mount
        this._popover = null          // { el, btn, kind } of the open popover, or null
        this._colorWheel = null

        QuickControlPanel._ensureStylesheet()
        document.body.classList.add('quickbar-on')

        // Button grid, below the ? button and grab bar. Injected into the handle
        // so it rides the same collapsed strip.
        this._col = document.createElement('div')
        this._col.className = 'qcp-col'
        // A near miss between two buttons must not open the sheet.
        this._col.addEventListener('click', (e) => e.stopPropagation())
        const defs = [
            ['add', () => this._api.addLight()],
            ['remove', () => this._api.removeLight()],
            ['color', (btn) => this._togglePopover('color', btn)],
            ['intensity', (btn) => this._togglePopover('intensity', btn)],
            ['exposure', (btn) => this._togglePopover('exposure', btn)],   // global (always enabled)
            ['size', (btn) => this._togglePopover('size', btn)],
            ['depth', (btn) => this._togglePopover('depth', btn)],
            ['quadaim', () => this._api.toggleQuadAim()],     // quad-only look-at mode (yellow when active)
            ['snap', () => this._api.snapSurface()],
            ['hide', () => this._api.toggleVisibility()],   // eye glyph + yellow when hidden, set in refresh()
            ['lock', () => this._api.toggleLock()],
            ['overlays', () => this._api.toggleOverlays()], // global: hide all overlays/gizmos (yellow when hidden)
        ]
        this._btns = {}
        for (const [id, action] of defs) {
            const b = document.createElement('button')
            b.type = 'button'
            b.className = 'qcp-btn'
            b.dataset.qcp = id
            b.textContent = ICONS[id] || ''   // SVG-glyph buttons (hide) set innerHTML in refresh()
            b.title = QuickControlPanel._title(id)
            // stopPropagation: a tap on a button must act, not toggle the sheet
            // (the #sheet-handle click handler toggles sheet-open).
            b.addEventListener('click', (e) => {
                e.stopPropagation()
                if (b.disabled) return
                action(b)
            })
            this._btns[id] = b
            this._col.appendChild(b)
        }
        handle.appendChild(this._col)

        // Close an open popover on any outside pointerdown (capture phase so it
        // wins over canvas handlers). Buttons stopPropagation, so their own taps
        // never reach this.
        this._onDocDown = (e) => {
            if (this._popover && !this._popover.el.contains(e.target) &&
                e.target !== this._popover.btn) this._closePopover()
        }
        document.addEventListener('pointerdown', this._onDocDown, true)

        // Rotating the phone moves the buttons out from under an open popover.
        this._onOrientation = () => this._closePopover()
        this._orientationQuery = window.matchMedia('(orientation: portrait)')
        this._orientationQuery.addEventListener('change', this._onOrientation)

        this.refresh()
    }

    /** Re-sync enabled/greyed state + lock icon from app state. Idempotent;
     *  call it from the app's panel-refresh chokepoint. */
    refresh() {
        const s = this._api.getState()
        const sel = s.hasSelection
        const free = sel && !s.locked   // editable: selected AND not locked
        this._setEnabled('add', true)             // always (arms add-placement mode)
        // Add-placement mode: yellow while armed (next canvas click drops the light).
        this._btns.add.classList.toggle('qcp-active', !!s.addMode)
        this._setEnabled('remove', free)
        this._setEnabled('snap', free)
        // Snap-to-surface is a stateful toggle: yellow when the light is on the
        // surface, grey when it's free-depth (a depth scroll/drag flips it to grey).
        this._btns.snap.classList.toggle('qcp-active', !!s.surfaceMode)
        this._setEnabled('color', free)
        this._setEnabled('intensity', free)
        this._setEnabled('exposure', true)        // global — independent of selection
        this._setEnabled('size', free)
        this._setEnabled('depth', free)
        this._setEnabled('lock', sel)             // selected → can lock/unlock
        // Lock glyph reflects current state; yellow background when locked.
        this._btns.lock.textContent = s.locked ? ICONS.unlock : ICONS.lock
        this._btns.lock.title = QuickControlPanel._title(s.locked ? 'unlock' : 'lock')
        this._btns.lock.classList.toggle('qcp-active', !!s.locked)
        // Hide (visibility) toggle: main-menu eye glyph; yellow when the light is hidden.
        // Allowed even on a locked light (visibility isn't a frozen property).
        this._setEnabled('hide', sel)
        this._btns.hide.innerHTML = s.hidden ? EYE_CLOSED : EYE_OPEN
        this._btns.hide.title = s.hidden ? 'Show the selected light' : 'Hide the selected light'
        this._btns.hide.classList.toggle('qcp-active', !!s.hidden)
        // Overlays/gizmos toggle: global (always available), yellow when hidden (clean view).
        this._setEnabled('overlays', true)
        this._btns.overlays.classList.toggle('qcp-active', !!s.overlaysHidden)
        // Quad look-at (aim) toggle: only present for quad lights, enabled when the
        // quad is editable, highlighted yellow while active. (Quads always drag to
        // move; orientation is set via aim.)
        const isQuad = s.lightType === 'quad'
        this._btns.quadaim.style.display = isQuad ? '' : 'none'
        if (isQuad) {
            this._setEnabled('quadaim', free)
            this._btns.quadaim.classList.toggle('qcp-active', !!s.quadAim)
        }
        // A popover whose button just got disabled must not linger.
        if (this._popover && this._btns[this._popover.kind]?.disabled) this._closePopover()
    }

    destroy() {
        this._closePopover()
        document.removeEventListener('pointerdown', this._onDocDown, true)
        this._orientationQuery.removeEventListener('change', this._onOrientation)
        this._col.remove()
        document.body.classList.remove('quickbar-on')
    }

    // ---- popovers -------------------------------------------------------

    _togglePopover(kind, btn) {
        if (this._popover && this._popover.kind === kind) { this._closePopover(); return }
        this._closePopover()
        const el = document.createElement('div')
        el.className = 'qcp-pop'
        if (kind === 'color') this._buildColorPopover(el)
        else if (kind === 'intensity') el.appendChild(this._makeSliderRow('', this._api.intensityEl))
        else if (kind === 'exposure') el.appendChild(this._makeSliderRow('', this._api.exposureEl))
        else if (kind === 'size') this._buildSizePopover(el)
        else if (kind === 'depth') this._buildDepthPopover(el)
        this._mount.appendChild(el)
        this._popover = { el, btn, kind }
        this._positionPopover(el, btn)
    }

    _closePopover() {
        if (!this._popover) return
        this._popover.el.remove()
        this._popover = null
        this._colorWheel = null
    }

    // Place the popover beside the button grid, clamped into the viewport: above
    // it in portrait, to its left in landscape. Clear of the whole grid, so no
    // button ends up under the slider.
    _positionPopover(el, btn) {
        const r = btn.getBoundingClientRect()
        const strip = this._col.parentElement.getBoundingClientRect()
        const pad = 8
        const w = el.offsetWidth, h = el.offsetHeight
        const clamp = (v, size, max) => Math.max(pad, Math.min(max - size - pad, v))
        const portrait = window.matchMedia('(orientation: portrait)').matches
        const left = portrait ? r.left + r.width / 2 - w / 2 : strip.left - w - pad
        const top = portrait ? strip.top - h - pad : r.top + r.height / 2 - h / 2
        el.style.left = `${Math.round(clamp(left, w, window.innerWidth))}px`
        el.style.top = `${Math.round(clamp(top, h, window.innerHeight))}px`
    }

    _buildColorPopover(el) {
        const canvas = document.createElement('canvas')
        canvas.width = 220; canvas.height = 220   // 2× CSS for crispness (matches main wheel)
        canvas.className = 'qcp-wheel'
        el.appendChild(canvas)
        const [h, s] = this._api.color.getHS()
        // Second ColorWheel instance; its picks drive the canonical color path.
        this._colorWheel = new ColorWheel(canvas, (hh, ss) => this._api.color.setHS(hh, ss))
        this._colorWheel.setHS(h, s)
    }

    // Depth has no canonical DOM slider (it's a world distance), so this popover owns
    // its slider and drives the app's depth adapter. The slider is log-scaled around
    // the depth at open time (center = current, ends = ÷4 / ×4), so it reads as a
    // relative near↔far control. Live `set` per input (draft); `commit` on release
    // (one final refine + history) — same deferred-refine shape as the other sliders.
    _buildDepthPopover(el) {
        const d0 = Math.max(1e-3, this._api.depth.get())
        const RANGE = 4
        const toDepth = (v) => d0 * Math.pow(RANGE, (v - 0.5) * 2)
        const row = document.createElement('div')
        row.className = 'qcp-pop-row'
        const lab = document.createElement('span')
        lab.className = 'qcp-pop-label'; lab.textContent = '⇕'
        const slider = document.createElement('input')
        slider.type = 'range'; slider.className = 'qcp-pop-slider'
        slider.min = '0'; slider.max = '1'; slider.step = '0.001'; slider.value = '0.5'
        slider.addEventListener('input', () => this._api.depth.set(toDepth(parseFloat(slider.value))))
        slider.addEventListener('change', () => this._api.depth.commit())
        row.appendChild(lab); row.appendChild(slider)
        el.appendChild(row)
    }

    _buildSizePopover(el) {
        const s = this._api.getState()
        // Light-type aware: sphere → one radius slider; quad → width + height.
        const rows = s.lightType === 'quad'
            ? [['W', this._api.quad.widthEl], ['H', this._api.quad.heightEl]]
            : [['', this._api.radiusEl]]
        for (const [label, srcEl] of rows) {
            if (!srcEl) continue
            el.appendChild(this._makeSliderRow(label, srcEl))
        }
    }

    // A popover slider that DRIVES the canonical <input type=range> `srcEl`:
    // mirrors its range, and on input/change writes srcEl.value and dispatches
    // the matching event so the app's existing handler runs (draft+settle, the
    // history-on-change commit) and the main panel slider stays in lockstep.
    _makeSliderRow(label, srcEl) {
        const row = document.createElement('div')
        row.className = 'qcp-pop-row'
        if (label) {
            const lab = document.createElement('span')
            lab.className = 'qcp-pop-label'
            lab.textContent = label
            row.appendChild(lab)
        }
        const slider = document.createElement('input')
        slider.type = 'range'
        slider.className = 'qcp-pop-slider'
        slider.min = srcEl.min; slider.max = srcEl.max
        slider.step = srcEl.step || 'any'; slider.value = srcEl.value
        const drive = (type) => {
            srcEl.value = slider.value
            srcEl.dispatchEvent(new Event(type, { bubbles: true }))
        }
        slider.addEventListener('input', () => drive('input'))
        slider.addEventListener('change', () => drive('change'))
        row.appendChild(slider)
        return row
    }

    // ---- helpers --------------------------------------------------------

    _setEnabled(id, on) {
        const b = this._btns[id]
        b.disabled = !on
        b.classList.toggle('qcp-disabled', !on)
    }

    static _title(id) {
        return {
            add: 'Add a light — then click a point on the surface to place it',
            remove: 'Remove the selected light',
            color: 'Light color',
            intensity: 'Light intensity',
            exposure: 'Global exposure (overall brightness)',
            size: 'Light size',
            depth: 'Light depth (toward / away from camera)',
            quadaim: 'Quad: aim/look-at mode — click a point to aim the light at it',
            snap: 'Snap to surface (on = sticks to surface; off = free depth)',
            hide: 'Hide the selected light',
            lock: 'Lock the selected light',
            overlays: 'Show / hide all light overlays & gizmos (lights unselectable while hidden)',
            unlock: 'Unlock the selected light',
        }[id] || ''
    }

    static _ensureStylesheet() {
        if (document.querySelector('link[data-qcp-style]')) return
        const link = document.createElement('link')
        link.rel = 'stylesheet'
        link.href = STYLESHEET_HREF
        link.dataset.qcpStyle = '1'
        document.head.appendChild(link)
    }
}
