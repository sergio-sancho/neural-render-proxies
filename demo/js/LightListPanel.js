/**
 * LightListPanel — lights grouped by layer, with per-light AND per-layer
 * controls.
 *
 * Layout:
 *   LIGHTS                [+ Layer] [+ Light]
 *   Layer 1   (✎ ◉ lock 👁 ✕)
 *     Light 1 (◉ ✎ lock 👁 ✕)
 *     Light 2
 *   Layer 2
 *     Light 3
 *
 * Light rows are draggable onto a layer header (or another light row) to move
 * them between layers. Inline renaming (✎) works for both lights and layers;
 * ◉ is hold-to-preview (solo a light / focus a layer); ✕ on a layer deletes
 * the layer AND its lights (disabled while locked or for the last layer).
 * Styling lives in css/style.css.
 */

export const EYE_OPEN = `<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.3"><path d="M1.5 8s2.5-4.2 6.5-4.2S14.5 8 14.5 8 12 12.2 8 12.2 1.5 8 1.5 8z"/><circle cx="8" cy="8" r="2.1"/></svg>`
export const EYE_CLOSED = `<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.3"><path d="M2.5 9.5C4 11.2 5.9 12.2 8 12.2s4-1 5.5-2.7"/><path d="M5.2 11.8l-.6 1.7M10.8 11.8l.6 1.7M2.7 10.2l-1.4 1.1M13.3 10.2l1.4 1.1"/></svg>`
const PENCIL = `<svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.3"><path d="M3 13l.7-2.8L11 2.9a1.2 1.2 0 0 1 1.7 0l.4.4a1.2 1.2 0 0 1 0 1.7L5.8 12.3 3 13z"/></svg>`
const LOCK_CLOSED = `<svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.3"><rect x="3.5" y="7" width="9" height="6.5" rx="1.2"/><path d="M5.5 7V5a2.5 2.5 0 0 1 5 0v2"/></svg>`
const LOCK_OPEN = `<svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.3"><rect x="3.5" y="7" width="9" height="6.5" rx="1.2"/><path d="M5.5 7V5a2.5 2.5 0 0 1 4.9-.7"/></svg>`

const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]))

export class LightListPanel {
    constructor(callbacks) {
        this._cb = callbacks
        this._container = null
        this._listEl = null
        this._renaming = false       // while true, renders are deferred so the
        this._gainDrag = false       // inline input / mid-drag slider isn't
        this._pendingRender = null   // wiped by async frame renders
    }

    mount(containerEl) {
        if (!containerEl) return
        this._container = document.createElement('div')
        this._container.id = 'relight-light-list'
        this._container.innerHTML = `
            <div class="lights-header">
                <span class="section-title">Lights</span>
                <div class="lights-header-btns">
                    <button id="relight-reset" class="mini-btn reset-btn" title="Reset: clear this scene's saved session and start fresh (undoable with Cmd+Z)">Reset</button>
                    <button id="relight-add-layer" class="mini-btn" title="Add a layer (max 10)">＋ Layer</button>
                    <button id="relight-add-light" class="mini-btn" title="Add a light to the selected layer">＋ Light</button>
                </div>
            </div>
            <div id="relight-lights-container"></div>
        `
        containerEl.appendChild(this._container)
        this._listEl = this._container.querySelector('#relight-lights-container')
        this._container.querySelector('#relight-reset').addEventListener('click', () => this._cb.onReset())
        this._container.querySelector('#relight-add-layer').addEventListener('click', () => this._cb.onAddLayer())
        this._container.querySelector('#relight-add-light').addEventListener('click', () => this._cb.onAdd())
    }

    // Reflect add-light placement mode on the "＋ Light" button (yellow while armed).
    // The button lives in the persistent header (render() only repaints the list),
    // so the class survives re-renders.
    setAddArmed(on) {
        this._container?.querySelector('#relight-add-light')?.classList.toggle('armed', !!on)
    }

    unmount() {
        if (this._container) {
            this._container.remove()
            this._container = null
            this._listEl = null
            this._renaming = false
            this._pendingRender = null
        }
    }

    render(lights, layers, selectedLightId) {
        if (!this._listEl) return
        if (this._renaming || this._gainDrag) {
            this._pendingRender = [lights, layers, selectedLightId]
            return
        }
        const selectedLayer = lights.find(l => l.id === selectedLightId)?.layer ?? 0

        const html = []
        layers.forEach((layer, li) => {
            const members = lights.filter(l => (l.layer ?? 0) === li)
            const headClass = ['layer-head', layer.visible ? '' : 'hidden-light',
                layer.locked ? 'locked' : '', li === selectedLayer ? 'selected-layer' : '']
                .filter(Boolean).join(' ')
            html.push(`<div class="${headClass}" data-layer-idx="${li}">
                <span class="layer-name">${esc(layer.name)}</span>
                ${members.length === 0 ? '<span class="layer-empty">empty</span>' : ''}
                <input type="range" class="layer-gain" data-li="${li}" min="0" max="2" step="0.05" value="${layer.gain ?? 1}" title="Layer exposure (gain): ${(layer.gain ?? 1).toFixed(2)}" ${layer.locked ? 'disabled' : ''}>
                <button class="icon-btn layer-rename" data-li="${li}" title="Rename layer">${PENCIL}</button>
                <button class="icon-btn layer-solo" data-li="${li}" title="Hold to view this layer alone">◉</button>
                <button class="icon-btn layer-lock" data-li="${li}" title="${layer.locked ? 'Unlock layer' : 'Lock layer (freezes all its lights)'}">${layer.locked ? LOCK_CLOSED : LOCK_OPEN}</button>
                <button class="icon-btn layer-eye" data-li="${li}" title="${layer.visible ? 'Hide layer' : 'Show layer'}">${layer.visible ? EYE_OPEN : EYE_CLOSED}</button>
                <button class="icon-btn layer-remove" data-li="${li}" title="${layer.locked || layers.length <= 1 ? 'Cannot delete (locked or last layer)' : 'Delete layer and its lights'}" ${layer.locked || layers.length <= 1 ? 'disabled' : ''}>✕</button>
            </div>`)
            for (const l of members) {
                const effLocked = l.locked || layer.locked
                const rowClass = ['light-row', l.id === selectedLightId ? 'selected' : '',
                    (l.visible && layer.visible) ? '' : 'hidden-light', effLocked ? 'locked' : '']
                    .filter(Boolean).join(' ')
                const swatch = `background:rgb(${Math.round(l.color[0] * 255)},${Math.round(l.color[1] * 255)},${Math.round(l.color[2] * 255)})`
                const swatchClass = l.subtract ? 'light-swatch subtract' : 'light-swatch'
                html.push(`<div class="${rowClass}" data-light-id="${l.id}" data-layer-idx="${li}" ${effLocked ? '' : 'draggable="true"'}>
                    <span class="${swatchClass}" style="${swatch}" title="${l.subtract ? 'Subtractive light' : ''}"></span>
                    <span class="light-name">${esc(l.name)}</span>
                    <button class="icon-btn light-solo" data-solo-id="${l.id}" title="Hold to view this light alone">◉</button>
                    <button class="icon-btn light-rename" data-rename-id="${l.id}" title="Rename light">${PENCIL}</button>
                    <button class="icon-btn light-lock" data-lock-id="${l.id}" title="${l.locked ? 'Unlock light' : 'Lock light (freeze position, color, intensity, radius)'}" ${layer.locked ? 'disabled' : ''}>${l.locked ? LOCK_CLOSED : LOCK_OPEN}</button>
                    <button class="icon-btn light-eye" data-toggle-id="${l.id}" title="${l.visible ? 'Hide' : 'Show'}">${l.visible ? EYE_OPEN : EYE_CLOSED}</button>
                    <button class="icon-btn light-remove" data-remove-id="${l.id}" title="${effLocked ? 'Unlock to remove' : 'Remove light'}" ${effLocked ? 'disabled' : ''}>✕</button>
                </div>`)
            }
        })
        this._listEl.innerHTML = html.join('')
        this._wire()
    }

    _wire() {
        const el = this._listEl
        const cb = this._cb

        el.querySelectorAll('.light-row').forEach(row => {
            const id = parseInt(row.dataset.lightId)
            row.addEventListener('click', (e) => {
                if (e.target.closest('button')) return
                cb.onSelect(id)
            })
            // Drag a light to another layer (header or any row of that layer)
            row.addEventListener('dragstart', (e) => {
                e.dataTransfer.setData('text/plain', String(id))
                e.dataTransfer.effectAllowed = 'move'
                row.classList.add('dragging')
            })
            row.addEventListener('dragend', () => row.classList.remove('dragging'))
        })

        // Both layer headers and light rows accept drops (a row targets its layer)
        el.querySelectorAll('[data-layer-idx]').forEach(target => {
            const li = parseInt(target.dataset.layerIdx)
            target.addEventListener('dragover', (e) => {
                e.preventDefault()
                e.dataTransfer.dropEffect = 'move'
                target.classList.add('drop-target')
            })
            target.addEventListener('dragleave', () => target.classList.remove('drop-target'))
            target.addEventListener('drop', (e) => {
                e.preventDefault()
                target.classList.remove('drop-target')
                const id = parseInt(e.dataTransfer.getData('text/plain'))
                if (!isNaN(id)) cb.onMoveToLayer(id, li)
            })
        })

        el.querySelectorAll('[data-toggle-id]').forEach(b =>
            b.addEventListener('click', () => cb.onToggleVisibility(parseInt(b.dataset.toggleId))))
        el.querySelectorAll('[data-remove-id]').forEach(b =>
            b.addEventListener('click', () => cb.onRemove(parseInt(b.dataset.removeId))))
        el.querySelectorAll('[data-lock-id]').forEach(b =>
            b.addEventListener('click', () => cb.onToggleLock(parseInt(b.dataset.lockId))))
        el.querySelectorAll('[data-rename-id]').forEach(b =>
            b.addEventListener('click', () => this._beginRename(
                el.querySelector(`.light-row[data-light-id="${b.dataset.renameId}"] .light-name`),
                (name) => cb.onRename(parseInt(b.dataset.renameId), name))))
        el.querySelectorAll('[data-solo-id]').forEach(b => {
            const id = parseInt(b.dataset.soloId)
            b.addEventListener('pointerdown', (e) => { e.preventDefault(); cb.onSoloHold(id, true) })
            b.addEventListener('pointerup', () => cb.onSoloHold(id, false))
            b.addEventListener('pointerleave', () => cb.onSoloHold(id, false))
        })

        // Layer controls
        el.querySelectorAll('.layer-rename').forEach(b =>
            b.addEventListener('click', () => this._beginRename(
                el.querySelector(`.layer-head[data-layer-idx="${b.dataset.li}"] .layer-name`),
                (name) => cb.onRenameLayer(parseInt(b.dataset.li), name))))
        el.querySelectorAll('.layer-eye').forEach(b =>
            b.addEventListener('click', () => cb.onToggleLayerVisibility(parseInt(b.dataset.li))))
        el.querySelectorAll('.layer-lock').forEach(b =>
            b.addEventListener('click', () => cb.onToggleLayerLock(parseInt(b.dataset.li))))
        el.querySelectorAll('.layer-remove').forEach(b =>
            b.addEventListener('click', () => cb.onRemoveLayer(parseInt(b.dataset.li))))
        el.querySelectorAll('.layer-solo').forEach(b => {
            const li = parseInt(b.dataset.li)
            b.addEventListener('pointerdown', (e) => { e.preventDefault(); cb.onLayerSoloHold(li, true) })
            b.addEventListener('pointerup', () => cb.onLayerSoloHold(li, false))
            b.addEventListener('pointerleave', () => cb.onLayerSoloHold(li, false))
        })
        // Layer gain: live recomposite per input; commit (+ deferred re-render)
        // on release. Renders are deferred during the drag (see render()).
        el.querySelectorAll('.layer-gain').forEach(s => {
            const li = parseInt(s.dataset.li)
            s.addEventListener('pointerdown', () => { this._gainDrag = true })
            s.addEventListener('input', () => cb.onLayerGain(li, parseFloat(s.value), false))
            s.addEventListener('change', () => {
                this._gainDrag = false
                cb.onLayerGain(li, parseFloat(s.value), true)
                if (this._pendingRender) {
                    const p = this._pendingRender
                    this._pendingRender = null
                    this.render(...p)
                }
            })
        })
    }

    // Inline rename shared by light and layer names. While the input is open,
    // async frame renders are deferred (see render()).
    _beginRename(span, commit) {
        if (!span) return
        this._renaming = true
        const input = document.createElement('input')
        input.type = 'text'
        input.className = 'light-name-input'
        input.value = span.textContent
        span.replaceWith(input)
        input.focus()
        input.select()
        let done = false
        const finish = (name) => {
            if (done) return
            done = true
            this._renaming = false
            if (name && name !== span.textContent) {
                commit(name)   // app re-renders the panel with the new name
            } else if (this._pendingRender) {
                this.render(...this._pendingRender)
            } else {
                input.replaceWith(span)
            }
            this._pendingRender = null
        }
        input.addEventListener('keydown', (e) => {
            e.stopPropagation()
            if (e.key === 'Enter') finish(input.value.trim())
            else if (e.key === 'Escape') finish(null)
        })
        input.addEventListener('blur', () => finish(input.value.trim()))
        input.addEventListener('click', (e) => e.stopPropagation())
    }
}
