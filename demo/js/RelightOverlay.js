export class RelightOverlay {
    draw(ctx, canvasWidth, canvasHeight, stats) {
        const { fps, latency, mode, depth, lightCount, quality, draftLabel, clamped } = stats

        ctx.save()
        // The overlay canvas is supersampled (backing store SS× its CSS size). Draw the HUD in
        // logical (CSS) px via a matching scale so text/boxes keep their size but render crisp.
        const ss = (ctx.canvas && ctx.canvas.clientWidth) ? ctx.canvas.width / ctx.canvas.clientWidth : 1
        ctx.scale(ss, ss)
        const W = canvasWidth / ss, H = canvasHeight / ss
        ctx.font = '14px monospace'

        // FPS/latency (top-left)
        const perfLabel = `${fps.toFixed(1)} fps | ${latency.toFixed(0)}ms`
        const perfW = ctx.measureText(perfLabel).width + 16
        ctx.fillStyle = 'rgba(0,0,0,0.6)'
        ctx.fillRect(4, 4, perfW, 22)
        ctx.fillStyle = '#0f0'
        ctx.fillText(perfLabel, 8, 19)

        // Cache-quality chip (second row): is what you see converged?
        if (quality) {
            const qLabel = quality.toUpperCase()
            const qColor = quality === 'final' ? '#0f0' : quality === 'refining' ? '#ff0' : '#fa0'
            const qW = ctx.measureText(qLabel).width + 16
            ctx.fillStyle = 'rgba(0,0,0,0.6)'
            ctx.fillRect(4, 30, qW, 22)
            ctx.fillStyle = qColor
            ctx.fillText(qLabel, 12, 45)
        }

        // Mode indicator (top-right); orange + WALL when the light is pinned
        // at the density-clamp boundary.
        let modeLabel = mode === 'free'
            ? `FREE d=${depth != null ? depth.toFixed(0) : '?'}`
            : 'SURFACE'
        if (clamped) modeLabel += ' · WALL'
        const modeW = ctx.measureText(modeLabel).width + 16
        ctx.fillStyle = 'rgba(0,0,0,0.6)'
        ctx.fillRect(W - modeW - 4, 4, modeW, 22)
        ctx.fillStyle = clamped ? '#f80' : (mode === 'free' ? '#ff0' : '#0f0')
        ctx.fillText(modeLabel, W - modeW + 4, 19)

        // Light count (bottom-left)
        const lightLabel = `${lightCount} light${lightCount !== 1 ? 's' : ''}`
        ctx.fillStyle = 'rgba(0,0,0,0.6)'
        ctx.fillRect(4, H - 26, ctx.measureText(lightLabel).width + 16, 22)
        ctx.fillStyle = '#aaf'
        ctx.fillText(lightLabel, 12, H - 11)

        // Active draft mode (bottom-right) — in auto mode this is the live rung.
        if (draftLabel) {
            const dLabel = draftLabel.toUpperCase()
            const dW = ctx.measureText(dLabel).width + 16
            ctx.fillStyle = 'rgba(0,0,0,0.6)'
            ctx.fillRect(W - dW - 4, H - 26, dW, 22)
            ctx.fillStyle = '#aaf'
            ctx.fillText(dLabel, W - dW + 4, H - 11)
        }

        ctx.restore()
    }
}
