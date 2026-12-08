export class RelightOverlay {
    draw(ctx, canvasWidth, canvasHeight, stats) {
        const { fps, latency } = stats

        ctx.save()
        // The overlay canvas is supersampled (backing store SS× its CSS size). Draw the HUD in
        // logical (CSS) px via a matching scale so text/boxes keep their size but render crisp.
        const ss = (ctx.canvas && ctx.canvas.clientWidth) ? ctx.canvas.width / ctx.canvas.clientWidth : 1
        ctx.scale(ss, ss)
        ctx.font = '14px monospace'

        // FPS/latency (top-left)
        const perfLabel = `${fps.toFixed(1)} fps | ${latency.toFixed(0)}ms`
        const perfW = ctx.measureText(perfLabel).width + 16
        ctx.fillStyle = 'rgba(0,0,0,0.6)'
        ctx.fillRect(4, 4, perfW, 22)
        ctx.fillStyle = '#0f0'
        ctx.fillText(perfLabel, 8, 19)

        ctx.restore()
    }
}
