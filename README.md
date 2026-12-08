# Neural Render Proxies — project page

Static project page for the paper *Neural Render Proxies for Interactive and
Differentiable Lighting*. Plain HTML/CSS/JS, no build step.

## Run locally

From the repo root, start any static file server and open it in the browser:

```bash
python3 -m http.server 8000
# then open http://localhost:8000/
```

## WebGPU

The **Interactive Demo** page requires WebGPU.

**Check it:** visit [webgpureport.org](https://webgpureport.org/), or run
`navigator.gpu` in the browser console (an object = OK, `undefined` = not enabled).
In Chrome, `chrome://gpu` should show *WebGPU: Hardware accelerated*.

**Enable it:**

- **Chrome / Edge (macOS, Windows)** — `chrome://flags` → **#enable-unsafe-webgpu**
  → *Enabled* → restart.
- **Chrome (Linux / Ubuntu)**
  1. `sudo apt install mesa-vulkan-drivers vulkan-tools` (check with `vulkaninfo | head`)
  2. `chrome://flags` → **#enable-unsafe-webgpu** and **#enable-vulkan** → *Enabled* → restart
  3. If still failing, launch with:
     ```bash
     google-chrome --enable-unsafe-webgpu --enable-features=Vulkan \
                   --use-angle=vulkan --ozone-platform=x11
     ```
- **Safari (macOS)** — Settings → Advanced → *Show features for web developers*, then
  Develop → Feature Flags → **WebGPU**.
- **Firefox** — `about:config` → **dom.webgpu.enabled** → `true` → restart.
