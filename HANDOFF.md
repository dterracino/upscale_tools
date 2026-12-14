# Development handoff

## Step 1 · Shared upscaling core

The duplicate Real-ESRGAN module under `legacy/` was removed after checking its public API and model support against `upscale_tools`. The original source remains in Git history.

`model_registry.py` owns model IDs and records native scale, supported output scales, precision, and tiling for the current backends. `UpscaleSession` owns a loaded backend for sequential use with one configuration. It accepts a decoded Pillow image and optional alpha and returns the upscaled image, alpha, and effective model, scale, and device. The CLI handles paths, options, and reporting. The existing `upscale_image()` function uses the same session while preserving its public signature and tuple return.

Real-ESRGAN still uses FP32 and untiled inference. A `RealESRGAN_x4plus` request for 2× still runs a native 4× network before resizing. Waifu2x delegates automatic tiling to the Vulkan runner. Its TTA subclass extends the command produced by the pinned `waifu2x-python` 2.0.4 wrapper. Recheck that integration before changing the wrapper version.

Validation included 215 unit tests, Pyright with zero findings in `upscale_tools/`, and live Real-ESRGAN and Waifu2x CLI runs at 2× and 4× on the local 16 GiB GPU. All four produced exact dimensions and preserved alpha. Live rembg runs preserved existing transparency both alone and after 2× upscaling. Both requirements files passed pip dry-run resolution against the existing venv. The image I/O suite still emits its pre-existing warnings about unclosed images opened by tests.

`pyproject.toml` is the authoritative package and dependency configuration. The legacy requirements commands remain editable-install entry points for the CPU and CUDA profiles, with each supplying the matching PyTorch index. Use `.venv\Scripts\python.exe -m pyright` for strict checking of the runtime package, launcher, and local third-party declarations. Update those narrow declarations when changing a dependency whose public types they describe. The wheel and source archive built successfully, the wheel included all bundled Waifu2x assets, and the installed CLI ran both engines at 2× against an RGBA image.

Quality enhancement now uses a two-dimensional unsharp mask to select all three color channels per pixel. The previous tests disabled enhancement and installed a global OpenCV mock, which bypassed the failing path. The suite now exercises real OpenCV and includes a 4× CLI regression that checks enhanced colors and preserved alpha with inference stubbed out.

## Step 2 · Model qualification

Compare the exact 4× NMKD Superscale checkpoint, SwinIR-M real-world 4× and classical 2×, and Real-ESRGAN Anime 6B with the current baselines. Evaluate one optional Spandrel adapter for these checkpoints. Benchmark Kandinsky ImageSR 2.0 on a single 3090 as the first modern generative candidate. Keep VOSR 2.0 as a comparison candidate. Record checkpoint provenance, licenses, visible artifacts, latency, peak VRAM, and safe image sizes before setting defaults.

## Step 3 · MCP

Build submit, status, and result retrieval into the first version. Run jobs independently of client connections. Test locally over stdio and remotely over SSH and stdio before configuring Secure MCP Tunnel. Follow the SSH preflight and deployment paths in `AGENTS.md`. The user installed `tunnel-client` under `D:\tunnel-client` and added it to the server's PATH for live setup. The final validation is a ChatGPT attachment-to-result round trip that retrieves the full-resolution output, including results too large for an inline tunnel response.
