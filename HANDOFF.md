# Development handoff

## Step 1 · Shared upscaling core

The duplicate Real-ESRGAN module under `legacy/` was removed after checking its public API and model support against `upscale_tools`. The original source remains in Git history.

`model_registry.py` owns model IDs and records native scale, supported output scales, precision, and tiling for the current backends. `UpscaleSession` owns a loaded backend for sequential use with one configuration. It accepts a decoded Pillow image and optional alpha and returns the upscaled image, alpha, and effective model, scale, and device. The CLI handles paths, options, and reporting. The existing `upscale_image()` function uses the same session while preserving its public signature and tuple return.

Real-ESRGAN still uses FP32 and untiled inference. A `RealESRGAN_x4plus` request for 2× still runs a native 4× network before resizing. Waifu2x delegates automatic tiling to the Vulkan runner. Its TTA subclass extends the command produced by the pinned `waifu2x-python` 2.0.4 wrapper. Recheck that integration before changing the wrapper version.

Validation included 215 unit tests, Pyright with zero findings in `upscale_tools/`, and live Real-ESRGAN and Waifu2x CLI runs at 2× and 4× on the local 16 GiB GPU. All four produced exact dimensions and preserved alpha. Live rembg runs preserved existing transparency both alone and after 2× upscaling. Both requirements files passed pip dry-run resolution against the existing venv. The image I/O suite still emits its pre-existing warnings about unclosed images opened by tests.

`pyproject.toml` is the authoritative package and dependency configuration. The legacy requirements commands remain editable-install entry points for the CPU and CUDA profiles, with each supplying the matching PyTorch index. Use `.venv\Scripts\python.exe -m pyright` for strict checking of the runtime package, launcher, and local third-party declarations. Update those narrow declarations when changing a dependency whose public types they describe. The wheel and source archive built successfully, the wheel included all bundled Waifu2x assets, and the installed CLI ran both engines at 2× against an RGBA image.

Quality enhancement now uses a two-dimensional unsharp mask to select all three color channels per pixel. The previous tests disabled enhancement and installed a global OpenCV mock, which bypassed the failing path. The suite now exercises real OpenCV and includes a 4× CLI regression that checks enhanced colors and preserved alpha with inference stubbed out.

The CLI passes an explicit `cpu`, `gpu`, or `auto` upscaling mode to `UpscaleSession`. The shared device policy selects a single GPU by index. In auto mode, Real-ESRGAN and Spandrel use the CPU if PyTorch finds no GPU. Waifu2x checks its Vulkan device indexes with an empty native batch and requires a Vulkan GPU. Its adapter rejects both explicit CPU mode and the legacy CPU ID before starting the executable.

Live validation covered explicit CUDA CPU mode, CUDA CPU fallback with devices hidden, explicit GPU selection, Waifu2x Vulkan auto selection, and Spandrel CUDA auto selection. The bundled Waifu2x 20250915 executable crashed in CPU mode when called directly as well as through the CLI. Its CPU crash has an open upstream fix. [Waifu2x PR 252](https://github.com/nihui/waifu2x-ncnn-vulkan/pull/252)

## Step 2 · Model qualification

The optional Spandrel adapter supports native 4× NMKD Superscale, SwinIR-M real-world 4× and classical 2×, and Real-ESRGAN Anime 6B. It owns RGB inference and stitches tile cores with 32 pixels of context per side. The registry owns each checkpoint's URL, expected SHA-256, and scale. The cache checks hashes before loading and installs completed downloads atomically.

The December 14 local comparison used only `nude.png` (500 × 889) on the RTX 3080 Ti Laptop GPU, with enhancement disabled. Outputs and timings are in `.cache/model-comparison/20261214-134459/`. The four added models produced exact native dimensions and peaked at 0.97–1.22 GiB of PyTorch-allocated CUDA memory. A fresh-cache SwinIR classical CLI run downloaded and verified its checkpoint and produced a PNG byte-identical to the session run. This is one input size and does not establish model quality rankings or maximum safe dimensions.

Checkpoint sources are linked in the README. OpenModelDB lists NMKD Superscale under WTFPL, and the mirror matched its published hash. SwinIR and Real-ESRGAN Anime 6B use their authors' release files. Benchmark Kandinsky ImageSR 2.0 on a single 3090 during server qualification. Keep VOSR 2.0 as a comparison candidate.

For the same input, whole-image inference on NMKD and the two SwinIR checkpoints allocated 4.50–5.68 GiB of CUDA memory. In bands around tile boundaries, 99% of absolute color-channel differences between tiled and whole-image output were at most 2 levels on an 8-bit scale. The raw comparison is saved as `tile-comparison.json` alongside the output files.

## Step 3 · MCP

Build submit, status, and result retrieval into the first version. Run jobs independently of client connections. Test locally over stdio and remotely over SSH and stdio before configuring Secure MCP Tunnel. Follow the SSH preflight and deployment paths in `AGENTS.md`. The user installed `tunnel-client` under `D:\tunnel-client` and added it to the server's PATH for live setup. The final validation is a ChatGPT attachment-to-result round trip that retrieves the full-resolution output, including results too large for an inline tunnel response.
