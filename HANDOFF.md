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

`upscaler-mcp` is implemented and installed under `D:\upscaler-mcp`. The [MCP plan](docs/MCP_PLAN.md) defines the job and tool contracts. The stdio server and the independent workers share a SQLite queue. One state directory serves a single trusted operator. Scope any live plugin accordingly.

All 229 local tests passed and strict Pyright reported zero findings. Local stdio inference covered upscale only, background removal only, and the combined operation. The stdio transport test reassembled an 11 MiB artifact and verified its SHA-256 after reconnecting.

On the GPU server, a legacy MCP client submitted combined jobs and disconnected. A new client polled the jobs and verified their full-resolution RGBA results by SHA-256. SwinIR classical 2× produced 128 × 80 on GPU 0, and NMKD Superscale 4× produced 256 × 160 on GPU 1. The default Real-ESRGAN 4× and U²-Net pipeline also produced a verified 256 × 160 result on GPU 0. A separate test removed a staged fixture and confirmed the new client reported the job as failed with a diagnostic tied to its job ID. The workers used `--once` and exited after testing. The smoke tests used a synthetic image in `fixtures` and the separate `smoke-state` directory. The Windows SSH procedure is in [AGENTS.md](AGENTS.md#gpu-server-access-and-deployment).

The installed tunnel client is `D:\tunnel-client\tunnel-client.exe`. The `upscaler-mcp` profile lives in `D:\upscaler-mcp\tunnel-profiles` and reads `CONTROL_PLANE_API_KEY`. The operator saved the key in a Windows-encrypted CLIXML file and loaded it in the PowerShell session running the tunnel. The tunnel's loopback health and readiness endpoints both returned HTTP 200, and the operator confirmed ChatGPT successfully called `get_image_capabilities`. One GPU 0 test worker was started via foreground SSH and reported idle in the live queue. Restart the worker if its SSH session ends.

The first ChatGPT attachment submission reached the live server and was rejected because the state had no configured attachment origins. The updated service logs and returns the rejected HTTPS hostname and excludes the URL path and query. The operator's retry reported `oaisdmntprcentralus.blob.core.windows.net`. Its exact HTTPS origin is now in `D:\upscaler-mcp\state\config.json`. The tunnel relaunched its stdio subprocess, readiness returned HTTP 200, and one GPU worker was idle. Keep fixture access confined to `smoke-state`. The remaining live checks are attachment submission, polling, and a transparent result over 10 MiB downloaded byte-for-byte. [OpenAI Secure MCP Tunnel guide](https://developers.openai.com/api/docs/guides/secure-mcp-tunnels)

The next ChatGPT submission passed attachment origin and download checks, then exceeded the pixel limit. SwinIR classical 2× processed a synthetic 1,600 × 1,250 input on the second 3090, returning 3,200 × 2,500 with 1.07 GiB peak PyTorch allocation. That deployment raised the model and standalone background removal to 2 MP input. Size errors now show the actual dimensions and the selected operation's limit.

The 40 MP qualification under `D:\upscaler-mcp\qualification-40mp-20261214-153135` produced 8,000 × 5,000 RGBA PNGs with synthetic input. NMKD 4× took 21.66 seconds with 1.24 GiB peak PyTorch allocation and produced 120,769,695 bytes. SwinIR classical 2× took 169.41 seconds with 1.07 GiB peak allocation and produced 95,207,381 bytes. Both retained alpha and passed byte-exact chunk retrieval over MCP stdio. The live state now caps these models at 40 MP delivered resolution and keeps the existing limits for other upscale models and standalone background removal. The tunnel is ready and the worker is idle. Download of a large output in the ChatGPT widget still needs a live test.
