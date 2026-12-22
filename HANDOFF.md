# Development handoff

The [documentation index](docs/README.md) links to current references, open work, and the archived review. The sections below record implementation and deployment history.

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

Checkpoint sources are linked in the README. OpenModelDB lists NMKD Superscale under WTFPL, and the mirror matched its published hash. SwinIR and Real-ESRGAN Anime 6B use their authors' release files. Kandinsky ImageSR 2.0 and VOSR 2.0 remain candidates for a future model comparison.

For the same input, whole-image inference on NMKD and the two SwinIR checkpoints allocated 4.50–5.68 GiB of CUDA memory. In bands around tile boundaries, 99% of absolute color-channel differences between tiled and whole-image output were at most 2 levels on an 8-bit scale. The raw comparison is saved as `tile-comparison.json` alongside the output files.

## Step 3 · MCP

`upscaler-mcp` is implemented and installed under `D:\upscaler-mcp`. The [MCP reference](docs/MCP_PLAN.md) defines the job and tool contracts. The stdio server and the independent workers share a SQLite queue. One state directory serves a single trusted operator. Scope any live plugin accordingly.

All 229 local tests passed and strict Pyright reported zero findings. Local stdio inference covered upscale only, background removal only, and the combined operation. The stdio transport test reassembled an 11 MiB artifact and verified its SHA-256 after reconnecting.

On the GPU server, a legacy MCP client submitted combined jobs and disconnected. A new client polled the jobs and verified their full-resolution RGBA results by SHA-256. SwinIR classical 2× produced 128 × 80 on GPU 0, and NMKD Superscale 4× produced 256 × 160 on GPU 1. The default Real-ESRGAN 4× and U²-Net pipeline also produced a verified 256 × 160 result on GPU 0. A separate test removed a staged fixture and confirmed the new client reported the job as failed with a diagnostic tied to its job ID. The workers used `--once` and exited after testing. The smoke tests used a synthetic image in `fixtures` and the separate `smoke-state` directory. The Windows SSH procedure is in [AGENTS.md](AGENTS.md#gpu-server-access-and-deployment).

The installed tunnel client is `D:\tunnel-client\tunnel-client.exe`. The `upscaler-mcp` profile lives in `D:\upscaler-mcp\tunnel-profiles` and reads `CONTROL_PLANE_API_KEY`. The operator saved the key in a Windows-encrypted CLIXML file and loaded it in the PowerShell session running the tunnel. The tunnel's loopback health and readiness endpoints both returned HTTP 200, and the operator confirmed ChatGPT successfully called `get_image_capabilities`. One GPU 0 test worker was started via foreground SSH and reported idle in the live queue. Restart the worker if its SSH session ends.

The first ChatGPT attachment submission reached the live server and was rejected because the state had no configured attachment origins. The operator's retry reported `oaisdmntprcentralus.blob.core.windows.net`. Adding its exact HTTPS origin let later submissions reach image validation. Keep fixture access confined to `smoke-state`. [OpenAI Secure MCP Tunnel guide](https://developers.openai.com/api/docs/guides/secure-mcp-tunnels)

On December 15, 2026, ChatGPT supplied `sdmntprcentralus.oaiusercontent.com` for another attachment. Both observed HTTPS origins were initially added to the exact allowlist. OpenAI's file-input contract supplies a download URL without specifying a stable hostname list. [OpenAI file input reference](https://developers.openai.com/plugins/reference#define-file-inputs)

The trusted personal deployment now uses `attachment_policy: public_https`. The server checks every resolved IPv4 or IPv6 address, pins each connection attempt to a validated address, retains TLS certificate verification for the original hostname, and verifies the connected peer. The transport uses HTTPS on port 443 with redirects and environment proxies disabled. It enforces a 20-second download budget, the existing per-image byte and pixel limits, and image validation. Logs audit hostnames. The original origins remain in the configuration for the optional `allowlist` mode, which applies the same outbound safeguards. The previous live configuration is backed up under `D:\upscaler-mcp\public-attachments-20261215-115552`.

The next ChatGPT submission passed attachment origin and download checks, then exceeded the pixel limit. SwinIR classical 2× processed a synthetic 1,600 × 1,250 input on the second 3090, returning 3,200 × 2,500 with 1.07 GiB peak PyTorch allocation. That deployment raised the model and standalone background removal to 2 MP input. Size errors now show the actual dimensions and the selected operation's limit.

The 40 MP qualification under `D:\upscaler-mcp\qualification-40mp-20261214-153135` produced 8,000 × 5,000 RGBA PNGs with synthetic input. NMKD 4× took 21.66 seconds with 1.24 GiB peak PyTorch allocation and produced 120,769,695 bytes. SwinIR classical 2× took 169.41 seconds with 1.07 GiB peak allocation and produced 95,207,381 bytes. Both retained alpha and passed byte-exact chunk retrieval over MCP stdio. The live state caps these models at 40 MP delivered resolution and keeps the existing limits for other upscale models and standalone background removal. The ChatGPT widget download proved unsuccessful.

## Persistent image production · Phase 1

Phase 1 of the [production specification](docs/Upscaler-MCP-Production-Specification.md) is implemented. The repository had no consumer of `read_image_chunk` outside the retired app and its tests. `get_image_job_result` now returns metadata and a server-local path for saved artifacts. Named submissions save automatically. `save_image_job` persists a completed artifact without rerunning the GPU. Phase 2 remains in the specification for later development.

Choose an absolute `output_directory` in the existing service `config.json`. The destination must support same-volume hard links between its staging and final files. Keep temporary job `files` and the production directory separate. The SQLite migration adds the requested name, checkpoint token, and saved-image journal in place. Reserved paths survive restarts. The journal reconciles interrupted publication using the staging file's identity and never replaces a file already at the final path. Run the service with filesystem permissions appropriate for a trusted operator.

Named jobs remain running while saving. A persistence failure reports a terminal failure and leaves the encoded temporary artifact available for a manual retry through its normal retention period. A successful retry restores the job's success state. Saved files have no artifact expiration. Missing or size-changed saved files are reported as unavailable when no other copy remains. The original `expires_at` field shows expiration only for temporary data. The `saved_images` table owns metadata for permanent results independently of temporary cleanup.

Validation covered 239 unit tests, strict Pyright, and real NMKD 4× GPU inference on the local 3080 Ti. The isolated SSH and stdio run under `D:\upscaler-mcp\phase1-smoke-20261214-160642` used RTX 3090 GPU 1. It verified automatic naming, an unnamed combined upscale/enhance/background-removal job, later saving without reprocessing, collision suffixes, and SHA-256 checks on both 256 × 160 RGBA PNGs. The live tunnel and its configuration were left in place.

The operator confirmed that the filename and result information in live ChatGPT matched the file in the GPU server's `ready` folder. This closes the live named-file acceptance check. The GPU smoke tests provide the separate byte-integrity checks.

## Optional preview and live production deployment

`output.preview` defaults to `false`. The worker uses the final processed pixels and alpha to encode an original-input-resolution PNG. `get_image_job_result` reports `preview_available` and `get_image_job_preview` returns native MCP image content. The PNG shares temporary job retention, including when the production artifact was saved. Preview failure and the 7 MiB raw transport ceiling leave the production artifact intact. Idempotency comparison treats old jobs that omitted `preview` as equivalent to `preview: false`.

The isolated SSH and stdio run under `D:\upscaler-mcp\preview-smoke-20261214-161843` validated a named 256 × 160 WebP and a 64 × 40 PNG preview with alpha on RTX 3090 GPU 0. The wheel from that directory was installed in the live venv. `D:\upscaler-mcp\state\config.json` now points at `D:\upscaler-mcp\ready` while the existing attachment origins and model limits are retained. The tunnel relaunched its stdio child and the GPU 0 worker was restarted. The previous configuration is in `live-config-before.json` in the staging folder.

ChatGPT job `4d013914-178c-49c9-b6c4-fef03f65a855` succeeded and generated a 1536 × 1024 RGBA PNG. The native preview tool returned the image over stdio. A subsequent experiment added an inline MCP Apps preview, which rendered a PNG in a headless browser test.

The operator confirmed that repeated calls to `get_image_job_preview` let ChatGPT evaluate the image without exhausting its context. The `show_image_job_preview` widget exhausted context when the preview rendered, even though its raw response contained a single base64 copy in `_meta`. The widget and display tool were removed. The [ChatGPT preview compatibility note](docs/Upscaler-MCP-Production-Specification.md#chatgpt-preview-compatibility) records the observations and the unverified explanation. `get_image_job_preview` remains the only preview tool and returns exactly one native PNG image block.

## Single worker and restart recovery

The operator chose one GPU worker backed by the queue. The focused MCP and artifact-persistence suite passed all 14 tests, including re-opening the queue after a stdio process exits, reclaiming an expired lease, and saving a checkpointed result with a fresh worker. A read-only SSH check confirmed the live SQLite database and running processes. The check found no matching Windows startup task or service. Automatic startup after a full reboot remains unverified.

## Phase 2 direction

The next implementation is pending review of the [shared MCP deployment plan](docs/MCP-SHARED-DEPLOYMENT-PLAN.md). It proposes separate tunnel profiles for the two ChatGPT workspaces, one loopback HTTP MCP server, one SQLite queue and GPU worker, shared jobs and Ready folders, and a Windows PySide6 dashboard. The first profile feature is folder routing. Full processing recipes, inheritance, and persisted effective settings remain in the [production profile design](docs/Upscaler-MCP-Production-Specification.md#phase-2--production-profiles-future-work).

## CLI JSON sidecars

AI Enhance can run the independently installed CLI with `--write-sidecar` and read `<output filename>.json` once the command succeeds. The versioned UTF-8 JSON records the resolved operations and image metadata with elapsed timings in seconds. The CLI publishes it atomically after saving the image. [JSON sidecar contract](README.md#json-processing-sidecar)

Standalone background removal on Windows used to fall back to CPU after ONNX Runtime failed to find `cublasLt64_12.dll`. The CUDA 12.8 PyTorch wheel already contained the DLL. The shared background-removal adapter now calls ONNX Runtime's preload API before opening a CUDA-capable Windows session, including when the caller has never imported PyTorch.

Deployed the fix to `D:\upscaler-mcp\.venv` on December 15, 2026. The server's previous ONNX Runtime GPU 1.32.0 targeted CUDA 13 and failed at cuDNN inference in a direct probe. The GPU extra now pins ONNX Runtime GPU 1.24.4, matching the existing PyTorch CUDA 12.8 install. On RTX 3090 GPU 0, ONNX profiling confirmed CUDA kernel execution with ONNX Runtime 1.24.4 both with and without PyTorch imported. The isolated MCP smoke job verified a named RGBA file, its SHA-256, and a native PNG preview after reconnecting.

The deployment restarted the single GPU worker and the stdio child. The original tunnel client stayed up and passed both health endpoints, and a fresh SSH/stdio connection reported seven tools and one idle worker. The live configuration hash and all seven succeeded job records were retained. The deployment files and rollback wheels are under `D:\upscaler-mcp\cuda-rembg-20261215-af26b80`. AI Enhance was observed configured to launch the same upscaler venv.
