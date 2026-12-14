# Upscaler MCP implementation plan

## Scope

Deploy a private `upscaler-mcp` server alongside an independent image worker. The server accepts one attached image per job, queues it, and returns a UUID. A consumer can reconnect, poll status, and retrieve the full-resolution result. The CLI and the worker share the same image processing code and model registry.

Use a single submission tool. Background removal alone is a first-class request with `remove_background` as its only operation. Combined requests run upscaling first, then enhancement, then background removal.

## Tools

| Tool | Request | Result |
| --- | --- | --- |
| `get_image_capabilities` | No arguments | Enabled models, supported scales, options, defaults, output formats, and effective limits. Generate this from the same registry and deployment config used for validation. |
| `get_service_status` | No arguments | Whether the service is accepting jobs, queue depth and capacity, and worker state (`idle`, `busy`, or `offline`). A responding MCP server can report an offline worker. |
| `submit_image_job` | `image`, `operations`, optional `output` and `idempotency_key` | `job_id`, `status: queued`, and `poll_after_seconds` after the input and queue record are durable. A matching retry returns the existing job ID. |
| `get_image_job_status` | `job_id` | `queued`, `running`, `succeeded`, `failed`, or `expired`. Include the current stage while running, a suggested poll interval while pending, and a stable error code and message on failure. |
| `get_image_job_result` | `job_id` | Successful jobs return a manifest with file name, MIME type, dimensions, byte length, SHA-256, expiry, effective settings, and a download route. For other states, return the current state with guidance on whether to poll again. |
| `read_image_chunk` | `job_id`, `offset` | Bounded bytes for the completed artifact and the next offset. Use from the download component in ChatGPT and from the stdio test client. |

## Submission options

An operation block enables that operation. Require at least one block and reject unknown options or unsupported combinations. The top-level `image` is separate from `operations` so ChatGPT can pass an attachment through `openai/fileParams`. [OpenAI file inputs](https://developers.openai.com/plugins/reference#define-file-inputs)

| Field | Contract |
| --- | --- |
| `operations.upscale` | `scale` is required and must be `2` or `4`. `model` defaults to `RealESRGAN_x4plus`, matching the CLI. The model ID implies the backend and determines supported scales. Waifu2x alone accepts `noise` (`0`–`3`, default `0`) and `tta` (default `false`). |
| `operations.enhance` | Requires `upscale` in v1. `strength` is an integer from `0` to `100`, default `60`. `back_projection` defaults to `true`. |
| `operations.remove_background` | Works by itself or with upscaling. `model` defaults to `u2net` and is restricted to the deployment's enabled rembg models. `alpha_matting` defaults to `false`. Background-only jobs preserve the input dimensions. |
| `output` | `format` is `png`, lossless `webp`, or `jpeg`, with `png` as the default. `jpeg_quality` is accepted for JPEG only and defaults to `95`. Require PNG or WebP whenever output has transparency. |

For background removal alone, the `operations` value can be `{"remove_background": {}}`. For a combined job, it can be `{"upscale": {"model": "nmkd-superscale-4x", "scale": 4}, "enhance": {}, "remove_background": {}}`.

The deployment controls GPU assignment, model availability, and filesystem locations. Return the effective model and options with the result. Reject Waifu2x requests if the deployment has no compatible Vulkan worker.

## Queue and persistence

1. Validate the typed options and attachment. Read the attachment into a private job directory with bounded fetch time and byte size. Enforce image type, decoded dimensions, and model-specific output limits before inference. Use a controlled fixture URL source during stdio tests and the authorized ChatGPT attachment handoff in live mode.
2. Publish the verified input to the job directory and insert the `queued` row in SQLite. Return the job ID only after both succeed. Clean up partial uploads and unreferenced staging files. Keep temporary attachment URLs out of durable job records and logs.
3. An independent worker atomically claims the oldest eligible job. Store a claim token, lease, and attempt count. Keep the lease alive during inference. Fence result publication by claim token so an old worker cannot publish after its job is reclaimed. Allow one recovery retry for an interrupted worker; validation and processing errors are terminal.
4. Encode the result to a temporary file and atomically publish it before marking the job `succeeded`. Remove the input after the job reaches a terminal state. Retain completed artifacts for 24 hours initially, then expire their manifests and remove the files. Scope UUID lookup and idempotency keys to the authenticated caller; the UUID alone supplies no authorization.

Start with a configurable limit of 16 pending jobs and one GPU worker. Enable a second worker for the second RTX 3090 after concurrent claim and recovery tests pass. Each job runs on one worker and one GPU. Publish per-model image limits only after testing the target system.

The stdio deployment binds each server and state directory to a configured trusted operator. Job callers cannot choose that owner. Before sharing one state directory across multiple users, provide trusted per-user identity at the transport boundary. Keep the fixture directory disabled for live traffic and configure exact HTTPS attachment origins.

## Protocol and file delivery

- Use the official Python MCP SDK and test each supported protocol revision. For handshake-era clients, verify `initialize` and protocol-level `ping`. For the `2026-07-28` revision, verify `server/discover`. Verify `tools/list`, schema validation, and `tools/call` on both supported paths. `get_service_status` reports application readiness independently of protocol liveness. [MCP specification update](https://blog.modelcontextprotocol.io/posts/2026-07-28/) · [Python SDK compatibility notes](https://py.sdk.modelcontextprotocol.io/deprecated/)
- Keep stdio stdout reserved for MCP messages. Write diagnostics to stderr or service logs. Run the stdio front end and worker as separate processes so closing a client leaves queued and running jobs intact.
- Secure MCP Tunnel has a 120-second request deadline and a 10 MiB limit on each serialized request or response. Keep submission focused on validation and staging. For result delivery, the ChatGPT component retrieves bounded chunks, assembles the original file, and checks its SHA-256. Prove that this works in the target ChatGPT workspace with an output larger than 10 MiB before calling delivery complete. [Secure MCP Tunnel limits](https://developers.openai.com/api/docs/guides/secure-mcp-tunnels#limits)

## Implementation and acceptance order

1. **Shared pipeline and local service.** Extract typed operation settings and shared processing from the CLI. Implement the worker, queue, tool schemas, and stdio transport. Test protocol discovery and liveness, worker-offline readiness, each operation combination, invalid options, queue capacity, retry deduplication, caller isolation, worker recovery, expiry, and byte-exact chunk retrieval. Run the existing CLI suite as a regression check.
2. **GPU server over SSH and stdio.** Deploy under `D:\upscaler-mcp` using the SSH procedure in [AGENTS.md](../AGENTS.md#gpu-server-access-and-deployment). Run a real job, disconnect, reconnect from a fresh stdio session, and retrieve the same result. Verify device placement and the recovery and concurrent claim paths before enabling the second worker.
3. **Secure MCP Tunnel and ChatGPT.** Configure the installed `D:\tunnel-client` after the local and SSH tests pass. Verify plugin discovery, attachment upload, polling, and an exact full-resolution download across the tunnel. The result handoff test must cover transparency and a file above the tunnel's inline limit.
