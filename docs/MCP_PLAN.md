# Upscaler MCP reference

## Scope

The private `upscaler-mcp` server runs alongside an independent image worker. The server accepts one attached image per job, queues it, and returns a UUID. A consumer can reconnect, poll status, and retrieve metadata about the server-local result. The CLI and the worker share the same upscaling code and model registry. The [production specification](Upscaler-MCP-Production-Specification.md) defines the local file workflow and future profiles.

Use a single submission tool. Background removal alone is a first-class request with `remove_background` as its only operation. Combined requests run upscaling first, then enhancement, then background removal.

## Tools

| Tool | Request | Result |
| --- | --- | --- |
| `get_image_capabilities` | No arguments | Enabled models, supported scales, options, defaults, output formats, and effective limits. Generate this from the same registry and deployment config used for validation. |
| `get_service_status` | No arguments | Whether the service is accepting jobs, queue depth and capacity, and worker state (`idle`, `busy`, or `offline`). A responding MCP server can report an offline worker. |
| `submit_image_job` | `image`, `operations`, optional `output`, `name`, and `idempotency_key` | `job_id`, `status: queued`, and `poll_after_seconds` after the input and queue record are durable. A matching retry returns the existing job ID. Named images are saved after processing. |
| `get_image_job_status` | `job_id` | `queued`, `running`, `succeeded`, `failed`, or `expired`. Include the current stage while running, a suggested poll interval while pending, and a stable error code and message on failure. |
| `get_image_job_result` | `job_id` | Result manifest with filename, MIME type, dimensions, byte length, SHA-256, effective settings, and local persistence state. |
| `save_image_job` | `job_id`, `name` | Save an existing encoded image to the production directory and return its actual filename and path. |
| `get_image_job_preview` | `job_id` | Return an available opt-in PNG at the original input resolution as a single native MCP image block for model visual evaluation. |

## Submission options

An operation block enables that operation. Require at least one block and reject unknown options or unsupported combinations. The top-level `image` is separate from `operations` so ChatGPT can pass an attachment through `openai/fileParams`. [OpenAI file inputs](https://developers.openai.com/plugins/reference#define-file-inputs)

| Field | Contract |
| --- | --- |
| `operations.upscale` | `scale` is required and must be `2` or `4`. `model` defaults to `RealESRGAN_x4plus`, matching the CLI. The model ID implies the backend and determines supported scales. Waifu2x alone accepts `noise` (`0`–`3`, default `0`) and `tta` (default `false`). |
| `operations.enhance` | Requires `upscale` in v1. `strength` is an integer from `0` to `100`, default `60`. `back_projection` defaults to `true`. |
| `operations.remove_background` | Works by itself or with upscaling. `model` defaults to `u2net` and is restricted to the deployment's enabled rembg models. `alpha_matting` defaults to `false`. Background-only jobs preserve the input dimensions. |
| `output` | `format` is `png`, lossless `webp`, or `jpeg`, with `png` as the default. `jpeg_quality` is accepted for JPEG only and defaults to `95`. Require PNG or WebP whenever output has transparency. Set `preview: true` to request a temporary PNG preview. |

For background removal alone, the `operations` value can be `{"remove_background": {}}`. For a combined job, it can be `{"upscale": {"model": "nmkd-superscale-4x", "scale": 4}, "enhance": {}, "remove_background": {}}`.

The deployment controls GPU assignment, model availability, and filesystem locations. Return the effective model and options with the result. Reject Waifu2x requests if the deployment has no compatible Vulkan worker.

## Queue and persistence

1. Validate the typed options and attachment. Read the attachment into a private job directory with bounded fetch time and byte size. Enforce image type, decoded dimensions, and model-specific output limits before inference. Use a controlled fixture URL source during stdio tests and the authorized ChatGPT attachment handoff in live mode.
2. Publish the verified input to the job directory and insert the `queued` row in SQLite. Return the job ID only after both succeed. Clean up partial uploads and unreferenced staging files. Keep temporary attachment URLs out of durable job records and logs.
3. An independent worker atomically claims the oldest eligible job. Store a claim token, lease, and attempt count. Keep the lease alive during inference. Fence result publication by claim token so an old worker cannot publish after its job is reclaimed. Allow one recovery retry for an interrupted worker; validation and processing errors are terminal.
4. Checkpoint the encoded result in temporary storage. For named jobs, publish the production copy before marking the job `succeeded`. A persistence failure preserves the temporary result for retry. Remove the input after processing and expire temporary results according to `result_ttl_seconds`. Keep saved metadata and production files beyond temporary expiration. Scope UUID lookup and idempotency keys to the authenticated caller.

The queue capacity defaults to 16 pending jobs. The deployment uses one GPU worker and processes one job at a time. Use `get_image_capabilities` to read the deployment's effective per-model limits.

The queue and staged input files live under a persistent state root. On the GPU server, restart the worker and stdio service with `D:\upscaler-mcp\state` so they reopen the same `jobs.sqlite3` database and `files` directory. Queued jobs retain their IDs and order. An interrupted job can be reclaimed once its lease expires (40 seconds after the last heartbeat). If a named job already encoded its result, the new worker retries saving that result without rerunning inference. Queue recovery starts when the worker comes back online. Verify Windows startup separately if the deployment must recover without an operator after a reboot.

The stdio deployment binds each server and state directory to a configured trusted operator. Job callers cannot choose that owner. Before sharing one state directory across multiple users, provide trusted per-user identity at the transport boundary. Keep the fixture directory disabled for live traffic. `public_https` allows changing attachment hostnames in a trusted personal deployment. Both attachment modes require public HTTPS destinations on port 443, pin the connection to a validated address, and reject redirects. `allowlist` additionally requires an exact configured origin.

## Protocol and file delivery

- Use the official Python MCP SDK and test each supported protocol revision. For handshake-era clients, verify `initialize` and protocol-level `ping`. For the `2026-07-28` revision, verify `server/discover`. Verify `tools/list`, schema validation, and `tools/call` on both supported paths. `get_service_status` reports application readiness independently of protocol liveness. [MCP specification update](https://blog.modelcontextprotocol.io/posts/2026-07-28/) · [Python SDK compatibility notes](https://py.sdk.modelcontextprotocol.io/deprecated/)
- Keep stdio stdout reserved for MCP messages. Write diagnostics to stderr or service logs. Run the stdio front end and worker as separate processes so closing a client leaves queued and running jobs intact.
- Secure MCP Tunnel has a 120-second request deadline and a 10 MiB limit on each serialized request or response. Keep submission focused on validation and staging. Results contain metadata and the path to a saved file on the internal server. [Secure MCP Tunnel limits](https://developers.openai.com/api/docs/guides/secure-mcp-tunnels#limits)
- Use the native image result for visual evaluation. See the [ChatGPT preview compatibility note](Upscaler-MCP-Production-Specification.md#chatgpt-preview-compatibility) before changing preview delivery.

## Release verification

1. **Local checks.** Exercise protocol discovery, image operations, queue behavior, persistence, and expiration. Run the CLI regression suite.
2. **GPU server over SSH and stdio.** Run a named GPU job, disconnect, reconnect from a fresh stdio session, and check its metadata and saved bytes. Verify a save retry and concurrent file naming.
3. **Secure MCP Tunnel and ChatGPT.** Verify plugin discovery, attachment upload, polling, and the saved production file on the GPU server.
