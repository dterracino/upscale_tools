# Upscaler MCP — Persistent Image Production

## Implementation specification

**Phase 1** shipped persistent local storage, metadata results, and opt-in native previews. The [handoff](../HANDOFF.md#persistent-image-production--phase-1) records implementation and validation, and the [documentation index](README.md#open-work) tracks outstanding verification.

**Phase 2** is the deferred design for configurable production profiles.

## 1. Background and motivation

The Upscaler MCP server accepts images from ChatGPT, queues processing jobs, and executes image processing on an internal GPU worker. Capability discovery, attachment retrieval, validation, job submission, status polling, GPU execution and result metadata retrieval have been successfully tested.

The intended workflow is to collaboratively create artwork in ChatGPT, approve the artwork, and submit it to the internal server for production preparation. The primary initial use case is apparel artwork for Printify, but the processing service must remain platform-independent.

The server runs on an internal machine. It does not expose a publicly accessible artifact web server. An earlier implementation attempted to return full-resolution output through an embedded widget and chunked image transfer; the download button did not work in testing. Full-resolution delivery back to ChatGPT is not necessary for the intended workflow.

The successfully tested job `57e190f4-23c7-499f-a3bb-8e8c1c8b130f` used `nmkd-superscale-4x` at 4× on an NVIDIA GeForce RTX 3090, producing a 4488 × 5608 PNG of 31,815,359 bytes. Returning that file to ChatGPT provides little benefit when its next consumer is a local production workflow.

ChatGPT normally works from the original artwork and production metadata. An optional processed preview is available for checking the final appearance at the original input resolution.

## 2. Goals and scope

### Phase 1 requirements

- Allow the client to provide an optional human-readable output name when submitting an image job.
- Automatically persist successfully completed named jobs to a configured local output directory.
- Allow an existing successful job to be saved under a name after processing.
- Keep unnamed jobs temporary, subject to the existing retention policy.
- Return structured processing and persistence metadata instead of image bytes or a download widget.
- Support optional processed PNG previews via a separate MCP tool.
- Protect saved artifacts from temporary job cleanup.
- Preserve existing image operations, models, attachment handling, queue behavior, GPU execution and validation.

### Out of scope for Phase 1

Do not implement production profiles, automatic Printify upload, product creation, external object storage, signed URLs, publicly accessible HTTP download endpoints, native-resolution crop retrieval, or new image-processing algorithms in this phase.

Phase 1 retired the custom result/download widget and its private chunk tool after checking repository consumers.

## 3. Intended user workflow

1. The user and ChatGPT generate and refine artwork.
2. The user approves the design and asks ChatGPT to prepare it for production.
3. ChatGPT submits the image, a descriptive name, and the requested processing operations.
4. The server validates the attachment and processing parameters and queues the job.
5. The GPU worker processes the image using the existing engine.
6. The server saves the completed artifact to its configured local production output directory.
7. ChatGPT retrieves the final status and metadata, confirming the output name, location, resolution and processing result.
8. The user retrieves the saved file locally for subsequent production or Printify upload.

An alternate workflow permits experimentation with unnamed jobs. The user can subsequently select a successful result and ask ChatGPT to save it permanently under a descriptive name without rerunning GPU processing.

## 4. MCP interface

| Tool | Phase 1 behavior |
| --- | --- |
| `get_image_capabilities` | Return enabled models, operation settings, and deployment limits. |
| `get_service_status` | Report queue and worker readiness. |
| `submit_image_job` | Queue processing with an optional `name` for automatic saving. |
| `get_image_job_status` | Report processing status, polling guidance, and persistence state. |
| `get_image_job_result` | Return metadata, persistence information, and preview availability. |
| `get_image_job_preview` | Return native MCP PNG image content for an available opt-in preview. |
| `save_image_job` | Persist an existing encoded artifact. |

### 4.1. `submit_image_job`

The optional `name` defaults to null and accepts a human-readable design label. The extension is determined by the actual encoded output format.

Example request (the attachment placeholder stands for the existing ChatGPT attachment mechanism):

```json
{
  "image": "<attached image>",
  "name": "This Is Fine",
  "operations": {
    "upscale": {
      "model": "nmkd-superscale-4x",
      "scale": 4
    }
  },
  "output": {
    "format": "png"
  }
}
```

Named jobs are automatically persisted when processing completes. Unnamed jobs follow the existing temporary retention lifecycle. The initial submission response remains asynchronous and returns the job ID, queue status, and existing polling fields. Do not block submission until GPU processing completes.

The requested name is validated before queueing and persisted in job metadata. Idempotent submission compares the input hash, effective job options, and normalized requested name.

### 4.2. `save_image_job`

Example request.

```json
{
  "job_id": "57e190f4-23c7-499f-a3bb-8e8c1c8b130f",
  "name": "This Is Fine"
}
```

The tool must locate an existing completed artifact, validate the requested name, and persist its existing encoded bytes without rerunning image processing or re-encoding it.

Return the saved artifact metadata, final filename, local path and persistence status. Handle nonexistent, expired, failed and unfinished jobs explicitly. Saving a job whose temporary result has expired is only possible if a durable copy remains available.

Repeating a save for the same job and case-insensitive normalized name returns the existing saved artifact when available. A different name creates a separate saved copy.

### 4.3. `get_image_job_result`

The tool returns structured metadata including effective settings, hash, dimensions, byte length, and persistence state.

Example of a named, persisted result (path is illustrative):

```json
{
  "job_id": "57e190f4-23c7-499f-a3bb-8e8c1c8b130f",
  "status": "succeeded",
  "stage": null,
  "error_code": null,
  "error_message": null,
  "poll_after_seconds": null,
  "preview_available": false,
  "artifact": {
    "name": "This Is Fine",
    "file_name": "This Is Fine.png",
    "mime_type": "image/png",
    "width": 4488,
    "height": 5608,
    "byte_length": 31815359,
    "sha256": "071783241a5d74ca9b57787278b0bdfff71c72e1a34f29a48daf6e28396538e2",
    "persisted": true,
    "local_path": "D:\\upscaler-mcp\\ready\\This Is Fine.png",
    "effective_settings": {
      "operations": {
        "upscale": {
          "model": "nmkd-superscale-4x",
          "scale": 4
        }
      },
      "output": {
        "format": "png",
        "preview": false
      },
      "upscaling_device": "GPU: NVIDIA GeForce RTX 3090 (cuda:0)"
    }
  },
  "persistence": {
    "status": "saved",
    "error_code": null,
    "error_message": null
  },
  "expires_at": null
}
```

For a temporary result, `persisted` is false, `local_path` is null, and `expires_at` gives the temporary artifact expiration time. A saved result reports null for `expires_at`. Any preview still follows temporary retention.

For saved artifacts, expiration must not imply that the persistent file will be removed. A human-readable `content` message can report that the image was saved, but structured fields are authoritative. Only report a saved file after persistence actually succeeds.

### 4.4. Optional processed previews

Set `output.preview` to `true` when submitting the job. Its default is `false`. After processing, use the final pixels and alpha to render a PNG at the original input dimensions, independently of the production encoder. `get_image_job_result` reports `preview_available`. `get_image_job_preview(job_id)` returns one native MCP `ImageContent` block with MIME type `image/png` for model visual evaluation and direct MCP clients. The preview shares the temporary job retention period even after the production artifact is saved.

An encoding failure or a PNG that exceeds the transport budget leaves the preview unavailable and allows the production artifact to complete. Preserve the requested preview dimensions rather than silently shrinking them again to meet the transport budget.

#### ChatGPT preview compatibility

In the December 14, 2026 live test, ChatGPT evaluated the PNG successfully across repeated `get_image_job_preview` calls. Rendering the image with the former `show_image_job_preview` widget exhausted the chat context. The display response carried the PNG only in component `_meta`, and a raw response audit found one base64 copy on the wire. The host may have counted serialized image data during widget rendering. Its internal handling has not been verified.

Keep `get_image_job_preview` as a native image response. Reintroduce inline preview rendering only after a live ChatGPT test with representative image sizes confirms that rendering preserves usable conversation context.

## 5. Storage and persistence

### 5.1. Configured output directory

Set the absolute `output_directory` in the service's `config.json`. The operator chooses a writable directory outside temporary job storage. Publication requires same-volume hard links between staging and final files within that destination.

The GPU server layout is shown below.

```text
D:\upscaler-mcp\
├── state\files\          # Temporary job files
└── ready\                # Durable production artifacts
    ├── This Is Fine.png
    ├── This Is Fine (2).png
    └── ADHD Open Tabs.png
```

The actual path must be chosen by the operator. Do not hardcode the example path or accept arbitrary output paths from clients. Keep the directory structure simple in Phase 1; project hierarchies, routing and product-specific folders can be introduced later.

Ensure the configured directory is writable by the service account. Persistent and temporary storage must have separate cleanup boundaries even if they reside on the same filesystem.

### 5.2. Shared persistence service

Automatic named-job completion and `save_image_job` use the same artifact persistence service. The GPU worker processes images, the persistence service stores results, the job repository manages state, and MCP handlers expose results.

The persistence service handles the following operations.

- Resolve and validate a completed artifact.
- Normalize its requested output name and choose the extension from the actual output format.
- Reserve a collision-safe destination within the configured root.
- Copy the encoded artifact without modifying its bytes.
- Publish it atomically after copying successfully.
- Record the final destination and persistence state in durable job/artifact metadata.
- Return the actual filename and path to the caller.

### 5.3. Filename safety and collision handling

Names are descriptive labels, not paths. Reject traversal components, absolute paths, drive prefixes, UNC paths, path separators and embedded NUL characters. Normalize or reject other invalid filesystem characters according to the platform; handle Windows reserved device names, trailing periods/spaces, empty names, and path-length limits. Define a reasonable name-length limit and document it.

Keep names human-readable, including ordinary spaces. If a name already contains the matching extension, do not append it twice. Reject or normalize conflicting extensions consistently. Ensure the resolved destination remains within the configured root; prevent symlink/reparse-point escapes where relevant.

Never silently overwrite an existing file. Use numbered suffixes such as `This Is Fine (2).png` and `This Is Fine (3).png`. Reserve names in a concurrency-safe manner; a check-then-write sequence alone is insufficient. Account for case-insensitive filename collisions on Windows.

### 5.4. Atomic publication and integrity

A future downstream watcher may consume files placed in the Ready directory. Never expose a partially written production file under its final name.

Write to a unique staging file on the destination filesystem, close it, verify integrity as appropriate, then publish it using an atomic no-overwrite operation or equivalent reservation mechanism. Do not use an overwrite-capable rename blindly. Clean up abandoned staging files safely. Preserve the original encoded bytes and transparency; do not transcode the result merely to save it.

Use the existing artifact hash and byte length to verify the saved copy where available. Preserve the temporary source until the durable copy and its metadata have been committed. Recover or reconcile interrupted saves on restart where supported by the existing storage architecture.

### 5.5. Retention

Named, saved artifacts are permanent until explicitly managed by the operator or a future storage policy. Existing temporary expiration must never delete them. Temporary source and staging files may be cleaned up using the existing retention policy once safe.

Keep sufficient durable metadata to resolve saved results by job ID after worker/service restarts and temporary cleanup. If the existing job repository expires records, retain a small separate artifact index or durable manifest rather than retaining all temporary job data indefinitely. Reconcile missing saved files truthfully if an operator moves or deletes them outside the service.

## 6. Job lifecycle and error handling

Preserve the existing queued/running/succeeded/failed lifecycle and polling behavior. A named job should not report successful completion of its entire requested workflow before automatic persistence has finished.

If GPU processing succeeds and persistence fails, the job reports failure with a persistence error and retains the encoded output where possible. `save_image_job` can retry with those bytes and restore the job's success state.

Persistence reports `not_requested`, `pending`, `saving`, `saved`, `failed`, or `missing`. The `missing` state means the recorded production file is unavailable or has changed size.

Handle at least the following conditions using the existing error response mechanism:

| Condition | Required behavior |
| --- | --- |
| Invalid name | Reject before queuing or copying. |
| Unknown job ID | Return a clear not-found error. |
| Job still queued/running | Return a not-ready error; do not silently queue another job. |
| Processing failed | Explain that no completed artifact is available. |
| Temporary artifact expired/missing | Return an explicit artifact-unavailable error unless a saved copy exists. |
| Output directory unavailable | Return a persistence/configuration error. |
| Permission denied / disk full | Return an actionable persistence error, preserving source if possible. |
| Filename collision | Allocate another name; never overwrite. |
| Interrupted save | Do not advertise incomplete output as saved. |

Logs should include job IDs, processing model, persistence outcome, destination and actionable error context. Avoid logging attachment credentials, signed source URLs or secrets. Apply existing MCP authentication/authorization to save and result operations. Do not expand inbound network access.

## 7. Storage compatibility

Phase 1 migrates existing SQLite job state in place and uses the `saved_images` journal to recover interrupted publication and preserve metadata after temporary cleanup. Reuse the production artifact and persistence contracts when adding profiles.

## 8. Acceptance criteria

| ID | Test | Expected result |
| --- | --- | --- |
| A01 | Existing unnamed upscale request | Processes successfully with unchanged settings and temporary retention. |
| A02 | Named 4× upscale request | Automatically saves the completed image to the configured root. |
| A03 | Save an existing successful unnamed job | Saves existing bytes without GPU reprocessing. |
| A04 | Retrieve named result | Returns true persistence state, actual filename/path, dimensions, MIME type, effective settings and hash. |
| A05 | Retrieve unnamed result | Returns temporary metadata, no persistent path, and correct expiration. |
| A06 | Filename collision across distinct jobs | Produces distinct files without overwriting either artifact. |
| A07 | Repeat identical save | Returns the existing saved artifact under the recommended idempotent semantics. |
| A08 | Concurrent saves with the same name | No overwritten, truncated or duplicate-reservation outputs. |
| A09 | Invalid names and traversal attempts | Safely rejected or normalized according to the documented policy; no writes outside root. |
| A10 | Save queued, failed, unknown or expired job | Appropriate explicit errors; no false success. |
| A11 | Unwritable directory / disk full | Persistence failure reported; recoverable processed output retained where possible. |
| A12 | Temporary cleanup after a named job | Saved image survives cleanup and remains discoverable. |
| A13 | Restart service after save | Persistent image and saved metadata remain available. |
| A14 | Compare source output and persisted file | Byte length and SHA-256 match; alpha and encoding preserved. |
| A15 | Watch output directory during a save | No incomplete file appears under its final production name. |
| A16 | Result delivery | No custom download widget or full-resolution image payload required. |
| A17 | Existing capability discovery, status and image operations | Continue to function. |
| A18 | End-to-end ChatGPT attachment test | Submit actual artwork, poll, retrieve metadata, and verify the named output on the internal server. |

The operator confirmed A18 by matching ChatGPT's result information to the named file in the GPU server's `ready` folder. Separate GPU smoke tests verified saved-file SHA-256.

Use small fixture images and a mocked processor for most automated tests. Run at least one actual GPU integration test using a supported model and scale, such as `nmkd-superscale-4x` at 4×. Do not change existing deployment limits simply to satisfy the tests.

---

# Phase 2 — Production profiles (future work)

## 9. Concept

Production profiles are named, reusable, server-defined processing recipes that transform approved source artwork into assets suitable for a particular downstream workflow. Build the reusable profile resolver and validation before adding the first production recipe.

The goal is to let ChatGPT request an outcome such as `printify-tshirt`, rather than repeatedly specifying every model, scale, background, output dimension, color profile and export parameter.

Do not implement this phase as part of the initial persistence change. Avoid coupling the Phase 1 persistence service to any particular future profile or vendor.

## 10. Example profile catalog

| Profile ID | Intended use |
| --- | --- |
| `printify-tshirt` | First profile. Prepare high-resolution T-shirt artwork with appropriate transparency and print-area sizing, then deliver it to Laurie's agent's drop folder. |
| `printify-mug` | Artwork sized and positioned for a particular mug print template. |
| `sticker` | High-resolution artwork with transparency and suitable canvas configuration. |
| `album-cover` | Square artwork at a configured resolution and color profile. |
| `illustration` | Upscaling settings suited to illustrated artwork and line art. |
| `photograph` | Upscaling settings suited to photographic detail. |
| `custom` | Explicit operations without a predefined production recipe; may instead be represented by omitting the profile. |

The T-shirt profile is the initial implementation target. Its exact product, print provider, and canvas dimensions remain to be chosen. The other rows are future examples. Additional workflows may include suncatcher artwork, HueForge source images, and other Digital Forge assets.

## 11. Profile capabilities

A profile may define some or all of the following:

- Processing model, scale, enhancement strength and background removal behavior.
- Preservation or cleanup of the alpha channel, including edge quality and transparent pixel handling.
- Target canvas dimensions, aspect-ratio policy, alignment, margins and padding.
- Resizing strategy (fit, fill, crop or no resize), with no unintended distortion or destructive cropping by default.
- Output format, color space/ICC profile, compression and optional resolution metadata.
- Minimum effective resolution for a specified physical print size, maximum file size, transparency requirements and other validation rules.
- A server-configured final delivery directory, inherited by profiles that share a downstream workflow.

DPI/PPI metadata alone does not create additional image detail. Validate actual pixel dimensions against physical print size and the requirements of the selected product/template. Preserve transparency when required and avoid automatically removing intentional backgrounds. Color conversion should respect embedded ICC profiles and alpha channels.

## 12. Profile configuration and discovery

Use a typed, validated server-side configuration or registry. Profiles have a stable ID, descriptive label, version, optional parent, and the settings they define or override. Keep the resolver independent of inference and file delivery so it can be tested on its own.

Expose available profiles through `get_image_capabilities` or a dedicated `list_production_profiles` tool. Return enough information for ChatGPT to choose a suitable profile. Validate profile references and operation overrides before queueing.

Example future request:

```json
{
  "image": "<attached image>",
  "name": "This Is Fine",
  "profile": "printify-tshirt",
  "operations": {
    "upscale": {
      "model": "nmkd-superscale-4x"
    }
  }
}
```

Resolve settings in this order.

1. Start with server defaults.
2. Apply ancestors in order from the root profile to the selected profile.
3. Apply the fields explicitly supplied in the job's JSON, restricted to the profile's permitted overrides.
4. Validate the fully resolved settings against the model, deployment limits, and required product constraints.

Merge nested settings by field so the example request changes only the upscaling model and retains the inherited scale. Preserve the distinction between an omitted field and an explicit value such as `false` or `0`. Define any allowed reset behavior per field. Reject unknown parents, inheritance cycles, unknown keys, and forbidden overrides before queueing.

At submission, persist the profile ID, version, resolved processing settings, and configured delivery destination with the job. The worker uses that snapshot across retries and restarts. Record effective processing settings and validation results in the result metadata.

## 13. Future processing architecture

Evolve the current engine toward a composable pipeline where appropriate, with independently testable stages. A possible workflow is:

```text
Source validation
    → Optional background removal
    → AI upscaling
    → Optional enhancement / alpha cleanup
    → Canvas sizing and padding
    → Color profile normalization
    → Export encoding
    → Production validation
    → Atomic local persistence
```

The exact stage order and which stages are enabled depend on the profile and model requirements. Avoid assuming this is universally optimal. Keep the existing processing engine intact during Phase 1.

Production validation should distinguish blocking errors from warnings. An invalid production asset must not silently enter a Ready folder as if it had passed all checks.

### Final delivery

The T-shirt profile's server-side `delivery_directory` points to the drop folder monitored by Laurie's agent. Keep the normal saved artifact and copy its encoded bytes after production validation and local persistence succeed. The caller can select the profile. The destination path is resolved from the server configuration and is outside the request override schema.

Stage the copy in the destination filesystem and publish the finished file atomically, with a journal that makes delivery retryable without reprocessing or emitting a second file for the same job. Report delivery status separately from the local save so an unavailable drop folder leaves the saved image recoverable. Agree on filename collision handling and how delivery is acknowledged if the watcher moves files out of the folder.

Laurie's agent consumes the completed image and drafts the T-shirt product in Printify and the listing in Etsy. Upscaler owns the validated image and filesystem handoff.

## 14. Optional future enhancements

- Retain original input files and processing manifests for reproducible reprocessing.
- Organize artwork by project, collection, design and revision rather than job ID alone.
- Add job/artifact browsing and reprocessing tools if the catalog grows.
- Add optional native-resolution crop retrieval for troubleshooting super-resolution quality. A downscaled preview is not necessary for the normal workflow.

## 15. Design constraints and open decisions

Phase 2 still needs the T-shirt product and print-area template, model choices, override policy, and validation thresholds. Confirm the drop-folder path, access for the worker and watcher, and how the watcher signals receipt or moves delivered files. The first end-to-end profile test should cover inherited settings, one sparse JSON override, atomic delivery, and draft creation by Laurie's agent.

The principal architectural decision is firm: **the internal server owns the full-resolution production artifact; ChatGPT receives metadata and confirmation rather than requiring the artifact to be transferred back.**
