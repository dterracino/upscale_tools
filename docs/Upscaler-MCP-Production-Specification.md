# Upscaler MCP — Persistent Image Production

## Implementation specification

**Phase 1:** Persistent local image storage and simplified result delivery  
**Phase 2:** Configurable production profiles (future enhancement)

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

Remove the custom result/download widget from the primary workflow. Chunked download machinery is no longer needed for this workflow; inspect existing consumers before removing it. If compatibility requires retaining it temporarily, leave it deprecated and unused by the default result path.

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

## 4. MCP interface changes

Preserve existing tool names and current input/output fields where possible. The examples below describe intended contract additions, not a mandate to replace existing response schemas wholesale. Inspect the repository before implementation and follow its existing conventions, typed schemas, validation framework and error taxonomy.

| Tool | Phase 1 change |
| --- | --- |
| `get_image_capabilities` | Preserve existing behavior; optionally advertise local persistence support if useful for discovery. |
| `get_service_status` | Preserve existing behavior. |
| `submit_image_job` | Add optional `name`. |
| `get_image_job_status` | Preserve polling contract; expose persistence state if useful. |
| `get_image_job_result` | Return metadata and persistence information; do not include a widget, image bytes or download URL by default. |
| `get_image_job_preview` | Return native MCP PNG image content for an available opt-in preview. |
| `save_image_job` | New tool to persist an existing successful job. |

### 4.1. `submit_image_job`

Add an optional `name: string | null = null` parameter. It represents a human-readable design name, not a filesystem path. The extension is determined by the actual encoded output format.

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

Persist the requested name in job metadata so worker restarts do not lose the automatic-save intent. Validate names at submission before expensive processing begins. Preserve the existing idempotency key behavior; include the name in request equivalence checks if appropriate to the existing implementation.

### 4.2. `save_image_job`

Proposed request:

```json
{
  "job_id": "57e190f4-23c7-499f-a3bb-8e8c1c8b130f",
  "name": "This Is Fine"
}
```

The tool must locate an existing completed artifact, validate the requested name, and persist its existing encoded bytes without rerunning image processing or re-encoding it.

Return the saved artifact metadata, final filename, local path and persistence status. Handle nonexistent, expired, failed and unfinished jobs explicitly. Saving a job whose temporary result has expired is only possible if a durable copy remains available.

Recommended semantics: repeated saves of the same job with the same normalized name return the existing saved artifact when it still exists, rather than generating duplicate files. A different name creates a separate saved copy, not an implicit rename or deletion. Do not add rename/delete tools in Phase 1.

### 4.3. `get_image_job_result`

Return structured metadata using the existing result contract as the basis. Retain existing metadata such as effective settings, hash, dimensions and byte length. Add persistence fields; stop returning the embedded download widget and download-tool instructions in the default response.

Example of a named, persisted result (path is illustrative):

```json
{
  "job_id": "57e190f4-23c7-499f-a3bb-8e8c1c8b130f",
  "status": "succeeded",
  "stage": null,
  "error_code": null,
  "error_message": null,
  "poll_after_seconds": null,
  "artifact": {
    "name": "This Is Fine",
    "file_name": "This Is Fine.png",
    "mime_type": "image/png",
    "width": 4488,
    "height": 5608,
    "byte_length": 31815359,
    "sha256": "071783241a5d74ca9b57787278b0bdfff71c72e1a34f29a48daf6e28396538e2",
    "persisted": true,
    "local_path": "D:\\Upscaler\\Ready\\This Is Fine.png",
    "effective_settings": {
      "operations": {
        "upscale": {
          "model": "nmkd-superscale-4x",
          "scale": 4
        }
      },
      "output": {
        "format": "png"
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

For an unnamed temporary job, return `persisted: false`, omit or set `local_path` to null, and preserve the temporary artifact expiration timestamp. Do not expose internal temporary paths unnecessarily. Define `expires_at` clearly: if it currently denotes job-record retention rather than artifact retention, retain its existing meaning and introduce an explicit artifact expiration field instead of silently changing semantics.

For saved artifacts, expiration must not imply that the persistent file will be removed. A human-readable `content` message can report that the image was saved, but structured fields are authoritative. Only report a saved file after persistence actually succeeds.

### 4.4. Optional processed previews

Set `output.preview` to `true` when submitting the job. Its default is `false`. After processing, use the final pixels and alpha to render a PNG at the original input dimensions, independently of the production encoder. `get_image_job_result` reports `preview_available`. `get_image_job_preview(job_id)` returns one native MCP `ImageContent` block with MIME type `image/png` for model visual evaluation and direct MCP clients. The preview shares the temporary job retention period even after the production artifact is saved.

An encoding failure or a PNG that exceeds the transport budget leaves the preview unavailable and allows the production artifact to complete. Preserve the requested preview dimensions rather than silently shrinking them again to meet the transport budget.

#### ChatGPT preview compatibility

In the December 14, 2026 live test, ChatGPT evaluated the PNG successfully across repeated `get_image_job_preview` calls. Rendering the image with the former `show_image_job_preview` widget exhausted the chat context. The display response carried the PNG only in component `_meta`, and a raw response audit found one base64 copy on the wire. The host may have counted serialized image data during widget rendering. Its internal handling has not been verified.

Keep `get_image_job_preview` as a native image response. Reintroduce inline preview rendering only after a live ChatGPT test with representative image sizes confirms that rendering preserves usable conversation context.

## 5. Storage and persistence

### 5.1. Configured output directory

Introduce a server-side configuration setting for the persistent output root, for example `UPSCALE_OUTPUT_DIR`. Use the existing configuration mechanism and naming conventions where practical.

Illustrative layout:

```text
D:\Upscaler\
├── Jobs\                 # Existing temporary job storage
└── Ready\                # Durable production artifacts
    ├── This Is Fine.png
    ├── This Is Fine (2).png
    └── ADHD Open Tabs.png
```

The actual path must be chosen by the operator. Do not hardcode the example path or accept arbitrary output paths from clients. Keep the directory structure simple in Phase 1; project hierarchies, routing and product-specific folders can be introduced later.

Ensure the configured directory is writable by the service account. Persistent and temporary storage must have separate cleanup boundaries even if they reside on the same filesystem.

### 5.2. Shared persistence service

Implement one reusable artifact persistence service, invoked by both automatic named-job completion and `save_image_job`. Follow separation of concerns: the GPU worker processes images, the persistence service stores results, the job repository manages state, and MCP handlers validate requests and expose results.

Suggested responsibilities:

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

Recommended implementation: track processing and persistence separately. If GPU processing succeeds but persistence fails, retain the temporary output where possible, expose the persistence failure explicitly, and allow `save_image_job` to retry without rerunning GPU processing. If the current API uses only a single terminal status, use a failure status with a distinguishable persistence-stage error and preserve the successful processing artifact. Document the chosen state mapping and ensure retries remain possible.

Suggested persistence states: `not_requested`, `pending`, `saving`, `saved`, `failed`. These are proposed values; align with existing conventions. Never confuse GPU success with successful file storage.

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

## 7. Implementation sequence

1. Inspect current tool schemas, job repository, worker completion path, retention cleanup, artifact representation and result widget implementation.
2. Introduce the configured persistent output root and shared persistence service.
3. Add durable name/persistence metadata and the optional submission parameter.
4. Integrate automatic persistence into the worker completion lifecycle.
5. Implement `save_image_job` using the same persistence service.
6. Simplify `get_image_job_result` to metadata-first delivery; remove or deprecate obsolete UI/download behavior as appropriate.
7. Update documentation, tool descriptions, migration/configuration examples and tests.
8. Run unit, integration and end-to-end MCP tests; report any compatibility changes or unresolved failures.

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

Use small fixture images and a mocked processor for most automated tests. Run at least one actual GPU integration test using a supported model and scale, such as `nmkd-superscale-4x` at 4×. Do not change existing deployment limits simply to satisfy the tests.

---

# Phase 2 — Production profiles (future work)

## 9. Concept

Capture this design now for future implementation. Production profiles are named, reusable, server-defined processing recipes that transform approved source artwork into assets suitable for a particular downstream workflow.

The goal is to let ChatGPT request an outcome such as `printify-tshirt`, rather than repeatedly specifying every model, scale, background, output dimension, color profile and export parameter.

Do not implement this phase as part of the initial persistence change. Avoid coupling the Phase 1 persistence service to any particular future profile or vendor.

## 10. Example profile catalog

| Profile ID | Intended use |
| --- | --- |
| `printify-tshirt` | High-resolution apparel artwork with appropriate transparency and print-area sizing. |
| `printify-mug` | Artwork sized and positioned for a particular mug print template. |
| `sticker` | High-resolution artwork with transparency and suitable canvas configuration. |
| `album-cover` | Square artwork at a configured resolution and color profile. |
| `illustration` | Upscaling settings suited to illustrated artwork and line art. |
| `photograph` | Upscaling settings suited to photographic detail. |
| `custom` | Explicit operations without a predefined production recipe; may instead be represented by omitting the profile. |

These IDs and behaviors are examples, not finalized presets. Additional workflows may include suncatcher artwork, HueForge source images, and other Digital Forge assets. Printify product and print-provider requirements vary; do not assume one universal apparel canvas size.

## 11. Profile capabilities

A profile may define some or all of the following:

- Processing model, scale, enhancement strength and background removal behavior.
- Preservation or cleanup of the alpha channel, including edge quality and transparent pixel handling.
- Target canvas dimensions, aspect-ratio policy, alignment, margins and padding.
- Resizing strategy (fit, fill, crop or no resize), with no unintended distortion or destructive cropping by default.
- Output format, color space/ICC profile, compression and optional resolution metadata.
- Minimum effective resolution for a specified physical print size, maximum file size, transparency requirements and other validation rules.
- Output routing into configured production directories.

DPI/PPI metadata alone does not create additional image detail. Validate actual pixel dimensions against physical print size and the requirements of the selected product/template. Preserve transparency when required and avoid automatically removing intentional backgrounds. Color conversion should respect embedded ICC profiles and alpha channels.

## 12. Profile configuration and discovery

Use a typed, validated server-side configuration or registry. Profiles should have a stable ID, descriptive label, version, and explicit parameters. Keep them separate from the processing implementation so they can be added or changed without introducing a new MCP tool per product.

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

Recommended resolution order: server defaults, then profile settings, then explicitly provided permitted overrides. Omitted values must not accidentally override profile settings through schema defaults. Enforce deployment limits and mandatory product constraints after merging. Reject unknown or incompatible overrides instead of silently ignoring them.

Resolve and snapshot the effective profile settings at submission, including profile version, so queued jobs are deterministic even when configuration changes before execution. Record the actual resolved processing parameters and validation results in the artifact metadata.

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

## 14. Optional future enhancements

- Retain original input files and processing manifests for reproducible reprocessing.
- Organize artwork by project, collection, design and revision rather than job ID alone.
- Add job/artifact browsing and reprocessing tools if the catalog grows.
- Add optional native-resolution crop retrieval for troubleshooting super-resolution quality. A downscaled preview is not necessary for the normal workflow.
- Add a separate Printify integration service that consumes validated local output, uploads assets, creates draft products, generates mockups, and returns identifiers/status. Keep marketplace-specific authentication, product creation and publication outside the generic upscaler. Do not automatically publish products without a defined authorization workflow.

## 15. Design constraints and open decisions

The requirements above capture the agreed direction. The following implementation details are recommended defaults or proposals, not facts about the current codebase:

- The exact persistent output path, configuration key and filesystem layout are operator/repository decisions.
- Numbered collision suffixes, repeated-save idempotency, different-name copy semantics and the persistence-state enum are proposed behaviors to document and test.
- The existing repository schema, storage engine and retention implementation have not been inspected for this specification. Adapt field additions to preserve compatibility and use migrations if necessary.
- Whether obsolete download functionality has other consumers is unknown; verify before deletion.
- Profile definitions, exact Printify templates, model choices, override policy details and validation thresholds are deferred until Phase 2.

The principal architectural decision is firm: **the internal server owns the full-resolution production artifact; ChatGPT receives metadata and confirmation rather than requiring the artifact to be transferred back.**
