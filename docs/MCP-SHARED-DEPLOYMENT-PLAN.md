# Shared Upscaler MCP deployment plan

**Status: UNAPPROVED.** Rebuild the plan with the project owner before implementation.

This draft covers two ChatGPT workspaces, one shared GPU queue, named output destinations, and a PySide6 operator dashboard for the Windows GPU server.

## Two tunnel profiles, one MCP server, and one GPU worker

The dashboard will show four independently managed components. Both tunnel clients connect to the same Streamable HTTP MCP endpoint bound to loopback on the GPU server.

| Dashboard row | Responsibility | Health signal |
| --- | --- | --- |
| Upscaler tunnel | Connect the existing ChatGPT workspace to the shared MCP server. | Profile-specific tunnel readiness and MCP tool discovery. |
| Laurie’s tunnel | Connect Laurie’s ChatGPT workspace to the shared MCP server. | Independent readiness and discovery checks. |
| MCP server | Serve tools, validate and stage attachments, submit jobs, and serve job status and results. | Process state and local MCP health. |
| GPU worker | Claim queued jobs, run one inference job at a time, update job state, and save named results. | Process state, worker heartbeat, and current job stage. |

The MCP server validates and stages attachments in `D:\upscaler-mcp\state` and submits to its existing SQLite database. It returns a job ID after submission commits, so ChatGPT can poll while the GPU is busy. The worker takes the oldest eligible job across both workspaces and finishes it before claiming another. Keep the current queue capacity shared across both workspaces. Keep the existing claim lease, recovery limit, and checkpointed save. Enforce one live inference worker per state root with a process-lifetime lock acquired before GPU initialization. Test that a second launch exits without claiming work and that Windows releases the lock after a crash.

Both workspaces share job access by job ID. Either person can check status, retrieve results or previews, and request a save with its job ID, regardless of which tunnel submitted it. Retain the existing single configured owner as an internal compatibility detail so existing job IDs resolve as before. Both workspaces share the existing idempotency behavior.

Point both tunnel profiles at the same local MCP URL. Give each tunnel client its own loopback admin port, existing OpenAI tunnel credential reference, and logs. Verify that each workspace can discover and use its own profile. Keep stdio available for the existing smoke tests. [Existing queue and leases](MCP_PLAN.md#queue-and-persistence) · [OpenAI Secure MCP Tunnel](https://developers.openai.com/api/docs/guides/secure-mcp-tunnels)

## Output destinations

Use one optional MCP field, `target`, whose values are logical names such as `printify` and `coverart`. The tunnel clients forward MCP traffic. The MCP server records the requested target name in the queue and exposes the worker’s published target names through `get_image_capabilities`. The GPU worker owns the output configuration, resolves target names to directories, and writes the files.

| Request | Production destination |
| --- | --- |
| Omit `target` | `D:\upscaler-mcp\ready` |
| `"target": "printify"` | `D:\upscaler-mcp\ready\printify` |
| `"target": "coverart"` | `D:\upscaler-mcp\ready\coverart` |

Move `output_directory` and the target folder allowlist into worker-owned configuration, preserving the existing primary directory value at migration. The operator provisions all three directories in advance. The MCP server checks explicit target names against the worker’s published catalog before staging the attachment. The worker checks for existing directories, including the primary folder, without creating any. Accept only configured direct children and reject absolute paths, nested paths, traversal, and symlink or junction escapes. For named jobs, check the destination before inference and recheck it at publication and recovery. If it disappears after encoding, report a save failure and retain the encoded artifact for retry under the existing retention rules. Keep filesystem publication atomic and preserve collision suffixes.

Keep `save_image_job` as the explicit publication step for workflows that need review. For example, when reviewing background removal, ChatGPT submits without a name and requests a preview. It retrieves the preview once processing finishes. If the image is accepted, ChatGPT calls `save_image_job` with the job ID and final name. If the image is rejected, ChatGPT skips the save and the temporary result expires under the existing retention policy. Use a named submission only when automatic production saving is intended at submission time.

Extend `save_image_job` with the same optional `target`. Omission there uses the target recorded on the job, which defaults to the primary folder. The MCP tool enqueues a durable save request and returns its status for polling. The GPU worker handles it as a save-only operation using the encoded artifact. Update the tool contract and ChatGPT instructions for the change from an immediate save result to a queued save. Keep the source artifact eligible for saving while the request is pending, and record save success or failure independently when the original job already succeeded.

Record the target name when the MCP server accepts the job. When the worker first claims a job or save request that will write a file, record its resolved destination for recovery and retries. Treat a changed target as an idempotency conflict for the same submission key. Extend saved-image journal identity to include the destination, so repeating a save to the same directory returns the prior copy and the same name can be saved independently to another directory. Keep existing job and saved-image records readable. The worker records the actual saved path in result metadata for the MCP server to relay. [Existing production persistence contract](Upscaler-MCP-Production-Specification.md)

This phase adds delivery routing only. Processing recipes, inheritance, model defaults, and Printify or Etsy actions remain part of the later production-profile design. [Production profile design](Upscaler-MCP-Production-Specification.md#phase-2--production-profiles-future-work)

## PySide6 operator dashboard

Build a small Windows dashboard installed through an optional PySide6 dependency in `pyproject.toml`. Provide a launcher on the GPU server that opens the dashboard without a visible console.

- **Processes.** Show the four component rows with Start, Stop, Restart, PID, readiness, and the latest error or exit status. Disable conflicting actions while a transition is pending. Distinguish an online tunnel from a tunnel that can reach the shared MCP server.
- **Stopping and restarting.** A tunnel restart interrupts that workspace’s calls. An MCP server restart interrupts both workspaces’ calls while the GPU worker continues processing the queue. A GPU Stop or Restart drains the current job and stops before the next claim. During a worker stop, the dashboard shows that processing is paused and whether the server is still accepting jobs within queue capacity. A crash uses the existing lease recovery. Restart waits for confirmed exit before starting the replacement.
- **Folders and logs.** Open Ready, Printify, and Cover Art in Explorer using paths reported by the worker. The dashboard can use the last reported paths while the worker is stopped. Indicate which folders are unavailable. Open Logs and show recent component logs with basic filtering. Keep keys and attachment URLs out of the dashboard and logs.
- **Statistics.** Show queue depth and capacity, oldest queued job age, current job stage and elapsed time, succeeded and failed job counts over the last 24 hours, and free space on the output drive. Record attempt start and terminal outcome times in SQLite to drive those figures. Count each job once, even if the worker retried it, and report the 24-hour totals from when outcome tracking starts. Show the age of the last successful refresh when a data source is unavailable. Use read-only queue queries and local health endpoints.

Keep lifecycle control in a headless Windows host process so closing the dashboard or disconnecting an SSH or desktop session does not stop the service. The supervisor owns process handles, launch configuration, bounded logs, and credential references. The dashboard sends typed commands over a local operator-only endpoint and renders status snapshots. Keep Qt out of inference, job storage, and the service CLI. In staging, verify the Windows launch mechanism and credential access under the actual service account before choosing the production startup registration. [Qt process API](https://doc.qt.io/qtforpython-6/PySide6/QtCore/QProcess.html)

## Implementation and acceptance

1. **Shared HTTP server and queue.** Add the loopback Streamable HTTP entry point and the worker lock. Test two clients pointed at one HTTP server, including simultaneous submissions, reconnect and poll, shared access by job ID, existing idempotency behavior, and duplicate worker prevention.
2. **Output routing.** Add worker-owned configuration and destination resolution, target discovery, and durable save-only requests. Test a review workflow through preview and explicit save, and confirm a rejected preview leaves all production folders untouched. Test all three destinations, missing primary and target folders, a folder disappearing before save, invalid and escaping targets, filename collisions, a later save while the worker is stopped and restarted, retries without inference, and upgrade from the current SQLite schema. Confirm that only the worker publishes artifacts and that the service creates no output directories.
3. **Dashboard and supervisor.** Test all controls locally with dummy processes and a fixture database. Cover startup failure, a tunnel exit, worker drain and restart, log separation, stale statistics, folder opening, and closing and reopening the dashboard while jobs continue. Run the relevant test suite and strict Pyright with the repository’s Python 3.12 virtual environment.
4. **GPU staging.** Recheck free space and per-GPU VRAM. Use a separate staging state and existing fixture destinations on the server. Verify the existing SSH and stdio smoke path and the new local HTTP path first, then run overlapping submissions through both ChatGPT workspaces. Confirm one active inference at any time, retrieval through either tunnel with the same job ID, valid output bytes at each expected path, and useful failure status. Verify restart recovery and, before claiming unattended operation, reboot startup under the intended Windows account.
5. **Production cutover.** Schedule the cutover for an idle worker. Keep a consistent backup of the live state, configuration, and current package. Preserve existing jobs, credential storage, saved files, and the current shared job configuration. Start the two tunnel clients, one HTTP MCP server, and one GPU worker under dashboard control, then check both workspaces and all configured destinations. Document how to restore the prior runtime together with its compatible state, and account for jobs accepted after cutover before any rollback. Update the README, changelog, and handoff with verified behavior.

The plan assumes that named jobs continue to auto-save and unnamed jobs remain temporary until explicitly saved. Confirm that behavior before implementation if every successful job should instead be saved automatically.
