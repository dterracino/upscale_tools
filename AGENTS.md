# Development Instructions

These rules apply to every change in this repository. `upscale-tools` is a command-line tool for enhancing existing images using AI image models.

## General development rules

- Do not treat request for discussion as a request to make code changes. Discussions are for exploring ideas, gathering feedback, and reaching consensus before implementation.
- Do not treat a proposal as a mandate to implement it immediately. Always seek consensus and consider the broader impact on the project before making changes.
- Don't make changes to a planned implementation simply because I question something. Explain your reasoning for the item I am questioning first, and only change the planned implementation if it is justified and approved.
- If there is any question about whether a change was intended or correct, seek clarification and consensus before implementation.
- Treat every change as part of a larger system. Consider how it affects usage, performance, readability, and maintainability before implementation.

## Platform and dependencies

- Use Python 3.12.
- Prefer the standard library and focused dependencies. Any new runtime dependency needs a clear, project-specific benefit.
- Run every Python command through the repository virtual environment: `.venv\Scripts\python.exe` on Windows.
- Install dependencies into `.venv`; never depend on globally installed packages.
- Declare package metadata, runtime dependencies, and development dependencies in `pyproject.toml`. The requirements files select the installation profile and PyTorch wheel index.

## Architecture

- Follow Separation of Concerns (SoC). Domain rules, orchestration, input, rendering, collision, audio, persistence, UI, and content loading must remain independently testable.
- Follow DRY. Shared behavior, formulas, configuration, coordinate transforms, and asset identifiers must have one authoritative implementation.
- Prefer composition over inheritance and focused systems over broad `Manager` or `Utils` classes.
- Keep one primary public class per source file. Small private data types may remain beside the behavior they exclusively support.
- Do not introduce monolithic modules. Treat roughly 500 lines as a design-review signal rather than a hard limit: split a file when it owns multiple responsibilities, but do not fragment cohesive code solely to satisfy a line count.
- Avoid circular imports and hidden global state. Pass dependencies explicitly at the composition boundary.
- Use immutable value objects or snapshots at subsystem boundaries where practical.
- Communicate across loosely coupled systems with typed commands/events, not direct knowledge of unrelated concrete classes.

## Static analysis and typing

- Type all public APIs and important data structures.
- Keep `typeCheckingMode = "strict"` in `pyproject.toml` for all maintained runtime code and entry points. Run `.venv\Scripts\python.exe -m pyright` from the repository root and clear every error and warning before declaring a change complete.
- Fix the underlying type design whenever practical: narrow values, add annotations, improve protocols, or restructure interfaces.
- Do not use `# type: ignore`, `# pyright: ignore`, blanket suppression, or unsafe casts when a sound typed solution exists.
- If a suppression is unavoidable, keep it narrow and document the external API or runtime behavior that requires it.

## Development workflow

- Inspect live files before editing; do not patch from stale assumptions.
- Keep changes focused and preserve unrelated user work in a dirty worktree.
- When adding a subsystem, define its responsibility, inputs, outputs, ownership, and verification path before expanding it.
- Print or log effective configuration at startup, including defaults and command-line overrides.
- Keep and update a Github-style README.md with relevant project information, setup instructions, and usage guidelines.
- Keep and update a CHANGELOG.md with a record of notable changes, following the Keep a Changelog convention.
- Keep and update a handoff document that captures the current state, design decisions, and any relevant context for when it becomes necessary to transfer knowledge to another chat agent.

## GPU server access and deployment

- Use the existing Windows OpenSSH server at `192.168.50.69` with the account `dt-abs-r56-rtx3\dterr`. Its hostname is `DT-ABS-R56-RTX3070`, and it has two RTX 3090s with 24 GiB each.
- Use the existing SSH key at `$env:USERPROFILE\.ssh\ilsa_gpu_server_ed25519` and the trusted host key in `known_hosts`. Keep the private key on the client machine.
- Deploy to the server's `D:` drive. Use `D:\upscaler-mcp` for this project's code, Python 3.12 venv, model cache, job data, and logs. Recheck free disk space and per-GPU VRAM before staging weights or running inference.

Run this read-only preflight from local PowerShell. The probe uses an encoded command so the remote PowerShell receives the script without local shell interpolation.

```powershell
$upscaleSshKey = Join-Path $env:USERPROFILE '.ssh\ilsa_gpu_server_ed25519'
$upscaleSshOptions = @(
    '-i', $upscaleSshKey,
    '-o', 'IdentitiesOnly=yes',
    '-o', 'BatchMode=yes',
    '-o', 'StrictHostKeyChecking=yes',
    '-o', 'ConnectTimeout=8',
    '-l', 'dt-abs-r56-rtx3\dterr',
    '192.168.50.69'
)
$upscaleRemoteProbe = @'
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
hostname
nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv
Get-PSDrive D | Select-Object Name,@{Name='FreeGiB';Expression={[Math]::Round($_.Free / 1GB, 1)}}
'Upscaler deployment exists: ' + (Test-Path -LiteralPath 'D:\upscaler-mcp')
'@
$upscaleEncodedProbe = [Convert]::ToBase64String(
    [Text.Encoding]::Unicode.GetBytes($upscaleRemoteProbe)
)
ssh @upscaleSshOptions "powershell.exe -NoProfile -NonInteractive -EncodedCommand $upscaleEncodedProbe"
```

For remote MCP testing, reuse `$upscaleSshOptions` and launch the MCP server with the deployed venv's Python and absolute paths. Have the local MCP test client launch `ssh` with these arguments and use its stdin and stdout as the MCP stdio transport. Keep logs on stderr or in a file so stdout carries only MCP protocol messages.

The tested remote command for MCP stdio is `D:\upscaler-mcp\.venv\Scripts\python.exe -m upscale_tools.mcp_service --root D:\upscaler-mcp\smoke-state serve`. With the Python MCP SDK on Windows, pass the local Windows OpenSSH executable and `env=dict(os.environ)` to `StdioServerParameters` so OpenSSH inherits the environment it uses for authentication. Pass the remote command as a single SSH argument. Use `smoke-state` only for fixture tests and `D:\upscaler-mcp\state` for live jobs.

## MCP job lifecycle and validation

- Use submit, status, and result retrieval from the first implementation of any MCP server in this repository intended for Secure MCP Tunnel. The tunnel's 120-second request deadline includes time spent waiting in its queue. [Secure MCP Tunnel limits](https://developers.openai.com/api/docs/guides/secure-mcp-tunnels#limits)
- Submission validates the request, registers the job, and returns a job ID promptly. A worker runs inference independently of the MCP connection. The status tool reports the job state, and the result tool returns metadata by job ID. Keep temporary results available across client reconnects for the configured retention period and keep saved production files outside temporary cleanup.
- Test locally over stdio, then use SSH and stdio on the GPU server to submit, reconnect, poll, and retrieve metadata. Verify that a saved production file exists on the GPU server and that a failed job reports a useful status. Verify the attachment and metadata flow from ChatGPT after these checks pass.
