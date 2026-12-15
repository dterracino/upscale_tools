# Documentation

- [Project README](../README.md) covers installation, CLI usage, and MCP deployment.
- [Upscaler MCP reference](MCP_PLAN.md) describes the live tool contracts, queue, and release checks.
- [Production specification](Upscaler-MCP-Production-Specification.md) records the shipped local artifact workflow and the deferred design for production profiles.
- [Development handoff](../HANDOFF.md) records decisions, GPU qualification, and deployment history.
- [Historical archive](archive/README.md) contains the October 2025 review, the legacy implementation comparison, and the completed quality-enhancement integration fix.

## Open work

1. **Verify unattended startup after a GPU server reboot.** The queue and staged inputs already survive process restarts. Check that the single GPU worker and tunnel start automatically with the existing state directory if unattended recovery is required. [Worker and queue reference](MCP_PLAN.md#queue-and-persistence)
2. **Build the Phase 2 profile resolver first.** Resolve inherited settings and field-level JSON overrides, validate the result, and persist the effective settings with the job. Then add the T-shirt artwork profile and configure its final delivery folder for Laurie's agent. The exact print template, override policy, and drop folder remain open. [Phase 2 design](Upscaler-MCP-Production-Specification.md#phase-2--production-profiles-future-work)
