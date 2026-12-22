# Documentation

- [Project README](../README.md) covers installation, CLI usage, and MCP deployment.
- [Upscaler MCP reference](MCP_PLAN.md) describes the live tool contracts, queue, and release checks.
- [Production specification](Upscaler-MCP-Production-Specification.md) records the shipped local artifact workflow and the deferred design for production profiles.
- [Shared MCP deployment plan](MCP-SHARED-DEPLOYMENT-PLAN.md) proposes two tunnel profiles, shared output destinations, and a PySide6 operator dashboard.
- [Development handoff](../HANDOFF.md) records decisions, GPU qualification, and deployment history.
- [Historical archive](archive/README.md) contains the October 2025 review, the legacy implementation comparison, and the completed quality-enhancement integration fix.

## Open work

1. **Review the shared deployment plan.** The proposed next release covers two tunnel profiles, a single GPU worker, folder routing, and the dashboard. Verify unattended startup as part of staged Windows deployment. [Shared MCP deployment plan](MCP-SHARED-DEPLOYMENT-PLAN.md)
2. **Plan full processing profiles after folder routing.** Resolve inherited settings and field-level JSON overrides, validate the result, and persist the effective settings with the job. Then add the T-shirt artwork profile and configure its final delivery folder for Laurie's agent. The exact print template and override policy remain open. [Phase 2 design](Upscaler-MCP-Production-Specification.md#phase-2--production-profiles-future-work)
