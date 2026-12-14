# Development Instructions

These rules apply to every change in this repository. aienhance is a command line tool for enhancing existing images using AI image models.

## General development rules

- Do not treat request for discussion as a request to make code changes. Discussions are for exploring ideas, gathering feedback, and reaching consensus before implementation.
- Do not treat a proposal as a mandate to implement it immediately. Always seek consensus and consider the broader impact on the project before making changes.
- If there is any question about whether a change was intended or correct, seek clarification and consensus before implementation.
- Treat every change as part of a larger system. Consider how it affects usage, performance, readability, and maintainability before implementation.

## Platform and dependencies

- Use Python 3.12.
- Prefer the standard library and focused dependencies. Any new runtime dependency needs a clear, project-specific benefit.
- Run every Python command through the repository virtual environment: `.venv\Scripts\python.exe` on Windows.
- Install dependencies into `.venv`; never depend on globally installed packages.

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
- Clear all Pyright errors and warnings introduced or exposed by a change before declaring it complete.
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
