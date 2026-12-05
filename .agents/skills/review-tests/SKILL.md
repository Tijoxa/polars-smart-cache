---
name: review-tests
description: Review tests and run relevant pytest checks for code, test, dependency, and build changes in snowpark-rs.
---

# Review and run relevant tests

Inspect the task's working-tree changes, including staged and untracked files. Review added or modified tests under `tests/`. Remove task-created probes and tests that duplicate existing coverage. Keep distinct regression coverage and preserve unrelated edits.

Run `uv run --locked pytest` from the repository root for Python behavior changes. Start with the affected file or pytest filter when identifiable, and run the complete suite for shared code or packaging changes. The unit tests use synthetic data.

For packaging changes, build with `uv build --no-sources` and verify that the installed wheel imports. Use `uvx ruff check` and `uvx ty check` for relevant static checks. Report the checks run and any checks blocked by the environment.
