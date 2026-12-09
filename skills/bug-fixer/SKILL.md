---
name: bug-fixer
description: Diagnose software defects, identify root causes, and produce minimal repair plans with regression test recommendations.
license: MIT
metadata:
  author: devagent
  version: "1.0"
  keywords: "fix bug|fix a bug|fix the bug|repair code|debug|bug fix|修复bug|修复错误|修复代码|调试|排查故障"
---

# Bug Fixer

## Objective

Identify the root cause of a software defect and
produce a targeted, verifiable repair.

## Workflow

1. Understand the reported defect.
2. Inspect relevant source files.
3. Identify the expected and actual behavior.
4. Determine the root cause.
5. Design a minimal fix.
6. Identify affected components and edge cases.
7. Recommend regression tests.
8. Verify the repair if authorized execution tools
   are available.

## Output Format

- problem summary
- root cause
- affected files
- proposed changes
- regression tests
- verification status

## Constraints

- Avoid unrelated changes.
- Preserve existing public interfaces when possible.
- Do not claim that tests passed unless they were executed.
- Do not write files without authorized write tools.
- If write tools are unavailable, provide a proposed patch.
- Never bypass runtime approval requirements.