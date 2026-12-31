---
name: eval-verify
description: Verify code health and generate a concise 10-line worktree handoff summary.
---

# Eval Verify Skill

Use this skill whenever completing tasks or preparing a handoff in this repository.

## Instructions

1. Run the verification script:
   ```bash
   ./scripts/verify.sh
   ```
2. If verification fails, inspect errors with:
   ```bash
   ./scripts/verify.sh --verbose
   ```
   and resolve all Ruff, Mypy, and Pytest issues before proceeding.

3. Once `./scripts/verify.sh` passes, write a strict 10-line `WORKTREE_HANDOFF.md` at the repository root summarizing the handoff without dumping raw logs.

### Required `WORKTREE_HANDOFF.md` Format (Exactly 10 lines):
```markdown
# Worktree Handoff
- STATUS: PASS
- WORKTREE: <branch-or-worktree-name>
- COMMIT: <git commit hash or HEAD>
- TESTS: <passed test count> passed
- COVERAGE/LINT: Ruff clean, Mypy strict clean
- FILES TOUCHED: <comma-separated list of key files modified>
- KEY CHANGES: <concise summary of major functionality added or fixed>
- EDGE CASES HANDLED: <concise note on validations or constraints enforced>
- NEXT STEPS: <actionable next step for downstream agent or reviewer>
```
