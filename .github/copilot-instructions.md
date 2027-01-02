# Copilot Instructions — Implementation Workflow

All agents implementing code, build, or documentation changes in `ggeorgovassilis/vllm-pascal` must follow this ticket-driven workflow:

## 1. Always Work From a Ticket

- Every change must be associated with a GitHub issue (`#<N>`).
- Do not start implementing changes without an existing ticket. If no ticket exists for the requested work, create one first (or confirm the ticket number with the user).

## 2. Create a Ticket Branch

- Create a dedicated branch off up-to-date `main` whose name starts with the ticket number:
  `<ticket-number>-<short-kebab-slug>` (for example, `21-release-management`).

## 3. Switch to the Ticket Branch

- Check out the ticket branch (or a dedicated worktree checked out on that branch) **before** making any edits.
- Never commit implementation changes directly to `main`.
- Implement, test, and validate all changes on the ticket branch, then push the branch to `origin`.

## 4. Request Explicit User Review & Approval

- When the work is complete and verified, present a concise summary of the changes and validation results to the user.
- Ask the user to review the pushed branch and **explicitly approve it or request changes**.
- **Stop here and wait.** Do **not** open a Pull Request, merge into `main`, or close the ticket until the user gives explicit approval.
- If the user requests changes, address them on the same ticket branch, re-validate, push, and ask for review again.

## 5. Submit and Merge the Pull Request (Only After Approval)

- Once the user explicitly approves the branch:
  1. Open a Pull Request from `<ticket-number>-<short-kebab-slug>` into `main` (include `Closes #<ticket-number>` in the PR body and summarize the changes/validation).
  2. Because the user has already reviewed and approved the branch, merge the PR into `main` right away (e.g., `gh pr merge --merge --delete-branch`).

## 6. Close Out Branch, PR, and Ticket

- Verify the Pull Request is merged and closed.
- Delete the ticket branch on `origin` and locally (and remove any dedicated worktree for that branch), then switch back to an up-to-date `main`.
- Verify the GitHub issue `#<ticket-number>` is closed (close it explicitly with `gh issue close <ticket-number>` if it was not auto-closed by the PR merge).
