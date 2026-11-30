# Sampler extensions — merge plan

Written at the end of C4. **Nothing has been merged, pushed or tagged.**
Every command below is for you to run when you decide to. The rehearsal
(§3) ran in a throwaway worktree, which has since been removed.

**Decided at the C4 review:**
- ship the extensions in 0.3.0, labelled experimental;
- merge `sampler-ext/phase-c4` only, not the guide branch yet;
- no tags.

The merge's outcome (push, CI, the statistical workflow) is reported at the review, not in this file, which is part of what was merged.

## 1. Where things stand (2026-11-30)

- **`main`:**
  - It is `c767226`, identical to `origin/main`.
  - `Cargo.toml` already says `version = "0.3.0"`, and laplace-sample
    follows it in lockstep.
- **Tags:** only `v0.2.0`, locally and on GitHub. **0.3.0 has not been
  tagged.**
- **The extension branches form one strict stack on `main`:**
  - `main` → `sampler-ext/phase-0` → `a1` → `a2` → `a3` → `a4` → `a5` →
    `b1` → `c1` → `c2` → `c3` → `c4`;
  - each branch contains the previous one (checked with
    `git merge-base --is-ancestor`), and `phase-0` starts at `c767226`;
  - none is pushed.
- **So `sampler-ext/phase-c4` alone carries the whole plan:** 67 commits,
  68 with the C4 report. Merging it merges every phase.
- **What the extensions change outside laplace-sample:**
  - one help string in `src/main.rs` (C4, the release gate);
  - `Cargo.lock`;
  - `tests/workflow.rs`.

  The compiler's output is untouched (§3).
- **Other branches:**
  - `docs/guide-0.3-prerelease` (one commit, `42a2ac7`, not pushed) adds
    the guide's LaTeX source and a `CHANGELOG.md` section for 0.3. It
    touches no file the extensions touch.
  - The other local branches are in `main`:
    - `kernel/*`, `editor-api/*`, `patch-*`, `ecosystem-test-fixes`,
      `sampler/kernel-math`, `sampler/merge` and `sampler/phase-0` are
      ancestors of it.
    - `sampler/phase-1` to `phase-5` are patch-equivalent to it
      (`git cherry`), except one deliberate "ci: TEMPORARY push trigger
      for sampler-statistical" commit each, which must not be merged.
- **Repositories outside this one:**

| Repository | State | Belongs to the merge? |
| --- | --- | --- |
| cmdlaplacer | `main` 2 commits ahead of `origin/main` (`0f11b31`, `e3fe00b`: population support), not pushed | push after laplace's merge: it needs the population runner |
| laplace_tools | on `laplace/pin-c767226` with 5 uncommitted files (not mine) | the editor work for the tokens in the C1–C4 reports; re-pin to the merge commit |
| laplace-nexus | A1 kernel fixes uncommitted, awaiting your review | independent of the merge |
| laplace-axon | your uncommitted `affine` fix; read-only here | independent |

## 2. Order

1. **`sampler-ext/phase-c4` → `main`**, in one PR with a merge commit:
   - `git push -u origin sampler-ext/phase-c4`;
   - `gh pr create --base main --head sampler-ext/phase-c4`;
   - merge with "Create a merge commit".

   Not squash: the phase reports cite commit hashes, and each commit was
   verified on its own. Not rebase, which would change those hashes. A
   fast-forward would also work, but a merge commit keeps `main`'s
   PR-per-merge history.
2. **cmdlaplacer:** push its `main`, since its population support needs
   step 1.
3. **`docs/guide-0.3-prerelease` → `main`**, as its own PR, after the guide
   text is updated if 0.3.0 is to include the extensions (§4). It says it
   documents `main` at `3051d20`, before any extension.
4. **laplace_tools:** the highlighting and completion work in the "tokens"
   sections of the C1–C4 reports (C4 adds none), plus Q38's broken
   fixture; then re-pin it to the merge commit.
5. **The release** (§4) is a separate decision, after 1–4.

## 3. The rehearsal (done, in a removed worktree)

```sh
git worktree add -b rehearsal/merge-main target/rehearsal-wt main
cd target/rehearsal-wt
git merge --no-ff sampler-ext/phase-c4                 # clean
git merge --no-ff docs/guide-0.3-prerelease            # clean
export CARGO_TARGET_DIR=../rehearsal
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p laplace-sample --release --features profile --all-targets -- -D warnings
cargo test --workspace
cargo test -p laplace-sample --test population -- --ignored
# the 16 reference CSVs against the baseline (identical.sh)
```

Results, on the tree with both merges, at `960d58f` (C4 step 2; the report
commit after it changes only docs):

| Check | Result |
| --- | --- |
| both merges | clean, no conflicts |
| `cargo fmt --check` | ok |
| clippy `-D warnings`, default and `profile` | ok |
| workspace tests | 1126 passed, 0 failed, 57 ignored |
| population end-to-end (ignored) | 5 passed |
| the 16 reference CSVs | identical |
| `laplace build`: `main`'s binary vs the merged one | byte-identical on the five axon-survey models (ex1, ex2, ex4, ex5, ex7) |

**Not covered:**
- `examples/gps-model` needs `laplace install`, which fetches its package;
  that was not run.
- The long ignored suites (`population_suite` ~10 min, the B1 and A-phase
  measurement tests) last ran on their own branches. `population_suite`'s
  results are in the C3 and C4 reports; nothing since has changed the code
  they exercise.

**Before the real merge**, rerun the table above on the PR's head, plus
`cargo test --release -p laplace-sample --test population_suite --
--ignored` (about 10 minutes).

**CI on the PR:**
- `ci.yml` and `sampler.yml` run on every pull request.
- `sampler-statistical.yml` runs only weekly or by manual dispatch. It runs
  the `statistical` and `sbc` tests, but not `population_suite`.
- Dispatch it on the PR branch once (`gh workflow run
  sampler-statistical.yml --ref sampler-ext/phase-c4`). Adding
  `population_suite` to it is a later choice; that has not been done.

## 4. 0.3.0 or 0.4.0?

**0.3.0 has not been tagged**, so this is still open. `main` is at 0.3.0
in `Cargo.toml`, and the guide is a 0.3 pre-release.

**Recommendation: ship the extensions as part of 0.3.0, labelled
experimental.**
- **Nothing released would break.** No 0.3.0 exists, `laplace build`
  output is unchanged (§3), and existing `.lapkernel` and `.lapsampler`
  files keep working, which every phase checked.
- **It matches the earlier decision** (open-questions, "Phase 5 go"):
  custom samplers ship in 0.3.0, labelled experimental. The extensions
  are more of that sampler, under the same label.
- **The alternative costs a cycle.** Tagging 0.3.0 from today's `main`
  means a guide and release notes for a 0.3.0 that is already behind
  `main`, then a 0.4.0 soon after.

**Choose 0.4.0 instead if** you want 0.3.0 to be exactly what the
pre-release guide documents (`main` at `3051d20` plus the kernel work),
and the extensions to get their own guide chapter and release. Then tag
`v0.3.0` on `c767226` before merging, and bump to 0.4.0 in the merge PR.

**Either way, before the tag:**
- update the guide to the chosen scope;
- add a `CHANGELOG.md` entry for the extensions (the one on
  `docs/guide-0.3-prerelease` predates them);
- decide Q40 and the nested R-hat threshold (C4 report §3).

## 5. Not part of this plan

- Pushing, PRs, merging and tagging (all yours).
- The guide's content.
- `docs/laplace-guide-prerelease_0.3.{pdf,xopp}` stay uncommitted (C4
  report §5).
