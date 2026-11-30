# Sampler extensions — C4 report: cleanup and merge prep

Branch `sampler-ext/phase-c4`, from the tip of `sampler-ext/phase-c3`
(`0b9b809`). Nothing pushed, merged or tagged.

**Short version.**

| Item | Outcome |
| --- | --- |
| 1. Q39 release gate | **Done.** `laplace release` gates population kernels through their `tests/<k>.lapsampler`. Tested with a passing and a failing population kernel, by unit test and by a real `laplace release --dry-run`. |
| 2. Q40 archive size | **Implemented, measured, and not shipped.** Raising the default made DE-MC-Z clearly worse. The default stays as it was; the rule is documented and tested. Your decision (§2). |
| 3. Nested R-hat threshold | **τ is applied correctly. The √(1 + τ) form is the paper's conservative option, and its derivation assumes members are independent, which ours are not.** A corrected threshold is proposed. **Nothing changed** (§3). |
| 4. Q41 work-stealing | Recorded. Determinism holds under four stated conditions. Not implemented. |
| 5. Guide files | **Not committed.** They don't belong on this branch (§5). |
| 6. Merge plan | `docs/sampler/ext-merge-plan.md`. Rehearsed merge is clean and green. **0.3.0 is not tagged**; recommendation: ship in 0.3.0, experimental. |

## 1. Q39: population kernels in the release gate

- **The design.** `laplace release` already ran `laplace sampler test
  kernels/<k>.lapkernel --tier must-pass` for each kernel. That command
  stays. What changed is `sampler test`: on a `uses population` kernel it
  runs the package's **test sampler `tests/<k>.lapsampler`**, beside
  `tests/<k>.test.toml`, and judges the run as a population run (nested
  R-hat and population ESS, as the suite does since C3).
- **Why a test sampler, not a default wrapper.** The population size and
  the adaptation are the author's choices (Q39's recommendation).
  `laplace sampler test` on the kernel and the release gate get the same
  behaviour for free.
- **Refusals**, each with a `help:` showing what to write:
  - a missing test sampler;
  - a test sampler that does not run `<k>` (it might run another kernel
    of the package, and the gate would pass `<k>` on that kernel's
    results).

  The checker already refuses `population { }` when no kernel uses it.
- **Tests:**
  - **Fixture package** `laplace-sample/tests/fixtures/population_package`:
    DE-MC, and the stretch move with its `(d − 1)·log z` correction
    removed.
  - **Real run** of `laplace sampler test kernels/<k>.lapkernel --tier
    must-pass` on each: DE-MC passes and exits 0 (C3's numbers exactly).
    The broken kernel exits 1: means of x² are 45–51 MCSE off, and nested
    R-hat is up to 2.04.
  - **Real `laplace release patch --dry-run`** on a git copy of the
    package, with the release binaries on `PATH`: both kernels gated,
    "not released: …stretch_uncorrected.lapkernel", exit 1, no tag.
  - **`population_suite`:** the ignored end-to-end test, plus two fast
    refusal tests that run by default.
  - **`tests/workflow.rs`:** the compiler side, with a fake
    `laplace-sample` that fails only `broken`. Not released, only the
    broken kernel named, nothing committed or tagged.

## 2. Q40: the default shared-archive size: measured, not raised

As asked, I raised the default `max` to keep everything warmup appends,
`max(initial, N) + N·⌊warmup/thin⌋`, bounded by 10⁷ numbers. Then I
measured it. **It made DE-MC-Z worse.**

ODE target (K = 4, N = 32, 2000 + 2000), worst nested R-hat / population
ESS:

| `max` | seed 3 | seed 4 |
| --- | --- | --- |
| 1000 (default, C2) | 1.0006 / 4366 | 1.0017 / 1498 |
| 2000 | 1.0005 / 5466 | 1.0019 / 1774 |
| 3200 (second half of warmup) | 1.0022 / 817 | 1.0031 / 1130 |
| 6480 (everything) | 1.0043 / 547 | 1.0072 / 347 |

- **Suite:** with "everything", `corr_gauss_10` missed the nested limit
  (1.00029 > 1.00025). SBC still passed.
- **Why:** the archive is frozen after warmup. A larger `max` keeps
  earlier warmup states, and difference moves drawn from them are too
  large. Dropping early warmup is what the cap was doing well, so C3's
  premise for Q40 was wrong.

**So the default stays `1000·⌈d/10⌉`**:
- the rule and the reason are in `ArchiveSettings::resolve`'s doc
  comment;
- a unit test states it;
- the wiki gives the numbers;
- the run's "keeps only the last" **warning** is now a neutral **note**.

**Your call:** keep this, or raise it anyway. The data leaves room only
for a rule based on the last fraction of warmup (2000 was as good as
1000), and it would need more than one target to choose.

## 3. The nested R-hat threshold, re-checked against the paper

Source: the paper's LaTeX (arXiv:2110.13017v6, `main_ba.tex`):
- §2 (definitions);
- §3.1, Theorem 3.1;
- Corollary 3.4 and Corollary 3.5;
- §3.3 (variance) and §3.4 (threshold);
- §4.2, footnote 4;
- §5.

### What the formula assumes

- **Notation.** K superchains of M chains, each with N sampling
  iterations. Ours: K = 8 populations (4 in the benchmarks), M = 20–72
  members, N = 20000–60000.
- **Independence.** "Because the chains are identically distributed and
  conditionally independent" (§3.1) is what turns the persistent
  variance into `(1/M)·Var(chain mean)` (Theorem 3.1). The 1/M in eq. 29
  comes from that, with N = 1 (Corollary 3.5). All formal statements also
  assume *constrained* superchains, where every chain starts at the same
  point.
- **The threshold (§3.4).**
  - For N = 1: `nR̂ ≤ √(1 + 1/M + τ)`.
  - For N > 1, verbatim: "we may run a large number of subchains for a
    long enough number of sampling iterations (perhaps more so than needed
    to achieve our target ESS) to 'kill' the contribution of the
    persistent variance. The threshold on nR̂ may then be √(1 + τ), though
    this is likely conservative since the persistent variance doesn't
    completely vanish. Alternatively, we could attempt to calculate the
    persistent variance using an estimator of the ESS, … if N is
    sufficiently large."
- **τ (§4.2, footnote 4).** τ = 10⁻⁴ is "a fifth of the scaled variance
  we tolerate with an ESS of 2000", where that variance is the variance of
  the **grand mean over all chains**, divided by Var_p f. So the target ESS
  is the total ESS of the final estimate.
- **The 1.004** they quote is √(1 + 1/128 + 10⁻⁴) for N = 1. It is almost
  all the 1/M term, not τ.

### How our 1.00025 compares

| Question | Answer |
| --- | --- |
| Is τ = 1/(5·400) right? | **Yes.** Our ESS rule (> 400) is on the population ESS of the pooled estimate, which is the paper's "total ESS". |
| Is √(1 + τ) the right form? | **It is the paper's own N > 1 option, which it calls "likely conservative".** It assumes the persistent variance has been made negligible. |
| Do our populations fit the derivation? | **No, in two ways.** Members interact, so they are not conditionally independent; and each member starts at its own point, so populations are not constrained superchains. The law-of-total-variance split of B into nonstationary and persistent parts still holds. The 1/M form of the persistent part does not. |

**The cost of the conservative form, made exact.** Treat a population as
one Markov chain on the product space, so M = 1 in the paper's sense.
Corollary 3.4 then says a *stationary* run has
`nR̂² − 1 ≳ 1/ESS_k`, where ESS_k is one population's ESS. So 1.00025 sits
below the stationary floor until ESS_k > 1/τ = 2000. Even beyond that,
B̂ is estimated from K means.

Probability that one stationary quantity fails, at K = 8:

| ESS per population | current √(1 + τ) | proposed below |
| --- | --- | --- |
| 1000 | 0.84 | 0.16 |
| 2000 | 0.43 | 0.05 |
| 3000 | 0.16 | 0.014 |
| 5000 | 0.014 | 0.0009 |
| ESS per population for a 1% false-alarm rate | **5279** | **3279** |

That is why C3's fixtures need 20000–60000 draws per member. The threshold
is not wrong, but it pays for a guarantee the paper says it doesn't need.

### Proposed correction (not applied)

```
nR̂ ≤ √(1 + mean_k(1 / ESS_k) + τ),   τ = 1 / (5 · 400)
```

- **ESS_k** is each population's ESS, estimated from **that population's
  own population-mean series**: its autocorrelation, scaled as our
  population ESS is. Between-population disagreement cannot inflate it,
  so a run that has not converged cannot buy itself a looser threshold.
- **It is the paper's "Alternatively" (§3.4)**, and it has the same shape
  as eq. 29. In the paper's own setting (N = 1, M independent chains)
  ESS_k = M, and it reduces to eq. 29 exactly.
- **With the ESS > 400 rule kept**, the threshold is at most
  √(1 + K/400 + τ) ≈ 1.0102 at K = 8, so it never becomes looser than
  ordinary R-hat's 1.01.
- **On the C3 runs** it changes no verdict. Every suite pass stays a pass,
  since a population ESS ≥ 38000 means thresholds of about 1.0003.
  DE-MC-Z on the ODE model (1.0006 against 1.00071) would pass. Every run
  C3 called unconverged stays unconverged.
- **What it would allow:** test files with about 40% fewer draws per
  member, for the same false-alarm rate.

**Nothing was changed.** If you keep 1.00025, the release gate already
uses it. User-facing summaries should then quote the paper's guidance
next to nested R-hat. The suite's footnote does already. The other places
are `sample`'s stderr note and cmdlaplacer's `laplace_population_summary()`,
which would each show "nested R-hat X (limit √(1 + τ) = 1.00025 for ESS
400; Margossian et al. 2024 §3.4)". If you take the correction, its
implementation is one function in `diagnostics.rs` plus the per-population
ESS. Then re-run `population_suite`, and lower the fixtures' draw counts
only if you want to.

## 4. Q41: dynamic scheduling within a half-step

Recorded in `open-questions.md`; not implemented.
- **The determinism proof survives** if four conditions hold:
  - per-member RNG streams;
  - members read only state frozen at the barrier;
  - reductions in member order, never in completion order;
  - each member's output sink travels with the member.
- **Obstacles:**
  - kernels are `!Send` today, per the module doc; I did not check what
    makes them so;
  - stealing cannot beat the single slowest member.
- **Recommendation:** measure per-member half-step times first. If the
  spread is across workers rather than within one member, try
  per-population barriers before stealing, since they need no `Send`
  change.

## 5. The two guide files: not committed

- **`docs/laplace-guide-prerelease_0.3.pdf`** is a pdfTeX build of the
  0.3 pre-release guide. Its source,
  `docs/laplace-for-stan-users-0.3-prerelease.tex`, lives on the unmerged
  branch `docs/guide-0.3-prerelease`, and the guide says it documents
  `main` at `3051d20`, before the extensions. If a built copy belongs in
  the repository, it belongs on that branch, or at the release as the
  tracked `docs/laplace-guide.pdf` (today the 0.2 guide). Not as a second
  file on the sampler branch.
- **`docs/laplace-guide-prerelease_0.3.xopp`** is a Xournal++ annotation
  layer over that PDF, with 25 handwritten strokes: your review notes, not
  project material.

Both stay untracked.

## 6. Merge prep

See `docs/sampler/ext-merge-plan.md`.
- **The stack:** `sampler-ext/phase-c4` contains every phase as a strict
  stack on `main` (`c767226`, the same as `origin/main`).
- **The rehearsal merge** of c4, then `docs/guide-0.3-prerelease`, into
  `main` in a throwaway worktree:
  - both merges were clean;
  - fmt, clippy (default and `profile`) and 1126 tests passed;
  - the population end-to-end tests passed;
  - the 16 reference CSVs were identical;
  - `laplace build` was byte-identical between `main`'s binary and the
    merged one on five axon-survey models.
- **Version:** 0.3.0 is not tagged; only `v0.2.0` exists. Recommendation:
  ship as part of 0.3.0, experimental. The conditions are in the plan.

## 7. Verification

Each commit was checked on its staged tree:
- fmt `--check`;
- clippy `-D warnings`, in the default and `profile` configurations;
- the workspace tests: 1125 and 1126 passed, 0 failed.

On top of that:
- `tests/population.rs`: 5 passed after each code change;
- the 16 reference CSVs: identical on the merged tree;
- `docs/laplace-guide-prerelease_0.3.{pdf,xopp}`: not committed.

## 8. Highlighting tokens for laplace_tools

**No new tokens.** C4 adds a file convention, not syntax:
`tests/<kernel>.lapsampler` is a kernel package's test sampler for a
population kernel. An editor's "run sampler test" action on a population
kernel can now run the kernel file directly. A wizard that creates a
population kernel could also write that file.

## 9. Commits

- `59334d5`: step 1, the release gate runs population kernels (Q39).
- `960d58f`: step 2, archive size measured, not raised (Q40); Q41
  recorded.
- this report and the merge plan.


## 10. After the C4 review

**Decisions:**
- ship in 0.3.0, labelled experimental;
- keep the Q40 default;
- the threshold correction is approved;
- merge `sampler-ext/phase-c4` into `main`, without the guide branch and
  without tags.

### 10.1 The corrected nested R-hat limit

`diagnostics::nested_rhat_threshold`:

```
nR-hat <= min( sqrt(1 + mean_k(1 / ESS_k) + tau), 1.01 ),   tau = 1 / (5 * 400)
```

- **ESS_k** (`population_ess_each`) is population k's own ESS: the
  split-half ESS of its mean series alone, scaled to the pooled variance
  of the rank-normalized draws. Between-population disagreement cannot
  lower it. A test checks that a shifted population makes nested R-hat
  fail while its limit stays tight.
- **With one draw per chain** the persistent term is 1/M, which is eq. 29.
  With an unusable ESS_k (constant or too short) it falls back to the
  conservative √(1 + τ).
- **Cited in code:** the paper's eq. 29 and its "Alternatively" option,
  quoted.
- **Where it is used:**
  - the suite, and so the release gate. Each quantity has its own limit,
    and the table prints their range;
  - `sample`'s stderr, which prints the guidance as a `note:`;
  - cmdlaplacer's `laplace_population_summary()`, with new
    `rhat_nested_limit` and `rhat_nested_ok` columns and an `ess_target`
    argument.
- **Cross-checked:** the shared fixture now carries `ess_each`
  (`posterior::ess_basic`) and `rhat_nested_limit`. Rust and R reproduce
  them to 1e-9.
- **The mixed sampler's lowest limit** sits at about 1.00026. The NUTS
  block's `theta_tilde` has ESS_k of 15000–29000 from 3000 draws (NUTS is
  antithetic there), so its limit is close to √(1 + τ). That is the
  formula working, not the fallback (checked per variable).
- **The C3 ODE run** (DE-MC-Z, seed 3) now passes every quantity. The
  closest is `lp__`, at 1.00060 against its limit of 1.00066.

### 10.2 Re-run C3 validation, and the new draw counts

Each fixture was scanned downward from its C3 count with its own test file
(only `draws` changed), at the suite's seed (20261123). The lowest count
whose verdicts all stayed "pass" was then checked at seed 7. Where seed 7
failed, the next count up was taken.

| Fixture | C3 draws | Scan at the suite's seed | Seed 7 | **New** |
| --- | --- | --- | --- | --- |
| DE-MC (N = 20) | 20000 | passes down to 8000; 6000 fails (eight schools, 1.00054) | 8000 fails (`corr_gauss_10`), 10000 passes | **10000** |
| DE-MC-Z (N = 10) | 20000 | passes down to 12000; 10000 fails | 12000 passes | **12000** |
| stretch (N = 20, thin 3) | 60000 | passes down to 24000; 18000 fails | 24000 passes | **24000** |
| mixed DE-MC + NUTS (N = 8) | 20000 | passes down to 3000; 2000 fails | 3000 passes | **3000** |

At the new counts the whole `population_suite` passes (8 tests):
- the three kernel suites;
- the mixed sampler;
- the three SBC runs, whose settings are unchanged;
- the release-gate pair: DE-MC passes, the broken stretch move does not
  converge, with |z| up to 72.

It takes under 4 minutes instead of about 10.

| Sampler | Worst nested R-hat | Min population ESS |
| --- | --- | --- |
| DE-MC | 1.00025 | 19811 |
| DE-MC-Z | 1.00036 | 22170 |
| stretch | 1.00040 | 17598 |
| mixed | 1.00023 | 12263 |

All are under each quantity's own limit. The margins are thinner than at
C3's counts by design: the counts are the fewest that pass.

**A bug fixed along the way.** The ignored release-gate test (C4 step 1)
asserted that the config source *ends with* `.test.toml`. For a population
kernel it ends with "; sampler …". I had verified the gate through the CLI
and the real `laplace release --dry-run`, but never ran that ignored test.

### 10.3 Q42

Recorded: the archive cap as the most recent X% of what warmup appends,
motivated by Q40's table. It also records what deciding X needs (targets,
seeds, warmup lengths). Not implemented.

### 10.4 Merge

Done after this report was committed: `sampler-ext/phase-c4` merged into
`main` with a merge commit, `main` pushed, the `sampler-statistical`
workflow dispatched on `main`, and cmdlaplacer's `main` pushed. No tags.
The outcome is reported at the review.

**STOP C4.**
