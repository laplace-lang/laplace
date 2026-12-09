# The laplace-lang package index: policy

This index is a list of names. Each name points at one package in its
author's own git repository; every published version records its tag, the
exact commit and a checksum. No source code is stored here.

## What review covers

A registered package ships a test suite (`tests/*.laplacetest`, the
sampler test suite for a kernel package, or `tests/*.test.toml` value cases
run on the JAX backend for a model package) that shows its functions do
what they claim, numerically.

- **CI checks the mechanical part on every registration and every version:**
  the tests exist and pass, and every public function is called by at least
  one test. A version that breaks its own tests cannot be published.
- **A maintainer judges the human part, at registration:** do the tests check
  meaningful values against an independent reference, with sensible
  tolerances?

Review does not certify correctness beyond what the tests show. Reading the
tests, not every function, is what keeps review tractable.

### What a good test suite looks like

- Reference values from an **independent implementation** (R, SciPy, a
  published table), with the source in a comment next to the value:
  `// R: dnorm(1.5, 0, 2, log = TRUE)`.
- **Edge cases:** zero, boundaries of the support, very large and very small
  arguments, the degenerate sizes (an empty or one-element vector).
- **Tolerances justified:** `expect_near` with an absolute tolerance where
  values are near zero, `expect_rel_near` where they span magnitudes. Say why
  in a comment when the tolerance is loose.
- Not good enough: a test that checks a function against itself, or only
  that it does not crash.

## Names

- **First come, first served.** A name is registered through an issue (the
  "Register a package" form). Registered names are lower case, at least three
  characters, valid laplace package names, and not in `reserved-names.txt`.
- **Reserved names** include laplace and Stan words, and Python keywords and
  core Python/JAX names: a package name may one day become a Python module
  name.
- **Typo-squatting** is judged by a maintainer. CI flags a name one edit away
  from an existing one; it does not decide.
- A registered name is never deleted and never reused.

## Never delete

Nothing is removed from the index: not a package file, not a version, not a
version's tag, commit or checksum. CI rejects any pull request that tries.
A broken release is **yanked**: it is skipped when new dependencies are
resolved, but projects whose lock already pins it keep installing it. The
owner can unyank it.

## Versions, yanks and metadata

Owners publish with `laplace publish` and yank with `laplace yank`. Both open
pull requests here; CI checks them and, when the author is an owner and every
check passes, merges them without a maintainer. A registered package may
depend only on other registered packages, by version range.

## Ownership transfer and abandonment

- An owner can add or remove owners with a pull request; a maintainer
  approves it.
- To take over an abandoned name, open a "Transfer or report a name" issue.
  It stays open for **60 days**, with the current owners pinged on the issue
  and on their repository. If they do not respond, a maintainer decides.

## Licenses

Every package declares an SPDX license expression in its `laplace.toml`.
Every identifier in it must be on `spdx-ids.txt`: OSI-approved licenses,
refreshed by the maintainers.

## Credits

Code ported from another project must say so in the package's `credits`
(the original project, its authors and its license), and the original's
license must allow it. A port without credits is removed by yanking and,
for a registration, refused.

## Appeals

Disagree with a decision? Comment on the issue or pull request, or open a new
issue explaining why. A different maintainer reviews it when there is one.
