# laplace-registry

The package index of [laplace](https://github.com/laplace-lang/laplace). A
list of names: each `packages/<name>.toml` points at a package's own git
repository and records every published version (tag, commit, checksum). No
source code lives here. Rules: [POLICY.md](POLICY.md). The index's
metadata is MIT-licensed ([LICENSE](LICENSE)), so it can be mirrored freely;
each package keeps its own license, recorded in its entry.

## Using packages

```console
$ laplace search spline
$ laplace info splines
$ laplace add splines
```

## Registering a name

Open the **Register a package** issue (`laplace publish` prints a link with
the form already filled in). A maintainer reviews the package and its tests,
then comments `/approve`; a bot opens the pull request adding the name. The
name starts with no versions.

## Publishing a version

From the package's repository, after `laplace release`:

```console
$ laplace publish
```

It checks everything CI will check, runs the tests, and opens a pull request
here. A pull request from an owner that passes is merged automatically.

## Yanking

```console
$ laplace yank stats@1.2.0          # withdraw from new resolutions
$ laplace yank --undo stats@1.2.0   # restore
```

Nothing is deleted: projects that lock a yanked version keep it.

## Transferring a name

Owners add or remove owners with a pull request editing `owners`; a
maintainer approves it. For an abandoned name, open the **Transfer or report
a name** issue (see POLICY.md).

## For maintainers

- `MAINTAINERS` lists who may `/approve`; `CODEOWNERS` must agree with it.
- `reserved-names.txt` and `spdx-ids.txt` are maintained by hand.
- Every pull request runs `laplace registry check` (`.github/workflows/check.yml`),
  pinned to a compiler release. Exit 0 merges, 3 labels `needs-maintainer`,
  1 fails.
- Set up before opening the index:
  - the labels `registration`, `transfer`, `report` and `needs-maintainer`;
  - a `REGISTRY_BOT_TOKEN` secret (a GitHub App token), so the pull
    requests `approve.yml` opens trigger `check.yml` (GitHub never runs
    workflows for pull requests opened with the default token);
  - branch protection on `main` that lets the `check` workflow merge (no
    required human review for package files; CODEOWNERS still guards the
    policy files).
