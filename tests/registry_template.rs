//! The index repository template (`registry-template/`) is read by the
//! compiler (`laplace registry check`, `new-entry`) and linked to by it
//! (`laplace publish`'s registration URL). These tests keep the two in step.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

fn template(path: &str) -> String {
    let full = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("registry-template")
        .join(path);
    fs::read_to_string(&full).unwrap_or_else(|e| panic!("{}: {e}", full.display()))
}

fn list(path: &str) -> BTreeSet<String> {
    template(path)
        .lines()
        .map(|l| l.split('#').next().unwrap().trim().to_string())
        .filter(|l| !l.is_empty())
        .collect()
}

#[test]
fn reserved_names_cover_the_spec_and_are_refused() {
    let reserved = list("reserved-names.txt");
    for name in [
        "laplace", "stan", "stanc", "cmdstan", "std", "core", "math", "test", "tests", "example",
        "examples", "registry", "pkg", "lambda", "class", "def", "import", "from", "pass", "yield",
        "global", "async", "python", "jax", "jnp", "lax", "numpy", "np", "scipy", "numpyro",
        "blackjax", "builtins",
    ] {
        assert!(reserved.contains(name), "`{name}` is not reserved");
    }
    for name in &reserved {
        assert_eq!(name, &name.to_lowercase(), "reserved names are lower case");
        let (problems, _) = laplace::registry::check::name_rules(name, &reserved, &BTreeSet::new());
        assert!(!problems.is_empty(), "`{name}` would be accepted");
    }
}

#[test]
fn the_accepted_licenses_include_what_init_detects() {
    let ids = list("spdx-ids.txt");
    for id in [
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "MPL-2.0",
        "ISC",
    ] {
        assert!(ids.contains(id), "{id}");
        assert!(laplace::registry::check::license_problems(id, &ids).is_empty());
    }
}

#[test]
fn the_registration_form_has_the_fields_publish_prefills() {
    let form = template(".github/ISSUE_TEMPLATE/register.yml");
    for id in [
        "name",
        "repo",
        "subdir",
        "license",
        "authors",
        "description",
        "credits",
    ] {
        assert!(
            form.contains(&format!("    id: {id}\n")),
            "register.yml has no field `{id}`"
        );
    }
    // approve.yml reads the answers by these labels.
    let approve = template(".github/workflows/approve.yml");
    for label in [
        "Package name",
        "Repository",
        "Subdirectory",
        "License",
        "Authors",
        "Description",
        "Credits",
    ] {
        assert!(
            form.contains(&format!("label: {label}\n")),
            "register.yml: {label}"
        );
        assert!(
            approve.contains(&format!("field(\"{label}\")")),
            "approve.yml: {label}"
        );
    }
}

#[test]
fn workflows_pin_one_compiler_and_use_the_checks_exit_codes() {
    let check = template(".github/workflows/check.yml");
    let approve = template(".github/workflows/approve.yml");
    let pin = |text: &str| {
        text.lines()
            .find_map(|l| l.trim().strip_prefix("LAPLACE_VERSION: "))
            .map(str::to_string)
    };
    assert_eq!(pin(&check), pin(&approve));
    assert!(pin(&check).is_some());
    assert!(check.contains(&format!(
        "{}) verdict=maintainer",
        laplace::registry::check::EXIT_NEEDS_MAINTAINER
    )));
    assert!(check.contains("--match-head-commit"));
}

#[test]
fn maintainers_and_codeowners_agree() {
    let maintainers = list("MAINTAINERS");
    assert!(!maintainers.is_empty());
    let codeowners = template("CODEOWNERS");
    for m in &maintainers {
        assert!(
            codeowners.contains(&format!("@{m}")),
            "{m} is not in CODEOWNERS"
        );
    }
    for file in [
        "POLICY.md",
        "reserved-names.txt",
        "spdx-ids.txt",
        "MAINTAINERS",
        ".github/",
        "LICENSE",
    ] {
        assert!(
            codeowners.contains(&format!("/{file}")),
            "{file} is not guarded"
        );
    }
}
