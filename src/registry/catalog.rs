//! What `laplace search` and `laplace info` print. Pure functions over
//! index entries: deterministic, no ranking, no I/O.

use super::index::IndexEntry;

/// One `laplace search` hit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchHit {
    pub name: String,
    /// The newest version that is not yanked, if any.
    pub latest: Option<String>,
    pub description: Option<String>,
    pub license: Option<String>,
}

/// Every entry whose name or description contains `query`, ignoring case,
/// sorted by name. An empty query matches everything.
pub fn search(entries: &[IndexEntry], query: &str) -> Vec<SearchHit> {
    let query = query.trim().to_lowercase();
    let mut hits: Vec<SearchHit> = entries
        .iter()
        .filter(|e| {
            e.name.to_lowercase().contains(&query)
                || e.description
                    .as_deref()
                    .is_some_and(|d| d.to_lowercase().contains(&query))
        })
        .map(|e| SearchHit {
            name: e.name.clone(),
            latest: e.latest(false).map(|v| v.version.to_string()),
            description: e.description.clone(),
            license: e.license.clone(),
        })
        .collect();
    hits.sort_by(|a, b| a.name.cmp(&b.name));
    hits
}

/// The hits as aligned lines: name, latest version, description, license.
pub fn render_search(hits: &[SearchHit]) -> String {
    let name_width = hits.iter().map(|h| h.name.len()).max().unwrap_or(0);
    let version = |h: &SearchHit| h.latest.clone().unwrap_or_else(|| "(yanked)".into());
    let version_width = hits.iter().map(|h| version(h).len()).max().unwrap_or(0);
    let mut out = String::new();
    for h in hits {
        let mut line = format!(
            "{:name_width$}  {:version_width$}  {}",
            h.name,
            version(h),
            h.description.as_deref().unwrap_or("-")
        );
        if let Some(license) = &h.license {
            line.push_str(&format!("  ({license})"));
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}

/// The `laplace info` page of one entry. `index_url` is used to link the
/// registration issue when the index is on GitHub.
pub fn render_info(entry: &IndexEntry, index_url: &str) -> String {
    let mut out = format!("{}\n", entry.name);
    let mut field = |label: &str, value: String| {
        out.push_str(&format!("  {label:<12}{value}\n"));
    };
    if let Some(description) = &entry.description {
        field("description", description.clone());
    }
    field("repository", entry.repo.clone());
    if let Some(subdir) = &entry.subdir {
        field("subdir", subdir.clone());
    }
    field("owners", entry.owners.join(", "));
    field(
        "license",
        entry
            .license
            .clone()
            .unwrap_or_else(|| "(not declared)".into()),
    );
    field(
        "authors",
        if entry.authors.is_empty() {
            "(not declared)".into()
        } else {
            entry.authors.join(", ")
        },
    );
    if !entry.credits.is_empty() {
        field("credits", entry.credits.join("; "));
    }
    let issue = match issue_url(index_url, entry.registered.issue) {
        Some(url) => format!("#{} ({url})", entry.registered.issue),
        None => format!("#{}", entry.registered.issue),
    };
    field(
        "registered",
        format!("{}, issue {issue}", entry.registered.date),
    );

    let versions: Vec<_> = entry.versions(true).collect();
    if versions.is_empty() {
        out.push_str("  versions    (none published yet)\n");
        return out;
    }
    out.push_str("  versions\n");
    let width = versions
        .iter()
        .map(|v| v.version.to_string().len())
        .max()
        .unwrap_or(0);
    // Newest first, as a reader scans for it.
    for v in versions.iter().rev() {
        let mut line = format!("    {:width$}  tag {}", v.version.to_string(), v.tag);
        if !v.kind.is_functions() {
            line.push_str(&format!("  {}", v.kind.as_str()));
        }
        if let Some(laplace) = &v.laplace {
            line.push_str(&format!("  requires laplace {laplace}"));
        }
        if v.yanked {
            line.push_str("  YANKED");
        }
        out.push_str(&line);
        out.push('\n');
    }
    out
}

/// `<index>/issues/<n>` for an index hosted on GitHub.
fn issue_url(index_url: &str, issue: u64) -> Option<String> {
    let normalized = super::normalize_repo_url(index_url);
    normalized
        .starts_with("https://github.com/")
        .then(|| format!("{normalized}/issues/{issue}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::PackageKind;
    use crate::registry::index::{IndexVersion, Registration};
    use std::collections::BTreeMap;

    fn version(v: &str, yanked: bool) -> IndexVersion {
        IndexVersion {
            version: v.parse().unwrap(),
            tag: format!("v{v}"),
            commit: "0".repeat(40),
            checksum: format!("sha256:{}", "a".repeat(64)),
            laplace: None,
            kind: PackageKind::Functions,
            yanked,
            dependencies: BTreeMap::new(),
        }
    }

    fn entry(name: &str, description: Option<&str>, versions: &[(&str, bool)]) -> IndexEntry {
        let mut e = IndexEntry::new(
            name,
            &format!("https://github.com/someone/{name}"),
            vec!["someone".into()],
            Registration {
                issue: 12,
                date: "2027-01-15".into(),
            },
        );
        e.description = description.map(str::to_string);
        for (v, yanked) in versions {
            e.add_version(version(v, *yanked)).unwrap();
        }
        e
    }

    fn entries() -> Vec<IndexEntry> {
        let mut stats = entry(
            "stats",
            Some("Common statistical helper functions"),
            &[("1.0.0", false), ("1.1.0", false)],
        );
        stats.license = Some("MIT".into());
        vec![
            stats,
            entry("splines", Some("B-spline bases"), &[("0.2.0", false)]),
            entry("gone", None, &[("1.0.0", true)]),
            entry("gps", Some("Gaussian processes with STATS helpers"), &[]),
        ]
    }

    #[test]
    fn search_matches_name_or_description_ignoring_case_sorted_by_name() {
        let names = |q: &str| -> Vec<String> {
            search(&entries(), q).into_iter().map(|h| h.name).collect()
        };
        assert_eq!(names("STAT"), ["gps", "stats"]);
        assert_eq!(names("spline"), ["splines"]);
        assert_eq!(names("bases"), ["splines"]);
        assert_eq!(names(""), ["gone", "gps", "splines", "stats"]);
        assert!(names("nothing like it").is_empty());
    }

    #[test]
    fn search_output_is_aligned_and_deterministic() {
        let text = render_search(&search(&entries(), ""));
        assert_eq!(
            text,
            "gone     (yanked)  -\n\
             gps      (yanked)  Gaussian processes with STATS helpers\n\
             splines  0.2.0     B-spline bases\n\
             stats    1.1.0     Common statistical helper functions  (MIT)\n"
        );
        assert_eq!(render_search(&[]), "");
    }

    #[test]
    fn info_lists_everything_with_versions_newest_first() {
        let mut stats = entries().remove(0);
        stats.authors = vec!["A. Person".into()];
        stats.credits = vec!["Ported from R".into()];
        stats.get_mut(&"1.1.0".parse().unwrap()).unwrap().yanked = true;
        stats.get_mut(&"1.1.0".parse().unwrap()).unwrap().laplace = Some(">=0.4".into());
        let text = render_info(&stats, "https://github.com/laplace-lang/laplace-registry");
        assert_eq!(
            text,
            "stats\n\
             \x20 description Common statistical helper functions\n\
             \x20 repository  https://github.com/someone/stats\n\
             \x20 owners      someone\n\
             \x20 license     MIT\n\
             \x20 authors     A. Person\n\
             \x20 credits     Ported from R\n\
             \x20 registered  2027-01-15, issue #12 \
             (https://github.com/laplace-lang/laplace-registry/issues/12)\n\
             \x20 versions\n\
             \x20   1.1.0  tag v1.1.0  requires laplace >=0.4  YANKED\n\
             \x20   1.0.0  tag v1.0.0\n"
        );
    }

    #[test]
    fn info_without_versions_or_metadata_says_so() {
        let gps = entries().remove(3);
        let text = render_info(&gps, "/tmp/index.git");
        assert!(text.contains("  license     (not declared)\n"), "{text}");
        assert!(
            text.contains("  registered  2027-01-15, issue #12\n"),
            "{text}"
        );
        assert!(
            text.ends_with("  versions    (none published yet)\n"),
            "{text}"
        );
    }
}
