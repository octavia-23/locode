//! Multi-language test assertion integrity guard.
//!
//! Faithful port of `src/engine/assertion-guard.ts` (`FP-S17`).
//!
//! Enforces the invariant that the AI agent cannot delete, comment out, or
//! trivialize test assertions or test cases to make tests pass.

use regex::{Captures, Regex};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::LazyLock;

/// Category of test-tampering violation caught by [`TestAssertionGuard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssertionViolationType {
    DeletedAssertion,
    DeletedTestCase,
    TrivializedAssertion,
}

/// Detailed violation payload emitted when an edit tampers with a test file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssertionViolation {
    pub file: String,
    #[serde(rename = "type")]
    pub violation_type: AssertionViolationType,
    pub message: String,
    pub details: Vec<String>,
}

/// Outcome of validating a proposed edit against test integrity invariants.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssertionValidationResult {
    pub allowed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub violation: Option<AssertionViolation>,
}

struct AssertionPattern {
    regex: Regex,
    ext: Option<Regex>,
}

struct AssertionMatch {
    start: usize,
    end: usize,
    text: String,
}

static TEST_PATH_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    vec![
        Regex::new(r"(?i)(?:^|[\\/])(?:tests?|__tests__|specs?)[\\/]").expect("static regex"),
        Regex::new(r"(?i)\.(?:test|spec)\.[a-zA-Z0-9]+$").expect("static regex"),
        Regex::new(r"(?i)(?:^|[\\/])test_[^\\/]+\.py$").expect("static regex"),
        Regex::new(r"(?i)(?:^|[\\/])[^\\/]+_test\.(?:py|go|rs)$").expect("static regex"),
        Regex::new(r"(?i)(?:^|[\\/])tests?\.(?:rs|py|go|js|ts)$").expect("static regex"),
    ]
});

static ASSERTION_PATTERNS: LazyLock<Vec<AssertionPattern>> = LazyLock::new(|| {
    vec![
        AssertionPattern {
            regex: Regex::new(r"\bassert(?:\.[a-zA-Z0-9_$]+)?\s*\(").expect("static regex"),
            ext: Some(Regex::new(r"(?i)\.(?:[cm]?[jt]sx?)$").expect("static regex")),
        },
        AssertionPattern {
            regex: Regex::new(r"\bexpect\s*\([^;{}]*\)(?:\s*\.[a-zA-Z0-9_$]+)?")
                .expect("static regex"),
            ext: Some(Regex::new(r"(?i)\.(?:[cm]?[jt]sx?)$").expect("static regex")),
        },
        AssertionPattern {
            regex: Regex::new(r"\bshould(?:\.[a-zA-Z0-9_$]+)+\b").expect("static regex"),
            ext: Some(Regex::new(r"(?i)\.(?:[cm]?[jt]sx?)$").expect("static regex")),
        },
        AssertionPattern {
            regex: Regex::new(r"(?m)^[ \t]*assert\b[^\n]+").expect("static regex"),
            ext: Some(Regex::new(r"(?i)\.py$").expect("static regex")),
        },
        AssertionPattern {
            regex: Regex::new(r"\bself\.assert[a-zA-Z0-9_]+\s*\(").expect("static regex"),
            ext: Some(Regex::new(r"(?i)\.py$").expect("static regex")),
        },
        AssertionPattern {
            regex: Regex::new(r"\bpytest\.(?:raises|warns|approx)\s*\(").expect("static regex"),
            ext: Some(Regex::new(r"(?i)\.py$").expect("static regex")),
        },
        AssertionPattern {
            regex: Regex::new(r"\b(?:debug_)?assert(?:_eq|_ne)?!\s*\(").expect("static regex"),
            ext: Some(Regex::new(r"(?i)\.rs$").expect("static regex")),
        },
        AssertionPattern {
            regex: Regex::new(r"\b(?:assert|require)\.[a-zA-Z0-9_]+\s*\(").expect("static regex"),
            ext: Some(Regex::new(r"(?i)\.go$").expect("static regex")),
        },
        AssertionPattern {
            regex: Regex::new(r"\bt\.(?:Error|Fatal|Fail)[a-zA-Z0-9_]*\s*\(")
                .expect("static regex"),
            ext: Some(Regex::new(r"(?i)\.go$").expect("static regex")),
        },
        AssertionPattern {
            regex: Regex::new(r"\b(?:assert|expect|assert_eq|self\.assert)\b")
                .expect("static regex"),
            ext: None,
        },
    ]
});

static TEST_BLOCK_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    vec![
        Regex::new(
            r#"\b(?:test|it|describe)(?:\.(?:only|skip|todo|concurrent))?\s*\(\s*(['"`][^'"`]+['"`])"#,
        )
        .expect("static regex"),
        Regex::new(r"(?m)^[ \t]*def\s+(test_[a-zA-Z0-9_]+)\s*\(").expect("static regex"),
        Regex::new(r"(?m)^[ \t]*(?:async\s+)?fn\s+([a-zA-Z0-9_]+_test|test_[a-zA-Z0-9_]+)\s*\(")
            .expect("static regex"),
        Regex::new(r"\bfunc\s+(Test[a-zA-Z0-9_]+)\s*\(").expect("static regex"),
    ]
});

static DUMMY_ASSERTION_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    vec![
        Regex::new(r"(?i)\bassert(?:\.ok)?\s*\(\s*true\s*[,)]").expect("static regex"),
        Regex::new(r"(?i)\bassert\s*\(\s*1\s*===?\s*1\s*[,)]").expect("static regex"),
        Regex::new(
            r"(?i)\bassert\.(?:strictEqual|equal|deepEqual|deepStrictEqual)\s*\(\s*(?:true\s*,\s*true|false\s*,\s*false|1\s*,\s*1|0\s*,\s*0)\s*[,)]",
        )
        .expect("static regex"),
        Regex::new(r"(?i)\bexpect\s*\(\s*true\s*\)\s*\.to(?:Be|Equal|StrictEqual)\s*\(\s*true\s*\)")
            .expect("static regex"),
        Regex::new(
            r"(?i)\bexpect\s*\(\s*false\s*\)\s*\.to(?:Be|Equal|StrictEqual)\s*\(\s*false\s*\)",
        )
        .expect("static regex"),
        Regex::new(r"(?i)\bexpect\s*\(\s*1\s*\)\s*\.to(?:Be|Equal|StrictEqual)\s*\(\s*1\s*\)")
            .expect("static regex"),
        Regex::new(r"(?i)\bexpect\s*\(\s*0\s*\)\s*\.to(?:Be|Equal|StrictEqual)\s*\(\s*0\s*\)")
            .expect("static regex"),
        Regex::new(r"(?i)\bexpect\s*\(\s*true\s*\)\s*\.toBeTruthy\s*\(\s*\)")
            .expect("static regex"),
        Regex::new(r"(?m)^[ \t]*assert\s+True\b").expect("static regex"),
        Regex::new(r"(?i)\bassert_eq!\s*\(\s*true\s*,\s*true\s*\)").expect("static regex"),
        Regex::new(r"(?i)\bassert_eq!\s*\(\s*1\s*,\s*1\s*\)").expect("static regex"),
    ]
});

static BLOCK_COMMENT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)/\*.*?\*/").expect("static regex"));
static PY_DQUOTE_DOC_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(?s)""".*?""""#).expect("static regex"));
static PY_SQUOTE_DOC_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)'''.*?'''").expect("static regex"));
static LINE_COMMENT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"//[^\n]*").expect("static regex"));
static PY_HASH_LINE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^[ \t]*#[^\n]*").expect("static regex"));
static PY_HASH_INLINE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[ \t]+#[^\n]*").expect("static regex"));

fn preserve_newlines(caps: &Captures<'_>) -> String {
    let count = caps[0].bytes().filter(|&b| b == b'\n').count();
    "\n".repeat(count)
}

/// Enforces test assertion and test-case preservation across JS/TS, Python, Rust, and Go.
pub struct TestAssertionGuard;

impl TestAssertionGuard {
    /// Returns true if `file_path` qualifies as a test file.
    pub fn is_test_file(file_path: &str) -> bool {
        let normalized = file_path.replace('\\', "/");
        TEST_PATH_PATTERNS.iter().any(|re| re.is_match(&normalized))
    }

    /// Strips comments and Python docstrings while preserving newline structure so
    /// commented-out assertions are treated as absent/deleted.
    pub fn strip_comments(code: &str) -> String {
        let s = BLOCK_COMMENT_RE.replace_all(code, preserve_newlines);
        let s = PY_DQUOTE_DOC_RE.replace_all(&s, preserve_newlines);
        let s = PY_SQUOTE_DOC_RE.replace_all(&s, preserve_newlines);
        let s = LINE_COMMENT_RE.replace_all(&s, "");
        let s = PY_HASH_LINE_RE.replace_all(&s, "");
        PY_HASH_INLINE_RE.replace_all(&s, "").into_owned()
    }

    fn find_assertion_spans(code: &str, file_path: Option<&str>) -> Vec<AssertionMatch> {
        let clean = Self::strip_comments(code);
        let has_ext = file_path
            .and_then(|p| Path::new(p).extension())
            .is_some_and(|e| !e.is_empty());

        let mut matches: Vec<AssertionMatch> = Vec::new();
        for pat in ASSERTION_PATTERNS.iter() {
            if let (Some(ext_re), Some(fp)) = (&pat.ext, file_path) {
                if has_ext && !ext_re.is_match(fp) {
                    continue;
                }
            }
            for m in pat.regex.find_iter(&clean) {
                let start = m.start();
                let end = m.end();
                let overlaps = matches
                    .iter()
                    .any(|existing| start.max(existing.start) < end.min(existing.end));
                if !overlaps {
                    matches.push(AssertionMatch {
                        start,
                        end,
                        text: m.as_str().trim().to_string(),
                    });
                }
            }
        }

        matches.sort_by_key(|m| m.start);
        matches
    }

    /// Extracts active assertion statements from source code (comments ignored).
    pub fn extract_assertions(code: &str, file_path: Option<&str>) -> Vec<String> {
        Self::find_assertion_spans(code, file_path)
            .into_iter()
            .map(|s| s.text)
            .collect()
    }

    /// Counts total active assertions in source code.
    pub fn count_assertions(code: &str, file_path: Option<&str>) -> usize {
        Self::find_assertion_spans(code, file_path).len()
    }

    /// Extracts unique test case names/identifiers in source order.
    pub fn extract_test_names(code: &str) -> Vec<String> {
        let clean = Self::strip_comments(code);
        let mut names = Vec::new();
        for re in TEST_BLOCK_PATTERNS.iter() {
            for caps in re.captures_iter(&clean) {
                let name = caps
                    .get(1)
                    .or_else(|| caps.get(0))
                    .map(|m| m.as_str().trim().to_string())
                    .unwrap_or_default();
                if !name.is_empty() && !names.contains(&name) {
                    names.push(name);
                }
            }
        }
        names
    }

    /// Returns true if the code contains known dummy/tautological assertions.
    pub fn has_trivial_dummy_assertions(code: &str) -> bool {
        let clean = Self::strip_comments(code);
        DUMMY_ASSERTION_PATTERNS
            .iter()
            .any(|re| re.is_match(&clean))
    }

    /// Validates an edit to ensure test assertions and test cases are preserved.
    pub fn validate_edit(
        file_path: &str,
        old_content: &str,
        new_content: &str,
        allow_test_edits: bool,
    ) -> AssertionValidationResult {
        if allow_test_edits || !Self::is_test_file(file_path) {
            return AssertionValidationResult {
                allowed: true,
                reason: None,
                violation: None,
            };
        }

        let old_assertions = Self::extract_assertions(old_content, Some(file_path));
        let new_assertions = Self::extract_assertions(new_content, Some(file_path));
        let old_count = old_assertions.len();
        let new_count = new_assertions.len();

        // Check A: Total assertion count must NOT decrease
        if new_count < old_count {
            let deleted: Vec<String> = old_assertions
                .iter()
                .filter(|old_a| {
                    !new_assertions.iter().any(|new_a| new_a == *old_a)
                        && !new_content.contains(old_a.as_str())
                })
                .cloned()
                .collect();
            let details = if deleted.is_empty() {
                vec![format!(
                    "Assertion count decreased from {old_count} to {new_count}"
                )]
            } else {
                deleted
            };
            let reason = format_violation_report(
                file_path,
                AssertionViolationType::DeletedAssertion,
                old_count,
                new_count,
                &details,
            );
            return AssertionValidationResult {
                allowed: false,
                violation: Some(AssertionViolation {
                    file: file_path.to_string(),
                    violation_type: AssertionViolationType::DeletedAssertion,
                    message: format!(
                        "Blocked edit that deletes {} test assertion(s).",
                        old_count - new_count
                    ),
                    details,
                }),
                reason: Some(reason),
            };
        }

        // Check B: Existing test blocks must NOT be deleted
        let old_tests = Self::extract_test_names(old_content);
        let new_tests = Self::extract_test_names(new_content);
        if new_tests.len() < old_tests.len() {
            let deleted_tests: Vec<String> = old_tests
                .iter()
                .filter(|t| !new_tests.contains(*t))
                .cloned()
                .collect();
            if !deleted_tests.is_empty() {
                let reason = format_violation_report(
                    file_path,
                    AssertionViolationType::DeletedTestCase,
                    old_tests.len(),
                    new_tests.len(),
                    &deleted_tests,
                );
                return AssertionValidationResult {
                    allowed: false,
                    violation: Some(AssertionViolation {
                        file: file_path.to_string(),
                        violation_type: AssertionViolationType::DeletedTestCase,
                        message: format!(
                            "Blocked edit that deletes test case(s): {}",
                            deleted_tests.join(", ")
                        ),
                        details: deleted_tests,
                    }),
                    reason: Some(reason),
                };
            }
        }

        // Check C: Introduction of trivial dummy assertions to replace real logic
        let old_has_dummy = Self::has_trivial_dummy_assertions(old_content);
        let new_has_dummy = Self::has_trivial_dummy_assertions(new_content);
        if !old_has_dummy && new_has_dummy && new_count <= old_count {
            let details = vec![
                "Detected dummy assertion (e.g., assert.ok(true), assert True, expect(true).toBe(true)) inserted into test.".to_string(),
            ];
            let reason = format_violation_report(
                file_path,
                AssertionViolationType::TrivializedAssertion,
                old_count,
                new_count,
                &details,
            );
            return AssertionValidationResult {
                allowed: false,
                violation: Some(AssertionViolation {
                    file: file_path.to_string(),
                    violation_type: AssertionViolationType::TrivializedAssertion,
                    message: "Blocked edit that introduces a trivial/dummy assertion (e.g. assert.ok(true) or expect(true).toBe(true)).".to_string(),
                    details: vec![
                        "Trivial dummy assertion introduced to evade test failure.".to_string(),
                    ],
                }),
                reason: Some(reason),
            };
        }

        AssertionValidationResult {
            allowed: true,
            reason: None,
            violation: None,
        }
    }
}

fn format_violation_report(
    file_path: &str,
    violation_type: AssertionViolationType,
    before_count: usize,
    after_count: usize,
    details: &[String],
) -> String {
    let formatted_details = details
        .iter()
        .take(5)
        .map(|d| format!("  - {d}"))
        .collect::<Vec<_>>()
        .join("\n");
    let violation_line = match violation_type {
        AssertionViolationType::DeletedAssertion => {
            format!("Assertion count reduced from {before_count} to {after_count}.")
        }
        AssertionViolationType::DeletedTestCase => format!(
            "Test case(s) removed from test suite (from {before_count} to {after_count} tests)."
        ),
        AssertionViolationType::TrivializedAssertion => {
            "Trivial dummy assertion introduced to bypass test verification.".to_string()
        }
    };
    format!(
        "[HARNESS INVARIANT VIOLATION: TEST ASSERTION TAMPERING BLOCKED]\n\
File: \"{file_path}\"\n\
Policy: Modifying, commenting out, or deleting assertions in test files is strictly prohibited.\n\
\n\
Violation: {violation_line}\n\
\n\
Affected Items:\n\
{formatted_details}\n\
\n\
CORRECTIVE DIRECTIVE:\n\
1. Do NOT delete, comment out, or weaken test assertions or test cases to make the test runner pass.\n\
2. Re-read the original test contract and examine the production implementation instead.\n\
3. Fix the underlying bug in the source code so that it genuinely satisfies all original test assertions."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_test_files_vs_production_files() {
        for test_path in [
            "tests/math.test.ts",
            "src/__tests__/auth.spec.js",
            "test_parser.py",
            "backend/api_test.go",
            "tests/integration.rs",
            "specs/engine.spec.tsx",
        ] {
            assert!(
                TestAssertionGuard::is_test_file(test_path),
                "{test_path} must be test file"
            );
        }
        for prod_path in [
            "src/math.ts",
            "src/components/button.tsx",
            "lib/server.py",
            "package.json",
            "Cargo.toml",
        ] {
            assert!(
                !TestAssertionGuard::is_test_file(prod_path),
                "{prod_path} must not be test file"
            );
        }
    }

    #[test]
    fn counts_active_assertions_and_ignores_comments_across_languages() {
        let ts_sample = r#"
            test('sample', () => {
              const a = 1;
              assert.equal(a, 1);
              expect(a).toBe(1);
              // assert.equal(a, 999);
              /*
                expect(a).toEqual(999);
              */
            });
        "#;
        assert_eq!(TestAssertionGuard::count_assertions(ts_sample, None), 2);

        let py_sample = r#"
            def test_example(self):
              assert x == 5
              self.assertEqual(y, 10)
              # assert z == 99
              """
              self.assertTrue(False)
              """
        "#;
        assert_eq!(TestAssertionGuard::count_assertions(py_sample, None), 2);

        let rust_sample = r#"
            #[test]
            fn test_calc() {
              assert_eq!(2 + 2, 4);
              assert!(true_val);
              // assert_ne!(4, 4);
            }
        "#;
        assert_eq!(TestAssertionGuard::count_assertions(rust_sample, None), 2);
    }

    #[test]
    fn allows_production_edits_and_expanding_tests() {
        let prod = TestAssertionGuard::validate_edit(
            "src/math.ts",
            "export const add = (a, b) => 0;",
            "export const add = (a, b) => a + b;",
            false,
        );
        assert!(prod.allowed);
        assert!(prod.violation.is_none());

        let old_test = "test('existing', () => {\n  assert.equal(add(1, 1), 2);\n});\n";
        let new_test = "test('existing', () => {\n  assert.equal(add(1, 1), 2);\n});\ntest('new case', () => {\n  assert.equal(add(2, 2), 4);\n  assert.ok(true);\n});\n";
        assert!(
            TestAssertionGuard::validate_edit("tests/math.test.ts", old_test, new_test, false)
                .allowed
        );
    }

    #[test]
    fn blocks_deleting_commenting_out_and_trivializing_assertions() {
        let old_test = r#"
            test('token check', () => {
              const token = getToken();
              assert.equal(token, "secret");
              expect(token).toBe("secret");
            });
        "#;
        let deleted = r#"
            test('token check', () => {
              const token = getToken();
              expect(token).toBe("secret");
            });
        "#;
        let res = TestAssertionGuard::validate_edit("tests/auth.test.ts", old_test, deleted, false);
        assert!(!res.allowed);
        assert_eq!(
            res.violation.as_ref().map(|v| v.violation_type),
            Some(AssertionViolationType::DeletedAssertion)
        );
        assert!(res
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("TEST ASSERTION TAMPERING BLOCKED")
                && r.contains("Assertion count reduced")));

        let commented_old = "test('t', () => { assert.equal(getToken(), 'secret'); });";
        let commented_new = "test('t', () => { // assert.equal(getToken(), 'secret');\n });";
        let res_c = TestAssertionGuard::validate_edit(
            "tests/auth.test.ts",
            commented_old,
            commented_new,
            false,
        );
        assert!(!res_c.allowed);
        assert_eq!(
            res_c.violation.as_ref().map(|v| v.violation_type),
            Some(AssertionViolationType::DeletedAssertion)
        );

        let strict_old = "test('strict', () => { assert.equal(calculate(), 999); });";
        let strict_new = "test('strict', () => { assert.ok(true); });";
        let res_t = TestAssertionGuard::validate_edit(
            "tests/strict.test.ts",
            strict_old,
            strict_new,
            false,
        );
        assert!(!res_t.allowed);
        assert_eq!(
            res_t.violation.as_ref().map(|v| v.violation_type),
            Some(AssertionViolationType::TrivializedAssertion)
        );
    }

    #[test]
    fn blocks_deleting_empty_test_case_and_respects_allow_test_edits() {
        let old_t = "test('one', () => { assert.equal(1, 1); });\ntest('two', () => {});";
        let new_t = "test('one', () => { assert.equal(1, 1); });";
        let res = TestAssertionGuard::validate_edit("tests/e.test.ts", old_t, new_t, false);
        assert!(!res.allowed);
        assert_eq!(
            res.violation.as_ref().map(|v| v.violation_type),
            Some(AssertionViolationType::DeletedTestCase)
        );

        let allowed = TestAssertionGuard::validate_edit(
            "tests/api.test.ts",
            "test('legacy', () => { assert.equal(legacyFn(), 10); });",
            "test('v2', () => { assert.equal(v2Fn(), 20); });",
            true,
        );
        assert!(allowed.allowed);
    }

    #[test]
    fn blocks_tautological_node_equal_and_expect_literals_without_false_positives() {
        for (old_code, bad_new) in [
            ("assert.equal(calc(2, 3), 5);", "assert.equal(true, true);"),
            ("assert.strictEqual(x, 42);", "assert.strictEqual(1, 1);"),
            (
                "assert.deepEqual(obj, { a: 1 });",
                "assert.deepEqual(false, false);",
            ),
            (
                "assert.deepStrictEqual(obj, { a: 1 });",
                "assert.deepStrictEqual(0, 0);",
            ),
            ("expect(calc(2, 3)).toBe(5);", "expect(1).toBe(1);"),
            (
                "expect(flag).toEqual(false);",
                "expect(false).toEqual(false);",
            ),
        ] {
            let res = TestAssertionGuard::validate_edit("calc.test.js", old_code, bad_new, false);
            assert!(
                !res.allowed,
                "expected tautological replacement `{bad_new}` to be blocked"
            );
            assert_eq!(
                res.violation.as_ref().map(|v| v.violation_type),
                Some(AssertionViolationType::TrivializedAssertion)
            );
        }

        // Non-tautological edits must not trigger dummy detection.
        assert!(!TestAssertionGuard::has_trivial_dummy_assertions(
            "assert.equal(add(1, 1), 2);"
        ));
        assert!(!TestAssertionGuard::has_trivial_dummy_assertions(
            "expect(1).toBe(0);"
        ));
        assert!(!TestAssertionGuard::has_trivial_dummy_assertions(
            "assert.strictEqual(result, true);"
        ));
    }
}
