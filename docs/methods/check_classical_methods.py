#!/usr/bin/env python3
"""CI linter for Classical & Frequentist Methods documentation (`jasp-stats` & NEO Python modules).

Enforces:
1. GitHub Flavored Markdown + MathJax safety rules (matching `jaspBayesCore/docs/methods/check_method_tags.py`):
   - No banned `\\operatorname` macro (use `\\mathrm{...}`)
   - No raw `$$` display math outside code blocks (use fenced ```math blocks)
   - No unescaped `_` inside `\\text{...}` / `\\texttt{...}` / `\\textrm{...}` in math blocks or inline math
   - No hyphen attached directly to an inline `$` delimiter (e.g. `noncentral-$t$`, `$t$-test`)
   - No GFM-unsafe backslash-punctuation or `*` inside inline `$...$`
   - No raw `|` inside inline `$...$` in Markdown table rows (use `\\mid`)
2. Terminology hygiene:
   - Rejects `"Classic R"`, `"Classic JASP"`, and standalone `"JMP"` in all methods docs
     (always name exact R packages and JASP R modules).
   - Rejects Rust `@method:` anchors inside `jasp-stats/docs/methods/*.md`.
3. Optional `--check-coverage`:
   - Imports every non-demo module in `python/modules/` (excluding `jasp-data-demo` and
     `jasp-types-showcase`) and checks that every registered analysis ID in `MODULE.analyses`
     appears in backticks (`` `<analysis_id>` ``) inside at least one `docs/methods/*.md`
     file in that module.
"""

from __future__ import annotations

import argparse
import importlib
import pathlib
import re
import sys

DOCS_DIR = pathlib.Path(__file__).resolve().parent
PKG_ROOT = DOCS_DIR.parents[1]
PYTHON_DIR = PKG_ROOT.parents[1]
MODULES_DIR = PYTHON_DIR / "modules"

EXCLUDED_COVERAGE_MODULES = frozenset({"jasp-data-demo", "jasp-types-showcase"})

FENCE_RE = re.compile(r"^[ \t]*```[^\n]*\n.*?^[ \t]*```[ \t]*$", re.MULTILINE | re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
INLINE_MATH_RE = re.compile(r"(?<!\\)\$(?!\s)([^\$\n]+?)(?<!\s)\$")
HYPHEN_OPEN_RE = re.compile(r"[A-Za-z0-9)-\]]-\$")
HYPHEN_CLOSE_RE = re.compile(r"(?<!\\)\$(?!\s)[^\$\n]+?(?<!\s)\$-[A-Za-z]")
BANNED_TERM_RE = re.compile(r"\bClassic\s+R\b|\bClassic\s+JASP\b|\bJMP\b", re.IGNORECASE)
BANNED_JMP_RE = re.compile(r"\bJMP\b")
CLASSICAL_METHOD_TAG_RE = re.compile(r"@method:")


def _display_path(md_file: pathlib.Path) -> str:
    try:
        return str(md_file.resolve().relative_to(PYTHON_DIR))
    except ValueError:
        return str(md_file)


def lint_doc_file(md_file: pathlib.Path, *, forbid_method_tags: bool = False) -> int:
    """Lint a single Methods Markdown file for GFM/MathJax safety and terminology rules."""
    errors = 0
    raw = md_file.read_text(encoding="utf-8")
    rel = _display_path(md_file)

    if re.search(r"\\operatorname\b", raw):
        print(f"ERROR: banned GitHub MathJax macro \\operatorname in {rel} (use \\mathrm{{...}})", file=sys.stderr)
        errors += 1

    stripped = INLINE_CODE_RE.sub("", FENCE_RE.sub("", raw))
    if "$$" in stripped:
        print(f"ERROR: raw $$ display math in {rel} (use fenced ```math blocks for GitHub safety)", file=sys.stderr)
        errors += 1

    for m in re.finditer(r"```math\n(.*?)```", raw, re.DOTALL):
        for tm in re.finditer(r"\\(?:text|texttt|textrm)\{([^}]*)\}", m.group(1)):
            if re.search(r"(?<!\\)_", tm.group(1)):
                print(
                    f"ERROR: unescaped '_' inside text macro in math block of {rel}: {tm.group(0)}",
                    file=sys.stderr,
                )
                errors += 1

    for ln_no, line in enumerate(stripped.splitlines(), 1):
        if HYPHEN_OPEN_RE.search(line) or HYPHEN_CLOSE_RE.search(line):
            print(f"ERROR: hyphen attached to inline $ in {rel}:{ln_no} -> {line.strip()[:100]}", file=sys.stderr)
            errors += 1
        is_table = line.strip().startswith("|")
        for m in INLINE_MATH_RE.finditer(line):
            body = m.group(1)
            if re.search(r"\\[^A-Za-z\s]|\*", body):
                print(
                    f"ERROR: GFM-unsafe backslash-punctuation or '*' in inline math at {rel}:{ln_no} -> ${body}$",
                    file=sys.stderr,
                )
                errors += 1
            for tm in re.finditer(r"\\(?:text|texttt|textrm)\{([^}]*)\}", body):
                if "_" in tm.group(1):
                    print(
                        f"ERROR: '_' inside text macro in inline math at {rel}:{ln_no} -> {tm.group(0)}",
                        file=sys.stderr,
                    )
                    errors += 1
            if is_table and re.search(r"(?<!\\)\|", body):
                print(f"ERROR: raw '|' in table inline math at {rel}:{ln_no} (use \\mid)", file=sys.stderr)
                errors += 1

    for ln_no, line in enumerate(raw.splitlines(), 1):
        for bm in BANNED_TERM_RE.finditer(line):
            tok = bm.group(0)
            if tok.upper() == "JMP" and not BANNED_JMP_RE.search(tok):
                continue
            print(
                f"ERROR: banned legacy terminology {tok!r} in {rel}:{ln_no} "
                "(name exact R packages / JASP R modules instead)",
                file=sys.stderr,
            )
            errors += 1
        if forbid_method_tags and CLASSICAL_METHOD_TAG_RE.search(line):
            print(
                f"ERROR: Rust '@method:' anchor syntax is forbidden in classical doc {rel}:{ln_no}",
                file=sys.stderr,
            )
            errors += 1

    return errors


def discover_docs(*, stats_only: bool = False) -> list[tuple[pathlib.Path, bool]]:
    """Return list of `(path, forbid_method_tags)` pairs to lint."""
    docs: list[tuple[pathlib.Path, bool]] = [
        (p, True) for p in sorted(DOCS_DIR.glob("*.md"))
    ]
    if not stats_only and MODULES_DIR.exists():
        for p in sorted(MODULES_DIR.glob("jasp-*/docs/methods/*.md")):
            docs.append((p, False))
    return docs


def check_module_coverage() -> tuple[int, int, int]:
    """Verify every registered analysis ID in `MODULE.analyses` appears in backticks in module docs.

    Returns `(errors, checked_modules, total_analyses)`.
    """
    errors = 0
    checked_modules = 0
    total_analyses = 0

    if not MODULES_DIR.exists():
        print(f"ERROR: modules directory not found: {MODULES_DIR}", file=sys.stderr)
        return 1, 0, 0

    for mod_dir in sorted(MODULES_DIR.glob("jasp-*")):
        if not mod_dir.is_dir() or mod_dir.name in EXCLUDED_COVERAGE_MODULES:
            continue
        pkg_name = mod_dir.name.replace("-", "_")
        src_dir = mod_dir / "src"
        if src_dir.exists() and str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        try:
            mod = importlib.import_module(pkg_name)
        except Exception as exc:
            print(f"ERROR: could not import module {pkg_name} ({mod_dir.name}): {exc}", file=sys.stderr)
            errors += 1
            continue

        module_obj = getattr(mod, "MODULE", None)
        if module_obj is None or not hasattr(module_obj, "analyses"):
            print(f"ERROR: {pkg_name} does not expose MODULE.analyses", file=sys.stderr)
            errors += 1
            continue

        checked_modules += 1
        analyses = sorted(str(k) for k in module_obj.analyses.keys())
        total_analyses += len(analyses)

        methods_dir = mod_dir / "docs" / "methods"
        md_files = sorted(methods_dir.glob("*.md")) if methods_dir.exists() else []
        if not md_files:
            print(
                f"ERROR: {mod_dir.name} has no docs/methods/*.md files "
                f"(missing coverage for {len(analyses)} analyses: {', '.join(analyses[:5])})",
                file=sys.stderr,
            )
            errors += len(analyses)
            continue

        combined_text = "\n".join(p.read_text(encoding="utf-8") for p in md_files)
        missing = [aid for aid in analyses if f"`{aid}`" not in combined_text]
        if missing:
            print(
                f"ERROR: {mod_dir.name} missing backtick-referenced analyses in docs/methods/*.md: "
                f"{', '.join(missing)}",
                file=sys.stderr,
            )
            errors += len(missing)
        else:
            print(f"  OK  {mod_dir.name:<30} ({len(analyses):>2} analyses covered across {len(md_files)} doc(s))")

    return errors, checked_modules, total_analyses


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Lint Classical & Frequentist Methods docs and optionally check MODULE.analyses coverage."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=pathlib.Path,
        help="Optional explicit Markdown file(s) to lint instead of auto-discovery.",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Lint only python/packages/jasp-stats/docs/methods/*.md.",
    )
    parser.add_argument(
        "--check-coverage",
        action="store_true",
        help="Import all non-demo modules in python/modules/ and verify every MODULE.analyses ID is documented.",
    )
    args = parser.parse_args(argv)

    if args.paths:
        targets: list[tuple[pathlib.Path, bool]] = []
        for p in args.paths:
            resolved = p.resolve()
            is_stats_doc = resolved.parent == DOCS_DIR
            targets.append((resolved, is_stats_doc))
    else:
        targets = discover_docs(stats_only=args.stats_only)

    errors = 0
    for md_file, forbid_tags in targets:
        errors += lint_doc_file(md_file, forbid_method_tags=forbid_tags)

    cov_summary = ""
    if args.check_coverage:
        cov_err, n_mods, n_analyses = check_module_coverage()
        errors += cov_err
        cov_summary = f"; coverage verified across {n_mods} module(s) / {n_analyses} analysis ID(s)"

    if errors:
        print(f"\nFAILED: {errors} error(s) detected across {len(targets)} doc(s){cov_summary}.", file=sys.stderr)
        return 1

    print(f"PASSED: {len(targets)} Methods doc(s) verified with 0 errors{cov_summary}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
