"""AST-based 9-tier DAG, nested cycle, LoC budget, naming hygiene, and punctuation guards."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REPO_ROOT / "src" / "pack_llama"

MODULE_TIERS: dict[str, int] = {
    "core": 0,
    "ldlq": 1,
    "yaqa": 2,
    "encode": 2,
    "calibration": 3,
    "exl3_adapter": 3,
    "polish": 4,
    "allocate": 5,
    "bench": 5,
    "draft": 6,
    "runner": 7,
    "cli": 8,
    "__init__": 8,
}

MAX_MODULE_LOC = 1200
FORBIDDEN_ROOT_IMPORTS: frozenset[str] = frozenset({"honkquant", "blockquant"})
FORBIDDEN_FILENAME_TOKENS: tuple[str, ...] = (
    "qwen",
    "glimmer",
    "mistral",
    "nemochonk",
    "llama3",
    "stage5",
    "phase4",
    "publish",
    "_helpers",
)


def _top_level_units() -> set[str]:
    units: set[str] = set()
    for path in PACKAGE_ROOT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(PACKAGE_ROOT)
        units.add(rel.stem if len(rel.parts) == 1 else rel.parts[0])
    return units


def _extract_file_imports(path: Path) -> tuple[set[str], set[str], set[str]]:
    """Return (top_level_internal_targets, intra_pkg_rel_targets, root_external_imports)."""
    rel = path.relative_to(PACKAGE_ROOT)
    parts_dir = rel.parts[:-1]
    is_subpkg = bool(parts_dir)
    subpkg = parts_dir[0] if is_subpkg else None
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    top_internal: set[str] = set()
    intra_internal: set[str] = set()
    external_roots: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                root = parts[0]
                external_roots.add(root)
                if root == "pack_llama" and len(parts) >= 2:
                    top_internal.add(parts[1])
                    if (
                        is_subpkg
                        and parts[1] == subpkg
                        and len(parts) >= 3
                        and parts[1 : len(parts_dir) + 1] == list(parts_dir)
                        and len(parts) > len(parts_dir) + 1
                    ):
                        intra_internal.add(parts[len(parts_dir) + 1])
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level == 0 and mod:
                parts = mod.split(".")
                root = parts[0]
                external_roots.add(root)
                if root == "pack_llama" and len(parts) >= 2:
                    top_internal.add(parts[1])
                    if (
                        is_subpkg
                        and parts[1] == subpkg
                        and len(parts) >= 3
                        and parts[1 : len(parts_dir) + 1] == list(parts_dir)
                        and len(parts) > len(parts_dir) + 1
                    ):
                        intra_internal.add(parts[len(parts_dir) + 1])
            elif node.level in (1, 2, 3):
                # Resolve relative import anchor depth from rel.parts[:-1].
                if node.level == 1:
                    if mod:
                        target_parts = [*parts_dir, *mod.split(".")]
                        if target_parts and target_parts[: len(parts_dir)] == list(parts_dir):
                            intra_internal.add(target_parts[len(parts_dir)])
                    elif is_subpkg:
                        for alias in node.names:
                            if alias.name != "*":
                                intra_internal.add(alias.name.split(".")[0])
                else:
                    up = node.level - 1
                    anchor = parts_dir[:-up] if up <= len(parts_dir) else ()
                    if not anchor:
                        if mod:
                            top_internal.add(mod.split(".")[0])
                        else:
                            for alias in node.names:
                                if alias.name != "*":
                                    top_internal.add(alias.name.split(".")[0])
                    elif mod:
                        # Relative jump inside a nested subpackage (e.g. polish/blocks -> polish/*).
                        first = mod.split(".")[0]
                        if anchor[0] == subpkg and len(anchor) == 1:
                            # Cross-sibling import within same top-level subpackage.
                            top_internal.add(subpkg)
                        else:
                            intra_internal.add(first)
    return top_internal, intra_internal, external_roots


def _find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    """Standard 3-color DFS cycle detector returning the cycle path if any exists."""
    state: dict[str, int] = {}
    stack: list[str] = []

    def dfs(u: str) -> list[str] | None:
        state[u] = 1
        stack.append(u)
        for v in sorted(graph.get(u, ())):
            if v == u:
                return [u, u]
            st = state.get(v, 0)
            if st == 1:
                idx = stack.index(v)
                return [*stack[idx:], v]
            if st == 0:
                cyc = dfs(v)
                if cyc is not None:
                    return cyc
        stack.pop()
        state[u] = 2
        return None

    for node in sorted(graph):
        if state.get(node, 0) == 0:
            cyc = dfs(node)
            if cyc is not None:
                return cyc
    return None


def test_pack_llama_zero_forbidden_imports() -> None:
    py_files = sorted(p for p in PACKAGE_ROOT.rglob("*.py") if "__pycache__" not in p.parts)
    assert py_files, f"no python files found under {PACKAGE_ROOT}"
    violations: list[str] = []
    for py_file in py_files:
        _, _, roots = _extract_file_imports(py_file)
        bad = roots & FORBIDDEN_ROOT_IMPORTS
        if bad:
            rel = py_file.relative_to(PACKAGE_ROOT)
            violations.append(f"{rel} imports forbidden modules: {sorted(bad)}")
    assert not violations, "\n".join(violations)


def test_all_top_level_modules_registered_in_tiers() -> None:
    units = _top_level_units()
    missing = sorted(units - set(MODULE_TIERS))
    stale = sorted(set(MODULE_TIERS) - units)
    assert not missing, f"Modules missing from MODULE_TIERS: {missing}"
    assert not stale, f"Stale entries in MODULE_TIERS: {stale}"


def test_pack_llama_strictly_acyclic_tier_dag() -> None:
    py_files = sorted(p for p in PACKAGE_ROOT.rglob("*.py") if "__pycache__" not in p.parts)
    assert py_files, f"no python files found under {PACKAGE_ROOT}"

    pkg_graph: dict[str, set[str]] = {}
    tier_violations: list[str] = []

    for py_file in py_files:
        rel = py_file.relative_to(PACKAGE_ROOT)
        src = rel.stem if len(rel.parts) == 1 else rel.parts[0]
        top_targets, _, _ = _extract_file_imports(py_file)
        known_targets = {t for t in top_targets if t in MODULE_TIERS and t != src}
        pkg_graph.setdefault(src, set()).update(known_targets)

        src_tier = MODULE_TIERS[src]
        for dst in sorted(known_targets):
            dst_tier = MODULE_TIERS[dst]
            if src_tier < dst_tier:
                tier_violations.append(
                    f"{rel} ({src}, Tier {src_tier}) imports {dst} (Tier {dst_tier})"
                )

    assert not tier_violations, "Tier ordering violations:\n" + "\n".join(tier_violations)
    cycle = _find_cycle(pkg_graph)
    assert cycle is None, f"Package circular import cycle detected: {' -> '.join(cycle)}"


def test_subpackages_strictly_acyclic() -> None:
    pkg_dirs = sorted(
        {
            p.parent
            for p in PACKAGE_ROOT.rglob("__init__.py")
            if "__pycache__" not in p.parts and p.parent != PACKAGE_ROOT
        }
    )
    assert pkg_dirs, "expected nested subpackages"
    for pkg_dir in pkg_dirs:
        files = sorted(p for p in pkg_dir.glob("*.py") if p.name != "__init__.py")
        names = {p.stem for p in files}
        graph: dict[str, set[str]] = {}
        for py_file in files:
            _, intra_targets, _ = _extract_file_imports(py_file)
            graph[py_file.stem] = {t for t in intra_targets if t in names and t != py_file.stem}
        cycle = _find_cycle(graph)
        rel_dir = pkg_dir.relative_to(PACKAGE_ROOT)
        assert cycle is None, f"Intra-package cycle in {rel_dir}: {' -> '.join(cycle)}"


def test_source_file_loc_budget() -> None:
    oversized: list[str] = []
    for py_file in sorted(PACKAGE_ROOT.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        loc = len(py_file.read_text(encoding="utf-8").splitlines())
        if loc > MAX_MODULE_LOC:
            rel = py_file.relative_to(PACKAGE_ROOT)
            oversized.append(f"{rel}: {loc} lines > {MAX_MODULE_LOC}")
    assert not oversized, "Source files exceed LoC budget:\n" + "\n".join(oversized)


def test_source_filenames_model_and_phase_agnostic() -> None:
    bad: list[str] = []
    for py_file in sorted(PACKAGE_ROOT.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        low = py_file.name.lower()
        hits = [tok for tok in FORBIDDEN_FILENAME_TOKENS if tok in low]
        if hits:
            rel = py_file.relative_to(PACKAGE_ROOT)
            bad.append(f"{rel}: forbidden token(s) {hits}")
    assert not bad, "Forbidden source filenames:\n" + "\n".join(bad)


def test_repo_zero_em_and_en_dashes() -> None:
    scan_paths: list[Path] = [REPO_ROOT / "README.md"]
    for sub in ("src", "tests", "docs", "configs", "bench"):
        root = REPO_ROOT / sub
        if root.is_dir():
            for ext in ("*.py", "*.md", "*.yaml", "*.yml"):
                scan_paths.extend(p for p in root.rglob(ext) if "__pycache__" not in p.parts)
    hits: list[str] = []
    for path in sorted(set(scan_paths)):
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if "\u2014" in line or "\u2013" in line:
                hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}")
    assert not hits, "Found em/en dash characters:\n" + "\n".join(hits)
