"""AST-based acyclic tier DAG checker (package + intra-package) and forbidden-import guard."""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "pack_llama"

MODULE_TIERS: dict[str, int] = {
    # Tier 0: leaf specs, primitives, standalone helpers
    "specs": 0,
    "cuda_patch": 0,
    "calibrate": 0,
    "cal_prompts": 0,
    "cal_pools": 0,
    "decontam": 0,
    "config": 0,
    "sym_ops": 0,
    "hooks": 0,
    "draft_opt": 0,
    "fast_2sided": 0,
    "mistral_convert": 0,
    "moe_batch": 0,
    # Tier 1: traits, host probing, hessian math, standalone converters/drafter opts
    "traits": 1,
    "pool": 1,
    "hessian": 1,
    "fast_convert": 1,
    "yaqa_fast": 1,
    "mtp_opt": 1,
    # Tier 2: binary contract and quantization hooks
    "contract": 2,
    "encode": 2,
    "cal_probe": 2,
    # Tier 3: geometry and polish
    "geometry": 3,
    "polish": 3,
    # Tier 4: bit allocation, EPTP, verification
    "allocate": 4,
    "eptp": 4,
    "verify": 4,
    "bench": 4,
    # Tier 5: drafter pipeline and publishing
    "draft": 5,
    "publish": 5,
    # Tier 6: orchestrator
    "runner": 6,
    # Tier 7: CLI and package entry
    "cli": 7,
    "__init__": 7,
}

FORBIDDEN_ROOT_IMPORTS: frozenset[str] = frozenset({"honkquant", "blockquant"})


def _top_level_units() -> set[str]:
    units: set[str] = set()
    for path in PACKAGE_ROOT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(PACKAGE_ROOT)
        units.add(rel.stem if len(rel.parts) == 1 else rel.parts[0])
    return units


def _extract_file_imports(path: Path) -> tuple[set[str], set[str], set[str]]:
    """Return (top_level_internal_targets, intra_package_targets, root_external_imports)."""
    rel = path.relative_to(PACKAGE_ROOT)
    is_subpkg = len(rel.parts) > 1
    subpkg = rel.parts[0] if is_subpkg else None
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
                    if is_subpkg and parts[1] == subpkg and len(parts) >= 3:
                        intra_internal.add(parts[2])
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level == 0 and mod:
                parts = mod.split(".")
                root = parts[0]
                external_roots.add(root)
                if root == "pack_llama" and len(parts) >= 2:
                    top_internal.add(parts[1])
                    if is_subpkg and parts[1] == subpkg and len(parts) >= 3:
                        intra_internal.add(parts[2])
            elif node.level == 1:
                if is_subpkg:
                    if mod:
                        intra_internal.add(mod.split(".")[0])
                    else:
                        for alias in node.names:
                            if alias.name != "*":
                                intra_internal.add(alias.name.split(".")[0])
                elif mod:
                    top_internal.add(mod.split(".")[0])
                else:
                    for alias in node.names:
                        if alias.name != "*":
                            top_internal.add(alias.name.split(".")[0])
            elif node.level == 2 and is_subpkg:
                if mod:
                    top_internal.add(mod.split(".")[0])
                else:
                    for alias in node.names:
                        if alias.name != "*":
                            top_internal.add(alias.name.split(".")[0])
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
    subpkgs = sorted(
        d
        for d in PACKAGE_ROOT.iterdir()
        if d.is_dir() and d.name != "__pycache__" and (d / "__init__.py").is_file()
    )
    assert subpkgs, "expected at least one subpackage"
    for pkg_dir in subpkgs:
        files = sorted(p for p in pkg_dir.glob("*.py") if p.name != "__init__.py")
        names = {p.stem for p in files}
        graph: dict[str, set[str]] = {}
        for py_file in files:
            _, intra_targets, _ = _extract_file_imports(py_file)
            graph[py_file.stem] = {t for t in intra_targets if t in names and t != py_file.stem}
        cycle = _find_cycle(graph)
        assert cycle is None, f"Intra-package cycle in {pkg_dir.name}: {' -> '.join(cycle)}"
