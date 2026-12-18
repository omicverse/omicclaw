"""What the agent can actually call, counted rather than claimed.

The registry is populated by ``@register_function`` decorators as modules
import, so the only honest way to report its size is to ask the installed
package. Two ways to ask, and they disagree:

* ``grep -c '@register_function'`` over the source — **high**, because the
  codebase documents its own decorator. On omicverse 2.5.0 that is 1,370
  against 1,344 real registrations: 26 mentions inside docstrings and
  comments, five of them in ``_registry.py`` alone.
* walking the AST — the number below.

Anything published about the size of this surface should come from here, with
the omicverse version beside it, because the counts move between releases:
the figures that appeared in print (231 objects / 694 methods / 788 entries)
match no current release.
"""

from __future__ import annotations

import ast
import pathlib
from collections import Counter
from typing import Any


def _omicverse_root() -> pathlib.Path:
    import omicverse

    return pathlib.Path(omicverse.__file__).parent


def _scan(root: pathlib.Path) -> dict:
    cats: Counter = Counter()
    pairs: set = set()
    aliases = 0
    decorators = 0
    unparsed = 0

    for path in root.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text(errors="replace"))
        except Exception:                              # noqa: BLE001
            unparsed += 1
            continue
        for node in ast.walk(tree):
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                name = getattr(target, "id", None) or getattr(target, "attr", None)
                if name != "register_function":
                    continue
                decorators += 1
                kw = {
                    k.arg: k.value
                    for k in (dec.keywords if isinstance(dec, ast.Call) else [])
                }
                cat = kw.get("category")
                cat = cat.value if isinstance(cat, ast.Constant) else "?"
                cats[cat] += 1
                pairs.add((cat, node.name))
                al = kw.get("aliases")
                if isinstance(al, ast.List):
                    aliases += len(al.elts)

    return {
        "decorators": decorators,
        "resolvable": len(pairs),
        "duplicate_registrations": decorators - len(pairs),
        "categories": len(cats),
        "aliases": aliases,
        "files_unparsed": unparsed,
        "by_category": dict(cats.most_common()),
    }


def capability_summary() -> dict:
    """Counts, with the version they belong to.

    ``decorators`` is registration calls; ``resolvable`` is distinct
    (category, name) pairs, which is what a lookup can return; the difference
    is collisions, where two functions share a name within one category and
    only one of them is reachable. ``aliases`` is search strings, several per
    registration — a number that grows when a synonym is added and no
    capability is.
    """
    import omicverse

    out = _scan(_omicverse_root())
    out["omicverse_version"] = getattr(omicverse, "__version__", "unknown")
    return out


def available_capabilities(category: str | None = None) -> list:
    """Every registered entry point, optionally filtered by category."""
    root = _omicverse_root()
    found: list[dict[str, Any]] = []
    for path in root.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text(errors="replace"))
        except Exception:                              # noqa: BLE001
            continue
        for node in ast.walk(tree):
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                if (getattr(target, "id", None) or getattr(target, "attr", None)) \
                        != "register_function":
                    continue
                kw = {
                    k.arg: k.value
                    for k in (dec.keywords if isinstance(dec, ast.Call) else [])
                }
                cat = kw.get("category")
                cat = cat.value if isinstance(cat, ast.Constant) else "?"
                if category and cat != category:
                    continue
                al = kw.get("aliases")
                found.append({
                    "category": cat,
                    "name": node.name,
                    "module": str(path.relative_to(root.parent)),
                    "aliases": [
                        e.value for e in al.elts
                        if isinstance(e, ast.Constant)
                    ] if isinstance(al, ast.List) else [],
                })
    return sorted(found, key=lambda d: (d["category"], d["name"]))
