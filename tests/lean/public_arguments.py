# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Compare the reviewed argument inventory with public Python signatures."""

import ast
import re
from pathlib import Path

from abstract import ROOT

DOCUMENT = Path(__file__).with_name("layers") / "ARGUMENTS.md"


def signature(method):
    args = method.args
    for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
        if arg:
            arg.annotation = None
    text = ast.unparse(args)
    return re.sub(r"^(self|cls|ctx)(, |$)", "", text)


def inventory(modules, ops):
    owners = {}
    files = [ROOT / "transformer.py", ROOT / "ops/op.py", ROOT / "ops/linear.py"]
    files.append(ROOT / "ops/sequential.py")
    for folder in ("module", "attention", "ops/basic"):
        files.extend((ROOT / folder).rglob("*.py"))
    for path in files:
        prefix = "ops." if (ROOT / "ops") in path.parents else ""
        for cls in ast.parse(path.read_text()).body:
            if isinstance(cls, ast.ClassDef):
                owners[prefix + cls.name] = cls

    def lookup(name, method):
        cls = owners[name]
        for item in cls.body:
            if isinstance(item, ast.FunctionDef) and item.name == method:
                return name, item
        base = ast.unparse(cls.bases[0])
        if base in {"_LayerNormOp", "_RMSNormOp"}:
            base = base[1:-2]
        return lookup("ops." + base, method)

    calls = {}
    inherited = {}
    for prefix, mapping in (("", modules), ("ops.", ops)):
        for names in mapping.values():
            for name in names.split():
                methods = ("__init__", "forward")
                if name == "FusedMLAQUpProjFunction":
                    methods = ("forward", "backward")
                elif name == "FusedMLAQUpProjRopeQuant":
                    methods = ("run", "backward_linear", "wrap_mxfp8")
                for method in methods:
                    owner, node = lookup(prefix + name, method)
                    key = owner if method == "__init__" else owner + "." + method
                    calls[key] = signature(node)
                    if prefix + name != owner:
                        inherited.setdefault(key, []).append(prefix + name)
    return calls, inherited


def check_arguments(modules, ops):
    actual, inherited = inventory({"Linear": "Linear", **modules}, ops)
    reviewed = {}
    document = DOCUMENT.read_text()
    rows = re.findall(r"^\| `([\w.]+)` \| `(.+)` \|$", document, re.M)
    for key, args in rows:
        if key in reviewed:
            raise ValueError(f"Duplicate argument classification for {key}")
        parts = [] if args == "()" else args.split(", ")
        if any(p not in ("*", "/") and not p.startswith(("+", "!", "?")) for p in parts):
            raise ValueError(f"Classify each argument of {key} with +, ! or ?")
        reviewed[key] = ", ".join(p if p in ("*", "/") else p[1:] for p in parts)
    for key in sorted(actual.keys() | reviewed.keys()):
        if actual.get(key) != reviewed.get(key):
            raise ValueError(
                f"Classify arguments in {DOCUMENT.name} for {key}\n"
                f"reviewed: {reviewed.get(key)}\ncurrent:  {actual.get(key)}"
            )
    expected = {f"- `{key}` " + " ".join(sorted(users)) for key, users in inherited.items()}
    listed = set(document.split("## Inherited methods\n\n")[1].strip().splitlines())
    if expected != listed:
        raise ValueError(f"Review inherited signatures in {DOCUMENT.name}: {expected ^ listed}")
    print(f"Checked {len(actual)} public signatures", flush=True)


if __name__ == "__main__":
    from layer_suites import MODULES, OPS, check_coverage

    check_coverage()
    check_arguments(MODULES, OPS)
