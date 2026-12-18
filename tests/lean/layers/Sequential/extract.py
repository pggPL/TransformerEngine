# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Lower the two Sequential loops by executing one iteration on symbolic lists."""

import ast
from itertools import product
from pathlib import Path

from abstract import ROOT


def body_of(cls, method):
    fn = next(node for node in cls.body if getattr(node, "name", None) == method)
    assert ast.get_docstring(fn) is not None
    return fn.body[1:]


def iteration(cls, method, skeleton):
    body = body_of(cls, method)
    loop = next(node for node in body if isinstance(node, ast.For))
    code = compile(ast.Module(loop.body, []), "sequential.py", "exec")
    loop.body = [ast.Pass()]
    assert ast.dump(ast.Module(body, [])) == ast.dump(ast.parse(skeleton))
    return code


class Basic(str):
    pass


class Groups:
    def __init__(self, last):
        self.last = last
        self.rest = "[]" if last is None else "rest"

    def __bool__(self):
        return self.last is not None

    def __getitem__(self, key):
        assert key == -1 and self.last is not None
        return self.last

    def append(self, item):
        self.rest = self.term()
        self.last = item

    def term(self):
        if self.last is None:
            return self.rest
        if isinstance(self.last, list):
            items = "[]"
            for op in reversed(self.last):
                items = f"(ops ++ {items})" if op is Ellipsis else f"({op} :: {items})"
            value = f".inl {items}"
        else:
            value = f".inr {self.last}"
        return f"{value} :: {self.rest}"


class Inputs:
    def __init__(self, term="s.inputs"):
        self.term = term

    def __getitem__(self, key):
        assert key.step is None and (key.start is None) != (key.stop is None)
        op, count = ("take", key.stop) if key.start is None else ("drop", key.start)
        return Inputs(f"({self.term}.{op} {count})")

    def __radd__(self, xs):
        (x,) = xs
        return x, self.term


class Result(tuple):
    def __getitem__(self, key):
        if key == 0:
            return "r.1"
        assert key == slice(1, None)
        return "r.2"


class Fuser:
    num_extra_inputs = "(p.arity ops)"

    def __init__(self, extra):
        self.extra = extra

    def __call__(self, x, inputs, *, basic_op_kwargs):
        assert basic_op_kwargs is None
        self.call = f"p.fused ops {x} {inputs}"
        return Result() if self.extra else "r.1"


class Outputs:
    term = "s.outputs"

    def extend(self, extra):
        self.term = f"({self.term} ++ {extra})"


def forward(code, group):
    scope = dict(
        OperationFuser=Fuser,
        group_idx=0,
        module_group=group,
        group_op_kwargs=[None],
        x="s.x",
        extra_inputs=Inputs(),
        extra_outputs=Outputs(),
    )
    exec(code, scope)
    return f"⟨{scope['x']}, {scope['extra_inputs'].term}, {scope['extra_outputs'].term}⟩"


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    source = ast.parse((ROOT / "ops/sequential.py").read_text())
    cls = next(
        node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "Sequential"
    )
    default_kwargs = ast.parse(
        """
group_kwargs: list[Optional[list[dict[str, Any]]]] = [None] * len(self._module_groups)
if not op_kwargs:
    return group_kwargs
"""
    )
    assert ast.dump(ast.Module(body_of(cls, "_resolve_op_kwargs")[:2], [])) == ast.dump(
        default_kwargs
    )
    push = iteration(
        cls,
        "_make_module_groups",
        """
groups = []
for module in modules:
    pass
for idx, group in enumerate(groups):
    if isinstance(group, list):
        groups[idx] = OperationFuser(group)
return groups
""",
    )
    step = iteration(
        cls,
        "forward",
        """
if self._module_groups is None:
    self._module_groups = self._make_module_groups(self._modules.values())
group_op_kwargs = self._resolve_op_kwargs(op_kwargs)
x = input
extra_outputs: list[torch.Tensor] = []
for group_idx, module_group in enumerate(self._module_groups):
    pass
if extra_outputs:
    return (x,) + tuple(extra_outputs)
return x
""",
    )
    lean = [
        "import SequentialSpec\n\nnamespace TESequential\nvariable {A B T : Type}\n",
        "def pyPush : List (Group A B) → Op A B → List (Group A B)",
    ]
    ends = {"[]": lambda: None, ".inl ops :: rest": lambda: [...], ".inr b :: rest": lambda: "b"}
    items = {".inl a": Basic("a"), ".inr m": "m"}
    for last, item in product(ends, items):
        groups = Groups(ends[last]())
        exec(push, dict(groups=groups, module=items[item], FusibleOperation=Basic))
        lean.append(f"  | {last}, {item} => {groups.term()}")
    plain = forward(step, lambda x: f"(p.plain b {x})")
    single, multi = Fuser(False), Fuser(True)
    x, xy = forward(step, single), forward(step, multi)
    assert single.call == multi.call
    lean.extend(
        [
            "\ndef pyGroups (ops : List (Op A B)) := (ops.foldl pyPush []).reverse",
            "\ndef pyStep (p : Children A B T) (s : State T) : Group A B → State T",
            f"  | .inr b => {plain}",
            "  | .inl ops =>",
            f"    let r := {single.call}",
            "    match r.2 with",
            f"    | [] => {x}",
            f"    | _ :: _ => {xy}",
            "\ndef pyForward (p : Children A B T) (ops : List (Op A B)) (s : State T) :=",
            "  (pyGroups ops).foldl (pyStep p) s",
            "\nend TESequential\n",
        ]
    )
    Path("ExtractedSequential.lean").write_text("\n".join(lean))
    print("Sequential: six grouping transitions, three forward transitions")


if __name__ == "__main__":
    emit()
