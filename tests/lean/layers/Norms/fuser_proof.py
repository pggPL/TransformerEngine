# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Lower the fuser guards, pass selection, return ranges and saved tensor slices."""

import ast
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import F, ROOT, discard
from layers.Norms.extract import load_norm
from layers.Norms.fuser import Value


def plan_gate(env, bits):
    backward, bad_kw, extras, frozen, child_ok, tail_ok = bits
    mode = "backward" if backward else "forward"

    def op(ok):
        return NS(compile_unsupported_reason=lambda m: None if m == mode and ok else "unsupported")

    basic = NS(num_extra_inputs=int(extras), num_extra_outputs=0)
    chosen = [(op(child_ok), [0] if frozen else [0, 1]), (op(tail_ok), [1, 2] if frozen else [2])]
    other = [(op(False), [2])]
    fuser = NS(
        _basic_ops=[basic] * 3,
        first_op_requiring_backward=1,
        _forward_ops=other if backward else chosen,
        _backward_ops=chosen if backward else other,
    )
    kwargs = [{"kw": 1 if bad_kw else Value((2,), F, "x")}, {}, {}]
    return env["OperationFuser"]._custom_ops_unsupported_reason(fuser, kwargs, mode) is None


def tree(keys, run, bits=()):
    if len(bits) == len(keys):
        return str(run(bits)).lower()
    no, yes = (tree(keys, run, (*bits, bit)) for bit in (False, True))
    return no if no == yes else f"(if {keys[len(bits)]} then {yes} else {no})"


def gate(env, bits, mode, extra_input):
    compiling, registered, kw, extras, opaque, child = bits
    env["torch"].compiler.is_compiling = lambda: compiling
    env["warn_compile_eager_fallback"] = discard
    env["is_cpu_offload_enabled"] = lambda: not child
    env["is_value_opaque_quantizer"] = lambda _: opaque
    op = env["LayerNorm"]((5,), dtype=F)
    fuser = env["OperationFuser"]([op])
    fuser._forward_ops = fuser._backward_ops = [(op, [0])]
    op.compile_ops = tuple(
        object() if (registered == (m == mode)) else None for m in ("forward", "backward")
    )
    op.num_quantizers = lambda _: 1
    op.get_quantizer = lambda *_: object()
    op.num_extra_inputs = int(extras and extra_input)
    op.num_extra_outputs = int(extras and not extra_input)
    return fuser._use_custom_ops([{"kw": 1} if kw else {}], mode)


def select(env, custom, train, missing):
    saved = []

    def fwd(which):
        return lambda arg: (which, [()], (which,))

    def bwd(which):
        return lambda arg: (None if missing else which, [(which,)], [()])

    op = NS(
        pack_forward_args=discard,
        pack_backward_args=discard,
        forward_setup_context=lambda ctx, args, aux: saved.extend(aux),
        compile_ops=(fwd("compiled"), bwd("compiled")),
        forward_compute=fwd("eager"),
        backward_compute=bwd("eager"),
    )
    cls = env["FusibleOperation"]
    ctx = [NS(requires_grad=train)]
    out, _ = cls.fuser_forward(
        op,
        ctx,
        "x",
        basic_op_extra_inputs=[()],
        prev_op_grad_output_quantizer=None,
        next_op_input_quantizer=None,
        basic_op_kwargs=[{}],
        use_custom_ops=custom,
    )
    grad, [(param,)], _ = cls.fuser_backward(
        op, ctx, "g", basic_op_grad_extra_outputs=[()], use_custom_ops=custom
    )
    assert out == param and saved == ([out] if train else [])
    return out, "d" if grad == param else grad


def method(file, owner, name):
    source = ast.parse((ROOT / file).read_text())
    cls = next(x for x in source.body if isinstance(x, ast.ClassDef) and x.name == owner)
    return next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == name)


def loop_body(fn, iterable):
    [loop] = [n for n in ast.walk(fn) if isinstance(n, ast.For) and ast.unparse(n.iter) == iterable]
    return compile(ast.Module(loop.body, []), fn.name, "exec")


class Cursor(str):
    def __add__(self, value):
        return Cursor(f"({self} + {value})")


class Flat:
    cursor = Cursor("start")

    def extend(self, chunk):
        self.cursor += chunk

    def __getitem__(self, key):
        assert key.step is None
        return key.start, key.stop


def ranges():
    plan = method("dynamo/custom_op.py", "_OutputPlan", "parse")
    scope = dict(cursor=Cursor("start"), spec="width", user_ranges=[], _spec_slot_count=lambda x: x)
    exec(loop_body(plan, "user_specs"), scope)
    [(start, stop)] = scope["user_ranges"]

    op = "_OperationFuserAutogradFunction"
    fwd = method("ops/fuser.py", op, "forward")
    bwd = method("ops/fuser.py", op, "backward")
    ctx, flat = NS(to_save="width"), Flat()
    exec(loop_body(fwd, "basic_op_ctxs"), dict(ctx=ctx, to_save=flat, len=lambda x: x.cursor))
    exec(loop_body(bwd, "basic_op_ctxs"), dict(ctx=ctx, saved_tensors=flat))
    assert ctx.saved_tensors == (start, stop) and flat.cursor == scope["cursor"]
    assert ctx.to_save is None and ctx._saved_tensors_range is None

    assemble = method("dynamo/custom_op.py", "_OutputPlan", "_assemble")
    [slice_node] = [
        n
        for n in ast.walk(assemble)
        if isinstance(n, ast.Subscript) and ast.unparse(n.value) == "flat"
    ]
    span = eval(
        compile(ast.Expression(slice_node), "assemble", "eval"),
        dict(flat=flat, start=start, stop=stop),
    )
    assert span == (start, stop)
    return f"({start}, {stop}) :: ranges {scope['cursor']} rest"


HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace TEFuser
"""


def main():
    env = load_norm("LayerNorm", "layer_norm")
    keys = "compiling registered badKw extras opaqueOK childOK".split()

    def active(bits):
        answers = {
            gate(env, bits, mode, side)
            for mode, side in product(("forward", "backward"), (True, False))
        }
        assert len(answers) == 1
        return answers.pop()

    plan_keys = "backward badKw extras frozen childOK tailOK".split()

    observed = {}
    grad = {}
    for custom, train, missing in product((False, True), repeat=3):
        value, dx = select(env, custom, train, missing)
        assert observed.setdefault(custom, value) == value
        assert grad.setdefault(missing, dx) == dx

    code = (
        HEADER
        + f"""
def useCustom ({" ".join(keys)} : Bool) : Bool :=
  {tree(keys, active)}

def checkGroup ({" ".join(plan_keys)} : Bool) : Bool :=
  {tree(plan_keys, lambda bits: plan_gate(env, bits))}

def run {{T : Type}} (custom : Bool) (eager compiled : T) : T :=
  if custom then {observed[True]} else {observed[False]}

def dx {{T : Type}} (g : T) : Option T → T
  | none => {grad[True]}
  | some d => {grad[False]}

def ranges : Nat → List Nat → List (Nat × Nat)
  | _, [] => []
  | start, width :: rest => {ranges()}

end TEFuser
"""
    )
    Path("ExtractedFuser.lean").write_text(code)


if __name__ == "__main__":
    main()
