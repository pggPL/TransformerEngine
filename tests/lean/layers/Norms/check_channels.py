# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract a channel gradient update and the merge with a public cotangent."""

import ast
from itertools import product
from pathlib import Path

from abstract import F, discard, load
from layers.Norms.fuser import context, setup
from layers.Norms.fuser_proof import method
from layers.Norms.fuser_proof_ops import Plain


class Term(Plain):
    def __init__(self, value):
        super().__init__((8,), F, token=value)

    def is_floating_point(self):
        return True

    def __add__(self, other):
        return Term(f"({self.term} + {other.term})")


def loops():
    body = method("ops/fuser.py", "_OperationFuserAutogradFunction", "backward")

    def loop(source):
        [node] = [
            n for n in ast.walk(body) if isinstance(n, ast.For) and ast.unparse(n.iter) == source
        ]
        return compile(ast.Module([node], []), "backward", "exec")

    loop("reversed(backward_ops)")
    return loop("enumerate(dxs)"), loop("enumerate(basic_op_extra_output_channels[idx])")


def equations(name, loop):
    lines = [f"def {name} {{T : Type}} [Add T] : Bool → Option T → Option T → Option T"]
    for enabled, a, b in product((False, True), repeat=3):
        old = Term("a") if a else None
        new = Term("b") if b else None
        args = dict(basic_op_extra_output_channels=[["c"]], idx=0)
        if name == "collect":
            slots = {} if old is None else {"c": old}
            exec(
                loop,
                dict(
                    args,
                    channel_grads=slots,
                    dxs=[new],
                    basic_op_idxs=[1] if enabled else [0, 1],
                    basic_op_extra_input_sources=[[(0, 0)]],
                ),
            )
            result = slots.get("c")
        else:
            outputs = [[old]]
            exec(
                loop,
                dict(
                    args,
                    basic_op_grad_extra_outputs=outputs,
                    basic_op_extra_output_consumers=[[[1] if enabled else []]],
                    channel_grads={"c": new},
                ),
            )
            result = outputs[0][0]
        pattern = (
            f"{str(enabled).lower()}, {'some a' if a else 'none'}, {'some b' if b else 'none'}"
        )
        expr = "none" if result is None else "some " + result.term
        for var in ("a", "b"):
            if var not in expr:
                pattern = pattern.replace("some " + var, "some _")
        lines.append(f"  | {pattern} => {expr}")
    return "\n".join(lines)


def check():
    env = setup()
    env["warn_compile_eager_fallback"] = discard
    load(env, "ops/basic/make_extra_output.py", ["MakeExtraOutput"])
    load(env, "ops/basic/add_extra_input.py", ["AddExtraInput"])
    for n, public, compiled in product((0, 1, 2, 5), (False, True), (False, True)):
        producer = env["MakeExtraOutput"]().set_extra_output_channel(
            0, "c", output_to_caller=public
        )
        users = [env["AddExtraInput"]().set_extra_input_channel(0, "c") for _ in range(n)]
        fuser = env["OperationFuser"]([producer, *users])
        assert (
            fuser.num_extra_inputs == 0
            and fuser._basic_op_extra_output_consumers == [[list(range(1, n + 1))]] + [[]] * n
        )
        fn, ctx = context(env, True, compiled)
        x = Term("x").requires_grad_(True)
        y = fuser(x)
        if public:
            y, side = y
            assert side is x
        assert not ctx.use_custom_ops and not ctx.saved_tensors
        g = Term("g")
        dx, *tail = fn.backward(ctx, g, *([Term("p")] if public else []))
        assert tail == [None] * 4
        value = x
        acc = None
        for _ in users:
            value = x + value
            acc = g if acc is None else acc + g
        if public:
            acc = Term("p") if acc is None else Term("p") + acc
        assert y.term == value.term and dx.term == (g if acc is None else acc + g).term


if __name__ == "__main__":
    check()
    step, merge = loops()
    Path("ExtractedNormsChannels.lean").write_text(
        f"""-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace FuserChannels

{equations("collect",step)}

{equations("publish",merge)}

end FuserChannels
"""
    )
