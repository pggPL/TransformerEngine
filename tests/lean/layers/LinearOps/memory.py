# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace storage decisions through both operations, the fuser and the GEMM wrapper."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from layers.LinearOps import extract as e


class Trace:
    def __init__(self):
        self.stages = [[], [], [], []]
        self.last = 0
        self.saved = set()
        self.writes_main = False

    def add(self, stage, size, temp):
        assert self.last <= stage
        self.last = stage
        self.stages[stage].append([size, temp, "0"])

    def finish(self, split):
        forward = self.stages[0]
        if split:
            assert forward[-1][1] == "s.addBias"
            forward[-1][2] = "s.y"
        gemm = forward[-2 if split else -1]
        assert gemm[1] == "s.fwd"
        release = [
            size for size, _, _ in forward if size.startswith("s.q") and size not in self.saved
        ]
        gemm[2] = " + ".join(release) or "0"
        return [
            "[" + ", ".join(f"⟨{n}, {t}, {r}⟩" for n, t, r in stage) + "]" for stage in self.stages
        ]


def instrument(env):
    storage = env["Float8TensorStorage"]
    tex, linear, bias = env["tex"], env["BasicLinear"], env["Bias"]
    gemm, quantize, decode = tex.generic_gemm, tex.quantize, storage.dequantize
    save = linear.forward_setup_context
    bias_fwd, bias_bwd = bias.forward_compute, bias.backward_compute

    def multiply(a, ta, b, tb, out, *args, **kwargs):
        result = gemm(a, ta, b, tb, out, *args, **kwargs)
        if ta:
            assert out is None and not tb
            trace.add(0, "s.y", "s.fwd")
        elif tb:
            assert out is None or result[0] is out
            trace.writes_main = out is not None
            trace.add(3, "0" if trace.writes_main else "s.w", "s.wgrad")
        else:
            assert out is None
            trace.add(3, "s.x", "s.dgrad")
        return result

    def encode(x, q, *args, **kwargs):
        result = quantize(x, q, *args, **kwargs)
        stage, size, temp = {
            "input": (0, "s.qx", "s.packX"),
            "weight": (0, "s.qw", "s.packW"),
            "grad": (1, "s.qg", "s.packG"),
        }[q.role]
        trace.add(stage, size, temp)
        return result

    def restore(x, dtype):
        role = x._quantizer.role
        size, temp = {"input": ("s.x", "s.restoreX"), "weight": ("s.w", "s.restoreW")}[role]
        trace.add(2, size, temp)
        return decode(x, dtype)

    def setup(op, ctxs, args, aux):
        save(op, ctxs, args, aux)
        if ctxs[0].requires_grad:
            x, w = ctxs[0].to_save
            for value, original, saved, name in zip(
                (x, w), (args.input_, args.weight), aux, ("s.qx", "s.qw"), strict=True
            ):
                if isinstance(value, storage):
                    assert value is saved
                    trace.saved.add(name)
                else:
                    assert value is None or value is original

    def add_bias(args):
        result = bias_fwd(args)
        assert result[0] is not args.input_
        trace.add(0, "s.y", "s.addBias")
        return result

    def bgrad(args):
        dx, params, extras = bias_bwd(args)
        [(db,)] = params
        assert db is not args.grad_output
        if dx is None:
            trace.add(1, "s.bias", "s.reduce")
        else:
            assert isinstance(dx, storage)
            trace.add(1, "s.bias + s.qg", "s.bgrad")
        return dx, params, extras

    tex.generic_gemm = multiply
    tex.quantize = encode
    storage.dequantize = restore
    linear.forward_setup_context = setup
    bias.forward_compute = staticmethod(add_bias)
    bias.backward_compute = staticmethod(bgrad)


def keys(c):
    bias = not c.basic and c.bias
    active = c.dx or c.dw
    backward = active or (bias and c.trainB)
    reuse = c.fp8 and active and (not c.override or c.dequant)
    restore = ("both" if c.dw else "weight") if reuse and c.override else "skip"
    save = ("both" if c.dw else "weight") if reuse else ("discard" if c.fp8 else "dense")
    prep = "skip"
    if backward:
        if c.fp8 and not c.override:
            prep = "joint" if bias else "quantize"
        elif bias:
            prep = "reduce"
    grads = "skip"
    if active:
        grads = ("main" if c.main else "both") if c.dw else "input"
    split = bias and not c.fusion
    return (save + ("Bias" if split else ""), prep, restore, grads)


def main():
    global trace
    env = e.environment()
    instrument(env)
    tables = [{}, {}, {}, {}]
    for bits in product((False, True), repeat=len(e.FLAGS)):
        trace = Trace()
        c = NS(**dict(zip(e.FLAGS, bits, strict=True)))
        result = e.run(env, vars(c))
        modes = keys(c)
        need_bias = not c.basic and c.bias and c.trainB
        assert (result[1] != "none") == c.dx
        assert (result[2] != "none") == (c.dw and (not c.main or c.overwrite))
        assert (result[3] != "none") == need_bias
        assert (result[7] == "true") == (c.dx or c.dw or need_bias)
        assert trace.writes_main == (c.main and c.dw)
        assert (result[6] == "true") == (trace.writes_main and c.overwrite)
        stages = trace.finish(modes[0].endswith("Bias"))
        for table, mode, stage in zip(tables, modes, stages, strict=True):
            assert table.setdefault(mode, stage) == stage, (c, mode, stage)
    output = """import LayerMemory

namespace LinearOpsMemory
open LayerMemory

structure Bytes where
  x : Nat
  w : Nat
  y : Nat
  bias : Nat
  qx : Nat
  qw : Nat
  qg : Nat
  packX : Nat
  packW : Nat
  packG : Nat
  restoreX : Nat
  restoreW : Nat
  fwd : Nat
  addBias : Nat
  reduce : Nat
  bgrad : Nat
  dgrad : Nat
  wgrad : Nat
"""
    for name, table in zip(("Forward", "Prepare", "Restore", "Gradients"), tables, strict=True):
        output += f"\ninductive {name} where\n  | " + " | ".join(table) + "\n"
        output += f"\ndef {name}.steps (s : Bytes) : {name} → List Step\n"
        output += "".join(f"  | .{k} => {v}\n" for k, v in table.items())
    Path("ExtractedLinearOpsMemory.lean").write_text(output + "\nend LinearOpsMemory\n")


if __name__ == "__main__":
    main()
