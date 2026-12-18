# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Factor public TP/SP gradients into the full-gradient tensor terms and observed delivery choices."""

import itertools
from pathlib import Path

from layers.Activations.ops_public import BITS, run, table
from layers.LinearOps.check_parallel import MODES, PATHS, PRECISION, Rows, install, trace
from layers.LinearOps.correctness import Local, Sharded
from layers.LinearOps.public import Value, configure, construct, linear_environment, prepare
from collectives import K, L, M, N, P
from values import option


def joint_env():
    env = linear_environment()
    install(env)

    class Inspect(env["OperationFuser"]):
        def _use_custom_ops(self, kwargs, mode):
            use = super()._use_custom_ops(kwargs, mode)
            if mode == "forward":
                self.via_custom = use
            return use

    env["OperationFuser"] = Inspect
    return env


def probe(env, c, sample):
    configure(env, c.precision)
    mode, path = c.mode, c.route
    tp = {"single": None, "colSP": "column", "rowSP": "row"}.get(mode, mode)
    k = Sharded(K) if tp == "row" else K
    n = Sharded(N) if tp == "column" else Local(N)
    layer = construct(
        env,
        path == "basic",
        path == "biased",
        k,
        n,
        mode=tp,
        sp=mode.endswith("SP"),
        group=P,
        main=c.buffer != "off",
    )
    assert layer.weight.shape == (N, K)
    x = prepare(layer, c.dx, c.dw, c.db, size=L if mode == "colSP" else Rows(M))
    w = layer.weight
    old = Value(w.shape, "old")
    old.detach = lambda: old
    if c.buffer != "missing":
        w.main_grad = old
    w.overwrite_main_grad = c.buffer == "replace"
    w.grad_added_to_main_grad = False
    f = run(env, layer, x, compiling=c.jit)
    assert f.y.term == sample[0]
    fw = f.fuser.via_custom
    bw = getattr(f.ctx, "use_custom_ops", False)
    gx = gw = gb = None
    if f.active:
        try:
            gx, *rest = f.backward(Value(f.y.shape, "a.g"))
        except RuntimeError as err:
            assert "valid main_grad" in str(err)
            return (fw, bw, True, False, False, False, False, False, ".untouched")
        assert rest[:4] == [None] * 4
        gw, *tail = rest[4:]
        if path == "biased":
            (gb,) = tail
        else:
            assert not tail
    if gx is not None:
        assert gx.term == sample[1], (c, gx.term, sample[1])
    if gw is not None:
        assert gw.term == sample[2], (c, gw.term, sample[2])
    if gb is not None:
        assert option(gb) == sample[3], (c, option(gb), sample[3])
    if old.term != "old":
        assert old.term in (sample[2], f"(t.adds.fusedAdd old {sample[2]})"), (
            c,
            old.term,
            sample[2],
        )
        assert (old.term == sample[2]) == (gw is old)
    assert (old.term != "old") == ((gw is old) or w.grad_added_to_main_grad)
    write = ".untouched" if old.term == "old" else ".replace" if old.term == sample[2] else ".add"
    return (
        fw,
        bw,
        False,
        gx is not None,
        gw is not None,
        gb is not None,
        gw is old,
        w.grad_added_to_main_grad,
        write,
    )


def main():
    env = joint_env()
    full = {
        key: trace(env, *key, False, True, True, True, False)
        for key in itertools.product(MODES, PATHS, PRECISION)
    }
    inputs = dict(
        jit=BITS,
        dw=BITS,
        dx=BITS,
        buffer=("off", "add", "replace", "missing"),
        db=BITS,
        route=tuple(PATHS),
        mode=tuple(MODES),
        precision=tuple(PRECISION),
    )
    names = "customF customB rejected hasDX hasDW hasDB aliasMain marked".split()
    output = [(name, "Bool") for name in names] + [("write", "Update")]
    body = table(
        "Call", inputs, output, lambda c: probe(env, c, full[c.mode, c.route, c.precision])
    )
    Path("ExtractedLinearOpsTraining.lean").write_text(
        """import LinearOpsParallelSpec
namespace JointOps
open LinearOpsDist ParallelLinear

inductive Buffer where
  | off | add | replace | missing
  deriving DecidableEq

inductive Update where
  | untouched | replace | add
  deriving DecidableEq
"""
        + body
        + "\nend JointOps\n"
    )


if __name__ == "__main__":
    main()
