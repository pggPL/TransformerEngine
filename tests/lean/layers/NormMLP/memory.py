# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace LayerNormMLP storage identities, checkpoint replay and explicit releases."""

from itertools import product
from pathlib import Path
from unittest.mock import patch

import extract as layer

BITS = (False, True)


def trace(env, checkpoint, aux, fusion, rms, bias, activation):
    forward, backward, owned = [], [], {}
    statistics = []
    steps = forward

    def add(costs, temp, outputs):
        assert len(costs) == len(outputs)
        for key, tensor in zip(costs, outputs):
            assert tensor is not None and id(tensor) not in owned
            owned[id(tensor)] = (key, tensor)
        steps.append([costs, temp, []])

    def release(*ts):
        for t in ts:
            if t is not None and id(t) in owned:
                key, _ = owned.pop(id(t))
                if key != "x" or checkpoint or not aux:
                    steps[-1][2].append("z" if key == "dz" else key)

    def wrap(fn, record):
        def call(*args, **kw):
            result = fn(*args, **kw)
            record(result, *args, **kw)
            return result

        return call

    def norm(result, *args):
        y, mu, inv = result
        assert (mu is None) == rms
        statistics.append((mu, inv))
        add(["x", "stats"], "norm", [y, inv])

    def clear(*ts):
        mu, inv = statistics[-1]
        if mu is not None:
            assert any(t is mu for t in ts) == any(t is inv for t in ts)
        release(*ts)

    def gemm(result, a, b, layout="TN", **kw):
        assert not kw.get("gelu", False)
        out, db, *_ = result
        if layout == "TN":
            key, scratch = {"n": ("z", "first"), "k": ("y", "second")}[a.shape[0]]
        elif layout == "NN":
            key, scratch = {"k": ("dv", "dSecond"), "n": ("dn", "dFirst")}[a.shape[0]]
        else:
            assert layout == "NT"
            key, scratch = {"n": ("w1", "wFirst"), "k": ("w2", "wSecond")}[b.shape[1]]
            assert (db is not None) == (
                (key == "w1" and not fusion and bias != "off")
                or (key == "w2" and bias == "applied")
            )
        add([key], scratch, [out])

    def save(*ts):
        nonlocal steps
        keep = {id(t) for t in ts}
        saved = {k for i, (k, _) in owned.items() if i in keep}
        assert saved == (set() if checkpoint else {"x", "stats", "z", "v"})
        if not rms:
            assert (id(statistics[0][0]) in keep) == (not checkpoint)
        assert checkpoint or not aux or any(t is returned[0] for t in ts)
        release(
            *(
                t
                for i, (k, t) in owned.items()
                if i not in keep and k != "y" and not (k == "x" and aux)
            )
        )
        steps = backward
        return ts, None

    def capture(result, *args):
        if steps is forward:
            assert (result[1] is not None) == aux
            assert owned[id(result[0])][0] == "y"
            assert not aux or owned[id(result[1])][0] == "x"
            returned.append(result[1])

    def begin(args):
        mu, inv = statistics[-1]
        assert args.mu is mu and args.rsigma is inv
        assert owned[id(args.ln_out)][0] == "x"
        assert owned[id(args.act_out)][0] == "v"
        if checkpoint and aux:
            assert args.ln_out is not returned[0]

        def norm_back(result, *unused):
            add(["grad"], "dNorm", [result[0]])

        with patch.object(
            env["tex"], "layernorm_bwd", wrap(env["tex"].layernorm_bwd, norm_back)
        ), patch.object(env["tex"], "rmsnorm_bwd", wrap(env["tex"].rmsnorm_bwd, norm_back)):
            return old_backward(args)

    def forward_act(y, *args):
        add(["v"], "act", [y])

    def backward_act(y, *args):
        add(["dz"], "dAct", [y[1] if fusion else y])

    def extra(y, *args):
        add(["extra"], "plus", [y])

    old_backward = env["_layernorm_mlp_backward_impl"]
    returned = []
    hooks = dict(
        apply_normalization=wrap(env["apply_normalization"], norm),
        general_gemm=wrap(env["general_gemm"], gemm),
        clear_tensor_data=clear,
        prepare_for_saving=save,
        _layernorm_mlp_forward_impl=wrap(env["_layernorm_mlp_forward_impl"], capture),
        _layernorm_mlp_backward_impl=begin,
    )
    if fusion:
        hooks.update(
            bias_gelu_fused=wrap(env["bias_gelu_fused"], forward_act),
            bgrad_dgelu_fused=wrap(env["bgrad_dgelu_fused"], backward_act),
        )
    else:
        f, b, q = env["_ACT_FUNCS"][activation]
        hooks["_ACT_FUNCS"] = {activation: (wrap(f, forward_act), wrap(b, backward_act), q)}
    with patch.dict(env, hooks), patch.object(
        layer.Value, "__add__", wrap(layer.Value.__add__, extra)
    ):
        layer.run(env, rms, bias, aux, True, True, activation, fusion, False, checkpoint)
    release(*(t for k, t in owned.values() if k in ("dv", "dn", "extra")))
    return forward, backward


def render(steps):
    def size(key):
        if key == "dz":
            return "b.z + b.fusedBias"
        return "b." + {"y": "x", "dv": "v", "dn": "x", "extra": "x"}.get(key, key)

    def amount(keys):
        return " + ".join(map(size, keys)) or "0"

    return (
        "["
        + ",\n      ".join(
            f"⟨{amount(alloc)}, b.{temp}, {amount(free)}⟩" for alloc, temp, free in steps
        )
        + "]"
    )


def main():
    if not __debug__:
        raise RuntimeError("The memory extractor requires assertions")
    env, rows = layer.setup(), []
    count = 0
    for cp, aux, fusion in product(BITS, repeat=3):
        traces = set()
        for rms, bias, act in product(BITS, layer.BIAS, ["gelu"] if fusion else layer.ACTS[1:]):
            f, b = trace(env, cp, aux, fusion, rms, bias, act)
            traces.add((render(f), render(b)))
            count += 1
        assert len(traces) == 1
        rows.append((", ".join(str(x).lower() for x in (cp, aux, fusion)), *traces.pop()))

    lean = """import LayerMemory
namespace NormMLPMemory
open LayerMemory

structure Bytes where
"""
    fields = "x stats z v fusedBias w1 w2 grad norm first act second"
    fields += " dSecond wSecond dAct dFirst wFirst plus dNorm"
    lean += "".join(f"  {field} : Nat\n" for field in fields.split())
    for i, name in enumerate(["forward", "backward"], 1):
        lean += f"\ndef {name} (b : Bytes) (cp aux fusion : Bool) : List Step :=\n"
        lean += "  match cp, aux, fusion with\n"
        lean += "".join(f"  | {row[0]} =>\n    {row[i]}\n" for row in rows)
    Path("ExtractedNormMLPMemory.lean").write_text(lean + "\nend NormMLPMemory\n")
    print(f"LayerNormMLP memory: {count} traces")


if __name__ == "__main__":
    main()
