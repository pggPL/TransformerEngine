# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute the sparse autograd functions with named saved tensors and cotangents."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, load


class Width:
    def __mod__(self, blocks):
        assert blocks in (1, 2)
        return 0

    def __floordiv__(self, blocks):
        return f"P/{blocks}"


class Port(str):
    ndim = 2
    shape = ("tokens", Width())

    def contiguous(self):
        return self

    def clone(self, *, memory_format):
        assert memory_format == "dense"
        return Port(self + ".clone")


class Context:
    def save_for_backward(self, *args):
        self.saved_tensors = args

    def mark_dirty(self, x):
        assert x == "x"
        self.dirty = True


def native(name):
    def call(*args, **kwargs):
        assert (
            tuple(kwargs)
            == {
                "compress_f": ("ratio", "head_dim", "coff", "total_comp"),
                "compress_b": ("ratio", "head_dim", "coff"),
                "attend_f": ("attn_sink", "softmax_scale", "indexer_topk"),
                "attend_b": ("softmax_scale",),
            }[name]
        )
        trace.append([*args, *kwargs.values()])
        if name == "compress_f":
            return {"out": Port("out")}
        if name == "attend_f":
            return {"out": Port("out"), "lse": Port("lse")}
        keys = {
            "compress_b": ["grad_kv", "grad_score", "grad_ape"],
            "attend_b": ["dq", "dkv", "d_sink"],
        }[name]
        return dict(zip(keys, ("v.1", "v.2.1", "v.2.2"), strict=True))

    return call


def launch(x, cos, sin, left, right, cu, interleaved, module, inverse):
    trace.append([x, cos, sin, left, right, cu, interleaved, inverse])
    if inverse:
        assert x == "grad.clone"


def execute(owner, name, args, positions, mutation=None):
    trace.clear()
    ctx = Context()
    rope = mutation is not None
    path = "attention/rope.py" if rope else "attention/sparse_attention/dsa_cudnn.py"
    functions = load(env, path, ["forward", "backward"], owner)
    output = functions["forward"](ctx, *args)
    assert output == ("x.clone" if mutation == "copy" else "x" if rope else "out")
    result = functions["backward"](ctx, Port("grad"))
    assert len(result) == len(args) and all(
        t is None for i, t in enumerate(result) if i not in positions
    )
    if rope:
        assert getattr(ctx, "dirty", False) == (mutation == "marked_inplace")
        assert result[0] == "grad.clone"
        values = ["v.1", "zero", "zero"]
    else:
        values = [result[i] for i in positions]
    assert len(trace) == 2
    parts = [json.dumps(list(map(str, items))) for items in (trace[0], ctx.saved_tensors, trace[1])]
    zero = " (zero : V)" if rope else ""
    lines.append(
        f"""
def {name}Call : Call := ⟨{', '.join(parts)}⟩
def {name}Pull {{V : Type}}{zero} (kernel : Call → Triple V) : Triple V :=
  let v := kernel {name}Call
  ({', '.join(values)})"""
    )


def validate_layout_calls():
    for file in ("indexer", "dsv4_attention"):
        tree = ast.parse((ROOT / "attention/sparse_attention" / (file + ".py")).read_text())
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        for node in calls:
            if ast.unparse(node.func) == "apply_dsa_rope":
                enabled = any(
                    k.arg == "allow_inplace" and ast.literal_eval(k.value) for k in node.keywords
                )
                assert enabled == (ast.unparse(node.args[0]) == "q")
        names = {ast.unparse(node.func) for node in calls}
        if file == "indexer":
            assert "weights.reshape(-1, self.n_heads).contiguous" in names
        else:
            assert "result.transpose(0, 1).contiguous" in names


validate_layout_calls()
trace = []
compress = NS(
    csa_compressor_forward_wrapper=native("compress_f"),
    csa_compressor_backward_wrapper=native("compress_b"),
)
env = dict(
    once_differentiable=lambda f: f,
    _namespace=lambda name: compress,
    _dsa_op=lambda name: {
        "sparse_attention_forward_wrapper": native("attend_f"),
        "sparse_attention_backward_wrapper": native("attend_b"),
    }[name],
    _triton_rope_module=lambda: None,
    _launch_rope_q_triton=launch,
    torch=NS(contiguous_format="dense"),
)
lines = ["import SparseCorrectnessSpec", "", "namespace Sparse.Check"]
for overlap, name in [(False, "plain"), (True, "overlap")]:
    execute(
        "_Compress",
        name,
        [Port("kv"), Port("gate"), "ape", "cu", "cc", "ratio", overlap, "total"],
        (0, 1, 2),
    )
execute("_SparseAttention", "attn", ["q", "kv", "indices", "sink", "scale"], (0, 1, 3))
for mutation, name in [("copy", "rotate"), ("marked_inplace", "rotateQ")]:
    execute(
        "_RoPEQTriton",
        name,
        [Port("x"), "cos", "sin", "left", "right", "cu", True, mutation],
        (0,),
        mutation,
    )
Path("ExtractedSparseCorrectness.lean").write_text("\n".join(lines + ["", "end Sparse.Check", ""]))
