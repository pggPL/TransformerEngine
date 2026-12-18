# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace one pair of basic NCCL EP fusers sharing a prepared buffer."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, F, ROOT, Tensor, load


class Value(Tensor):
    def __init__(self, term, rows="n", dtype=B, *, vector=False):
        super().__init__((rows,) if vector else (rows, "hidden"), dtype)
        self.term = term

    def is_contiguous(self):
        return True

    def to(self, dtype):
        assert dtype == F
        return Value(f"(o.fp32 {self.term})", self.shape[0], dtype, vector=True)


class Quantized(Value):
    def dequantize(self, dtype):
        assert dtype == B
        return Value(f"(o.bf16 {self.term})")


def zeros(rows, *, dtype, device):
    assert (rows, dtype, device) == ("n", F, "gpu")
    return Value("0", rows, F, vector=True)


def dispatch(x, w, indices, buffer, recv, recv_w):
    assert recv is None and recv_w is None
    emit("d", f"o.dispatch {x.term} {w.term} {indices.term}")
    buffer.tokens_per_expert = Value("d.counts", "e", torch.int64, vector=True)
    buffer.route = "d.state"
    return Value("d.x"), Value("d.w", dtype=F, vector=True), buffer.route


def combine(y, grad_out, buffer, m, recipe):
    assert grad_out is None and recipe is buffer.combine_bwd_quant_recipe
    emit("c", f"o.combine {y.term} {buffer.route} {m}")
    return Value("c.1", "m"), "c.2"


def dispatch_bwd(state, u, v):
    emit("b", f"o.dispatchB {state} {u.term} {v.term}")
    return Value("b.1", "m"), Value("b.2", "k", F, vector=True)


def combine_bwd(state, g):
    return Value(f"(o.combineB {state} {g.term})")


def emit(name, value):
    lines.append(f"    let {name} := {value}")


def trace(quant_y, training=False, quant_u=False, has_v=False):
    buffer = NS(
        device="gpu",
        hidden_dim="hidden",
        handle_mem=Value("handle", dtype=torch.uint8),
        combine_bwd_quant_recipe=object(),
    )
    module = NS(config=buffer, buffer=buffer)
    x = Value("x", "m")
    w = Value("w", "k", F, vector=True)
    idx = Value("r", "k", torch.int64, vector=True)
    y = (Quantized if quant_y else Value)("y")
    dctx = NS(requires_grad=training)
    cctx = NS(requires_grad=training)
    kwargs = dict(
        prev_op_grad_output_quantizer=None, next_op_input_quantizer=None, basic_op_kwargs=[{}]
    )
    rx, [(counts, rw)] = dispatch_ops["fuser_forward"](
        module, [dctx], x, basic_op_extra_inputs=[(idx, w)], **kwargs
    )
    result, extra = combine_ops["fuser_forward"](
        module, [cctx], y, basic_op_extra_inputs=[(idx,)], **kwargs
    )
    assert extra == [()]
    out = f"⟨{rx.term}, {counts.term}, {rw.term}, {result.term}⟩"
    if not training:
        assert not hasattr(dctx, "dispatch_state") and not hasattr(cctx, "combine_state")
        lines.append("    " + out)
        return
    gy, params, extra = combine_ops["fuser_backward"](
        module, [cctx], Value("g", "m"), basic_op_grad_extra_outputs=[()]
    )
    assert params == [()] and extra == [(None,)]
    u = (Quantized if quant_u else Value)("u")
    v = Value("v", dtype=F, vector=True) if has_v else None
    gx, params, [(grad_idx, gw)] = dispatch_ops["fuser_backward"](
        module, [dctx], u, basic_op_grad_extra_outputs=[(None, v)]
    )
    assert params == [()] and grad_idx is None
    lines.append(f"    ({out}, ⟨{gx.term}, {gw.term}, {gy.term}⟩)")


def fuser(file, owner, *validators):
    path = ROOT / "ops/basic" / file
    load(env, path, validators)
    return load(env, path, ["fuser_forward", "fuser_backward"], owner)


torch = NS(Tensor=Tensor, bfloat16=B, float32=F, int64="i64", uint8="u8", zeros=zeros)
env = dict(
    torch=torch,
    TensorSpec=NS,
    QuantizedTensorStorage=Quantized,
    validate_ep_buffer=lambda name, config, buffer: buffer,
    _ep_prepare_and_dispatch_fwd=dispatch,
    _ep_combine_fwd=combine,
    _ep_dispatch_bwd=dispatch_bwd,
    _ep_combine_bwd=combine_bwd,
)
load(env, "ops/_common.py", ["is_quantized_tensor", "maybe_dequantize"])
dispatch_ops = fuser(
    "dispatch.py", "MoeDispatch", "_validate_dispatch_input", "_validate_routing_inputs"
)
combine_ops = fuser(
    "combine.py", "MoeCombine", "_validate_combine_inputs", "_validate_combine_grad_output"
)
lines = [
    """import MoESpec

namespace MoE

variable {m n k e : ℕ} (o : Ops m n k e) (r : Route m n k e)

def pyForward (quantY : Bool) (x : Vec m) (w : Vec k) (y : Vec n) : Output m n e :=
  match quantY with"""
]
for qy in (False, True):
    lines.append(f"  | {str(qy).lower()} =>")
    trace(qy)

lines.append(
    """
def pyTrain (quantY quantU : Bool) (x : Vec m) (w : Vec k) (y u : Vec n)
    (v : Option (Vec n)) (g : Vec m) : Output m n e × Grad m n k :=
  match quantY, quantU, v with"""
)
for qy, qu, present in product((False, True), repeat=3):
    case = "some v" if present else "none"
    lines.append(f"  | {str(qy).lower()}, {str(qu).lower()}, {case} =>")
    trace(qy, True, qu, present)

Path("ExtractedMoE.lean").write_text("\n".join(lines + ["", "end MoE", ""]))
