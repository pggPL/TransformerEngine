# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check independent Userbuffers fusion selection and communicator lookup."""

import ast
from enum import Enum
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, Tensor, Unsupported, load
from layers.Activations.ops_public import BITS, run, table
from layers.LinearOps.check_parallel import PRECISION, Rows, install, trace
from layers.LinearOps.correctness import Local, Sharded
from layers.LinearOps.public import Value, configure, construct, linear_environment, prepare
from collectives import K, L, M, N, P, gather, native, reduce


class Buffer:
    def __init__(self, mp):
        self.mp = mp

    def with_cublasmp(self):
        return self.mp

    def is_fp8_ubuf(self):
        return False

    def get_buffer(self, *, local_chunk, shape):
        value = Value(tuple(shape), "unwritten")
        if local_chunk:
            self.local = value
        else:
            self.full = value
        return value


def gemm(*args, **kw):
    result = native(*args, **kw)
    if kw["bulk_overlap"] and kw["comm_type"] == "RS":
        comm = kw["comm_overlap"]
        comm.local.copy_(reduce(comm.full, P, scatter=True)[0])
    return result


def setup():
    env = linear_environment()
    Tensor.size = lambda t, dim=None: t.shape if dim is None else t.shape[dim]
    install(env)
    torch = env["torch"]
    torch.distributed.is_initialized = lambda: True
    torch.distributed.get_world_size = lambda p=None: P if p is None else p
    env["canonicalize_device"] = lambda d: (
        d if hasattr(d, "type") else NS(type="cuda" if d == "gpu" else d, index=0)
    )
    env.update(
        Enum=Enum,
        Float8Quantizer=Unsupported,
        MXFP8Quantizer=Unsupported,
        get_distributed_world_size=torch.distributed.get_world_size,
        get_cublasmp_all_gather_output=lambda *args: None,
        _ub_initialized=True,
    )
    env["tex"].generic_gemm = gemm
    env["CommOverlapType"] = env["tex"].CommOverlapType = NS(AG="AG", RS="RS")
    load(env, "module/base.py", ["UserBufferQuantizationMode", "get_ub", "using_cublasmp_backend"])
    load(env, "ops/fused/userbuffers_forward_linear.py", ["UserbuffersForwardLinear"])
    load(env, "ops/fused/userbuffers_backward_linear.py", ["UserbuffersBackwardLinear"])
    load(env, "ops/fuser.py", ["register_forward_fusion", "register_backward_fusion"])
    file = ROOT / "ops/fused/__init__.py"
    roots = ast.parse(file.read_text())
    roots.body = [
        s
        for s in roots.body
        if isinstance(s, ast.Expr)
        and isinstance(s.value, ast.Call)
        and isinstance(s.value.args[0], ast.Attribute)
        and ast.unparse(s.value.args[0].value)
        in ("UserbuffersForwardLinear", "UserbuffersBackwardLinear")
    ]
    exec(compile(roots, str(file), "exec"), env)
    env["fill_userbuffers_buffer_for_all_gather"] = lambda comm, x, q, p: (
        x if comm.with_cublasmp() else gather(x, p, quantizer=q)[0],
        x,
    )
    return env


def attempt(env, c, mp):
    fmt = env["UserBufferQuantizationMode"]
    env["_ub_with_cublasmp"] = mp
    env["_ub_communicators"] = {
        ("qkv_" + op, f): Buffer(mp)
        for op in ("fprop", "dgrad", "wgrad")
        for f in fmt
        if f == fmt.FP8 or c.regular
    }
    configure(env, c.precision)
    k, n = (Sharded(K), Local(N)) if c.row else (K, Sharded(N))
    mode = "row" if c.row else "column"
    layer = construct(
        env,
        True,
        False,
        k,
        n,
        mode=mode,
        sp=c.sp,
        group=P,
        ub={"comm_name": "qkv"} if c.enabled else None,
    )
    x = prepare(layer, True, c.dw, False, size=L if c.sp and not c.row else Rows(M))

    try:
        f = run(env, layer, x, enabled=c.grad, compiling=c.jit)
    except RuntimeError as err:
        assert "Invalid configuration for Userbuffers" in str(err)
        return ".invalidForward", False, False
    except KeyError as err:
        assert "qkv_fprop" in str(err) and "use_fp8=False" in str(err)
        return ".missingForward", False, False
    forward = isinstance(f.fuser._forward_ops[0][0], env["UserbuffersForwardLinear"])
    backward = isinstance(f.fuser._backward_ops[0][0], env["UserbuffersBackwardLinear"])
    dx = dw = None
    if f.active:
        try:
            dx, *rest = f.backward(Value(f.y.shape, "a.g"))
            (dw,) = rest[4:]
        except RuntimeError as err:
            assert "Invalid configuration for Userbuffers" in str(err)
            return ".invalidBackward", forward, backward
        except KeyError as err:
            assert "qkv_dgrad" in str(err) and "use_fp8=False" in str(err)
            return ".missingBackward", forward, backward

    layout = ("rowSP" if c.row else "colSP") if c.sp else mode
    expected = trace(
        env, layout, "basic", c.precision, c.jit, c.grad, c.grad and c.dw, False, False
    )
    actual = (f.y.term, dx.term if dx else None, dw.term if dw else None, "none")
    assert expected == actual, (expected, actual, c)
    return ".ok", forward, backward


def main():
    env = setup()

    def execute(c):
        (result,) = {attempt(env, c, mp) for mp in BITS}
        return result

    axes = dict(
        enabled=BITS,
        precision=tuple(PRECISION),
        sp=BITS,
        grad=BITS,
        regular=BITS,
        row=BITS,
        dw=BITS,
        jit=BITS,
    )
    outputs = [("result", "Status"), ("fusedForward", "Bool"), ("fusedBackward", "Bool")]
    body = table("Call", axes, outputs, execute)
    Path("ExtractedLinearOpsUserbuffers.lean").write_text(
        """namespace LinearOpsUB
inductive Precision where
  | plain | normal | high | dequant
  deriving DecidableEq
inductive Status where
  | ok | invalidForward | invalidBackward | missingForward | missingBackward
  deriving DecidableEq
"""
        + body
        + "\nend LinearOpsUB\n"
    )


if __name__ == "__main__":
    main()
