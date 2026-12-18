# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace the support predicate, wrapper guards, and the MXFP8 scale view."""

import ast
from pathlib import Path
from types import SimpleNamespace as NS

import extract as mla
from abstract import ROOT, load
from symbolic import explore, render

SOURCE = "attention/fused_mla_q_uproj.py"
env = mla.env
cls = env["FusedMLAQUpProjRopeQuant"]
rotary = env["rotary_bwd_q_kernel"]
project = cls._kernel()
(minimum,) = (
    ast.literal_eval(stmt.value)
    for stmt in ast.parse((ROOT / SOURCE).read_text()).body
    if isinstance(stmt, ast.Assign)
    and ast.unparse(stmt.targets[0]) == "_CUDNN_FRONTEND_MIN_VERSION"
)
assert minimum == "1.27.0"
load(env, SOURCE, ["_cudnn_frontend_version_supported"])
env.update(
    _CUDNN_FRONTEND_MIN_VERSION=minimum,
    PackageNotFoundError=ModuleNotFoundError,
    PkgVersion=lambda v: tuple(map(int, v.split("."))),
)


class Compare:
    def __init__(self, value, threshold):
        self.value, self.threshold = value, threshold

    def __ne__(self, other):
        assert other == self.threshold
        return not self.value

    def __gt__(self, other):
        assert other == self.threshold
        return bool(self.value)

    def __eq__(self, other):
        assert other == self.threshold == 1
        return not self.value


def supported(c):
    def version(name):
        assert name == "nvidia-cudnn-frontend"
        if not c["installed"]:
            raise ModuleNotFoundError
        return "1.27.0" if c["recent"] else "1.26.9"

    env["os"].environ = {"NVTE_FUSED_MLA_Q_UPROJ": "1" if c["enabled"] else "0"}
    env["get_pkg_version"] = version
    env["get_device_compute_capability"] = lambda: (Compare(c["sm100"], 10), 0)
    cls._kernel = staticmethod(lambda: project if c["kernel"] else None)
    cls.is_supported.cache_clear()
    return (cls.is_supported(),)


class Other(mla.Value):
    pass


native_norm = mla.norm


def accepted(c):
    def norm(*args):
        x, m, s = native_norm(*args[:7], "RMSNorm", *args[8:])
        if isinstance(x, mla.MX):
            if c["missing"]:
                del x._rowwise_data
            x._with_gemm_swizzled_scales = bool(c["swizzled"])
        return x, m, s

    mla.norm = norm
    env["QuantizedTensor"] = (mla.MX, Other)
    env["MXFP8Tensor"] = Other if c["fp8"] and c["wrongWeight"] else mla.MX
    env["rotary_bwd_q_kernel"] = rotary if c["triton"] else None
    cls._kernel = staticmethod(lambda: project)
    tp = Compare(c["multi"], 1) if c["group"] else None
    kind = Compare(c["rms"], "RMSNorm")
    try:
        # Keep the abstract normalization contract independent of the comparison proxy.
        mla.run(1, bool(c["fp8"]), False, False, False, False, tp, kind)
    except (RuntimeError, AssertionError) as err:
        if not any(
            msg in str(err)
            for msg in (
                "TP>1",
                "RMSNorm only",
                "expects an MXFP8Tensor",
                "needs an MXFP8",
                "unswizzled",
                "requires Triton",
            )
        ):
            raise
        return (False,)
    return (True,)


class Axis(str):
    def __floordiv__(self, n):
        assert n == 32
        return f"({self} / {n})"


def scale_axis():
    env["MXFP8Tensor"] = lambda **kw: kw
    view = NS(view=lambda *axes: axes)
    query = cls.wrap_mxfp8(view, view, view, view, *map(Axis, ("s", "b", "h", "d")))
    assert query["rowwise_data"] == query["columnwise_data"] == ("s", "b", "h", "d")
    assert query["rowwise_scale_inv"] == ("s", "b", "h", "(d / 32)")
    axis, *rest = query["columnwise_scale_inv"]
    assert rest == ["b", "h", "d"]
    return axis


def emit(name, keys, fn):
    keys = keys.split()
    (out,), _ = explore(keys, fn)
    fields = "".join(f"  {k} : Bool\n" for k in keys)
    return f"""
structure {name} where
{fields}
def {name}.observed (c : {name}) : Bool :=
  {render(out, lambda v: str(v).lower())}
"""


Path("ExtractedMLAAdmission.lean").write_text(
    "namespace MLA.Admission\n"
    + emit("System", "enabled installed recent sm100 kernel", supported)
    + emit("Call", "group multi rms fp8 wrongWeight missing swizzled triton", accepted)
    + f"\ndef scaleRows (s b : Nat) := {scale_axis()} * b\n\nend MLA.Admission\n"
)
