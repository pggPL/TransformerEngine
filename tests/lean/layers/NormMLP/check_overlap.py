# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace BF16 overlapping collectives through the Python GEMM and backward paths."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import check_admission as api
import correctness as checked
import correctness_parallel as par
from abstract import B, load


class Buffer:
    def __init__(self, mp, name):
        self.name = name
        self.with_cublasmp = lambda: mp
        self.is_fp8_ubuf = lambda: False
        self.full = self.local = None

    def copy_into_buffer(self, x, local_chunk):
        assert local_chunk and not self.with_cublasmp()
        self.full = par.Value((x.shape[0] * par.R, x.shape[1]), f"(.gather {x.term})")

    def get_buffer(self, shape, local_chunk=False):
        if self.full is None:
            self.full = par.Value(shape, "pending")
            self.local = par.Value((par.M, shape[1]), "pending")
        result = self.local if local_chunk else self.full
        assert result.shape == tuple(shape)
        return result


def metadata(env, *args):
    tex = env["tex"]
    generic = tex.generic_gemm

    def native(a, ta, b, tb, out, *rest, comm_overlap, comm_type, extra_output, bulk_overlap, **kw):
        ub = comm_overlap
        if ub is not None:
            op = {
                ("fc1_fprop", "AG", False): "f1",
                ("fc2_fprop", "RS", False): "f2",
                ("fc2_dgrad", "AG", False): "d2",
                ("fc1_dgrad", "RS", False): "d1",
                ("fc1_dgrad", "AG", True): "bulkD",
                ("fc1_wgrad", "RS", True): "bulkW",
            }[ub.name, comm_type, bulk_overlap]
            env["events"].append(op)
        if comm_type == "AG" and ub.with_cublasmp():
            assert not bulk_overlap
            ub.full = par.Value((b.shape[0] * par.R, b.shape[1]), f"(.gather {b.term})")
            b = ub.full
        y, db, pre, _ = generic(
            a,
            ta,
            b,
            tb,
            None,
            *rest,
            comm_overlap=None,
            comm_type=None,
            extra_output=None,
            bulk_overlap=False,
            **kw,
        )
        if out is not None:
            assert out.shape == y.shape
            out.term = y.term
            y = out
        if comm_type == "RS":
            if bulk_overlap:
                assert not ub.with_cublasmp() and ub.full.term != "pending"
                ub.local.term = f"(.scatter {ub.full.term})"
            elif ub.with_cublasmp():
                y = par.Value((y.shape[0] // par.R, y.shape[1]), f"(.scatter {y.term})")
            else:
                assert extra_output.shape[-1] == y.shape[-1]
                extra_output.term = f"(.scatter {y.term})"
        return y, db, pre, extra_output

    with patch.object(tex, "generic_gemm", native):
        return checked.metadata(env, *args)


def setup():
    env = api.setup()
    par.install_parallel(env)
    load(
        env,
        "module/base.py",
        ["fill_userbuffers_buffer_for_all_gather", "get_cublasmp_all_gather_output"],
    )
    retained = env["get_cublasmp_all_gather_output"]

    def reuse(*args):
        result = retained(*args)
        if result is not None:
            env["events"].append("reuse")
        else:
            env["events"].append("retry")
        return result

    env["get_cublasmp_all_gather_output"] = reuse
    env["tex"].CommOverlapType = NS(AG="AG", RS="RS")
    env["torch"].distributed = NS(get_world_size=lambda g: g)
    env["get_ub_is_fp8"] = lambda *a: False
    for name, tag in (
        ("gather_along_first_dim", "gather"),
        ("reduce_scatter_along_first_dim", "scatter"),
        ("allreduce", "reduce"),
    ):
        env[name] = par.connect(env[name], tag)
    return env


def run(env, c):
    buffers = {}
    env["events"] = []
    env.update(
        using_cublasmp_backend=lambda: c.mp,
        _cublasmp_keeps_gathered_input=lambda: c.keep,
        get_ub=lambda name, fp8: buffers.setdefault(name, Buffer(c.mp, name)),
    )
    config = env["LayerNormMLP"](
        64,
        128,
        tp_group=2,
        set_parallel_mode=True,
        sequence_parallel=True,
        activation="relu",
        bias=False,
        return_layernorm_output=c.aux,
        return_layernorm_output_gathered=c.gathered,
        ub_overlap_ag=c.ag,
        ub_overlap_rs=c.rs,
        ub_overlap_rs_dgrad=c.rsD,
        ub_bulk_wgrad=c.bulkW,
        ub_bulk_dgrad=c.bulkD,
    )
    cls = env["Layer"]
    original = cls.forward

    def start(layer, x):
        for key in (
            "ub_overlap_ag",
            "ub_overlap_rs",
            "ub_overlap_rs_dgrad",
            "ub_bulk_wgrad",
            "ub_bulk_dgrad",
        ):
            setattr(layer, key, getattr(config, key))
        return original(layer, x)

    def size(x, index=None):
        return x.shape if index is None else x.shape[index]

    def empty(shape, **kw):
        if kw["dtype"] == B:
            return par.Value(shape, "pending")
        return api.Tensor(tuple(shape), **kw)

    with patch.object(cls, "forward", start), patch.object(par.Value, "size", size), patch.object(
        par.Value, "clone", lambda x: par.Value(x.shape, x.term)
    ), patch.object(par.Value, "is_contiguous", lambda x: True, create=True), patch.object(
        env["torch"], "empty", empty
    ):
        row = par.trace(env, metadata, True, c.aux, c.gathered, False, False, c.dw1, c.dw2, "off")
    events = env["events"]
    assert len(set(events)) == len(events)
    return row + tuple(str(op in events).lower() for op in OPERATIONS)


OPERATIONS = "f1 f2 d2 reuse retry d1 bulkD bulkW".split()
KEYS = "mp keep ag rs rsD bulkD bulkW aux gathered dw1 dw2".split()


def emit():
    env = setup()
    rows = {}
    for flags in product((False, True), repeat=len(KEYS)):
        c = NS(**dict(zip(KEYS, flags)))
        rows[flags] = run(env, c)
    names = ["c." + k for k in KEYS]
    terms = [checked.column(rows, i, names) for i in range(58 + len(OPERATIONS))]
    code = "import NormMLPParallel\nnamespace NormMLP.Overlap\nopen NormMeta Parallel\n\n"
    code += "structure Request where\n" + "".join("  " + k + " : Bool\n" for k in KEYS)
    code += (
        "\ndef actual (c : Request) (d : Dims) : Route :=\n  ⟨" + ",\n   ".join(terms[:8]) + "⟩\n"
    )
    for name, offset in (("real", 8), ("fake", 33)):
        code += (
            f"\ndef {name} (c : Request) (d : Dims) : List Slot :=\n  ["
            + ",\n   ".join(terms[offset : offset + 25])
            + "]\n"
        )
    code += "\nstructure Launch where\n" + "".join("  " + k + " : Bool\n" for k in OPERATIONS)
    code += "\ndef launched (c : Request) : Launch :=\n  ⟨" + ",\n   ".join(terms[58:]) + "⟩\n"
    print(f"LayerNormMLP overlap: {len(rows)} BF16 sequence-parallel training profiles")
    return code + "\nend NormMLP.Overlap\n"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The extractor requires assertions")
    Path("ExtractedNormMLPOverlap.lean").write_text(emit())
