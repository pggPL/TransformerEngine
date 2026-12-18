# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run public grouped dispatch through both GEMM wrappers to the native calls."""

import itertools
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import check_quantized as q
import extract
from abstract import load
from extract import B, N, SIZES, Buffer, Group

FLAGS = "bias dx dw save high dequant".split()


def direction(t, usage):
    if not isinstance(t, q.Storage):
        return t
    if usage == "rowwise":
        assert t._rowwise_data is not None
        return t
    assert usage == "columnwise" and t._columnwise_data is not None
    role = t._quantizer.role
    term = t.term.replace(f"(q.{role} ", f"(q.{role}c ")
    assert term != t.term
    return Buffer(t.shape, term)


def layout(a, b):
    return ("T" if a else "N") + ("T" if b else "N")


def discrete(
    a, ta, b, tb, out, dtype, sizes, bias, bias_dtype, single, gelu, grad, workspace, size, acc, sm
):
    assert dtype == bias_dtype == B and size == 4 and sm == 1 and not any(gelu)
    _, db, _ = extract.gemm(
        a,
        b,
        out,
        [],
        dtype,
        layout(ta, tb),
        m_splits=sizes,
        bias=bias,
        use_bias=any(bias),
        single_output=single,
        grad=grad,
        accumulate=acc,
    )
    return db if grad else bias


def native(route):
    def run(a, ta, b, tb, out, bias, scales, alpha, beta, setup, scratch, sm, acc):
        assert scales is alpha is beta is None
        assert setup == N and scratch == layout(ta, tb) and sm == 1
        assert (route == "in") == isinstance(a, list)
        assert (route == "out") == isinstance(out, list)
        weights = a if isinstance(a, list) else a.quantized_tensors
        dest = (
            out
            if isinstance(out, list)
            else out.quantized_tensors if scratch == "NT" else [out.rowwise_data]
        )
        extract.gemm(
            [direction(t, "rowwise" if ta else "columnwise") for t in weights],
            [direction(t, "columnwise" if tb else "rowwise") for t in b.quantized_tensors],
            dest,
            [],
            B,
            scratch,
            m_splits=SIZES,
            grad=scratch != "TN",
            accumulate=acc,
            bias=bias.quantized_tensors if bias is not None else None,
            use_bias=bias is not None,
            single_output=scratch != "NT",
        )
        return out

    return run


def setup():
    env = q.configure()
    Group.num_tensors = N
    Group.row_scaled_nvfp4 = False
    q.Storage._row_scaled_nvfp4 = False
    env.update(
        os=NS(getenv=lambda name, default: "0"),
        itertools=itertools,
        is_custom=lambda _: False,
        _unwrap_tensor=direction,
        _empty_tensor=Buffer,
        TE_DType={B: B},
        get_sm_count=lambda: 1,
        get_cublas_workspace=lambda *_: [Buffer((4,))],
        _get_grouped_gemm_setup_workspace=lambda _, n: n,
        _get_grouped_cublas_workspace=lambda _, key: key,
    )
    load(
        env,
        "cpp_extensions/gemm.py",
        [
            "_is_nvfp4_row_scaled_tensor",
            "_is_row_scaled_nvfp4",
            "general_grouped_gemm",
            "general_grouped_gemm_for_grouped_tensor",
        ],
    )
    tex = env["tex"]
    tex.te_general_grouped_gemm = discrete
    tex.te_general_grouped_gemm_for_discrete_in = native("in")
    tex.te_general_grouped_gemm_for_discrete_out = native("out")
    tex.te_general_grouped_gemm_for_grouped_tensor = native("packed")
    saved_env = dict(torch=NS(Tensor=(Buffer, tuple, list)))
    helpers = load(
        saved_env,
        "quantized_tensor.py",
        ["prepare_for_saving", "restore_from_saved", "restore_from_func_ctx"],
    )

    def restore(ctx):
        ctx.saved_tensors = ctx.saved
        result = helpers["restore_from_func_ctx"](ctx)
        assert ctx.tensor_objects is None
        return result

    env.update(prepare_for_saving=helpers["prepare_for_saving"], restore_from_func_ctx=restore)
    encode = q.grouped

    def encode_with_device(*args, **kwargs):
        value = encode(*args, **kwargs)
        for key in ["rowwise_data", "columnwise_data"]:
            if getattr(value, key) is True:
                setattr(value, key, NS(device=NS(index=0)))
        return value

    q.grouped = tex.group_quantize = encode_with_device
    return env


def plain(env):
    rows = []
    for bits in product((False, True), repeat=len(extract.FLAGS)):
        c = NS(**dict(zip(extract.FLAGS, bits)))
        # Cover both native selectors and exercise absent microbatch markers.
        raw = extract.run(
            env,
            c,
            c.first if c.first or c.save else None,
            c.grouped and c.prior,
            c.grouped and c.bias and c.save,
        )
        rows.append(extract.normalized(raw))
    lines = [
        "def plain {e : Nat} {X Y W : Type} [Add W] (k : Kernels X Y W) (c : Config)",
        "    (p : Packed e X Y W) : TEGrouped.Result X Y W where",
    ]
    for field in rows[0]:
        term = extract.branch([r[field] for r in rows], extract.FLAGS)
        lines.append(f"  {field} := {term}")
    return lines


def main():
    env = setup()
    rows = []
    count = 0
    for bits in product((False, True), repeat=len(FLAGS)):
        c = NS(**dict(zip(FLAGS, bits)), cache=True, first=True, present=False)
        common = None
        for kind, c.grouped, single in q.profiles(c):
            for c.fuse, c.delay in product((False, True), repeat=2) if c.dw else [(False, False)]:
                result = q.run(env, c, kind, single)
                row = {k: q.schema(k, result[k]) for k in ("y", "dx", "dw", "db")}
                if common is None:
                    common = row
                assert common == row, (c, kind, row, common)
                count += 1
        rows.append(common)
    print(f"Grouped GEMM directions: {count} runs, {len(rows)} normalized profiles")
    lines = [
        "import GroupedDispatchSpec",
        "namespace GroupedDispatch",
        "open TEGrouped GroupedQuantized",
        "def python {X Y W : Type} (k : Kernels X Y W) (q : Directions X Y W)",
        "    (c : Flags) (a : Args X Y W) : Products X Y W where",
    ]
    for field in rows[0]:
        term = extract.branch([row[field] for row in rows], FLAGS)
        lines.append(f"  {field} := {term}")
    lines.extend(plain(env))
    lines.append("end GroupedDispatch")
    Path("ExtractedGroupedDispatch.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
