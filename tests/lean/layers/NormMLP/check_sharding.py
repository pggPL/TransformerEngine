# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Observe the FSDP2 workspace lifecycle through the two dgrad GEMMs."""

from pathlib import Path
from unittest.mock import patch

import check_quantized as q
from check_admission import recipe_classes
from itertools import product

OPERANDS = {
    "a.w₁": ".first",
    "a.w₂": ".second",
    "(q.w1 a.w₁)": ".quantFirst",
    "(q.w2 a.w₂)": ".quantSecond",
}


def observe(env, recipes, c, fake):
    backward = env["_layernorm_mlp_backward_impl"]
    gemm = env["general_gemm"]
    quantize = env["tex"].quantize
    events = []
    failed = False

    def ordinary(env, module, recipe):
        env["FP8GlobalStateManager"].is_fp8_enabled = lambda: False

    def product(a, b, **kw):
        if kw.get("layout") == "NN":
            events.append(".dgrad " + (OPERANDS[a.term] if a is not None else ".missing"))
        return gemm(a, b, **kw)

    def generic(a, ta, b, tb, out, quant, dtype, bias, *args, **kw):
        if c.fp8:
            return q.gemm(a, ta, b, tb, out, quant, dtype, bias, *args, **kw)
        assert out is quant is None and dtype == q.B
        shape = (b.shape[1], a.shape[1]) if tb else (b.shape[0], a.shape[0] if ta else a.shape[1])
        grad = b.sum((0,)) if tb and bias is not None else None
        return q.Value(shape, "y"), grad, None, None

    def run(args):
        nonlocal failed
        try:
            return backward(args)
        except RuntimeError as err:
            if (
                "GEMM requested the columnwise representation" not in str(err)
                or events[-1] != ".dgrad .missing"
            ):
                raise
            failed = True
            return (None,) * 7

    def record(x, quant, *args, **kw):
        if quant.role.startswith("w"):
            events.append({"w1": ".cast .first", "w2": ".cast .second"}[quant.role])
        return quantize(x, quant, *args, **kw)

    profile = q.profile(**vars(c))
    with patch.object(q.api, "precision", q.api.precision if c.fp8 else ordinary), patch.object(
        env["tex"], "generic_gemm", generic
    ), patch.object(env["tex"], "quantize", record), patch.dict(
        env,
        general_gemm=product,
        _layernorm_mlp_backward_impl=run,
        clear_columnwise_cache=lambda w: events.append(".clear " + OPERANDS[w.term]),
    ):
        slots, _ = q.observe(env, recipes, "current", profile, fake)
    return slots, events, failed


KEYS = "sharded w32 fp8 x32 rms gate bias aux dw1 dw2 nonTN".split()


def emit():
    env, recipes = q.setup(), recipe_classes()
    rows = {}
    atoms = {}

    def compact(slots):
        return [atoms.setdefault(slot, "v" + str(len(atoms))) for slot in slots]

    failures = 0
    for flags in product((False, True), repeat=len(KEYS)):
        c = q.NS(**dict(zip(KEYS, flags)))
        real, events, fail = observe(env, recipes, c, False)
        fake, unseen, rejected = observe(env, recipes, c, True)
        assert not unseen and not rejected
        failures += fail
        order = "[" + ", ".join(events) + "]"
        rows[flags] = compact(real + fake) + [str(fail).lower(), order]
    names = ["c." + k for k in KEYS]
    impl = [q.column(rows, i, names) for i in range(39)]
    fake = [q.column(rows, i, names) for i in range(39, 78)]
    failure, order = (q.column(rows, i, names) for i in (78, 79))
    code = "import NormCorrectnessSupport\nnamespace NormMLP.Sharding\nopen NormMeta\n\n"
    code += "inductive Weight where\n  | first | second | quantFirst | quantSecond | missing\n\n"
    code += (
        "inductive Event where\n  | cast : Weight → Event\n  | dgrad : Weight → Event\n  | clear :"
        " Weight → Event\n\n"
    )
    code += "structure Profile where\n" + "".join("  " + k + " : Bool\n" for k in KEYS)
    code += "\n" + "\n".join(f"def {name} : Slot := {v}" for v, name in atoms.items())
    code += f"\n\ndef failed (c : Profile) : Bool := {failure}\n"
    code += f"\ndef events (c : Profile) : List Event := {order}\n"
    for name, slots in (("impl", impl), ("fake", fake)):
        code += (
            f"\ndef {name} (c : Profile) : List Slot × Option (List Slot) :=\n  (["
            + ",\n    ".join(slots[:32])
            + "],\n   "
        )
        code += (
            ("if failed c then none else " if name == "impl" else "")
            + "some ["
            + ",\n     ".join(slots[32:])
            + "])\n"
        )
    print(f"LayerNormMLP FSDP2: {len(rows)} profiles, {failures} missing dgrad operands")
    return code + "\nend NormMLP.Sharding\n"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The extractor requires assertions")
    Path("ExtractedNormMLPSharding.lean").write_text(emit())
