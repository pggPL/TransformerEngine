# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace local delta attention through the cuDNN frontend call."""

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, discard, load
from symbolic import Flag

SRC = ROOT / "attention/linear_attention"
PUBLIC = {
    "gdn": "GatedDeltaNetAttention",
    "gdn2": "GatedDeltaNet2Attention",
    "gdp": "GatedDeltaProductAttention",
    "kda": "KimiDeltaAttention",
}
LAYOUTS = {"thd": ("T",), "bshd": ("B", "S"), "sbhd": ("S", "B")}
BOOL = (True, False)


@dataclass(frozen=True)
class Tensor:
    expr: str
    shape: tuple
    key: str = ""
    is_cuda = True
    device = "cuda"

    def contiguous(self):
        return self

    def transpose(self, i, j):
        assert (i, j) == (0, 1)
        a, b, *tail = self.shape
        return Tensor(f"(swap {self.expr})", (b, a, *tail))

    def reshape(self, *shape):
        if shape == ("B", "S", -1):
            assert self.shape == ("T", "H", "V")
            return Tensor(f"(dense s {self.expr})", ("B", "S", "HV"))
        if shape == ("T", -1):
            assert self.shape == ("T", "H", "V")
            return Tensor(f"(flatten s {self.expr})", ("T", "HV"))
        assert shape == (-1, *self.shape[2:])
        n, size = {("B", "S"): ("length", "T"), ("T", "N"): ("house", "TN")}[self.shape[:2]]
        return Tensor(f"(merge s.{n} {self.expr})", (size, *shape[1:]))


class Domain(str):
    key = "gate_domain"


class Offsets:
    def __sub__(self, value):
        assert value == 1
        return "B"


def meta(value):
    if value is None:
        return "none"
    assert value.key
    return f'(m "{value.key}")'


def array(terms):
    return "[" + ", ".join(terms) + "]"


class Trace:
    saved = None
    request = None

    def checkpoint(
        self, fn, *args, distribute_saved_activations, get_rng_state_tracker, tp_group, **kw
    ):
        assert (
            not distribute_saved_activations and get_rng_state_tracker is None and tp_group == "tp"
        )
        assert self.saved is None
        self.saved = array(map(meta, args))
        return fn(*args, **kw)

    def lengths(self, query, layout, cu):
        assert query.key == "query_layer" and cu is self.cu
        self.layout = layout
        return NS(shape=(Offsets(),), key="offsets"), None if layout == "thd" else "S"

    def op(self, *args, output_final_state, **kw):
        assert self.request is None
        count = 6 if self.variant == "gdn2" else 5
        tensors = array(t.expr for t in args[:count])
        extra = array(map(meta, args[count:]))
        options = array(f'("{k}", {meta(v)})' for k, v in sorted(kw.items()))
        self.request = (
            f"⟨.{self.variant}, .{self.layout}, {tensors}, {extra}, {options}, "
            f"{str(output_final_state).lower()}⟩"
        )
        return Tensor("y", ("T", "H", "V")), Tensor("_state", ())

    def render(self, out):
        y, state = out if isinstance(out, tuple) else (out, None)
        value = f"({y.expr}, {'some ' + state.expr if state is not None else 'none'})"
        if self.saved is not None:
            value = f"checkpoint {self.saved} {value}"
        return f"let (y, _state) := kernel {self.request}\n    {value}"


def program(variant):
    base = SRC / "base.py"
    source = SRC / f"{variant}.py"
    env = dict(
        no_torch_dynamo=lambda **kw: lambda fn: fn,
        _needs_eager_linear_attention=discard,
        contextmanager=contextmanager,
        nvtx_range_push=discard,
        nvtx_range_pop=discard,
    )
    load(env, base, ["_to_thd"])
    methods = load(
        env,
        base,
        [
            "prepare_forward",
            "prepare_forward_ctx",
            "end_forward",
            "_dispatch_attention",
            "_checkpointed_attention_forward",
        ],
        "LinearAttentionBase",
    )
    methods.update(load(env, source, ["forward"], PUBLIC[variant]))
    layer = type(PUBLIC[variant], (), methods)()
    layer.cp_group, layer.tp_group, layer.tp_size = None, "tp", 1
    adapter = load(env, base, ["_run"], "LinearAttentionKernelAdapter")
    adapter.update(load(env, source, ["forward", "_call_op"], f"_{variant.upper()}KernelAdapter"))
    impl = type("Adapter", (), adapter)()
    impl.scale, impl.num_householder = NS(key="scale"), NS(key="num_householder")
    impl._validate_inputs = impl._validate_initial_state = impl._validate_safe_gate_params = discard
    setattr(layer, variant + "_attention", impl.forward)

    def run(layout, checkpoint, final, override, options):
        trace = Trace()
        trace.variant = variant
        env["checkpoint"] = trace.checkpoint
        impl._resolve_cu_seqlens = trace.lengths
        impl._op = trace.op
        trace.cu = NS(key="cu") if layout == "thd" else None
        other = "sbhd" if layout == "thd" else "thd"
        layer.qkv_format = other if override else layout
        inputs = {}
        for key in ["query_layer", "key_layer", "value_layer", "g", "beta"]:
            tail = {"query_layer": ("K",), "key_layer": ("K",), "value_layer": ("V",)}.get(key, ())
            if (variant == "gdn2" and key in ("g", "beta")) or (variant == "kda" and key == "g"):
                tail = ("K",)
            expanded = variant == "gdp" and key in ("key_layer", "value_layer", "beta")
            shape = (*LAYOUTS[layout], *(("N",) if expanded else ()), "H", *tail)
            inputs[key] = Tensor(f'(x "{key}")', shape, key)
        if variant == "gdn2":
            inputs["w"] = Tensor('(x "w")', (*LAYOUTS[layout], "H", "V"), "w")
        out = layer.forward(
            **inputs,
            **options,
            qkv_format=layout if override else None,
            cu_seqlens=trace.cu,
            checkpoint_core_attention=checkpoint,
            output_final_state=final,
        )
        return trace.render(out)

    return run


def settings(variant):
    names = ["use_qk_l2norm_in_kernel"]
    optional = ["initial_state"]
    if variant != "gdn":
        names += ["use_beta_sigmoid_in_kernel", "allow_neg_eigval"]
    if variant == "gdn2":
        names += ["beta_guard"]
    if variant in ("gdp", "kda"):
        names += ["safe_gate"]
        optional += ["a_log", "dt_bias"]
    if variant == "kda":
        optional += ["gate_lower_bound"]
    for bits in product(BOOL, repeat=len(names) + len(optional)):
        flags = dict(zip(names, bits))
        if flags.get("allow_neg_eigval") and not flags["use_beta_sigmoid_in_kernel"]:
            continue
        if flags.get("beta_guard") and not flags["use_qk_l2norm_in_kernel"]:
            continue
        opts = {name: Flag(name, flags) for name in names}
        for key, present in zip(optional, bits[len(names) :]):
            opts[key] = NS(key=key) if present else None
        if "safe_gate" in flags:
            if not flags["safe_gate"]:
                if any(opts[key] for key in optional[1:]):
                    continue
                yield dict(opts, gate_domain=Domain("linear"))
            opts["gate_domain"] = Domain("log")
        yield opts


def main():
    lines = [
        "-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
        "--",
        "-- See LICENSE for license information.",
        "",
        "import DeltaSpec",
        "namespace Delta",
        "def extracted {α μ : Type} [Inhabited α] (s : Shape) (x : String → Tensor α)",
        "    (m : Metadata μ) (kernel : Kernel α μ) (checkpoint : Checkpoint α μ)",
        "    : Variant → Layout → Bool → Bool → Result α",
    ]
    count = 0
    for variant in PUBLIC:
        run = program(variant)
        for layout, checkpoint, final in product(LAYOUTS, BOOL, BOOL):
            term = None
            for override, options in product(BOOL, settings(variant)):
                result = run(layout, checkpoint, final, override, options)
                count += 1
                if term is None:
                    assert all(value is not None for value in options.values())
                    term = result
                expected = term
                for key, value in options.items():
                    if value is None:
                        expected = expected.replace(f'(m "{key}")', "none")
                assert result == expected, (variant, layout, options, result, expected)
            lines.append(
                f"  | .{variant}, .{layout}, {str(checkpoint).lower()}, {str(final).lower()} =>\n  "
                f"  {term}"
            )
    Path("ExtractedDelta.lean").write_text("\n".join([*lines, "end Delta", ""]))
    print(f"Delta attention: {count} local forward paths")


if __name__ == "__main__":
    main()
