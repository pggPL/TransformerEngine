# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute TransformerLayer and its dropout helpers with symbolic sublayer results."""

import ast
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, discard, load

PROB = 0.125
RATE = 0.25


def boolean(value):
    assert isinstance(value, bool)
    return str(value).lower()


@dataclass
class Value:
    term: str
    empty: bool = False
    shape = (8, 2, 64)
    ndim = len(shape)
    dtype = "fp32"
    device = "cuda"

    def __bool__(self):
        raise TypeError("Tensor-dependent branch")

    def __add__(self, other):
        assert not self.empty and not other.empty
        return Value(f"(n.add {self.term} {other.term})")

    def __radd__(self, keep):
        assert keep == 1 - RATE
        return Value("n.keep") + self

    def floor_(self):
        self.term = f"(n.floor {self.term})"
        return self

    def div(self, keep):
        assert keep == 1 - RATE
        return Value(f"(n.div {self.term} n.keep)")

    def __mul__(self, other):
        return Value(f"(n.mul {self.term} {other.term})")

    def contiguous(self):
        return self

    def numel(self):
        return 0 if self.empty else 1


def dropout(x, p, training):
    assert p == PROB
    return Value(f"(n.dropout i {boolean(training)} {x.term})")


def rand(shape, dtype, device):
    assert shape == (8, 1, 1) and dtype == Value.dtype and device == Value.device
    return Value("(n.rand i)")


def setup():
    env = dict(
        torch=NS(
            nn=NS(Module=object, functional=NS(dropout=dropout)),
            rand=rand,
            enable_grad=nullcontext,
            get_default_dtype=lambda: "fp32",
        ),
        jit_fuser=lambda f: f,
        gpu_autocast_ctx=lambda enabled: nullcontext(),
        te_device_type=lambda: "cuda",
        get_default_init_method=lambda: discard,
        torch_is_autocast_gpu_enabled=lambda: False,
        CPLoadBalancingStrategy=NS(DUAL_CHUNK_SWAP=None),
        TransformerEngineBaseModule=NS(_validate_name=discard),
        LayerNorm=lambda *a, **k: lambda x: Value(f"(p.finish {x.term})"),
        RMSNorm=None,
    )
    for stmt in ast.parse((ROOT / "constants.py").read_text()).body:
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) in (
            "LayerTypes",
            "AttnMaskTypes",
        ):
            env[stmt.targets[0].id] = ast.literal_eval(stmt.value)
    env["dpa_utils"] = NS(
        **load(env, "attention/dot_product_attention/utils.py", ["check_set_window_size"])
    )
    load(
        env,
        "jit.py",
        [
            "bias_dropout_add",
            "get_bias_dropout_add",
            "bias_dropout_add_fused_train",
            "bias_dropout_add_fused_train_",
            "bias_dropout_add_fused_inference",
            "bias_dropout_add_fused_inference_",
        ],
    )
    load(env, "transformer.py", ["DropPath", "TransformerLayer"])
    return env


def residual(env, train, fusion, export, path, bias):
    env["is_in_onnx_export_mode"] = lambda: export
    layer = NS(training=train, bias_dropout_fusion=fusion, hidden_dropout=PROB)

    def drop_path(x):
        return Value(f"(pyDropPath n i true {boolean(train)} {x.term})")

    return (
        env["TransformerLayer"]
        ._bias_dropout_add(layer, Value("x"), bias, Value("skip"), drop_path if path else None)
        .term
    )


def trace(env, decoder, post, final, parallel, bias, path, train, fusion, export):
    statements = []
    index = 0

    def bind(expr):
        name = f"v{len(statements)}"
        statements.append(f"let {name} := {expr}")
        return name

    def child(*args, bias, return_bias, return_layernorm_output, attention_type=None, **kw):
        name = {"self": "attention", "cross": "cross", None: "mlp"}[attention_type]
        norm = kw.get("input_layernorm", True)
        flags = [bias, return_bias] if name == "mlp" else [norm, bias, return_bias]

        def call(x, **kwargs):
            memory = " " + kwargs["encoder_output"].term if name == "cross" else ""
            v = bind(f"p.{name} {' '.join(map(boolean, flags))} {x.term}{memory}")
            outputs = [Value(v + ".out")]
            if return_bias:
                outputs.append(Value(v + ".bias", empty=not bias))
            if norm and return_layernorm_output:
                outputs.append(Value(v + ".normalized"))
            return tuple(outputs) if len(outputs) > 1 else outputs[0]

        return call

    env.update(
        MultiheadAttention=child,
        LayerNormMLP=child,
        os=NS(getenv=lambda key, default: str(int(fusion))),
        is_in_onnx_export_mode=lambda: export,
    )
    try:
        layer = env["TransformerLayer"](
            64,
            128,
            4,
            layer_type="decoder" if decoder else "encoder",
            apply_residual_connection_post_layernorm=post,
            output_layernorm=final,
            parallel_attention_mlp=parallel,
            bias=bias,
            hidden_dropout=PROB,
            drop_path_rate=RATE if path else 0.0,
        )
    except ValueError as exc:
        if not str(exc).startswith("parallel_attention"):
            raise
        return "none"
    layer.training = train

    def bda(x, b, skip, drop_path=None):
        nonlocal index
        assert layer.training == train and layer.bias_dropout_fusion == fusion
        assert layer.hidden_dropout == PROB
        assert drop_path is None or drop_path.drop_prob == RATE
        arg = "none" if b is None or b.empty else f"(some {b.term})"
        v = bind(f"merge {index} {boolean(drop_path is not None)} {x.term} {arg} {skip.term}")
        index += 1
        return Value(v)

    layer._bias_dropout_add = bda
    result = layer.forward(Value("x"), encoder_output=Value("e"))
    return "\n    ".join(["", *statements, f"some {result.term}"])


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env = setup()
    lean = [
        "import TransformerSpec\n\nnamespace TETransformer\n",
        (
            "def pyDropPath {T : Type} (n : Native T) (i : Nat) (enabled training : Bool) (x : T) :"
            " T :="
        ),
        "  match enabled, training with",
    ]
    for enabled, train in product((False, True), repeat=2):
        module = env["DropPath"](RATE if enabled else 0.0)
        module.training = train
        y = module.forward(Value("x"))
        lean.append(f"  | {boolean(enabled)}, {boolean(train)} => {y.term}")
    lean.extend(
        [
            "\ndef pyResidual {T : Type} (n : Native T) (t : Runtime) (i : Nat) (path : Bool)",
            "    (x : T) (bias : Option T) (skip : T) : T :=",
            "  match t.training, t.fusion, t.exportMode, path, bias with",
        ]
    )
    for flags in product((False, True), repeat=4):
        absent = residual(env, *flags, None)
        assert residual(env, *flags, Value("b", empty=True)) == absent
        key = ", ".join(map(boolean, flags))
        lean.append(f"  | {key}, none => {absent}")
        lean.append(f"  | {key}, some b => {residual(env, *flags, Value('b'))}")

    lean.extend(
        [
            "\ndef pyForward {T : Type} (p : Children T)",
            "    (merge : Nat → Bool → T → Option T → T → T) (c : Config) (x e : T) : Option T :=",
            "  match c.decoder, c.post, c.finalNorm, c.parallel, c.bias, c.path with",
        ]
    )
    for flags in product((False, True), repeat=6):
        traces = {trace(env, *flags, *rt) for rt in product((False, True), repeat=3)}
        assert len(traces) == 1
        lean.append(f"  | {', '.join(map(boolean, flags))} => {traces.pop()}")
    lean.append("\nend TETransformer\n")
    Path("ExtractedTransformer.lean").write_text("\n".join(lean))
    print("TransformerLayer: 512 profiles, 48 bias/dropout/add traces, 4 DropPath traces")


if __name__ == "__main__":
    emit()
