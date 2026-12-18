# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute quantized LayerNormMLP operators and independently trace their TensorSpec twins."""

from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import blocks
import check_admission as api
from abstract import B, F, Tensor
from correctness import INPUTS, column
from layers.NormLinear.correctness_support import snapshot

M, K, H = 128, 256, 384


class Value(Tensor):
    def __init__(self, shape, term="", dtype=B):
        super().__init__(tuple(shape), dtype)
        self.term = term
        self.requires_grad = True

    def to(self, dtype):
        return self if dtype == self.dtype else Value(self.shape, self.term, dtype)

    def numel(self):
        assert self.ndim == 1
        return self.shape[0]

    def __add__(self, other):
        assert self.shape == other.shape
        return Value(self.shape, f"({self.term} + {other.term})")

    def sum(self, dim):
        assert dim == tuple(range(self.ndim - 1))
        return Value(self.shape[-1:], f"(db {self.term})")


def option(t):
    return "none" if t is None else f"(some {t.term})"


def gemm(
    a,
    ta,
    b,
    tb,
    out,
    q,
    dtype,
    bias,
    bdtype,
    gelu,
    gelu_in,
    grad,
    workspace,
    size,
    accumulate,
    **kw,
):
    assert q is out is kw["C"] is kw["comm_overlap"] is gelu_in is None
    assert dtype == bdtype == B and not gelu and not accumulate
    assert kw["alpha"] == 1 and kw["beta"] == 0
    assert hasattr(a, "_quantizer") and hasattr(b, "_quantizer")
    width = b.shape[1] if tb else a.shape[0]
    idx = "t₂" if width == K else "t₁"
    if ta:
        assert not grad and not tb and a.shape[1] == b.shape[1]
        shape = (b.shape[0], a.shape[0])
        expr = f"({idx}.tn {a.term} {b.term} {option(bias)})"
    elif tb:
        assert a.shape[0] == b.shape[0] and bias is None
        shape = (b.shape[1], a.shape[1])
        expr = f"({idx}.nt {a.term} {b.term})"
    else:
        assert grad and a.shape[0] == b.shape[1] and bias is None
        shape = (b.shape[0], a.shape[1])
        expr = f"({idx}.nn {a.term} {b.term} none)"
    return Value(shape, expr), None, None, None


def setup():
    env = api.setup()
    blocks.install(env)
    env["NVFP4TensorStorage"]._row_scaled_nvfp4 = False
    env["torch"].device = lambda d: d
    env["_NATIVE_GEMM_INPUT_STORAGES"] = env["QuantizedTensorStorage"]
    env["torch"].empty = lambda *shape, dtype, device: Value(
        shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape, dtype=dtype
    )
    tex = env["tex"]

    def record(a, ta, b, tb, *rest, **kw):
        if not tb:
            i = 2 if a.shape[0] == K else 1
            env["operands"]["w" + str(i) if ta else "d" + str(i)] = a.term
        return gemm(a, ta, b, tb, *rest, **kw)

    tex.generic_gemm = record

    def cast(x, q, out=None, noop=None):
        assert noop is None
        y = (
            (q.storage(x, q) if hasattr(q, "storage") else env["Float8TensorStorage"](x, q))
            if out is None
            else out
        )
        y.term = f"(q.{q.role} {x.term})"
        return y

    tex.quantize = cast
    tex.bgrad_quantize = lambda g, q: (g.sum((0,)), cast(g, q))
    for _, (name, _) in blocks.TYPES.items():
        env[name].quantize_impl = lambda q, x: cast(x, q)

    def norm(x, w, b, eps, out, q, dtype, margin, center):
        env["stats"] = f"(p.norm c.rms false a.eps {x.term} {w.term} {option(b)})"
        y = Value(x.shape, "s.y")
        return (
            (y if q is None else cast(y, q)),
            (None if b is None else Value((M,), "s.mean", F)),
            Value((M,), "s.inv", F),
        )

    tex.layernorm_fwd = norm
    tex.rmsnorm_fwd = lambda x, w, *rest: norm(x, w, None, *rest)

    def normback(g, x, mu, inv, w, *args):
        assert g.shape == x.shape
        term = f"(p.normBack c.rms false {g.term} {x.term} {option(mu)} {inv.term} {w.term})"
        return (
            Value(x.shape, term + ".dx"),
            Value(w.shape, term + ".dgamma"),
            Value(w.shape, term + ".dbeta"),
        )

    tex.layernorm_bwd = normback
    tex.rmsnorm_bwd = lambda g, x, *rest: normback(g, x, None, *rest)[:2]

    def act(x, q):
        y = Value((x.shape[0], H), f"(p.act c.act {x.term})")
        return y if q is None else cast(y, q)

    def pull(g, x, q):
        assert g.shape == (x.shape[0], H)
        y = Value(x.shape, f"(p.actBack c.act {g.term} {x.term})")
        return y if q is None else cast(y, q)

    for act_name in ("relu", "swiglu"):
        env["_ACT_FUNCS"][act_name] = act, pull, None
    return env


def configure(env, recipes, recipe, c):
    torch = env["torch"]
    torch.is_grad_enabled = lambda: c.train
    torch.compiler.is_compiling = lambda: True
    env["nonTN"] = c.nonTN
    name = "block" if recipe in blocks.BLOCK_FP8 else ("nv4" if recipe.startswith("nv") else recipe)
    m = env["LayerNormMLP"](
        K,
        H,
        activation="swiglu" if c.gate else "relu",
        normalization="RMSNorm" if c.rms else "LayerNorm",
        bias=c.bias,
        return_layernorm_output=c.aux,
        params_dtype=F if c.w32 else B,
    )
    options = {}
    if name == "block":
        options = dict(
            x_block_scaling_dim=2 if recipe == "block2Input" else 1,
            w_block_scaling_dim=2 if recipe == "block2Weight" else 1,
            grad_block_scaling_dim=2 if recipe == "block2Grad" else 1,
        )
    api.precision(env, m, recipes[api.RECIPES[name]](**options))
    if recipe != "current":
        for key, group in m.quantizers.items():
            for i, old in enumerate(group):
                role = {"x": "input", "g": "grad", "w": "weight", "y": "output"}[old.role[0]]
                q = blocks.quantizer(env, recipe, role)
                q.role = old.role
                group[i] = q
    m.is_fsdp2 = c.sharded
    m.fc1_weight.requires_grad = c.dw1
    m.fc2_weight.requires_grad = c.dw2
    for i, present in [(1, c.present1), (2, c.present2)]:
        if present:
            key = f"fc{i}_weight"
            q = m.quantizers["scaling_fwd"][1 if i == 1 else 4]
            q.set_usage(rowwise=True, columnwise=True)
            w = getattr(m, key)
            cached = env["tex"].quantize(w, q)
            cached.term = f"a.cached{i}"
            m._fp8_workspaces[key] = cached
    for name, p in m.named_parameters():
        p.term = (
            "a."
            + {
                "fc1_weight": "w₁",
                "fc2_weight": "w₂",
                "layer_norm_weight": "gamma",
                "layer_norm_bias": "beta",
                "fc1_bias": "b₁",
                "fc2_bias": "b₂",
            }[name]
        )
    x = Value((M, K), "a.x", F if c.x32 else B)
    return m, x


def observe(env, recipes, recipe, c, fake):
    env["operands"] = {}
    m, x = configure(env, recipes, recipe, c)
    side = "fake" if fake else "impl"
    slots = []
    values = []
    outputs = []
    aliases = {}

    def convert(t):
        return env["to_tensor_spec"](t) if fake and t is not None else t

    def operator(args):
        env["torch"].is_grad_enabled = lambda: False
        aliases.update(
            {
                n: convert(getattr(args, n))
                for n in [*INPUTS, "fc1_weight_workspace", "fc2_weight_workspace"]
            }
        )
        a = replace(args, **aliases)
        y, z, w1, w2, saved, attrs = env["_layernorm_mlp_forward_" + side](a)
        outputs.extend((y, z))
        assert args.activation == ("swiglu" if c.gate else "relu")
        assert args.eps == 1e-5 and not args.zero_centered_gamma
        if fake:
            assert y.requires_grad == c.train and (z is None or z.requires_grad == c.train)
        if not fake:
            values.extend((env["stats"], y.term, option(z)))
        slots.extend(snapshot((y, z, w1, w2), aliases, {}))
        aliases.update(ln_out=z, new_fc1_weight_workspace=w1, new_fc2_weight_workspace=w2)
        if not c.train:
            assert saved is None and attrs is None
            slots.extend(["none"] * 35)
            return y, z, w1, w2
        slots.extend(snapshot(saved, aliases, {}, attrs["saved_tensor_aliases"]))
        b = env["LayerNormMLPBwdArgs"]()
        restored = env["_layernorm_mlp_setup_ctx"](b, a, (y, z, w1, w2), attrs, saved)
        b.set_saved_tensors(restored)
        slots.extend(snapshot(restored, aliases, {}))
        g = convert(Value(y.shape, "a.g"))
        gz = convert(Value(z.shape, "a.residual")) if z is not None else None
        b.setup_grad_outputs((g, gz, None, None))
        grads = env["_layernorm_mlp_backward_" + side](b)
        slots.extend(snapshot(grads, aliases, {}))
        if not fake:
            values.extend(map(option, grads))
        return y, z, w1, w2

    env["_layernorm_mlp_op"] = operator
    out = m.forward(x, c.first if c.known else None)
    y, z = outputs
    if c.aux:
        assert out[0] is y and out[1] is z
    else:
        assert out is y and z is None
    if not fake:
        values.extend(env["operands"].get(k, "none") for k in ("w1", "w2", "d1", "d2"))
        values.extend(option(m._fp8_workspaces.get(f"fc{i}_weight")) for i in (1, 2))
    assert len(slots) == 39
    return slots, values


def profile(**kw):
    return NS(
        **(
            dict(
                train=True,
                aux=True,
                bias=True,
                rms=False,
                gate=False,
                dw1=True,
                dw2=True,
                known=False,
                first=False,
                present1=False,
                present2=False,
                sharded=False,
                w32=False,
                x32=False,
                nonTN=True,
            )
            | kw
        )
    )


MODES = "rms gate aux bias dw1 dw2".split()
CACHE = "sharded known first present1 present2 train w32 x32 nonTN".split()
RECIPES = ("current", *blocks.BLOCK_FP8, "mx8", "nv4")


def emit(env, recipes):
    atoms = {}
    values = {}
    definitions = []

    def terms(slots):
        return [atoms.setdefault(slot, "v" + str(len(atoms))) for slot in slots]

    def project(rows, names, start, stop):
        return [column(rows, i, names) for i in range(start, stop)]

    def slots(label, params, rows, names):
        for offset, side in ((0, "real"), (39, "fake")):
            cols = project(rows, names, offset, offset + 39)
            code = ",\n   ".join(cols)
            definitions.append(f"def {side}{label} {params} : List Slot :=\n  [{code}]")

    for recipe in RECIPES:
        rows = {}
        for flags in product((False, True), repeat=len(MODES) + 1):
            c = profile(**dict(zip(["train", *MODES], flags)))
            real, observed = observe(env, recipes, recipe, c, False)
            fake, _ = observe(env, recipes, recipe, c, True)
            rows[flags] = terms(real + fake)
            if c.train:
                assert values.setdefault(flags[1:], observed) == observed
        slots(recipe, "(train : Bool) (c : Profile)", rows, ["train", *["c." + k for k in MODES]])

    header = "inductive Recipe where\n  | " + " | ".join(RECIPES)
    for side in ("real", "fake"):
        dispatch = [f"  | .{r} => {side}{r}" for r in RECIPES]
        definitions.append(
            f"def {side} : Recipe → Bool → Profile → List Slot\n" + "\n".join(dispatch)
        )

    rows, weights = {}, {}
    for flags in product((False, True), repeat=len(CACHE)):
        c = profile(**dict(zip(CACHE, flags)))
        real, observed = observe(env, recipes, "current", c, False)
        fake, _ = observe(env, recipes, "current", c, True)
        rows[flags] = terms(real + fake)
        ws = [
            s.replace("(q.w1 a.w₁)", "w1").replace("(q.w2 a.w₂)", "w2").replace("a.cached", "old")
            for s in observed[-6:]
        ]
        for i in (2, 3):
            if ws[i] != "none":
                ws[i] = "(some " + ws[i] + ")"
        weights[flags] = ws
    axes = ["c." + k for k in CACHE]
    slots("Cache", "(c : Cache)", rows, axes)
    w = project(weights, axes, 0, 6)
    definitions.append(
        """def used {A B : Type} (c : Cache) (w1 old1 : A) (w2 old2 : B) : Operands A B :=
  ⟨"""
        + ",\n   ".join(w)
        + "⟩"
    )
    stats, *fields = project(values, ["c." + k for k in MODES], 0, 10)
    definitions.append(
        """def executed {m k n h : ℕ} (p : Layers m k n h) (t₁ : Tex n k) (t₂ : Tex k h)
    (q : Quantizers m k n h) (c : Profile) (a : Inputs m k n h) : Values m k n h :=
  let s := """
        + stats
        + "\n  ⟨"
        + ",\n   ".join(fields)
        + "⟩"
    )

    source = (
        "import NormMLPQuantizedSpec\nnamespace NormMLP.Quantized\nopen Joint TELinear NormMeta\n"
    )
    slots_code = "\n".join(f"def {name} : Slot := {slot}" for slot, name in atoms.items())
    print(
        f"LayerNormMLP quantized: {len(RECIPES)*len(values)*2} recipe profiles and"
        f" {len(rows)} cache profiles, {len(atoms)} unique slots"
    )
    return "\n\n".join([source, header, slots_code, *definitions, "end NormMLP.Quantized\n"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The extractor requires assertions")
    Path("ExtractedNormMLPQuantized.lean").write_text(emit(setup(), api.recipe_classes()))
