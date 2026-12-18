# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute the F16 fused attention operators and their separate TensorSpec implementations."""

import dataclasses
import math
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import Unsupported, discard, load
from extract import BASE, setup
from symbolic import explore, render

BACKENDS = BASE + "backends.py"
CPP = "cpp_extensions/fused_attn.py"
FORMATS = ("bshd", "sbhd", "thd")
PACKING = ("plain", "qkv", "qkvHead", "kv", "kvHead")


@dataclasses.dataclass(frozen=True)
class Dim:
    term: str

    def __str__(self):
        return self.term

    def __mul__(self, other):
        return self if other == 1 else Dim(f"({self} * {other})")

    def __rmul__(self, other):
        return self if other == 1 else Dim(f"({other} * {self})")


def dense(shape):
    return tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))


class Tensor:
    ndim = property(lambda t: len(t.shape))

    def __init__(self, shape, dtype, device, term=None, strides=None, **kw):
        self.shape = tuple(shape) if isinstance(shape, (tuple, list)) else (shape,)
        self.strides = tuple(strides) if strides else dense(self.shape)
        self.dtype, self.device, self.term = dtype, device, term
        self.requires_grad = True
        self.grad = None

    def dim(self):
        return self.ndim

    def __len__(self):
        return self.shape[0]

    def stride(self, dim=None):
        return self.strides if dim is None else self.strides[dim]

    def select(self, axis, index):
        return self.unbind(axis)[index]

    def reshape(self, *shape):
        assert self.ndim == 1 and shape == (1, -1, 1, 1)
        return Tensor((1, *self.shape, 1, 1), self.dtype, self.device, self.term)

    def numel(self):
        return math.prod(self.shape)

    def is_contiguous(self):
        return self.strides == dense(self.shape)

    def contiguous(self):
        return Tensor(self.shape, self.dtype, self.device, self.term)

    def zero_(self):
        return self

    def unbind(self, axis):
        def remove(xs):
            out = list(xs)
            del out[axis]
            return tuple(out)

        parts = tuple(
            Tensor(remove(self.shape), self.dtype, self.device, strides=remove(self.strides))
            for _ in range(self.shape[axis])
        )
        for i, t in enumerate(parts):
            t.parts = parts
            t.source = self
            if self.term == "packed":
                t.term = "x." + "qkv"[-len(parts) + i]
        return parts

    def as_strided(self, shape, strides):
        assert self is self.parts[0]
        assert tuple(shape) == self.source.shape and tuple(strides) == self.source.strides
        out = Tensor(shape, self.dtype, self.device, self.term, strides)
        out.parts = self.parts
        return out

    def __getitem__(self, index):
        if self.term == "rng":
            assert index in (slice(None, 1), slice(1, None))
            return Tensor((1,), self.dtype, self.device, "seed" if index.stop else "offset")
        assert index == slice(None, 3) and self.shape == (3,)
        return self

    def view(self, *shape):
        assert self.is_contiguous() and shape == (*self.shape[:-2], -1)
        return Tensor(
            (*shape[:-1], self.shape[-2] * self.shape[-1]), self.dtype, self.device, self.term
        )

    def to(self, dtype):
        return Tensor(self.shape, dtype, self.device, self.term)


class Backend(dict):
    @staticmethod
    def cast(x):
        return x


def split(tensor, axis, sizes):
    assert sizes == [1] * tensor.shape[axis]

    def squeezed(t, dim):
        assert dim == axis
        return t

    return tuple(NS(squeeze=partial(squeezed, t)) for t in tensor.unbind(axis))


def environment():
    env, owner = setup()
    env["owner"] = owner
    torch = env["torch"]
    torch.compiler.is_compiling = lambda: True
    torch.Tensor = Tensor
    torch.tensor = lambda xs, **kw: Tensor((len(xs),), term=tuple(xs), **kw)
    torch.empty = Tensor
    torch.empty_like = lambda t, **kw: t.contiguous()
    torch.contiguous_format = object()
    torch.cuda = NS(device=lambda _: nullcontext(), get_device_capability=lambda _: (9, 0))
    torch.float32, torch.int64, torch.int32 = ".fp32", ".int64", ".int32"
    torch.float16, torch.bfloat16 = "d.dtype", ".bf16"
    torch.amax = lambda t, dim: Tensor(
        tuple(n for i, n in enumerate(t.shape) if i not in dim), t.dtype, t.device
    )
    env.update(
        __name__=__name__,
        dataclass=dataclasses.dataclass,
        field=dataclasses.field,
        MXFP8TensorStorage=Unsupported,
        QuantizedTensorStorage=Unsupported,
        SplitAlongDim=NS(apply=split),
        Float8Quantizer=Unsupported,
        FusedAttnBackend=Backend(F16=1, No_Backend=0),
        _F16_RNG_ELTS_PER_THREAD=1,
        tex=NS(
            fused_attn_rng_state=lambda *_: Tensor((2,), ".int64", DEVICE, "rng"),
            cu_seqlens_to_actual_seqlens=lambda q, k, b: tuple(
                Tensor((b,), t.dtype, t.device, t.term) for t in (q, k)
            ),
        ),
        FP8GlobalStateManager=NS(get_fp8_recipe=lambda: None),
        get_nvtx_range_context=lambda *_: nullcontext(),
        nvtx_range_push=discard,
        nvtx_range_pop=discard,
        NVTE_CPU_OFFLOAD_V1=False,
        is_cpu_offload_enabled=lambda: False,
        prepare_for_saving=lambda *ts: (ts, None),
        restore_from_func_ctx=lambda ctx: ctx.saved_tensors,
        get_device_compute_capability=lambda: (9, 0),
        bucket=lambda n, *_: n,
        _import_cudnn_frontend=lambda: NS(backend_version=lambda: 92300),
        CPLoadBalancingStrategy=NS(DUAL_CHUNK_SWAP=None),
    )
    env["dataclasses"] = dataclasses
    load(env, "dynamo/tensor_spec.py", ["TensorSpec", "to_tensor_spec"])
    load(env, "dynamo/custom_op.py", ["_spec_view"])
    load(
        env,
        CPP,
        [
            "_formats",
            "_shape",
            "_raw",
            "_normalize",
            "_allocate",
            "_output_shape",
            "_allocate_gradients",
            "_prepare_inputs",
            "fused_attn_fwd",
            "fused_attn_bwd",
        ],
    )
    graph = load(env, CPP, ["__init__"], "_AttentionGraph")

    def bind(self, name, tensor, *args, **kwargs):
        self.tensors[name] = tensor

    env["_AttentionGraph"] = type(
        "Graph",
        (),
        dict(
            **graph,
            tensor=bind,
            stats=bind,
            add=bind,
            scalar=bind,
            execute=lambda graph: env["execute"](graph),
        ),
    )
    utils = load(env, BASE + "utils.py", ["get_qkv_format", "get_attention_quantizers"])
    vars(env["dpa_utils"]).update(utils)
    env["dpa_utils"].no_op_logger = owner.logger
    env["dpa_utils"].get_attention_backend = lambda _: (False, None, True, 1, False, None)
    load(
        env,
        BACKENDS,
        [
            "FusedAttnFwdArgs",
            "FusedAttnBwdArgs",
            "_fused_attn_qkv",
            "_fused_attn_forward_impl",
            "_fused_attn_forward_fake",
            "_fused_attn_setup_ctx",
            "_fused_attn_backward_impl",
            "_fused_attn_backward_fake",
            "_fused_attn_backward_op_impl",
            "_fused_attn_pack_grad",
            "_fused_attn_q_shape",
            "_fused_attn_stats_shape",
            "_needs_eager_fused_attention",
        ],
    )
    env["eager"] = NS(**load(env, BACKENDS, ["forward", "backward"], "FusedAttnFunc"))
    env["reentrant"] = NS(
        **load(env, "distributed.py", ["forward", "backward"], "_CheckpointFunction")
    )
    load(env, BACKENDS, ["forward"], "FusedAttention")
    return env


DEVICE = NS(type="cuda")


def metadata(t):
    if t is None:
        return "none"
    assert t.device is DEVICE
    shape = "[" + ", ".join(map(str, t.shape)) + "]"
    if t.is_contiguous():
        return f"(some (dense {shape} {t.dtype} d.device))"
    strides = "[" + ", ".join(map(str, t.strides)) + "]"
    return f"(some ⟨{shape}, {strides}, {t.dtype}, d.device⟩)"


def inputs(fmt, packing, dims=None):
    sq, sk, h, hg, tq, tk, dk, dv = dims or (
        Dim("d." + n) for n in ("sq", "sk", "h", "hg", "tq", "tk", "dk", "dv")
    )
    if packing.startswith("qkv"):
        sk, hg, tk = sq, h, tq
    if packing != "plain":
        dv = dk

    def shape(s, t, heads, width):
        return {
            "bshd": (2, s, heads, width),
            "sbhd": (s, 2, heads, width),
            "thd": (t, heads, width),
        }[fmt]

    q = Tensor(shape(sq, tq, h, dk), "d.dtype", DEVICE, "x.q")
    k = Tensor(shape(sk, tk, hg, dk), "d.dtype", DEVICE, "x.k")
    v = Tensor(shape(sk, tk, hg, dv), "d.dtype", DEVICE, "x.v")
    kwargs = dict(qkv_format=fmt, max_seqlen_q=sq, max_seqlen_kv=sk)
    layout = "_".join([fmt] * 3)
    if packing != "plain":
        count = 3 if packing.startswith("qkv") else 2
        axis = -2 if packing.endswith("Head") else -3
        packed = list(k.shape)
        packed.insert(len(packed) + axis + 1, count)
        buf = Tensor(packed, "d.dtype", DEVICE, "packed")
        layout = fmt[: axis + 1] + str(count) + fmt[axis + 1 :]
        kwargs["qkv_interleave_dim"] = axis
        if count == 3:
            kwargs["qkv_layer"] = buf
            q, k, v = None, None, None
        else:
            kwargs["kv_layer"] = buf
            layout = fmt + "_" + layout
            k, v = None, None
    return (q, k, v), kwargs, layout, (hg, dk, dv)


def slot(t):
    return "0" if t is None else t.term


def run(env, fmt, packing, flags, mode, *, dims=None, build=None):
    c = NS(**flags)
    qkv, kw, layout, (hg, dk, dv) = inputs(fmt, packing, dims)
    env["QKVLayouts"] = (layout,)
    env["uses_ragged_attention_graph"] = lambda _: bool(c.ragged)
    layer = NS(
        training=True,
        attention_dropout=0.1 if c.dropout else 0.0,
        attention_dropout_ctx=nullcontext,
        softmax_scale=0.125,
        layer_number=1,
        use_FAv2_bwd=False,
        deterministic=False,
        attention_type="self" if packing.startswith("qkv") else "cross",
        return_max_logit=fmt != "thd" and bool(c.maximum),
        softmax_type="learnable" if c.offset else "vanilla",
    )
    kw.update(
        cu_seqlens_q=Tensor((3,), ".int32", DEVICE, "cuQ"),
        cu_seqlens_kv=Tensor((3,), ".int32", DEVICE, "cuKV"),
        attn_mask_type="padding" if fmt == "thd" else "no_mask",
        checkpoint_core_attention=mode == "checkpoint",
        core_attention_bias_type="post_scale_bias" if c.bias else "no_bias",
        core_attention_bias=(
            Tensor(
                (1, dims[2] if dims else Dim("d.h"), kw["max_seqlen_q"], kw["max_seqlen_kv"]),
                "d.dtype",
                DEVICE,
                "x.bias",
            )
            if c.bias
            else None
        ),
    )
    env["_attention_backends"] = dict(backend_selection_requires_update=True, attention_params=None)
    env["torch"].compiler.is_compiling = lambda: mode not in ("eager", "checkpoint")
    if build is None:
        owner = env["owner"]
        vars(owner).update(
            vars(layer),
            cp_group=None,
            fused_attention=partial(env["forward"], layer),
            num_gqa_groups_per_partition=hg,
            hidden_size_per_attention_head_k=dk,
            hidden_size_per_attention_head_v=dv,
            softmax_offset=Tensor((Dim("d.h"),), ".fp32", DEVICE, "x.offset") if c.offset else None,
        )
    else:
        owner = build(layer, qkv, kw)
    observations = []
    terms = []
    gradients = []

    def execute(graph):
        p = graph.params
        ts = graph.tensors
        operands = [slot(ts.get(name)) for name in ("q", "k", "v", "bias", "sink")]
        terms.append("⟨" + ", ".join(operands) + "⟩")
        assert p["cu_seqlens_q"].term == "cuQ" and p["cu_seqlens_kv"].term == "cuKV"
        assert p["dropout"] == layer.attention_dropout and ts["attn_scale"].term == (0.125,)
        if c.dropout:
            assert ts["seed"].term == "seed" and ts["offset"].term == "offset"
        if fmt == "thd":
            assert ts["seq_q"].term == "cuQ" and ts["seq_kv"].term == "cuKV"
        if graph.backward:
            assert ts["stats"].term == "stats" and p["rng_state"].term == "rng"
            terms.extend((ts["o"].term, ts["do"].term))
            for key, role in zip(
                ("dq", "dk", "dv", "dbias", "dsink"), ("q", "k", "v", "bias", "offset")
            ):
                if key in ts:
                    ts[key].term = f"z.{role}"
        else:
            ts["o"].term = "original" if mode == "checkpoint" and not eager_calls else "y"
            ts["stats"].term = "stats"

    env["execute"] = execute

    def materialize(t):
        return t.create_tensor() if isinstance(t, env["TensorSpec"]) else t

    def specs(obj):
        names = [
            f.name for f in dataclasses.fields(obj) if isinstance(getattr(obj, f.name), Tensor)
        ]
        return env["_spec_view"](obj, names)

    def op(args):
        fake_result = env["_fused_attn_forward_fake"](specs(args))
        if mode == "fake":
            out, maximum, saved, attrs = fake_result
        else:
            out, maximum, saved, attrs = env["_fused_attn_forward_impl"](args)
            if mode != "real":
                attrs = fake_result[-1]
        out, maximum = materialize(out), materialize(maximum)
        saved = tuple(map(materialize, saved))
        bwd = env["FusedAttnBwdArgs"]()
        restored = env["_fused_attn_setup_ctx"](bwd, args, (out, maximum), attrs, saved)
        bwd.setup_saved_tensors(NS(saved_tensors=restored))
        dy = Tensor(out.shape, out.dtype, out.device, "g")
        bwd.grad_output = dy
        fn = "_fused_attn_backward_fake" if mode == "fake" else "_fused_attn_backward_op_impl"
        grads = tuple(map(materialize, env[fn](specs(bwd) if mode == "fake" else bwd)))
        observations.extend((out, maximum, *saved, *restored, *grads))
        if mode != "fake":
            dq, dk, dv, db, ds, dqkv, dkv = grads
            if dqkv is not None:
                dq, dk, dv = dqkv.parts
            if dkv is not None:
                dk, dv = dkv.parts
            gradients.extend(map(slot, (dq, dk, dv, db, ds)))
        return out, maximum

    eager_calls = []

    def eager(*args):
        ctx = NS()
        ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)
        out = env["eager"].forward(ctx, *args)
        primary = out[0] if isinstance(out, tuple) else out
        if mode == "checkpoint":
            eager_calls.append((ctx, args[:5], primary))
            return out
        dy = Tensor(primary.shape, primary.dtype, primary.device, "g")
        *grads, meta = env["eager"].backward(ctx, dy)
        assert meta is None
        gradients.extend(map(slot, grads))
        return out

    env["_fused_attn_op"] = op
    env["FusedAttnFunc"] = NS(apply=eager)
    if mode == "checkpoint":
        terms.extend(checkpoint(env, owner, qkv, kw, eager_calls))
        return tuple(terms)
    y = owner.forward(*qkv, **kw)
    out, maximum = y if isinstance(y, tuple) else (y, None)
    if mode == "eager" or mode == "values":
        return (*terms, out.term, *gradients)
    observations.extend((out, maximum))
    return tuple(map(metadata, observations))


def checkpoint(env, owner, qkv, kw, calls):
    def backward(outputs, incoming):
        context, params, out = calls[-1]
        assert outputs[0].term == out.term
        dy = Tensor(out.shape, out.dtype, out.device, incoming[0].term)
        *grads, meta = env["eager"].backward(context, dy)
        assert meta is None
        for param, grad in zip(params, grads, strict=True):
            if param is not None:
                param.grad = grad

    torch = env["torch"]
    torch.autograd = NS(_is_checkpoint_valid=lambda: True, backward=backward)
    torch.no_grad = torch.enable_grad = nullcontext
    torch.is_tensor = lambda t: isinstance(t, Tensor)
    torch.get_rng_state = torch.set_rng_state = discard
    env["FP8GlobalStateManager"].is_fp8_enabled = lambda: False
    env.update(
        _get_cuda_rng_state=discard,
        _set_cuda_rng_state=discard,
        _get_active_autocast_contexts=lambda: (nullcontext(), nullcontext()),
        noop_context_fn=lambda: (nullcontext(), nullcontext()),
        autocast=lambda **kw: nullcontext(),
        activation_recompute_forward=lambda **kw: nullcontext(),
        detach_variable=lambda xs: tuple(t.contiguous() for t in xs),
    )
    ctx = NS(needs_input_grad=(True,))
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)

    def reentrant(
        fn, *args, distribute_saved_activations, get_rng_state_tracker, tp_group, **kwargs
    ):
        return env["reentrant"].forward(
            ctx,
            fn,
            distribute_saved_activations,
            get_rng_state_tracker,
            tp_group,
            None,
            kwargs,
            *args,
        )

    env["checkpoint"] = reentrant
    y = owner.forward(*qkv, **kw)
    outputs = y if isinstance(y, tuple) else (y,)
    upstream = [
        Tensor(t.shape, t.dtype, t.device, "g" if i == 0 else "0") for i, t in enumerate(outputs)
    ]
    grads = env["reentrant"].backward(ctx, *upstream)
    assert len(calls) == 2 and grads[:6] == (None,) * 6
    return [
        outputs[0].term,
        *map(slot, grads[6:]),
        *(slot(t.grad) if t is not None else "0" for t in calls[-1][1][3:]),
    ]


def value_definition(name, mode, terms, profile="Flags"):
    args, *rest = map(render, terms)
    replay = ""
    if mode == "checkpoint":
        replay = f"\n  let original := y\n  let y := o.run {rest.pop(0)}"
    saved, out, dy, value, *grad = rest
    return (
        f"\ndef {name} {{T : Type}} [Zero T] (o : Native T) (c : {profile}) (x : Args T) (g : T) :"
        f" Result T :=\n  let y := o.run {args}{replay}\n  let z := o.pull {saved} {out} {dy}\n"
        f"  ⟨{value}, ⟨"
        + ", ".join(grad)
        + "⟩⟩"
    )


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env = environment()
    keys = "bias offset maximum ragged dropout".split()
    defs = ["import DPACorrectnessSpec", "", "namespace DPAProof", ""]
    layouts = [(fmt, pack) for fmt in FORMATS for pack in PACKING]
    for mode in ("real", "fake", "compiled"):
        defs.append(f"\ndef {mode} (d : Dims) (c : Flags) : Layout → List (Option Meta)")
        for fmt, pack in layouts:
            terms, _ = explore(keys, lambda f: run(env, fmt, pack, f, mode))
            defs.append(f"| (.{fmt}, .{pack}) => [" + ",\n    ".join(map(render, terms)) + "]")
    for mode in ("eager", "values", "checkpoint"):
        results = {}
        for fmt, pack in layouts:
            terms, _ = explore(keys, lambda f: run(env, fmt, pack, f, mode))
            results.setdefault(terms, []).append(f"(.{fmt}, .{pack})")
        assert len(results) == 1, (mode, results)
        ((terms, checked),) = results.items()
        defs.append(f"\ndef {mode}Layouts : List Layout := [" + ", ".join(checked) + "]")
        defs.append(value_definition(mode, mode, terms))
    Path("ExtractedDPACorrectness.lean").write_text("\n".join(defs) + "\n\nend DPAProof\n")


if __name__ == "__main__":
    emit()
