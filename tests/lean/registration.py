# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace the actual custom-op adapters with independent tokens at the kernel boundaries."""

import ast
import dataclasses
import types
from contextlib import nullcontext
from enum import Enum
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Optional, Union, get_args, get_origin, get_type_hints

from abstract import ROOT, discard, load

SOURCE = "dynamo/custom_op.py"
# Source, user outputs, saved slots before and after the module's setup callback.
PROFILES = {
    "linear": ("module/linear.py", 2, 4, 4),
    "layernorm_linear": ("module/layernorm_linear.py", 3, 8, 8),
    "layernorm_mlp": ("module/layernorm_mlp.py", 4, 14, 14),
    "fused_attn": ("attention/dot_product_attention/backends.py", 2, 14, 18),
}


@dataclasses.dataclass
class Token:
    index: int
    shape: tuple = ()
    dtype: str = "bf16"
    device = nullcontext()
    device.type = "cuda"

    def view(self, shape):
        return Token(self.index, shape)

    def numel(self):
        return 0 if self.shape == (0,) else 1


class Spec:
    def __init__(self, tensor):
        self.tensor = tensor
        self.index = tensor.index

    def create_inner_tensors(self):
        return [self.tensor]

    def create_tensor(self):
        return self.tensor

    def inner_names(self):
        return ["data"]

    def assemble(self, chunk):
        [tensor] = chunk
        return tensor


class Library:
    def __init__(self):
        self.ops = NS()
        self.fake = False

    def custom_op(self, name, impl, **_):
        op = NS()

        def dispatch(*args):
            op.args = args
            op.flat = (op.fake if self.fake else impl)(*args)
            return op.flat

        def autograd(backward, setup_context):
            op.backward = backward
            op.setup = setup_context

        dispatch.default = dispatch
        dispatch.op = op
        op.register_fake = lambda fn: setattr(op, "fake", fn)
        op.register_autograd = autograd
        setattr(self.ops, name.split("::")[1], dispatch)
        return op


def environment(library):
    env = dict(
        globals(),
        torch=NS(
            library=library,
            Tensor=Token,
            ops=NS(te=library.ops),
            device=lambda _: nullcontext(),
            empty=lambda n, dtype: Token(-1, (n,), dtype),
            complex32="complex32",
            Tag=NS(nondeterministic_seeded=0),
        ),
        _types=types,
        _TQ_MEMBERS={Token, Spec},
        _TE_OP_NAMESPACE="te",
        _OPAQUE_VALUE_BUNDLE_TYPE_NAME="bundle",
        OpaqueValueBundle=dict,
        TensorSpec=Spec,
        _is_simple_annot=lambda _: True,
        _PROCESS_GROUP_TYPE=None,
        _all_quantized_tensor_subclasses=list,
        _quantized_tensor_passthrough_ops=set(),
        tree_flatten=lambda items: (items, None),
        _mark_effectful=discard,
        to_tensor_spec=Spec,
        prepare_for_saving=lambda *xs: (xs, ()),
        restore_from_func_ctx=lambda ctx: ctx.saved_tensors,
    )
    for node in ast.parse((ROOT / SOURCE).read_text()).body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "_NONE_SENTINEL_DTYPE":
            exec(compile(ast.Module([node], []), SOURCE, "exec"), env)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in (
            "_FWD_TRAILING_SLOTS",
            "_TQ_KIND_KEY",
            "_SIMPLE_META_SLOT",
        ):
            env[node.targets[0].id] = ast.literal_eval(node.value)
    load(
        env,
        SOURCE,
        """
        _encode_none _decode_none _ArgPlan _FieldKind _FieldPlan _TensorOrQuantizedKind
        _SlotSpec _OutputPlan _RegisteredOp
        _is_union _strip_optional _is_tensor_storage_union _is_process_group_annot _parse_field
        _resolved_field_annotations _parse_arg_type _pack_tensor_or_quantized _unpack_tensor_or_quantized
        _spec_view _check_fwd_result _spec_slot_count _pack_fwd_result _pack_bwd_result _flatten_value
        _slice_user_grads _make_slot_forwarder _make_dispatch_rule _register_base_op
        _register_wrapper_op _register_op _register_autograd_for_op
        _register_custom_op_with_autograd_impl register_custom_op_with_autograd
    """.split(),
    )
    for t in (None, Token(0, (0,), "bf16"), Token(1, (0,), "fp32"), Token(2)):
        assert env["_decode_none"](env["_encode_none"](t)) is t
    sentinel = env["_encode_none"](None)
    assert sentinel.shape == (0,) and sentinel.dtype == "complex32"
    return env


def container(env, file, cls):
    fields = []
    methods = []
    annotation = {"torch.Tensor": Token, "TensorOrQuantized": Union[Token, Spec]}
    for stmt in cls.body:
        if isinstance(stmt, ast.AnnAssign):
            text = ast.unparse(stmt.annotation)
            inner = text.removeprefix("Optional[").removesuffix("]")
            if inner in annotation:
                typ = annotation[inner]
                fields.append((stmt.target.id, typ if text == inner else Optional[typ], None))
            else:
                assert "Tensor" not in text or "Callable" in text, text
        if isinstance(stmt, ast.FunctionDef) and stmt.name in (
            "setup_grad_outputs",
            "setup_saved_tensors",
            "set_saved_tensors",
        ):
            methods.append(stmt.name)
    # All carried scalar fields share one trailing slot.
    fields.append(("scalar", int, 0))
    namespace = load(env, file, methods, cls.name)
    return dataclasses.make_dataclass(cls.name, fields, namespace=namespace)


def trace(name):
    file, users, saved, restored = PROFILES[name]
    library = Library()
    env = environment(library)
    body = ast.parse((ROOT / file).read_text()).body
    [call] = [
        n
        for n in body
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func) == "register_custom_op_with_autograd"
    ]
    for arg in call.value.keywords:
        if arg.arg in ("fwd_arg_type", "bwd_arg_type"):
            [cls] = [n for n in body if isinstance(n, ast.ClassDef) and n.name == arg.value.id]
            env[cls.name] = container(env, file, cls)
    fwd_type = env[next(k.value.id for k in call.value.keywords if k.arg == "fwd_arg_type")]
    plan = env["_parse_arg_type"](fwd_type)
    fields = plan.tensor_field_names()
    inputs = fwd_type(**{k: Token(i, (k,)) for i, k in enumerate(fields)})
    result = {}

    def forward(args, fake=False):
        for field in fields:
            x = getattr(args, field)
            if getattr(inputs, field) is None:
                assert x is None
                continue
            assert isinstance(x, Spec) == fake and x.index == getattr(inputs, field).index
        tokens = [Spec(Token(i)) if fake else Token(i) for i in range(users + saved)]
        if sparse:
            tokens = [t if i % 2 == 0 else None for i, t in enumerate(tokens)]
        return (*tokens[:users], tokens[users:], {"plan": fake})

    def setup(_bwd, _fwd, outputs, attrs, tensors):
        assert attrs["plan"]
        result["users"] = positions(outputs)
        result["saved"] = positions(tensors)
        return [Token(i) for i in range(restored)]

    def backward(args, fake=False):
        received = {}
        for field, t in vars(args).items():
            if isinstance(t, (Token, Spec)):
                assert isinstance(t, Spec) == fake
                received[field] = t.index
        result["received"] = received
        return [
            (Spec(Token(i)) if fake else Token(i)) if mask & (1 << i) else None
            for i in range(grad_count)
        ]

    grad_count = len(
        next(k.value.elts for k in call.value.keywords if k.arg == "input_tensors_for_grad")
    )
    env.update(
        {
            f"_{name}_forward_impl": forward,
            f"_{name}_forward_fake": lambda args: forward(args, True),
            f"_{name}_setup_ctx": setup,
            (
                f"_{name}_backward_op_impl" if name == "fused_attn" else f"_{name}_backward_impl"
            ): backward,
            f"_{name}_backward_fake": lambda args: backward(args, True),
        }
    )
    exec(compile(ast.Module([call], []), file, "exec"), env)
    public = env[call.targets[0].id]

    def positions(ts):
        return [None if t is None else t.index for t in ts]

    sparse = False
    for fake in (False, True):
        library.fake = fake
        result["public"] = positions(public(inputs))
        for suffix in ("", "_base"):
            op = getattr(library.ops, name + suffix).op
            for mask in reversed(range(1 << grad_count)):
                ctx = NS()
                ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)
                op.setup(ctx, op.args, op.flat)
                grads = op.backward(ctx, [Token(restored + i) for i in range(len(op.flat))])
                scatter = {}
                for slot, grad in zip(plan.slot_names, grads, strict=True):
                    if grad is not None and grad != []:
                        assert grad.shape == (slot,)
                        scatter[slot] = grad.index
                if mask == (1 << grad_count) - 1:
                    full = scatter
                    yield dict(result, scatter=full)
                else:
                    assert scatter == {k: v for k, v in full.items() if mask & (1 << v)}
    sparse = True
    for field in fields:
        if "bias" in field or "workspace" in field or field.startswith("packed_"):
            setattr(inputs, field, None)
    expected = [i if i % 2 == 0 else None for i in range(users + saved)]
    for library.fake in (False, True):
        assert positions(public(inputs)) == expected[:users]
        op = getattr(library.ops, name).op
        op.setup(ctx, op.args, op.flat)
        assert result["users"] + result["saved"] == expected


def lean(xs):
    if isinstance(xs, dict):
        return "[" + ", ".join(f'("{k}", {v})' for k, v in xs.items()) + "]"
    return str(xs)


def main():
    rows = []
    for name in PROFILES:
        traces = list(trace(name))
        assert all(t == traces[0] for t in traces)
        t = traces[0]
        t["received"] = dict(sorted(t["received"].items(), key=lambda item: item[1]))
        values = [lean(t[k]) for k in ("public", "users", "saved", "received", "scatter")]
        rows.append(f"  | .{name} => ⟨{', '.join(values)}⟩")
    Path("ExtractedRegistration.lean").write_text(
        "import RegistrationSpec\nnamespace Registration\ndef observed : Op → Trace\n"
        + "\n".join(rows)
        + "\nend Registration\n"
    )


if __name__ == "__main__":
    main()
