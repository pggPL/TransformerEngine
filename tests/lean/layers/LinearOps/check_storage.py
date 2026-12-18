# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Track FP8 operand reuse and fused gradient storage in the public fuser."""

import contextlib
import math
from pathlib import Path
from types import SimpleNamespace as NS

from layers.Activations.ops_meta import profile
from layers.Activations.ops_public import BITS, run, table
from layers.LinearOps import correctness as meta
from layers.LinearOps.check_parallel import MODES, PRECISION, Rows, install
from layers.LinearOps.public import Value, configure, construct, linear_environment, prepare
from collectives import K, L, M, N, P


def usage(env, c):
    configure(env, c.precision)
    env["core"]["nonTN"] = c.nonTN
    mode = {"single": None, "colSP": "column", "rowSP": "row"}.get(c.mode, c.mode)
    k = meta.Sharded(K) if mode == "row" else K
    n = meta.Sharded(N) if mode == "column" else meta.Local(N)
    layer = construct(env, c.basic, c.bias, k, n, mode=mode, sp=c.mode.endswith("SP"), group=P)
    dense = prepare(layer, c.dx, c.dw, False, size=L if c.mode == "colSP" else Rows(M))
    q = env["Float8CurrentScalingQuantizer"]()
    q.role = "input"
    q.set_usage(rowwise=True, columnwise=c.both)
    x = q(dense)
    x.requires_grad = c.dx
    data = x._data
    assert data is not None
    f = run(env, layer, x, enabled=c.grad)
    assert f.y.shape == (L if c.mode == "rowSP" else M, N)
    assert x._do_not_clear
    preserved = x._data is data
    try:
        x.update_usage(rowwise_usage=True)
    except RuntimeError as err:
        assert "Cannot generate FP8 data" in str(err)
        return preserved, False
    return preserved, True


def fsdp(env, c):
    configure(env, "normal" if c.fp8 else "plain")
    layer = construct(env, c.basic, True, 16, 24, main=c.main)
    x = prepare(layer, True, c.dw, True, size=8)
    w = layer.weight

    def buffer(name, present):
        if not present:
            return None
        b = Value(w.shape, name)
        b.detach = lambda: b
        return b

    old, new = buffer("old", c.old), buffer("new", c.new)
    calls = []
    w.main_grad = old
    if c.sharded:
        w.__fsdp_param__ = True

        def fetch():
            calls.append(True)
            return new

        w.get_main_grad = fetch
    w.overwrite_main_grad = c.overwrite
    w.grad_added_to_main_grad = False
    f = run(env, layer, x, enabled=c.grad, compiling=c.jit)
    rejected = False
    if f.active:
        try:
            f.backward(Value(f.y.shape, "a.g"))
        except RuntimeError as err:
            assert "valid main_grad attribute" in str(err)
            rejected = True
    assert len(calls) <= 1

    def writes(buf, name):
        if buf is None or buf.term == name:
            return ".untouched"
        if buf.term.startswith(f"(t.adds.fusedAdd {name} (t.nt "):
            return ".added"
        assert buf.term.startswith("(t.nt "), buf.term
        return ".replaced"

    return bool(calls), rejected, w.grad_added_to_main_grad, writes(old, "old"), writes(new, "new")


def initialization(env, c):
    configure(env, "normal" if c.quantized else "plain")
    env["FP8GlobalStateManager"].with_fp8_parameters = lambda: c.quantized
    env["core"]["nonTN"] = c.nonTN
    env["contextlib"] = contextlib
    env["canonicalize_device"] = lambda d: NS(type=d or "cuda")
    torch = env["torch"]
    torch.is_grad_enabled = lambda: c.grad
    torch.no_grad = contextlib.nullcontext
    events, draws, workspaces = [], [], []

    @contextlib.contextmanager
    def fork():
        events.append("enter")
        yield
        events.append("leave")

    def initialize(t, *, a):
        assert a == math.sqrt(5) and t.device.type == "cuda"
        events.append("draw")
        draws.append(t)
        t.term = f"draw{len(draws)}"

    class Allocation(Value):
        def to(self, *, device):
            assert self.device.type == device.type
            return self

    def allocate(*dims, device, dtype):
        dims = dims[0] if isinstance(dims[0], tuple) else dims
        t = Allocation(dims, "empty")
        assert dtype == t.dtype
        t.device = device if not isinstance(device, str) else NS(type=device)
        return t

    class ParameterType(type):
        def __instancecheck__(cls, t):
            return getattr(t, "parameter", False)

    class Parameter(metaclass=ParameterType):
        def __new__(cls, t):
            t.parameter = True
            if t.device == "gpu":
                t.device = NS(type="cuda")
            return t

    torch.empty = allocate
    torch.empty_like = lambda t, device: allocate(*t.shape, device=device, dtype=t.dtype)
    torch.nn.Parameter = Parameter
    torch.nn.init.kaiming_uniform_ = initialize
    storage = env["Float8TensorStorage"]
    storage.quantize_ = lambda w, t: env["tex"].quantize(t, w._quantizer, out=w)
    env["BasicLinear"]._prealloc_cublas_workspace = lambda op: workspaces.append(op.weight)
    args = dict(
        device="meta" if c.deferred else "cuda",
        dtype="bf16",
        tensor_parallel_mode={"single": None, "colSP": "column", "rowSP": "row"}.get(
            c.mode, c.mode
        ),
        tensor_parallel_group=2,
        sequence_parallel=c.mode.endswith("SP"),
        rng_state_tracker_function=(lambda: NS(fork=fork)) if c.tracker else None,
    )
    if c.basic:
        layer = env["BasicLinear"](16, 24, **args)
        owner = layer
    else:
        layer = env["Linear"](16, 24, bias=c.bias, **args)
        owner = layer.basic_ops[0]
    immediate = len(draws)
    if c.deferred:
        layer.reset_parameters()
    first = layer.weight
    assert len(draws) == 1 and owner.weight is first
    if isinstance(first, storage):
        assert first.term == "(q.weight draw1)" and first._data is not None
        assert not first._quantizer.internal
    else:
        assert first.term == "draw1"
    if c.lost:
        owner.reset_recipe_state(recipe=None)
    rejected = False
    try:
        layer.reset_parameters()
    except RuntimeError as err:
        assert "no quantizer was available" in str(err)
        rejected = True
    assert len(draws) == 2 and layer.weight is owner.weight
    assert layer.weight.term == (
        "(q.weight draw1)" if rejected else "(q.weight draw2)" if c.quantized else "draw2"
    )
    if c.bias and not c.basic:
        assert layer.bias is layer.basic_ops[1].bias and layer.bias.shape == (first.shape[0],)
    traces = {("draw", "draw"): False, ("enter", "draw", "leave") * 2: True}
    return (
        immediate,
        traces[tuple(events)],
        isinstance(first, storage),
        getattr(first, "_transpose", None) is not None,
        rejected,
        first is layer.weight,
        len(workspaces),
        first.shape[0],
        first.shape[1],
    )


def main():
    env = linear_environment()
    install(env)
    u = table(
        "Input",
        dict(
            mode=tuple(MODES),
            precision=tuple(PRECISION),
            basic=BITS,
            bias=BITS,
            dx=BITS,
            dw=BITS,
            grad=BITS,
            nonTN=BITS,
            both=BITS,
        ),
        [("preserved", "Bool"), ("canReuse", "Bool")],
        lambda c: usage(env, c),
    )
    f = table(
        "FSDP",
        dict.fromkeys("main sharded old new grad dw jit fp8 basic overwrite".split(), BITS),
        [
            ("fetched", "Bool"),
            ("rejected", "Bool"),
            ("marked", "Bool"),
            ("initial", "Update"),
            ("fresh", "Update"),
        ],
        lambda c: fsdp(env, c),
    )
    init_env = linear_environment()
    init = table(
        "Init",
        dict(
            mode=tuple(MODES),
            **dict.fromkeys("deferred tracker quantized lost grad nonTN basic bias".split(), BITS),
        ),
        [
            ("immediate", "Nat"),
            ("tracked", "Bool"),
            ("isFP8", "Bool"),
            ("transposed", "Bool"),
            ("unavailable", "Bool"),
            ("reused", "Bool"),
            ("preallocs", "Nat"),
            ("rows", "Nat"),
            ("columns", "Nat"),
        ],
        lambda c: initialization(init_env, c),
    )
    env = meta.setup()

    def trace(c, fake):
        c.activation = "bf16"
        c.amp = False
        return meta.run(env, c, fake)

    m = profile(
        "Packed",
        dict(
            grad=("disabled", "bias", "input", "weight", "both"),
            recipe=("plain", "current", "high", "restore"),
            mode=("local", "column", "row", "colSP", "rowSP"),
            route=("basic", "linear", "separate", "fusion"),
            packedX=BITS,
            packedW=BITS,
            nonTN=BITS,
        ),
        "out auxX auxW savedX savedW qdy db dx dw".split(),
        trace,
    )
    Path("ExtractedLinearOpsStorage.lean").write_text(
        """import Metadata
namespace LinearOpsStorage
inductive Mode where
  | single | column | row | colSP | rowSP
  deriving DecidableEq
inductive Precision where
  | plain | normal | high | dequant
  deriving DecidableEq
inductive Update where
  | untouched | added | replaced
  deriving DecidableEq
"""
        + u
        + "\n"
        + f
        + "\n"
        + init
        + "\n"
        + m
        + "\nend LinearOpsStorage\n"
    )


if __name__ == "__main__":
    main()
