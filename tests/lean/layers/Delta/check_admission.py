# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract constructor, public guards, validation and dense offset cache behavior."""

import math
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load, discard
from layers.Delta import extract as src

HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import DeltaCorrectness

namespace Delta.Public

open Correctness

structure Config where
  parts : Nat
  heads : Nat
  key : Nat
  value : Nat
  house : Nat
  cuda : Bool
  group : Bool
  late : Bool
  gpu : Bool

structure Gates where
  g : Bool
  beta : Bool
  w : Bool
  negative : Bool
  sigmoid : Bool
  guard : Bool
  norm : Bool
  safe : Bool
  amplitude : Bool
  bias : Bool
  lower : Bool

inductive Domain where | log | linear | invalid

structure Geometry where
  tokens : Lane → Nat
  batch : Lane → Nat
  heads : Lane → Nat
  width : Lane → Nat
  house : Lane → Nat
  sequences : Nat
  stateValue : Nat

structure Key where
  device : Nat
  batch : Nat
  length : Nat
  deriving DecidableEq

structure Ramp where
  device : Nat
  size : Nat
  stride : Nat

structure Cache where
  key : Key
  offsets : Ramp
  allocated : Bool

structure Offsets where
  present : Bool
  rank : Nat
  count : Nat
  device : Nat
  int32 : Bool
"""


class Split(Exception):
    pass


class Decisions:
    def __init__(self):
        self.path = {}

    def __call__(self, guard):
        if guard not in self.path:
            raise Split(guard)
        return self.path[guard]

    def render(self, run):
        try:
            result = run(self)
        except Split as split:
            (guard,) = split.args
        except (ValueError, RuntimeError):
            return "False"
        else:
            return result or "True"
        self.path[guard] = True
        yes = self.render(run)
        self.path[guard] = False
        no = self.render(run)
        del self.path[guard]
        if yes == no:
            return yes
        if no == "False" and yes == "True":
            return guard
        if no == "True" and yes == "False":
            return f"¬({guard})"
        if no == "False":
            return f"({guard} ∧ {yes})"
        if yes == "False":
            return f"(¬({guard}) ∧ {no})"
        if yes == "True":
            return f"({guard} ∨ {no})"
        if no == "True":
            return f"(¬({guard}) ∨ {yes})"
        return f"(if {guard} then {yes} else {no})"


class Dim(int):
    def __new__(cls, decide, term):
        x = super().__new__(cls, 1)
        x.decide, x.term = decide, term
        return x

    @staticmethod
    def fmt(other):
        return other.term if isinstance(other, Dim) else str(other)

    def __eq__(self, other):
        return self.decide(f"{self.term} = {self.fmt(other)}")

    def __ne__(self, other):
        return not self == other

    def __lt__(self, other):
        return self.decide(f"{self.term} < {self.fmt(other)}")

    def __le__(self, other):
        return self.decide(f"{self.term} ≤ {self.fmt(other)}")

    def __gt__(self, other):
        return self.decide(f"{self.fmt(other)} < {self.term}")

    def __mod__(self, other):
        return Dim(self.decide, f"({self.term} % {self.fmt(other)})")

    def __add__(self, other):
        return Dim(self.decide, f"({self.term} + {self.fmt(other)})")

    def __floordiv__(self, other):
        return Dim(self.decide, f"({self.term} / {self.fmt(other)})")


def checkout(*, float32="f", float16="h", bfloat16="b"):
    class Module:
        def __call__(self, *args, **kw):
            return self.forward(*args, **kw)

    env = dict(
        torch=NS(
            nn=NS(Module=Module),
            cuda=NS(),
            Tensor=Tensor,
            float32=float32,
            float16=float16,
            bfloat16=bfloat16,
            int32="i",
        ),
        contextmanager=contextmanager,
        math=math,
        get_distributed_world_size=lambda group: group.size,
        no_torch_dynamo=lambda **kw: lambda fn: fn,
        nvtx_range_push=discard,
        nvtx_range_pop=discard,
    )
    load(
        env,
        src.SRC / "base.py",
        [
            "_needs_eager_linear_attention",
            "_validate_cu_seqlens",
            "LinearAttentionKernelAdapter",
            "AlignedTimelineKernelAdapter",
            "LinearAttentionBase",
        ],
    )
    env["LinearAttentionKernelAdapter"]._resolve_op = discard
    for v, name in src.PUBLIC.items():
        load(env, src.SRC / f"{v}.py", [name, f"_{v.upper()}KernelAdapter"])
    return env


class Tensor:
    is_cuda = True
    device = "gpu"

    def __init__(self, *shape, dtype="b"):
        self.shape = shape
        self.dtype = dtype

    def dim(self):
        return len(self.shape)

    def numel(self):
        return math.prod(self.shape)


def construct(env, v, decide):
    env["torch"].cuda.is_available = lambda: decide("c.cuda")
    parts = Dim(decide, "c.parts")
    group = NS(size=parts) if decide("c.group") else None
    kw = dict(num_householder=Dim(decide, "c.house")) if v == "gdp" else {}
    layer = env[src.PUBLIC[v]](
        Dim(decide, "c.heads"),
        (Dim(decide, "c.key"), Dim(decide, "c.value")),
        tp_size=0 if group else parts,
        tp_group=group,
        scale=1.0,
        **kw,
    )
    obj = getattr(layer, v + "_attention")
    assert obj.num_q_heads.term == "(c.heads / c.parts)"
    assert obj.qk_head_dim.term == "c.key" and obj.v_head_dim.term == "c.value"
    if v == "gdp":
        assert obj.num_householder.term == "c.house"
    if not group and decide("c.late"):
        layer.set_tensor_parallel_group(NS(size=parts))
    layer.prepare_forward(NS(is_cuda=decide("c.gpu"), device="query"), allow_non_contiguous=True)


def public(layer, v, domain, decide):
    def slot(flag):
        return Tensor() if decide("g." + flag) else None

    kw = dict(g=slot("g"), beta=slot("beta"))
    if v != "gdn":
        kw.update(
            allow_neg_eigval=decide("g.negative"), use_beta_sigmoid_in_kernel=decide("g.sigmoid")
        )
    if v == "gdn2":
        kw.update(
            w=slot("w"), use_qk_l2norm_in_kernel=decide("g.norm"), beta_guard=decide("g.guard")
        )
    if v in ("gdp", "kda"):
        kw.update(
            gate_domain=domain,
            safe_gate=decide("g.safe"),
            a_log=slot("amplitude"),
            dt_bias=slot("bias"),
        )
    if v == "kda":
        kw.update(gate_lower_bound=-5.0 if decide("g.lower") else None)
    layer._dispatch_attention = discard
    layer.forward(Tensor(), Tensor(), Tensor(), **kw)


class AtKernel(Exception):
    pass


def geometry(layer, v, layout, decide):
    adapter = getattr(layer, v + "_attention")
    adapter.num_q_heads = Dim(decide, "(c.heads / c.parts)")
    adapter.v_head_dim = Dim(decide, "c.value")
    adapter.qk_head_dim = Dim(decide, "c.key")
    adapter.num_householder = Dim(decide, "c.house")

    def dim(a, d):
        return Dim(decide, f"x.{d} .{a}")

    def tensor(a, width=False, dtype="b"):
        ds = [dim(a, "tokens")]
        if layout != "thd":
            ds.insert(0 if layout == "bshd" else 1, dim(a, "batch"))
        if v == "gdp" and a in ("key_layer", "value_layer", "beta"):
            ds.append(dim(a, "house"))
        ds.append(dim(a, "heads"))
        if width:
            ds.append(dim(a, "width"))
        return Tensor(*ds, dtype=dtype)

    def stop(*_, **kw):
        raise AtKernel

    class Count:
        def __sub__(self, n):
            assert n == 1
            return Dim(decide, "x.sequences") if layout == "thd" else dim("query_layer", "batch")

    adapter._resolve_cu_seqlens = lambda *a: (NS(shape=(Count(),)), None)
    adapter._call_op = stop
    kw = dict(
        g=tensor("g", v in ("gdn2", "kda"), "f"),
        beta=tensor("beta", v == "gdn2", "b" if v == "gdn2" else "f"),
        qkv_format=layout,
    )
    if v == "gdn2":
        kw.update(w=tensor("w", True))
    if decide("hasState"):
        kw.update(
            initial_state=Tensor(
                dim("initial_state", "batch"),
                dim("initial_state", "heads"),
                Dim(decide, "x.stateValue"),
                dim("initial_state", "width"),
                dtype="f",
            )
        )
    try:
        layer.forward(*(tensor(a, True) for a in ("query_layer", "key_layer", "value_layer")), **kw)
    except AtKernel:
        return
    raise AssertionError("Unexpected kernel bypass")


def safe_parameters(adapter, v, decide):
    a = Tensor(Dim(decide, "x.heads .a_log")) if decide("g.amplitude") else None
    dt = [Dim(decide, "x.heads .dt_bias")]
    if v == "kda":
        dt.append(Dim(decide, "x.width .dt_bias"))
    b = Tensor(*dt) if decide("g.bias") else None
    adapter.num_q_heads = Dim(decide, "(c.heads / c.parts)")
    adapter.qk_head_dim = Dim(decide, "c.key")
    adapter._validate_safe_gate_params(Tensor(), a, b)


def offsets(env, adapter, layout, decide, cache):
    def key(prefix):
        return tuple(Dim(decide, prefix + "." + field) for field in ("device", "batch", "length"))

    device, batch, length = key("now")
    q = Tensor(*((batch, length) if layout == "bshd" else (length, batch)))
    q.device = device

    class Range:
        def __init__(self, size, *, dtype, device):
            assert dtype == "i"
            self.device, self.size = device, size

        def __mul__(self, step):
            return f"⟨{self.device.term}, {self.size.term}, {step.term}⟩"

    env["torch"].arange = Range
    warm = cache and decide("warm")
    adapter._dense_cu_seqlens = "prior" if warm else None
    adapter._dense_cu_seqlens_key = key("old") if warm else None
    cu = None
    if not cache and decide("o.present"):
        cu = Tensor(dtype="i" if decide("o.int32") else "f")
        cu.device = Dim(decide, "o.device")
        cu.dim = lambda: Dim(decide, "o.rank")
        cu.numel = lambda: Dim(decide, "o.count")
    try:
        actual, seq = adapter._resolve_cu_seqlens(q, layout, cu)
    except TypeError as exc:
        if cu is None or cu.dtype == "i":
            raise
        raise ValueError from exc
    if cu is not None:
        assert cu is actual
        assert adapter._dense_cu_seqlens_key is adapter._dense_cu_seqlens is None
    if layout == "thd":
        assert seq is None
    else:
        assert seq is length
    if cache:
        assert actual is adapter._dense_cu_seqlens
        after = ", ".join(x.term for x in adapter._dense_cu_seqlens_key)
        return f"⟨⟨{after}⟩, {actual}, {str(actual != 'prior').lower()}⟩"


def extract():
    env = checkout()
    lines = [HEADER, "def constructed (c : Config) : Variant → Prop"]
    for v in src.PUBLIC:
        actual = Decisions().render(lambda d: construct(env, v, d))
        lines.append(f"  | .{v} => {actual}")
    env["torch"].cuda.is_available = lambda: True
    lines.append("def accepted (g : Gates) : Variant → Domain → Prop")
    for v, name in src.PUBLIC.items():
        layer = env[name](8, 64)
        for domain in ("log", "linear", "invalid"):
            actual = Decisions().render(lambda d: public(layer, v, domain, d))
            lines.append(f"  | .{v}, .{domain} => {actual}")
    env["_to_thd"] = lambda x, _: x
    lines.append(
        "def validated (c : Config) (x : Geometry) (hasState : Bool) : Variant → Layout → Prop"
    )
    for v, name in src.PUBLIC.items():
        layer = env[name](8, 64)
        for layout in src.LAYOUTS:
            actual = Decisions().render(lambda d: geometry(layer, v, layout, d))
            lines.append(f"  | .{v}, .{layout} => {actual}")
    lines.append("def safe (c : Config) (x : Geometry) (g : Gates) : Variant → Prop")
    for v in ("gdp", "kda"):
        adapter = getattr(env[src.PUBLIC[v]](8, 64), v + "_attention")
        actual = Decisions().render(lambda d: safe_parameters(adapter, v, d))
        lines.append(f"  | .{v} => {actual}")
    lines.append("  | _ => True")
    lines.append("def lengths (now : Key) (o : Offsets) : Variant → Layout → Prop")
    caches = set()
    for v, name in src.PUBLIC.items():
        adapter = getattr(env[name](8, 64), v + "_attention")
        for layout in src.LAYOUTS:
            actual = Decisions().render(lambda d: offsets(env, adapter, layout, d, False))
            lines.append(f"  | .{v}, .{layout} => {actual}")
            if layout != "thd":
                caches.add(Decisions().render(lambda d: offsets(env, adapter, layout, d, True)))
    (cache,) = caches
    lines.append("def resolve (now old : Key) (prior : Ramp) (warm : Bool) : Cache :=")
    lines.append("  " + cache)
    lines.append("end Delta.Public")
    return "\n".join(lines)


if __name__ == "__main__":
    Path("ExtractedDeltaAdmission.lean").write_text(extract() + "\n")
