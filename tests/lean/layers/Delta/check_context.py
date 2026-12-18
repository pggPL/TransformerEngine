# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract CP descriptors and the GDN Function's state and collective routing."""

import ast
import builtins
from bisect import bisect_right
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, load
from layers.Delta import extract as src
from check_admission import Decisions, Dim, Tensor as Query, checkout

COMMON = ROOT.parent / "common/linear_attention/__init__.py"
CP = src.SRC / "context_parallel.py"

HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Delta

namespace Delta.Context

structure Descriptor where
  sequence : Int
  start : Int
  count : Int
  stride : Int

inductive Role where | first | middle | last | only | idle | waiting | empty
inductive Source where | absent | zero | initial | state | localGrad | reduced
inductive Event where
  | forwardSummary | backwardSummary | gather | prefix (seeded : Bool)
  | localCall | reduce | save | pullback

structure Routing where
  events : List Event
  terminal : Source
  initialGradient : Source

structure Dispatch where
  parallel : Bool
  eager : Bool
  replay : Bool
"""


class Term(str):
    def __add__(self, x):
        return Term(f"({self} + {x})")

    def __sub__(self, x):
        return Term(f"({self} - {x})")

    def __mul__(self, x):
        return Term(f"({self} * {x})")

    def __neg__(self):
        return Term(f"(-{self})")


def descriptors():
    lines = ["def describe (sequence first last rank slots : Int) : Bool → Bool → Descriptor"]
    tree = ast.parse(COMMON.read_text())
    (loop,) = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.For) and ast.unparse(n.iter) == "enumerate(fragments)"
    ]
    for dense in (False, True):
        # Re-evaluate the descriptor-building statements with symbolic rank arithmetic.
        env = dict(
            dense=dense,
            slots=Term("slots"),
            cp_rank=Term("rank"),
            frag=NS(first_rank=Term("first"), last_rank=Term("last"), seq_id=Term("sequence")),
            forward_desc=[],
            backward_desc=[],
        )
        for stmt in loop.body:
            if isinstance(stmt, ast.Assign) or (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and ast.unparse(stmt.value.func) in ("forward_desc.append", "backward_desc.append")
            ):
                exec(compile(ast.Module(body=[stmt], type_ignores=[]), str(COMMON), "exec"), env)
        for reverse, key in enumerate(("forward_desc", "backward_desc")):
            (entry,) = env[key]
            lines.append(f"  | {dense}, {bool(reverse)} => ⟨{', '.join(map(str,entry))}⟩".lower())
    return lines


def dispatch(env, decide):
    class ProcessGroup:
        pass

    def parallel(adapter, q, k, v, gates, state, *, group, **kw):
        assert group is supplied and (q, k, v, gates["g"], gates["beta"], state) == args
        return True

    saved = []

    def checkpoint(
        fn, *inputs, distribute_saved_activations, get_rng_state_tracker, tp_group, **kw
    ):
        saved.append(inputs)
        return fn(*inputs, **kw)

    def imported(name, *a):
        if name == "__future__":
            return builtins.__import__(name, *a)
        assert name == "context_parallel"
        return NS(context_parallel_attention=parallel)

    env["checkpoint"] = checkpoint
    env["dist"] = NS(get_world_size=lambda _: Dim(decide, "ranks"), ProcessGroup=ProcessGroup)
    env["torch"].cuda.is_available = lambda: True
    supplied = ProcessGroup() if decide("group") else None
    layer = env["GatedDeltaNetAttention"](8, 64, cp_group=supplied)
    adapter = layer.gdn_attention
    assert adapter._cp_metadata_cache is None
    adapter._run = lambda *args, **kw: False
    args = tuple(Query() for _ in range(6))
    ck = decide("ck")
    fns = load(
        dict(env, __builtins__=dict(vars(builtins), __import__=imported)),
        src.SRC / "gdn.py",
        ["forward"],
        "_GDNKernelAdapter",
    )
    adapter.forward = fns["forward"].__get__(adapter)
    cp = layer.forward(*args[:5], initial_state=args[-1], checkpoint_core_attention=ck)
    eager = env["_needs_eager_linear_attention"](dict(self=layer, checkpoint_core_attention=ck))
    assert not saved or saved == [args]
    return f"⟨{cp}, {eager is not None}, {bool(saved)}⟩".lower()


class Indices(list):
    def reshape(self, *shape):
        assert shape == (-1, 4)
        return self

    def clone(self):
        return Indices(self)

    def __setitem__(self, key, value):
        assert key == (slice(None), 0) and value == -1
        super().__setitem__(slice(None), [(value, *x[1:]) for x in self])

    def index_select(self, dim, idx):
        assert dim == 0
        return Indices(self[i] for i in idx)


class Tensor:
    def __init__(self, names, shape=None):
        self.items = list(names)
        self.shape = shape or (len(self.items), 2, 8, 4)

    def new_zeros(self, shape, dtype=None):
        return Tensor(["zero"] * shape[0], shape)

    def new_empty(self, shape):
        return Tensor(["empty"] * shape[0], shape)

    def index_select(self, dim, idx):
        assert dim == 0
        return Tensor(self.items[i] for i in idx)

    def index_copy_(self, dim, idx, values):
        assert dim == 0 and len(idx) == len(values.items)
        for i, v in zip(idx, values.items):
            assert self.items[i] in ("zero", "identity")
            self.items[i] = v

    index_add_ = index_copy_

    def copy_(self, source):
        assert self.shape == source.shape
        self.items = source.items.copy()

    def __getitem__(self, s):
        return Tensor(self.items[s])

    def retain(self, *_):
        return self

    contiguous = detach = requires_grad_ = retain


def setup():
    env = dict(
        dataclass=dataclass,
        bisect_right=bisect_right,
        once_differentiable=lambda f: f,
        torch=NS(
            autograd=NS(Function=object),
            int64="i64",
            int32="i32",
            float32="f",
            tensor=lambda x, **kw: Indices(x),
            set_grad_enabled=lambda b: nullcontext(),
            enable_grad=nullcontext,
            zeros_like=lambda t: (
                Indices([0] * len(t)) if isinstance(t, Indices) else t.new_zeros(t.shape)
            ),
        ),
        dist=NS(),
        tex=NS(),
    )
    load(
        env,
        COMMON,
        [
            "LinearAttentionCPHostMetadata",
            "LinearAttentionFragment",
            "build_linear_attention_cp_host_metadata",
        ],
    )
    load(
        env,
        CP,
        [
            "_LinearAttentionCPDeviceMetadata",
            "_build_linear_attention_cp_device_metadata",
            "_LinearAttentionContextParallel",
            "_local_attention",
            "_selected_span",
            "_slot_indices",
        ],
    )
    return env


def run(env, dense, length, size, rank, initial, final, dy, df):
    if not length and not dense:
        rank = size - 1
    host = env["build_linear_attention_cp_host_metadata"]((0, length), size, rank, dense=dense)
    dev = env["_build_linear_attention_cp_device_metadata"](host, "cuda")
    meta = NS(host_metadata=host, device_metadata=dev)
    events = []
    count = host.local_cu_seqlens[-1]
    tensors = tuple(Tensor([x] * count, (count, 2, w)) for x, w in zip("qkvgb", (4, 4, 8, 1, 1)))
    ctx = NS(set_materialize_grads=lambda b: None)
    group = object()
    keys = ("g", "beta")
    receipt = []

    def save(*args):
        ctx.saved_tensors = args
        events.append(".save")

    def summarize(reverse, *args):
        q, k, v, gates, *rest = args
        for t, a in zip((q, k, v, gates["g"], gates["beta"]), "qkvgb"):
            assert t.items == [a] * count
        if reverse:
            assert rest[0].items == ["dy" if dy else "zero"] * count
        assert list(rest[-1]) == [0, count]
        events.append(".backwardSummary" if reverse else ".forwardSummary")
        return Tensor(["h"]), Tensor(["t"])

    def gather(h, t, g):
        assert g is group
        events.append(".gather")
        return h, t

    def prefix(seed, h, t, desc):
        reverse = bool(receipt)
        if host.fragments:
            assert desc[0][0] in (-1, 0)
            explicit = desc[0][0] != -1
            if explicit:
                assert seed.items == ["reduced" if reverse else "initial"]
        else:
            explicit = False
        assert (h.items, t.items) == (
            (["h"], ["t"])
            if (host.incoming_fragment_indices if reverse else host.outgoing_fragment_indices)
            else (["zero"], ["identity"])
        )
        events.append(f"(.prefix {str(explicit).lower()})")
        return Tensor(["end" if reverse else "start"] * len(host.fragments))

    def local(q, k, v, gates, cu, *, initial_state, output_final_state):
        assert (q, k, v, gates["g"], gates["beta"]) == tensors and output_final_state
        assert initial_state.items == ["start"] and cu == [0, count]
        events.append(".localCall")
        return Tensor(["y"] * count, v.shape), Tensor(["state"])

    def reduce(t, group):
        assert group is ctx.group_arg
        if receipt:
            assert t.items == ["df" if df else "zero"]
            t.items = ["reduced"]
        events.append(".reduce")

    def grad(out, inputs, cot, *, retain_graph):
        assert retain_graph and out[0].items == ["y"] * count and out[1].items == ["state"]
        assert inputs[:-1] == tensors and inputs[-1].items == ["start"]
        assert cot[0].items == ["dy" if dy else "zero"] * count and cot[1].items == ["end"]
        events.append(".pullback")
        return (*[Tensor(["d" + x] * count) for x in "qkvgb"], Tensor(["localGrad"]))

    env["_summary_buffers"] = lambda x, n: (Tensor(["zero"] * n), Tensor(["identity"] * n))
    env["_gather_summaries"] = gather
    env["tex"].linear_attention_affine_prefix = prefix
    env["dist"].all_reduce = reduce
    env["torch"].autograd.grad = grad
    adapter = NS(
        _cp_forward_summary=lambda *a: summarize(False, *a),
        _cp_backward_summary=lambda *a: summarize(True, *a),
        _call_op=local,
    )
    cp = env["_LinearAttentionContextParallel"]
    ctx.save_for_backward = save
    ctx.group_arg = group
    out, terminal = cp.forward(
        ctx,
        adapter,
        meta,
        group,
        {},
        final,
        keys,
        True,
        Tensor(["initial"]) if initial else None,
        *tensors,
    )
    receipt.append(out)
    gradients = cp.backward(
        ctx,
        Tensor(["dy"] * count, out.shape) if dy else None,
        Tensor(["df"]) if final and df else None,
    )
    assert gradients[:7] == (None,) * 7 and len(gradients) == 13
    for tensor, x in zip(gradients[8:], "qkvgb"):
        assert tensor.items == ["d" + x] * count
    state_grad = gradients[7]
    s = terminal.items[0] if terminal.items else "absent"
    g = state_grad.items[0] if state_grad is not None else "absent"
    return f"⟨{src.array(events)}, .{s}, .{g}⟩"


def main():
    public = checkout()
    term = Decisions().render(lambda d: dispatch(public, d))
    lines = [
        HEADER,
        *descriptors(),
        "def dispatch (ranks : Nat) (group ck : Bool) : Dispatch :=",
        term,
        "def route : Role → Bool → Bool → Routing",
    ]
    env = setup()
    examples = dict(
        first=(6, 3, 0),
        middle=(6, 3, 1),
        last=(6, 3, 2),
        only=(1, 2, 1),
        idle=(1, 2, 0),
        waiting=(2, 3, 0),
        empty=(0, 2, 0),
    )
    bits = (False, True)
    for (role, dims), initial, final in product(examples.items(), bits, bits):
        (term,) = {
            run(env, dense, *dims, initial, final, dy, df)
            for dense, dy, df in product(bits, repeat=3)
        }
        lines.append(f"  | .{role}, {str(initial).lower()}, {str(final).lower()} => {term}")
    Path("ExtractedDeltaContext.lean").write_text("\n".join([*lines, "end Delta.Context", ""]))


if __name__ == "__main__":
    main()
