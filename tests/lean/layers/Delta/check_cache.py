# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""GDN CP metadata reuse and autograd dispatch in context_parallel_attention."""

import ast
from collections import OrderedDict
from itertools import product
from pathlib import Path
from threading import Lock
from types import SimpleNamespace as NS

from abstract import load, discard
from layers.Delta import extract as src
from layers.Delta.check_admission import Decisions

CP = src.SRC / "context_parallel.py"

HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Delta

namespace Delta.Cache

structure Request where
  batch : Nat
  length : Nat
  tokens : Nat
  heads : Nat
  index : Nat
  version : Nat
  device : Nat
  size : Nat
  rank : Nat
  stream : Nat
  mode : Bool

inductive Part where
  | layout (l : Layout)
  | nat (n : Nat)
  | shape (x y : Nat)
  | flag (b : Bool)
  | unversioned

inductive Source where | build | module | shared

structure Access where
  origin : Source
  lookup : Bool
  publish : Bool

structure Flags where
  spans : Bool
  fragments : Bool
  initial : Bool
  final : Bool
  train : Bool
  tokenGrad : Nat → Bool
  stateGrad : Bool

inductive Dispatch where | ordinary | parallel (track : Bool)
"""


class Tag(int):
    def __new__(cls, name, value=1):
        token = super().__new__(cls, value)
        token.name = "r." + name
        return token


class Input:
    dtype = "int32"

    def __init__(self, shape, device, request):
        self.shape = shape
        self.device = device
        self.request = request
        self._version = Tag("version")

    def dim(self):
        return 1

    def tolist(self):
        return [0, 4]

    def contiguous(self):
        return self

    @property
    def requires_grad(self):
        return self.request()


def render(x):
    if x is None:
        return ".unversioned"
    if isinstance(x, str):
        return f".layout .{x}"
    if isinstance(x, tuple):
        a, b = x
        return f".shape {a.name} {b.name}"
    return (".flag " if x.name == "r.mode" else ".nat ") + x.name


class Stop(Exception):
    pass


def call(
    env,
    layout,
    supplied,
    inference=False,
    *,
    known=None,
    local=False,
    shared=False,
    mode=None,
    kernel=None,
):
    batch, length, tokens, heads = Tag("batch"), Tag("length", 2), Tag("tokens", 2), Tag("heads", 3)
    shape = {
        "thd": (tokens, heads, 4),
        "bshd": (batch, length, heads, 4),
        "sbhd": (length, batch, heads, 4),
    }[layout]
    flags = lambda s: mode("c." + s) if mode else False
    device = Tag("device")
    inputs = tuple(Input(shape, device, lambda j=i: flags(f"tokenGrad {j}")) for i in range(5))
    if kernel:
        for t, width in zip(inputs, kernel.widths):
            t.shape = (*shape[:-1], width)
    packed = {t: Input((tokens, heads, t.shape[-1]), device, t.request) for t in inputs}
    cu = Input((2,), device, discard) if supplied else None
    state = Input((), device, lambda: flags("stateGrad")) if flags("initial") else None
    lookups, publications = [], []
    host = NS(
        cu_seqlens=(0, 4),
        local_cu_seqlens=(0, 2),
        communicates=flags("spans"),
        fragments=flags("fragments"),
    )
    dev = NS(cu_seqlens=(0, 2))

    def metadata(source):
        return NS(host_metadata=host, device_metadata=dev, source=source)

    def lookup(key):
        lookups.append(key)
        return (key, metadata("shared"), cu) if shared else None

    def local_call(*a, **kw):
        raise Stop(".ordinary")

    def parallel(*args):
        assert args[1] is adapter._cp_metadata_cache[1]
        assert (
            args[5] == ("g", "beta")
            and args[7] is state
            and tuple(args[8:]) == tuple(packed.values())
        )
        if kernel:
            return kernel.output
        raise Stop(".parallel " + str(args[6]).lower())

    adapter = NS(
        _validate_inputs=discard,
        _validate_initial_state=discard,
        _prepare_cp_inputs=lambda a, b: (a, b),
        _op=discard,
    )
    if known is not None:
        adapter._cp_metadata_cache = (known if local else (), metadata("module"), cu)
    env.update(
        dist=NS(get_world_size=lambda _: Tag("size", 2), get_rank=lambda _: Tag("rank", 0)),
        torch=NS(
            Tensor=Input,
            int32="int32",
            cuda=NS(current_stream=lambda _: NS(cuda_stream=Tag("stream"))),
            is_inference_mode_enabled=lambda: Tag("mode"),
            is_inference=lambda t: inference,
            is_grad_enabled=lambda: flags("train"),
        ),
        _to_thd=lambda t, _: packed[t],
        _get_shared_cp_metadata=lookup,
        _cache_cp_metadata=publications.append,
        id=lambda _: Tag("index"),
        build_linear_attention_cp_host_metadata=lambda *a, **kw: host,
        _build_linear_attention_cp_device_metadata=lambda *a: dev,
        _LinearAttentionCPMetadata=lambda *a: metadata("build"),
        _LinearAttentionContextParallel=NS(apply=parallel),
        _local_attention=local_call,
    )
    try:
        restored = env["context_parallel_attention"](
            adapter,
            *inputs[:3],
            dict(zip(("g", "beta"), inputs[3:])),
            state,
            group="cp",
            qkv_format=layout,
            cu_seqlens=cu,
            output_final_state=flags("final"),
        )
    except Stop as stop:
        (dispatch,) = stop.args
    else:
        assert kernel
        return restored
    key, result, held = adapter._cp_metadata_cache
    assert held is cu
    assert not publications or publications == [adapter._cp_metadata_cache]
    assert not lookups or lookups == [key]
    if mode:
        return dispatch
    obs = f"⟨.{result.source}, {bool(lookups)}, {bool(publications)}⟩".lower()
    return key, obs


def lru():
    tree = ast.parse(CP.read_text())
    (size,) = [
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "_CP_METADATA_CACHE_SIZE"
    ]
    assert size == 8
    env = dict(
        _CP_METADATA_CACHE_SIZE=size,
        _cp_metadata_cache=OrderedDict(),
        _cp_metadata_cache_lock=Lock(),
    )
    load(env, CP, ["_get_shared_cp_metadata", "_cache_cp_metadata"])
    get, put = env["_get_shared_cp_metadata"], env["_cache_cp_metadata"]
    for i in range(size):
        put((i, i + 1))
    assert get(0) == (0, 1)
    put((size, size + 1))
    assert get(1) is None and get(0) == (0, 1) and get(size) == (size, size + 1)


def main():
    lru()
    env = {}
    load(env, CP, ["context_parallel_attention"])
    lines = [HEADER, "def key (r : Request) : Layout → Bool → Bool → List Part"]
    observed = {}
    bits = src.BOOL
    for layout, supplied, inference in product(src.LAYOUTS, bits, bits):
        if layout == "thd" and not supplied:
            lines.append(f"  | .thd, false, {str(inference).lower()} => []")
            continue
        key, _ = call(env, layout, supplied, inference)
        row = src.array(render(x) for x in key)
        lines.append(f"  | .{layout}, {str(supplied).lower()}, {str(inference).lower()} => {row}")
        for local, shared in product(bits, bits):
            new, access = call(
                env, layout, supplied, inference, known=key, local=local, shared=shared
            )
            assert src.array(render(x) for x in new) == row
            observed.setdefault((supplied, inference, local, shared), set()).add(access)
    lines.append("def access : Bool → Bool → Bool → Bool → Access")
    for args, items in observed.items():
        (term,) = items
        lines.append(f"  | {', '.join(map(str,args)).lower()} => {term}")
    term = Decisions().render(lambda d: call(env, "bshd", True, mode=d))
    lines.extend(["def dispatch (c : Flags) : Dispatch :=", term, "end Delta.Cache"])
    Path("ExtractedDeltaCache.lean").write_text("\n".join([*lines, ""]))


if __name__ == "__main__":
    main()
