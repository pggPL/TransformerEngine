# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace BF16 storage at kernel boundaries, including delayed wgrad."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from weakref import ref

import extract
from extract import B, K, M, N, SIZES


class Trace:
    def __init__(self):
        self.steps = []
        self.pending = []

    def alloc(self, size):
        self.pending.append(size)

    def call(self, scratch):
        self.steps.append((self.pending, scratch, []))
        self.pending = []

    def release(self, *sizes):
        assert not self.pending
        self.steps[-1][2].extend(sizes)

    def lean(self, omit=None):
        def total(xs):
            return " + ".join(x for x in xs if x != omit) or "0"

        assert not self.pending
        return "[" + ", ".join(f"⟨{total(a)}, {s}, {total(f)}⟩" for a, s, f in self.steps) + "]"


def run(grouped, delayed, fused, save, single_w, single_b):
    env = extract.setup()
    f, b, drain = Trace(), Trace(), Trace()
    stage = None
    offsets = []
    packed = []
    bias_stack = []
    casts = []
    module = env["GroupedLinear"]
    forward, backward_dw = module.forward, module.backward_dw
    fn = env["_GroupedLinear"]
    backward = fn.backward
    split_quantize = env["_split_quantization"]._split_quantize

    def empty(*shape, **kwargs):
        out = extract.empty(*shape, **kwargs)
        if stage:
            stage.alloc({(sum(SIZES), M): "y", (sum(SIZES), K): "x", (N, M, K): "w"}[out.shape])
        return out

    def stack(xs, dim):
        result = extract.Stack(xs, dim)
        if stage:
            assert stage is f and dim == 0
            bias_stack.append(ref(result))
            f.alloc("pack")
        return result

    class Group(extract.Group):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.offsets = kwargs.get("tensor_offsets")

        @classmethod
        def make_grouped_tensor_with_shapes(cls, **kwargs):
            if stage:
                assert stage is b and kwargs["shapes"] == [(M, K)] * N
                b.alloc("w")
            return super().make_grouped_tensor_with_shapes(**kwargs)

    def make_offsets(*args, **kwargs):
        sizes, views = extract.split_offsets(*args, **kwargs)
        offsets.extend(views)
        f.alloc("o")
        f.call("toff")
        return sizes, views

    class Accumulator:
        def __init__(self, value, index=None):
            self.value, self.index = value, index

        def __getitem__(self, index):
            return Accumulator(self.value[index], index)

        def to(self, dtype):
            assert dtype == B
            if not casts:
                b.alloc("bias")
            casts.append(self.index)
            return self.value

    def dbias(*args):
        raw = Accumulator(extract.grouped_dbias(*args))
        packed.append(ref(raw))
        b.alloc("2 * bias")
        b.call("tr")
        return raw

    def split(*args, **kwargs):
        parts, db = split_quantize(*args, **kwargs)
        if db is not None:
            assert len(db) == N
            stage.alloc("bias")
            stage.call("tr")
        return parts, db

    def gemm(*args, **kwargs):
        layout = kwargs.get("layout", "TN")
        if grouped:
            if stage is b:
                assert packed[0]() is not None
            if stage is f and bias_stack:
                assert bias_stack[0]() is kwargs["bias"].rowwise_data
            extract.grouped_gemm(*args, **kwargs)
        else:
            result = extract.gemm(*args, **kwargs)
            if layout == "NT" and kwargs.get("use_bias"):
                stage.alloc("bias")
        stage.call({"TN": "tf", "NN": "td", "NT": "tw"}[layout])
        if not grouped:
            if stage is drain and kwargs.get("use_bias"):
                stage.release("bias")
            return result
        return None

    def start(layer, *args):
        nonlocal stage
        stage = f
        out = forward(layer, *args)
        if bias_stack:
            assert len(bias_stack) == 1 and bias_stack[0]() is None
            f.release("pack")
        return out

    def back(ctx, *args):
        nonlocal stage
        stage = b
        saved = ctx.saved
        if grouped:
            assert len(offsets) == 3 and all(x is y for x, y in zip(saved[-3:], offsets))
            assert saved[-4] == SIZES
            assert len(saved) == 5 + (1 if single_w else N)
            assert (saved[0].term if save else saved[0].rowwise_data.term) == "p.x"
        else:
            assert len(saved) == 4 * N and all(t is None for t in saved[2 * N : 3 * N])
            if save:
                assert saved[0].term == "p.x" and all(t is None for t in saved[1:N])
            else:
                assert [t.term for t in saved[:N]] == [f"(cut p p.x {i})" for i in range(N)]
        ret = backward(ctx, *args)
        if delayed:
            b.call("0")
        if grouped:
            assert casts == ([None] if single_b else list(range(N)))
            assert packed[0]() is None
            b.release("2 * bias")
            if not delayed:
                b.release("o")
        return ret

    def flush(layer):
        nonlocal stage
        stage = drain
        if delayed and grouped:
            q = layer.wgrad_store.context
            ((tensors, _),) = q.queue
            assert tensors[0].offsets is offsets[1] and tensors[1].offsets is offsets[2]
        backward_dw(layer)
        if delayed and grouped:
            drain.release("o")

    module.forward, fn.backward, module.backward_dw = start, back, flush
    env["torch"].empty, env["torch"].stack = empty, stack
    env["tex"].splits_to_offsets_multi = make_offsets
    env["_split_quantization"]._split_quantize = split
    env.update(
        GroupedTensorStorage=Group,
        GroupedTensor=Group,
        compute_grouped_dbias=dbias,
        general_grouped_gemm=gemm,
        general_grouped_gemm_for_grouped_tensor=gemm,
    )
    config = NS(
        bias=True,
        ret=False,
        grouped=grouped,
        save=save,
        dx=True,
        dw=True,
        fuse=fused,
        delay=delayed,
        prior=False,
        overwrite=False,
    )
    trace = extract.run(env, config, False, single_w, single_b)
    assert trace["queued"] == str(int(delayed))
    return f, b, drain


def main():
    lines = ["import LayerMemory", "open LayerMemory", "namespace GroupedStorage"]
    forwards, backwards = {}, {}
    for grouped, delayed in product([False, True], repeat=2):
        f, b, drain = run(grouped, delayed, False, False, False, False)
        assert forwards.setdefault(grouped, f.lean()) == f.lean()
        backwards[grouped, delayed] = (b.lean(), drain.lean())
        layouts = [False, True] if grouped else [False]
        for fused, save, sw, sb in product([False, True], [False, True], layouts, layouts):
            f1, b1, d1 = run(grouped, delayed, fused, save, sw, sb)
            assert f1.lean() == f.lean("pack" if sb else None)
            assert b1.lean() == b.lean("w" if fused else None)
            assert d1.lean() == drain.lean()
    lines.append("def forward (y pack o toff tf : Nat) : Bool → List Step")
    for grouped, trace in forwards.items():
        lines.append(f"  | {str(grouped).lower()} => {trace}")
    lines.append("def backward (x w bias o tr td tw : Nat) : Bool → Bool → List Step × List Step")
    for (grouped, delayed), (trace, drain) in backwards.items():
        flags = f"{str(grouped).lower()}, {str(delayed).lower()}"
        lines.append(f"  | {flags} => ({trace}, {drain})")
    lines.append("end GroupedStorage")
    Path("ExtractedGroupedMemory.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
