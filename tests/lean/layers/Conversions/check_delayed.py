# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Follow the Quantize delayed buffers through both global reductions."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, load
from layers.Conversions.correctness_recipe import recipes
from layers.Norms.check_admission import lower
from layers.Norms.fuser import context
from layers.Norms.fuser_proof_ops import Plain


class Rows:
    def __init__(self, *shape, **_):
        self.items = [object() for _ in range(shape[0])]
        self.storage = object()

    def __getitem__(self, key):
        if isinstance(key, slice):
            out = Rows(0)
            out.items = self.items[key]
            out.storage = self.storage
            return out
        assert key == 0
        return Cell(self)

    def size(self, d):
        assert d == 0
        return len(self.items)

    def clone(self):
        out = Rows(0)
        out.items = self.items.copy()
        return out


class Cell:
    def __init__(self, owner):
        self.owner = owner

    def __getitem__(self, i):
        assert i == 0
        return self

    def reshape(self, shape):
        assert shape == (1,)
        return self


def setup():
    env = recipes()
    load(env, "quantization.py", ["CustomRecipeState"])
    names = """autocast_enter autocast_exit get_buffer_info get_meta_tensor_key get_key_in_buffer
        get_fwd_bwd_key get_unique_autocast_key split_key_in_buffer is_first_fp8_module
        is_fp8_enabled get_fp8_recipe get_fp8_group fp8_graph_capturing
        get_autocast_state set_autocast_state
        add_fp8_tensors_to_global_buffer reduce_and_update_fp8_tensors""".split()
    manager = type("Manager", (), load(env, "quantization.py", names, "FP8GlobalStateManager"))
    env.update(FP8GlobalStateManager=manager, _is_graph_capturing=lambda: False)

    class Q:
        def __init__(self, scale, amax, dtype):
            self.scale, self.amax, self.dtype = scale, amax, dtype

        def __call__(self, x):
            return env["tex"].quantize(x, self)

    env["Float8Quantizer"] = Q
    torch = env["torch"]
    torch.ones = torch.zeros = Rows
    torch.cat = lambda ts: ts
    torch.no_grad = nullcontext
    torch.cuda = NS(is_current_stream_capturing=lambda: False)
    torch.distributed = NS(is_initialized=lambda: False)

    def pad_history(x, pad):
        assert pad[:3] == (0, 0, 0)
        out = Rows(pad[-1])
        out.items = x.items + out.items
        return out

    torch.nn.functional = NS(pad=pad_history)
    return env


def run(env, bits):
    c = NS(**bits)
    manager = env["FP8GlobalStateManager"]
    manager.quantization_state = NS(
        autocast_depth=0,
        fp8_enabled=False,
        fp8_recipe=None,
        fp8_distributed_group=None,
        fp8_calibration=False,
        is_first_fp8_module=False,
        fp8_graph_capturing=False,
        autocast_arguments={},
        global_amax_buffer={},
        global_amax_history_buffer={},
        global_scale_buffer={},
    )
    op = env["Quantize"](True, True)
    call = env["OperationFuser"]([op]) if c.persistent else op.forward
    log = []

    def record(values, histories, scales, algo, dtype, margin):
        [row], [history], [scale] = values, histories, scales
        assert algo == "max" and row.owner is history
        log.append((history, scale, dtype, margin))

    env["tex"].fused_amax_and_scale_update_after_reduction = record

    def execute(long, hybrid, margin):
        log.clear()
        fn, ctx = context(env, True, False)
        recipe = env["DelayedScaling"](
            amax_history_len=4 if long else 2,
            reduce_amax=False,
            fp8_format=env["Format"].HYBRID if hybrid else env["Format"].E4M3,
            margin=int(bool(margin)),
        )
        prior = manager.get_autocast_state()
        manager.autocast_enter(enabled=True, fp8_recipe=recipe)
        x = Plain((16, 16), B).requires_grad_(True)
        y = call(x)
        manager.set_autocast_state(prior)
        manager.autocast_exit(True, False)
        dx, *tail = fn.backward(ctx, Plain(x.shape, B))
        assert tail == [None] * 4
        directions = []
        for t, (hist, scale, dtype, bias) in zip((y, dx), log, strict=True):
            q = t._quantizer
            assert hist is q.amax.owner and scale is q.scale.owner
            assert q.dtype == dtype
            directions.append((hist, scale, dtype, bias))
        return directions

    old = execute(c.oldLong, c.oldHybrid, c.oldMargin)
    new = execute(c.long, c.hybrid, c.margin)
    for (prev, s, _, _), (hist, scale, _, _) in zip(old, new, strict=True):
        assert s is scale
        assert hist.size(0) == (4 if c.long else 2)
        assert prev.items[:2] == hist.items[:2]
        assert (hist is prev) == (bool(c.long) == bool(c.oldLong))
        assert (hist.storage is prev.storage) == (hist is prev)
    (hf, _, f, m), (hb, _, b, bm) = new
    assert b in ("e4m3", "e5m2") and f == "e4m3" and bm == m and hf is not hb
    yield str(hf.size(0)), str(hf.storage is old[0][0].storage).lower(), str(
        b == "e5m2"
    ).lower(), str(bool(m)).lower()


if __name__ == "__main__":
    env = setup()
    code = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace QuantizeDelayed
structure Update where
  length : Nat
  reused : Bool
  hybrid : Bool
  margin : Bool
  deriving DecidableEq
"""
    code += lower(
        "Call",
        "update",
        "persistent oldLong oldHybrid oldMargin long hybrid margin",
        lambda bits: run(env, bits),
        "Update",
    )
    Path("ExtractedConversionsDelayed.lean").write_text(code + "\nend QuantizeDelayed\n")
