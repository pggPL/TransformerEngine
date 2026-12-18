# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Lower EP group checks. Trace determinism selection and the runtime overlap gate."""

import ast
from dataclasses import asdict, dataclass, fields, replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, load
from symbolic import boolean


def guards(fn, inputs):
    parents = {child: parent for parent in ast.walk(fn) for child in ast.iter_child_nodes(parent)}
    for stmt in ast.walk(fn):
        if not isinstance(stmt, ast.Raise):
            continue
        tests = []
        while parents[stmt] is not fn:
            guard = parents[stmt]
            assert isinstance(guard, ast.If) and stmt in guard.body
            tests.append(boolean(guard.test, inputs))
            stmt = guard
        yield "(" + " && ".join(reversed(tests)) + ")"


def function(nodes, name):
    return next(node for node in nodes if getattr(node, "name", None) == name)


ep = ast.parse((ROOT / "ep.py").read_text()).body
fused = "ops/fused/moe_overlap.py"
cls = function(ast.parse((ROOT / fused).read_text()).body, "FusedMoE")
boot = function(ep, "ep_bootstrap")
assert "eager = recv_capacity_per_rank is None" in map(ast.unparse, boot.body)
boot_guards = list(
    guards(
        boot,
        {
            "max_num_sms": "(g.budget != 0)",
            "sm_config is not None": "g.hasSm",
            "recv_capacity_per_rank is not None": "g.capacity.isSome",
            "recv_capacity_per_rank < 1": "decide (g.capacity.getD 0 < 1)",
            "_BOOTSTRAPPED": "g.active",
            "ep_group.size() < 2": "decide (g.ranks < 2)",
            "num_topk < 1": "decide (g.topK < 1)",
            "zero_copy": "g.zeroCopy",
            "eager": "g.capacity.isNone",
            "drop_on_overflow": "g.drop",
            "tex.ep_zero_copy_supported()": "g.symmetric",
        },
    )
)
dynamic = list(
    guards(
        function(cls.body, "_check_runtime_support"),
        {
            "torch.is_autocast_enabled()": "x.autocast",
            "torch.get_autocast_dtype('cuda') != torch.bfloat16": "!x.castBF",
            "fc1_op.need_backward_dw()": "x.delayFirst",
            "fc2_op.need_backward_dw()": "x.delaySecond",
        },
    )
)
dynamic.extend(
    guards(
        function(cls.body, "fuser_forward"),
        {
            "any((OUTPUT_BUFFER_KEY in kw or GRAD_INPUT_BUFFER_KEY in kw for kw in basic_op_kwargs))": (
                "(x.outputBuffer || x.gradBuffer)"
            ),
            "input_.is_contiguous()": "x.contiguous",
            "topk_idx.dtype not in (torch.int32, torch.int64)": (
                "(x.indices != 32 && x.indices != 64)"
            ),
            "buffer.eager": "x.eager",
            "torch.cuda.is_current_stream_capturing()": "x.capture",
        },
    )
)
assert "self._check_runtime_support()" in map(ast.unparse, function(cls.body, "fuser_forward").body)
for key in ("_check_runtime_support", "fuser_backward"):
    assert "_check_deterministic()" in map(ast.unparse, function(cls.body, key).body)

lines = [
    "import MoEBootstrapSpec",
    "",
    "namespace MoE.Bootstrap",
    "\ndef bootRejects (g : Group) : Bool :=\n  " + " ||\n  ".join(boot_guards),
    "\ndef runtimeRejects (x : Runtime) : Bool :=\n  " + " ||\n  ".join(dynamic),
]
flags = (False, True)
group = NS(size=lambda: 4, group_name="ep")
torch = NS(bfloat16="bf16", cuda=NS(current_device=lambda: 0))
events = []
env = dict(
    __name__=__name__,
    dataclass=dataclass,
    fields=fields,
    asdict=asdict,
    replace=replace,
    torch=torch,
    _BOOTSTRAPPED=False,
    _ATEXIT_REGISTERED=True,
    _check_nccl_runtime_version=lambda: None,
    _moe_overlap_available=lambda: False,
    dist=NS(barrier=lambda **kw: events.append(("barrier", kw["group"]))),
    tex=NS(
        get_nccl_comm_ptr=lambda g: 9,
        ep_initialize=lambda *args, **kw: events.append(("init", args)),
    ),
    warnings=NS(warn=lambda msg: events.append("warn")),
    release_symm_mem_pool=lambda: None,
)
env["tex"].ep_finalize = lambda: events.append("finalize")
load(
    env,
    "ep.py",
    [
        "EpSmConfig",
        "ep_bootstrap",
        "ep_finalize",
        "_deterministic_requested",
        "_group_deterministic",
        "_check_non_negative_ints",
        "_check_non_negative_int",
    ],
)
load(env, fused, ["_check_deterministic"])


def settings(allow, torch_flag):
    env["os"] = NS(
        getenv=lambda name, default: {"NVTE_ALLOW_NONDETERMINISTIC_ALGO": str(int(allow))}[name]
    )
    torch.are_deterministic_algorithms_enabled = lambda: torch_flag


def configured(override, allow, torch_flag, capacity):
    events.clear()
    settings(allow, torch_flag)
    env["ep_bootstrap"](group, 12, 128, 512, 2, capacity, deterministic=override)
    barrier, init = events
    assert barrier == ("barrier", group) and init[0] == "init"
    state = env["_BOOTSTRAP_SETTINGS"]
    assert init[1][:-1] == (9, "ep", 12, 128, capacity or 0, 512, "bf16", False, 2, False)
    assert env["_EP_GROUP"] is group and env["_EAGER"] == (capacity is None)
    assert state["num_local_experts"] == 3 and state["recv_capacity_per_rank"] == capacity
    assert env["_group_deterministic"]() == init[1][-1]
    env["ep_finalize"]()
    env["ep_finalize"]()
    assert events == [barrier, init, "finalize"] and not env["_BOOTSTRAPPED"]
    return str(init[1][-1]).lower()


lines.append(
    "\ndef configured (override : Option Bool) (allow torch : Bool) : Bool :=\n  match"
    " override,allow,torch with"
)
for override, allow, torch_flag in product((None, *flags), flags, flags):
    override_tag = "none" if override is None else "some " + str(override).lower()
    (choice,) = {configured(override, allow, torch_flag, cap) for cap in (None, 384)}
    lines.append(f"  | {override_tag},{str(allow).lower()},{str(torch_flag).lower()} => {choice}")

lines.append(
    "\ndef verdict (fixedOrder allow torch warn : Bool) : Verdict :=\n  match"
    " fixedOrder,allow,torch,warn with"
)
for fixed, allow, torch_flag, warn in product(flags, repeat=4):
    events.clear()
    settings(allow, torch_flag)
    env["_BOOTSTRAP_SETTINGS"] = {"deterministic": fixed}
    torch.is_deterministic_algorithms_warn_only_enabled = lambda: warn
    try:
        env["_check_deterministic"]()
    except RuntimeError as err:
        assert "deterministic" in str(err)
        decision = "reject"
    else:
        decision = "warning" if events == ["warn"] else "proceed"
    key = ",".join(str(flag).lower() for flag in (fixed, allow, torch_flag, warn))
    lines.append(f"  | {key} => .{decision}")
Path("ExtractedMoEBootstrap.lean").write_text("\n".join(lines + ["", "end MoE.Bootstrap", ""]))
