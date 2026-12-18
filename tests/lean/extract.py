# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Generate the Lean decisions from the current checkout, using Python's standard library."""

import ast
import itertools
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS

import abstract as e
from delayed_grad import checked_accumulate
from symbolic import Branch, boolean, explore, updates


if not __debug__:
    raise RuntimeError("The extractor requires Python assertions")

env = e.make_env()
env["_accumulate_delayed_grad"] = checked_accumulate(env["_accumulate_delayed_grad"])
tree = ast.parse((e.ROOT / "module/linear.py").read_text())


def one(nodes):
    (item,) = nodes
    return item


def function(name, parent=tree):
    return one(s for s in parent.body if isinstance(s, ast.FunctionDef) and s.name == name)


def assignment(fn, target, rhs=None):
    return one(
        s
        for s in ast.walk(fn)
        if isinstance(s, ast.Assign)
        and ast.unparse(s.targets[0]) == target
        and (rhs is None or ast.unparse(s.value) == rhs)
    )


def branch(fn, prefix):
    return one(
        s for s in ast.walk(fn) if isinstance(s, ast.If) and ast.unparse(s.test).startswith(prefix)
    )


def fragment(*nodes):
    return compile(ast.Module(body=list(nodes), type_ignores=[]), "linear.py", "exec")


linear = one(s for s in tree.body if isinstance(s, ast.ClassDef) and s.name == "Linear")
init = function("__init__", linear)
forward = function("forward", linear)
fwd = function("_linear_forward_impl")
bwd = function("_linear_backward_impl")
normalize = fragment(branch(forward, "skip_fp8_weight_update is not None"))
bias_routing = fragment(
    assignment(init, "self.apply_bias"),
    branch(init, "self.parallel_mode == 'row' and self.apply_bias"),
    assignment(forward, "linear_bias_tensor"),
)
extra_in = fragment(
    assignment(bwd, "gemm_out_is_dgrad"),
    one(
        s
        for s in ast.walk(bwd)
        if isinstance(s, ast.Assign)
        and ast.unparse(s.targets[0]) == "dgrad_includes_returned_input"
        and isinstance(s.value, ast.BoolOp)
    ),
)
extra_out = fragment(branch(bwd, "bwd_args.requires_dgrad and bwd_args.grad_returned_input"))
dgrad_call = one(
    c
    for c in ast.walk(bwd)
    if isinstance(c, ast.Call)
    and ast.unparse(c.func) == "general_gemm"
    and any(k.arg == "C" for k in c.keywords)
)
extra_arg = compile(
    ast.Expression(one(k.value for k in dgrad_call.keywords if k.arg == "C")), "linear.py", "eval"
)
cache = fragment(
    assignment(forward, "cache_name"),
    assignment(forward, "weight_workspace", "None"),
    branch(forward, "cache_name is not None"),
)
quantize = fragment(
    assignment(fwd, "update_ws"), assignment(fwd, "(weightmat, new_weight_workspace)")
)
publish = fragment(branch(forward, "new_weight_workspace is not None and cache_name is not None"))
select_dx = fragment(
    assignment(bwd, "weight_for_dgrad", "weight_fp8"),
    branch(bwd, "bwd_args.backward_override == 'dequantized'"),
)


class Tensor(e.Tensor):
    grad = None
    start = 0
    add_count = 0

    def to(self, dtype):
        result = Tensor(self.shape, dtype)
        result.source = getattr(self, "source", self)
        result.start = self.start
        return result

    def split(self, sizes, dim):
        assert dim == 0 and sum(sizes) == self.shape[0]
        parts = []
        start = self.start
        for n in sizes:
            part = Tensor((n, *self.shape[1:]), self.dtype)
            part.source = getattr(self, "source", self)
            part.start = start
            parts.append(part)
            start += n
        return parts

    def is_contiguous(self):
        return True

    def add_(self, other):
        self.add_count += 1
        self.added = other

    def sum(self, dim):
        assert dim == (0,)
        return Tensor((self.shape[-1],), self.dtype)

    def numel(self):
        return 16

    def __add__(self, other):
        return ("add", self, other)


def mat():
    return Tensor((16, 16), e.B)


env["is_distributed_weight"] = lambda w: getattr(w, "dist", False)
env["materialize_weight_for_backward"] = lambda w: [w]


def backward(c):
    get = lambda key: bool(getattr(c, key, False))
    weight, x = mat(), mat()
    weight.dist = get("dist")
    weight.overwrite_main_grad = get("overwrite")
    if get("marked"):
        weight.grad_added_to_main_grad = False
    main, fsdp, distributed = mat(), mat(), mat()
    weight.main_grad = main
    weight.grad_buffer = lambda: distributed
    if get("fsdp"):
        weight.__fsdp_param__ = True
        weight.get_main_grad = lambda: fsdp
    bias = Tensor((16,), e.B)
    bias.requires_grad = get("trainB")
    route = dict(
        self=NS(parallel_mode="row" if get("row") else None),
        bias=get("bias"),
        return_bias=get("returnB"),
        bias_tensor=bias,
    )
    exec(bias_routing, env, route)
    internal = route["linear_bias_tensor"]
    first = dict(
        skip_fp8_weight_update=object() if get("gpuFlag") else None,
        is_first_microbatch=get("first") if get("known") else None,
    )
    exec(normalize, env, first)
    store = env["WeightGradStore"](get("delay"), False)
    quant = env["Float8CurrentScalingQuantizer"]
    is_q = get("fp8") or get("debug")
    args = NS(
        inp=x,
        weight=weight,
        bias=internal,
        is_grad_enabled=True,
        activation_dtype=e.B,
        weight_requires_grad=get("dw"),
        input_requires_grad=get("dx"),
        bias_requires_grad=internal is not None and bias.requires_grad,
        debug=get("debug"),
        fp8=get("fp8"),
        custom=False,
        backward_override="high_precision" if get("override") else None,
        input_quantizer=quant() if is_q else None,
        weight_quantizer=quant() if is_q else None,
        grad_output_quantizer=quant() if is_q else None,
        grad_weight_quantizer=None,
        grad_input_quantizer=None,
        backward_input_needs_gather=False,
        is_first_microbatch=first["is_first_microbatch"],
        tp_group=None,
        parallel_mode="row" if get("row") else None,
        sequence_parallel=False,
        tensor_parallel=False,
        tp_size=1,
        ub_name=None,
        ub_overlap_ag_dgrad=False,
        ub_overlap_rs_dgrad=False,
        ub_bulk_dgrad=False,
        ub_bulk_wgrad=False,
        is_fsdp2=get("fsdp"),
        fsdp_group=None,
        cpu_offloading=False,
        fuse_wgrad_accumulation=get("fuse"),
        wgrad_store=store if get("delay") else None,
    )
    b = env["LinearBwdArgs"]()
    ctx = dict(
        saved_tensor_aliases=("inp", "weight", "weight", "bias" if internal else None),
        fsdp_shapes=[],
    )
    b.inputmat, b.weight_fp8, b.saved_weight, b.bias = env["_linear_setup_ctx"](
        b, args, (mat(), None), ctx, (None,) * 4
    )
    b.grad_output = mat()
    calls, final, hooks = [], [], []

    def tex_gemm(
        a,
        ta,
        dy,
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
        assert not ta and grad and kw["alpha"] == 1 and kw["beta"] == int(accumulate)
        assert kw["C"] is None
        if not tb:
            return mat(), None, None, None
        calls.append(dict(out=out, accumulate=accumulate))
        out = out if out is not None else mat()
        return out, Tensor((16,), e.B) if bias is not None else None, None, None

    def finalize(w, grads):
        final.append(True)
        return [None] if get("consume") else grads

    env["tex"].generic_gemm = tex_gemm
    env.update(finalize_weight_grads=finalize)
    fake_dw, _, fake_b = env["_linear_backward_fake"](b)
    dw, dx, db = env["_linear_backward_impl"](b)
    before = len(calls)
    pending = store.enabled and not store.context.empty()
    weight_parts = [mat(), mat()] if get("split") else [weight]
    bias_parts = [Tensor((8,), e.B), Tensor((8,), e.B)] if get("split") else [bias]
    for parts, active in ((weight_parts, get("dw")), (bias_parts, get("trainB"))):
        for p in parts:
            p.requires_grad = active
            if get("split"):
                p.shape = (8, *p.shape[1:])
            if get("prior"):
                p.grad = Tensor(p.shape, p.dtype)
    wleaf, bleaf = weight_parts[0], bias_parts[0]
    wprev, bprev = wleaf.grad, bleaf.grad
    if store.enabled:
        obj = NS(
            fuse_wgrad_accumulation=get("fuse"),
            wgrad_store=store,
            weight_names=["w", "w2"] if get("split") else ["w"],
            w=wleaf,
            w2=weight_parts[-1],
            use_bias=get("bias"),
            bias_names=["b", "b2"] if get("split") else ["b"],
            b=bleaf,
            b2=bias_parts[-1],
            _trigger_wgrad_accumulation_and_reduce_hooks=lambda: hooks.append(True),
        )
        obj.need_backward_dw = lambda: env["need_backward_dw"](obj)
        env["backward_dw"](obj)
        assert store.context.empty() and len(hooks) == 1
        for parts in (weight_parts, bias_parts):
            assert len({(p.grad is None, hasattr(p.grad, "added")) for p in parts}) == 1
    assert len(calls) <= 1
    assert before == int(get("dw") and not get("delay"))
    assert pending == (get("dw") and get("delay"))
    kw = calls[0] if calls else {}
    out = kw.get("out")
    result = dict(
        now=before == 1,
        pending=pending,
        called=bool(calls),
        toBuffer=out is not None,
        acc=kw.get("accumulate", False),
        fromFSDP=out is fsdp,
        fromDist=out is distributed,
        fromMain=out is main,
        markedNow=getattr(weight, "grad_added_to_main_grad", False),
        finalize=bool(final),
        hooks=bool(hooks),
        retW=dw is not None,
        fakeW=fake_dw is not None,
        setW=wleaf.grad is not wprev,
        addW=hasattr(wprev, "added"),
        internal=internal is not None,
        post=route["self"].gemm_bias_unfused_add,
        retB=db is not None,
        fakeB=fake_b is not None,
        setB=bleaf.grad is not bprev,
        addB=hasattr(bprev, "added"),
        retX=dx is not None,
    )
    assert all(type(v) is bool for v in result.values())
    if not get("delay") and not get("dist") and not get("debug"):
        assert result["fakeW"] == result["retW"] and result["fakeB"] == result["retB"]
    return result


def backward_dw(c):
    store = env["WeightGradStore"](True)
    events = []

    def job(i):
        events.append(i)
        return None, None

    if c.queued:
        store.put([0], job)
        store.put([1], job)
    obj = NS(
        wgrad_store=store,
        weight_names=["w"],
        w=NS(requires_grad=c.trainable),
        fuse_wgrad_accumulation=True,
        use_bias=False,
        _trigger_wgrad_accumulation_and_reduce_hooks=lambda: events.append("hook"),
    )
    obj.need_backward_dw = lambda: env["need_backward_dw"](obj)
    env["torch"].distributed = NS(is_initialized=lambda: False)
    try:
        env["backward_dw"](obj)
    except RuntimeError as exc:
        if not str(exc).startswith("Pop empty queue") or events:
            raise
        return dict(failed=True, popped=False, hooked=False)
    assert events in ([], ["hook"], [0], [0, "hook"]), events
    assert store.context.qsize() == 2 * bool(c.queued) - (0 in events)
    return dict(failed=False, popped=0 in events, hooked="hook" in events)


router = dict(dataclass=dataclass, __name__=__name__)
fwd_args = e.load(router, "module/linear.py", ["LinearFwdArgs"])["LinearFwdArgs"]
e.load(router, "module/linear.py", ["_dgrad_uses_ub_buffer", "_cache_for_recompute"])
e.load(router, "module/linear.py", ["forward", "_compile_eager_fallback_reason"], "Linear")


def dispatch(c):
    """Run both real guards, allowing either to reject for an additional reason."""
    events = []

    def compiled(args):
        events.append("compiled")
        return mat(), None

    def eager(*args):
        events.append("eager")
        return mat(), None, None

    def early(*args):
        events.append("early")
        reason = router["_compile_eager_fallback_reason"](module, *args)
        return reason or ("unsupported" if c.early else None)

    def late(args):
        events.append("late")
        reason = args.compile_unsupported_reason()
        return reason or ("unsupported" if c.late else None)

    router.update(
        torch=NS(
            compiler=NS(is_compiling=lambda: c.compiling),
            is_grad_enabled=lambda: c.gradOn,
            _dynamo=NS(graph_break=e.discard),
        ),
        FP8GlobalStateManager=NS(fp8_graph_capturing=lambda: False, is_fp8_enabled=lambda: False),
        is_in_onnx_export_mode=lambda: False,
        QuantizedTensor=e.Unsupported,
        QuantizedTensorStorage=e.Unsupported,
        is_cpu_offload_enabled=lambda: c.offload,
        is_distributed_weight=lambda _: c.dist,
        is_value_opaque_quantizer=lambda _: False,
        is_custom=lambda _: False,
        _linear_op=compiled if c.registered else None,
        _linear_eager=eager,
        check_gemm_dims=e.discard,
        warn_if_compile_disabled=e.discard,
        warn_compile_eager_fallback=e.discard,
        LinearFwdArgs=lambda **kw: NS(compile_unsupported_reason=lambda: late(fwd_args(**kw))),
    )

    def quantizers(*args):
        return (object() if c.unregistered else None,) + (None,) * 5

    module = NS(
        is_debug_iter=lambda: c.debug,
        _compile_eager_fallback_reason=early,
        _forward_eager_fallback=lambda *args: eager()[0],
        prepare_forward=lambda x, **kw: x,
        end_forward=e.discard,
        _get_weight_and_bias_tensors=lambda: (NS(requires_grad=True), None),
        _get_quantizers=quantizers,
        _get_debug_quantizers=quantizers,
        no_debug_features_active=lambda _: False,
        activation_dtype=e.B,
        wgrad_store=env["WeightGradStore"](c.delay),
        fuse_wgrad_accumulation=c.fuse,
        return_input=c.returnX,
        tp_size=1,
        parallel_mode=None,
        tp_group=None,
        symmetric_ar_type=None,
        fsdp_group=object() if c.manual else None,
        ub_name=None,
        **dict.fromkeys(
            (
                "fp8 fp8_calibration save_original_input sequence_parallel is_fsdp2 "
                "ub_overlap_ag_fprop ub_overlap_rs_fprop ub_overlap_ag_dgrad ub_overlap_rs_dgrad "
                "ub_bulk_dgrad ub_bulk_wgrad apply_bias gemm_bias_unfused_add "
                "return_bias"
            ).split(),
            False,
        ),
    )
    inp = e.Unsupported() if c.quantized else NS()
    inp.requires_grad = c.dx
    router["forward"](module, inp, fp8_output=c.fp8Out)
    assert events in (
        ["eager"],
        ["early", "eager"],
        ["early", "late", "eager"],
        ["early", "late", "compiled"],
    ), events
    return dict(
        compiled="compiled" in events,
        eager="eager" in events,
        first="early" in events,
        second="late" in events,
    )


def check_splits():
    cases = 0
    for sizes, tail in itertools.product(((2,), (2, 2), (1, 3, 2)), ((), (16,))):
        for flags in itertools.product((False, True), repeat=2 * len(sizes)):
            params = []
            for size, train, prior in zip(sizes, flags[::2], flags[1::2]):
                p = Tensor((size, *tail), e.B)
                p.requires_grad = train
                p.grad = Tensor(p.shape, p.dtype) if prior else None
                params.append(p)
            for _ in range(2):
                env["_accumulate_delayed_grad"](params, Tensor((sum(sizes), *tail), e.F))
            cases += 1
    print("Delayed gradient contract", cases, "cases")


def dx_route(c):
    t = Tensor((16, 16), e.B if c.same else e.F) if c.extra else None
    d = mat()
    args = NS(
        activation_dtype=e.B,
        grad_returned_input=t,
        requires_dgrad=c.dx,
        parallel_mode="column" if c.col else None,
        tp_size=2 if c.multi else 1,
    )
    ns = dict(
        bwd_args=args,
        gemm_out=d if c.out else None,
        ub_obj_dgrad=d if c.ub else None,
        grad_input_quantizer=d if c.quant else None,
        dgrad=d,
        dgrad_includes_returned_input=False,
    )
    if c.dx:
        exec(extra_in, env, ns)
    fused = eval(extra_arg, env, ns) if c.dx else None
    exec(extra_out, env, ns)
    assert fused is None or fused is t
    assert ns["dgrad"] is d or ns["dgrad"] == ("add", d, t)
    return dict(inGemm=fused is not None, after=ns["dgrad"] is not d)


def column_policy():
    """Translate the two weight-quantizer configuration blocks once each."""
    cache_call = one(
        k.value
        for k in assignment(forward, "fwd_args").value.keywords
        if k.arg == "cache_for_recompute"
    )
    assert (
        ast.unparse(cache_call) == "_cache_for_recompute(cache_name is not None, is_grad_enabled)"
    )
    (ret,) = function("_cache_for_recompute").body
    assert isinstance(ret, ast.Return)
    cache_expr = boolean(
        ret.value,
        {
            "cache_weight": "c.cache",
            "is_grad_enabled": "c.gradOn",
            "is_fp8_activation_recompute_enabled()": "c.region",
            "in_fp8_activation_recompute_phase()": "c.replay",
        },
    )
    fields = "gradOn dx cache region replay override fsdp dist".split()
    lines = [
        "structure Columns where",
        *(f"  {field} : Bool" for field in fields),
        "",
        f"def Columns.forReplay (c : Columns) : Bool := {cache_expr}",
    ]
    for side, fn in (("real", fwd), ("fake", function("_linear_forward_fake"))):
        block = one(
            node
            for node in ast.walk(fn)
            if isinstance(node, ast.If)
            and any(
                isinstance(s, ast.Expr)
                and isinstance(s.value, ast.Call)
                and ast.unparse(s.value.func) == "weight_quantizer.set_usage"
                for s in node.body
            )
        )
        *body, call = block.body
        assert (
            ast.unparse(call)
            == "weight_quantizer.set_usage(rowwise=True, columnwise=columnwise_usage)"
        )
        inputs = {
            "args.input_requires_grad": "c.dx",
            "args.cache_for_recompute": "c.forReplay",
            "args.is_grad_enabled": "c.gradOn",
            "args.is_fsdp2": "c.fsdp",
            "args.backward_override is not None": "c.override",
            "is_distributed_weight(args.weight)": "c.dist",
        }
        local = ["is_grad_enabled"]
        if side == "real":
            local += ["is_fsdp2", "is_dist_weight"]
            assert (
                ast.unparse(assignment(fn, "backward_override").value) == "args.backward_override"
            )
            inputs["backward_override is not None"] = "c.override"
        for key in local:
            inputs[key] = boolean(assignment(fn, key).value, inputs)
        expr = updates(body, "columnwise_usage", inputs)
        lines.append(f"def Columns.{side} (c : Columns) : Bool := {expr}")
    return "\n".join(lines)


def expr(term):
    if not isinstance(term, Branch):
        assert type(term) is bool
        return str(term).lower()
    low, high = expr(term.low), expr(term.high)
    x = "c." + term.key
    if low == "false":
        return x if high == "true" else f"({x} && {high})"
    if high == "false":
        return f"!{x}" if low == "true" else f"(!{x} && {low})"
    if high == "true":
        return f"({x} || {low})"
    if low == "true":
        return f"(!{x} || {high})"
    return f"(if {x} then {high} else {low})"


def table(name, axes, fields, run):
    keys = axes.split()

    def trace(flags):
        result = run(NS(**flags))
        return [result[field] for field in fields.split()]

    terms, count = explore(keys, trace)
    expressions = [expr(term) for term in terms]
    print(name, count, "paths for", 2 ** len(keys), "assignments")
    body = [f"structure {name} where"] + [f"  {k} : Bool" for k in keys]
    body += ["  deriving Inhabited", "", f"namespace {name}"]
    for field, result in zip(fields.split(), expressions, strict=True):
        arg = "c" if "c." in result else "_c"
        body.append(f"def {field} ({arg} : {name}) : Bool := {result}")
    body += [f"end {name}"]
    return "\n".join(body)


def dx_case(c):
    workspace, param = mat(), mat()
    mode = ("dequantized" if c.dequant else "high_precision") if c.override else None
    ns = dict(
        weight_fp8=workspace,
        saved_weight=param,
        bwd_args=NS(activation_dtype=workspace.dtype, backward_override=mode),
    )
    exec(select_dx, env, ns)
    w = ns["weight_for_dgrad"]
    assert w is workspace or w is param
    return dict(saved=w is param)


class Workspace:
    def __init__(self, value):
        self.value = value

    def quantize_(self, tensor, noop_flag):
        if not noop_flag:
            self.value = tensor


class Quantizer:
    internal = True

    def quantize(self, x, dtype):
        return Workspace(x)


def case(c):
    old, fresh = mat(), mat()
    fresh.dist = c.dist
    prior = Workspace(old)
    registry = {"weight": prior} if c.present else {}
    obj = NS(is_fsdp2=c.fsdp, _fp8_workspaces=registry)
    env["torch"].Tensor = type(fresh)
    flag = c.noop if c.gpuFlag else None
    ns = dict(
        self=obj,
        is_first_microbatch=c.first if c.known else None,
        skip_fp8_weight_update=flag,
        weight_tensor=fresh,
        use_compiled_op=c.compiled,
        weight=fresh,
        weight_quantizer=Quantizer(),
        fsdp_group=None,
        activation_dtype="bf16",
    )
    exec(normalize, env, ns)
    exec(cache, env, ns)
    ns["args"] = NS(
        weight_workspace=ns["weight_workspace"],
        cache_weight=ns["cache_name"] is not None,
        skip_fp8_weight_update=flag,
    )
    env["_is_weight_workspace_valid"] = lambda *_: c.compatible
    if c.quant:
        exec(quantize, env, ns)
        used = ns["weightmat"].value
        exec(publish, env, ns)
    else:
        used = fresh
    entry = registry.get("weight")
    assert used is old or used is fresh
    assert entry is None or entry.value is old or entry.value is fresh
    return dict(
        passOld=ns["weight_workspace"] is not None,
        useOld=used is old,
        newValue=entry is not None and entry.value is fresh,
        newObject=entry is not None and entry is not prior,
        hasEntry=entry is not None,
    )


if __name__ == "__main__":
    check_splits()
    parts = [
        "import Std\n\nnamespace LinearState",
        column_policy(),
        table(
            "W",
            "dw delay fuse dist consume fsdp marked overwrite gpuFlag known first split prior",
            "now pending called toBuffer acc fromFSDP fromDist fromMain markedNow finalize hooks "
            "retW fakeW setW addW",
            backward,
        ),
        table(
            "B",
            "bias returnB row dw delay split prior override fp8 debug trainB dx",
            "internal post retB fakeB setB addB retX",
            backward,
        ),
        table("X", "dx extra same col multi out ub quant", "inGemm after", dx_route),
        table(
            "Access",
            "quant dist fsdp present compatible gpuFlag noop known first compiled",
            "passOld useOld newValue newObject hasEntry",
            case,
        ),
        table("Operand", "override dequant", "saved", dx_case),
        table("DW", "trainable queued", "failed popped hooked", backward_dw),
        table(
            "Route",
            "compiling registered early late delay fuse debug dist returnX unregistered "
            "gradOn dx fp8Out offload manual quantized",
            "compiled eager first second",
            dispatch,
        ),
        "end LinearState",
    ]
    Path("Decisions.lean").write_text("\n\n".join(parts) + "\n")
