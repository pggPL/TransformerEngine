# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Public LayerNormMLP construction, compilation fallback and cache selection."""

import ast
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import extract as layer
from abstract import B, ROOT, Tensor, discard, load
from correctness import GATED, column, install


class Base:
    def __init__(self, name):
        self.params = {}
        self.fp8 = self.fp8_calibration = self.is_fsdp2 = False
        self.fsdp_group = self.fp8_meta = None
        self.activation_dtype = B
        self._fp8_workspaces = {}

    def set_tensor_parallel_group(self, group):
        self.tp_group = group

    def register_parameter(self, name, param, **kw):
        self.params[name] = param
        setattr(self, name, param)
        param.term = name
        param.requires_grad = True

    def named_parameters(self):
        return self.params.items()

    def parameters(self):
        return self.params.values()

    def prepare_forward(self, x, **kw):
        return x

    def is_debug_iter(self):
        return False

    def _enable_weight_preswizzle(self, *args):
        return False

    set_nccl_overlap_warning_if_tp = discard
    reset_parameters = discard
    _warn_missing_output_quantizer_role = discard
    end_forward = discard


def setup():
    env = layer.setup()
    install(env)
    env.update(
        Base=Base,
        os=NS(getenv=lambda key, default: default),
        warnings=NS(warn=discard),
        check_ub_name_initialized=discard,
        is_ub_initialized=lambda: True,
        using_cublasmp_backend=lambda: False,
        get_default_init_method=lambda: discard,
        init_method_constant=discard,
        Parameter=lambda t: t,
        te_device_type=lambda: "gpu",
        warn_compile_eager_fallback=discard,
        FP8FwdTensorIdx=NS(
            GEMM1_INPUT=0,
            GEMM1_WEIGHT=1,
            GEMM1_OUTPUT=2,
            GEMM2_INPUT=3,
            GEMM2_WEIGHT=4,
            GEMM2_OUTPUT=5,
        ),
        FP8BwdTensorIdx=NS(GRAD_OUTPUT1=0, GRAD_OUTPUT2=1),
        MXFP8Quantizer=type("MXFP8Quantizer", (), {}),
        NVFP4Quantizer=type("NVFP4Quantizer", (), {}),
        is_value_opaque_quantizer=lambda q: True,
        check_fp8_reduce_and_update=lambda: False,
    )
    state = env["FP8GlobalStateManager"]
    state.with_fp8_parameters = state.is_fp8_enabled = lambda: False
    torch = env["torch"]
    torch._check = lambda ok, why: None if ok else fail(why())
    torch._dynamo = NS(graph_break=discard)
    torch.get_default_dtype = lambda: B
    torch.empty = lambda *shape, dtype, device: Tensor(shape, dtype, device)
    torch.Tensor = type("Empty", (), {"to": lambda self, **kw: self})
    load(env, "utils.py", ["ensure_divisibility", "divide", "check_gemm_dims"])
    load(env, "module/_common.py", ["compile_unsupported_quantizer_reason"])
    load(env, layer.FILE, ["_recipe_supports_dbias_dact_fusion"])
    nodes = ast.parse((ROOT / layer.FILE).read_text()).body
    cls = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == "LayerNormMLP")
    methods = {
        "__init__",
        "forward",
        "_compile_eager_fallback_reason",
        "_get_quantizers",
        "_get_weight_quantizers",
        "_get_weight_tensors",
    }
    cls.body = [fn for fn in cls.body if isinstance(fn, ast.FunctionDef) and fn.name in methods]
    assert len(cls.body) == len(methods)
    cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
    future = ast.ImportFrom("__future__", [ast.alias("annotations")], 0)
    mod = ast.fix_missing_locations(ast.Module([future, cls], []))
    exec(compile(mod, layer.FILE, "exec"), env)
    return env


def fail(message):
    raise AssertionError(message)


def precision(env, module, recipe):
    state = env["FP8GlobalStateManager"]
    state.get_fp8_recipe = lambda: recipe
    state.is_fp8_enabled = lambda: True
    module.fp8 = True

    def quantizer(name):
        q = env["Float8CurrentScalingQuantizer"]()
        q.role = name
        return q

    module.quantizers = dict(
        scaling_fwd=[quantizer(s) for s in ("x1", "w1", "y1", "x2", "w2", "y2")],
        scaling_bwd=[quantizer(s) for s in ("g1", "g2")],
    )


def current():
    return NS(
        backward_override=None,
        delayed=lambda: False,
        float8_current_scaling=lambda: True,
        mxfp8=lambda: False,
        float8_block_scaling=lambda: False,
        custom=lambda: False,
    )


def public(env, module, x, first=None):
    class Output:
        def __add__(self, bias):
            return layer.Value((16, 64), f"(result + {bias.term})")

    seen = []
    y, aux = Output(), object()

    def operator(compiled, args):
        seen.append((compiled, args))
        return y, (aux if args.return_layernorm_output else None), None, None

    def eager(tensors, args, train):
        assert tensors == tuple(
            getattr(args, n)
            for n in (
                "inp",
                "ln_weight",
                "ln_bias",
                "fc1_weight",
                "fc1_bias",
                "fc2_weight",
                "fc2_bias",
            )
        )
        assert args.is_grad_enabled == train
        return operator(False, args)

    env["_layernorm_mlp_eager"] = eager
    env["_layernorm_mlp_op"] = lambda args: operator(True, args)
    out = module.forward(x, first)
    (event,) = seen
    return *event, out, y, aux


def build(env, c):
    names = []
    env.update(
        check_ub_name_initialized=names.append,
        is_ub_initialized=lambda: c.ready,
        using_cublasmp_backend=lambda: c.mp,
    )
    try:
        m = env["LayerNormMLP"](
            64,
            129 if c.odd else 128,
            tp_group=2 if c.tp else 1,
            set_parallel_mode=True,
            sequence_parallel=c.sp,
            normalization="Bad" if c.invalid else "LayerNorm",
            ub_overlap_ag=c.ag,
            ub_overlap_rs=c.rs,
            ub_overlap_rs_dgrad=c.rsD,
            ub_bulk_dgrad=c.bulkD,
            ub_bulk_wgrad=c.bulkW,
            delay_wgrad_compute=c.delay,
        )
    except (AssertionError, ValueError) as err:
        if not any(
            key in str(err)
            for key in (
                "Unsupported normalization",
                "is not divisible",
                "ub_bulk_wgrad",
                "initialize_ub()",
            )
        ):
            raise
        return None
    assert m.wgrad_store.delay_wgrad_compute() == c.delay
    for name, param in m.named_parameters():
        assert getattr(param, "skip_backward_post_hook", False) == (
            c.delay and name.startswith("fc")
        )
    return (
        m.sequence_parallel,
        m.ub_overlap_ag,
        m.ub_overlap_rs,
        m.ub_overlap_rs_dgrad,
        m.ub_bulk_dgrad,
        m.ub_bulk_wgrad,
        "fc1" in names,
        "fc2" in names,
    )


def layout(env, c, act):
    m = env["LayerNormMLP"](
        64,
        128,
        activation=act,
        normalization="RMSNorm" if c.rms else "LayerNorm",
        tp_group=2 if c.tp else 1,
        set_parallel_mode=c.parallel,
        sequence_parallel=c.sp,
        bias=c.bias,
        return_bias=c.returnB,
        return_layernorm_output=c.aux,
        return_layernorm_output_gathered=c.gathered,
        zero_centered_gamma=c.centered,
    )
    x = layer.Value((16, 64), "x")
    compiled, a, output, y, norm = public(env, m, x)
    out, *rest = output if isinstance(output, tuple) else (output,)
    assert not compiled and a.inp is x and a.activation == act
    assert a.fc1_weight is m.fc1_weight and a.fc2_weight is m.fc2_weight
    assert a.ln_weight.shape == (64,) and a.ln_weight is m.layer_norm_weight
    assert a.fc1_weight.shape[-1] == a.fc2_weight.shape[0] == 64
    assert a.tp_group == a.tp_size and a.tp_size == (2 if c.tp else 1)
    assert a.set_parallel_mode == c.parallel and a.zero_centered_gamma == c.centered
    assert a.return_layernorm_output_gathered == c.gathered
    if c.bias:
        assert m.fc1_bias.shape == a.fc1_weight.shape[:1] and m.fc2_bias.shape == (64,)
        assert a.fc1_bias is m.fc1_bias
    if a.fc2_bias is not None:
        assert a.fc2_bias is m.fc2_bias
    if c.returnB:
        assert rest.pop(0) is (m.fc2_bias if c.bias else None)
    if c.aux:
        assert rest.pop(0) is norm
    assert not rest
    if out is not y:
        assert out.term == "(result + fc2_bias)"
    return (
        a.fc1_weight.shape[0],
        a.fc2_weight.shape[1],
        a.sequence_parallel,
        a.ln_bias is not None,
        a.fc1_bias is not None,
        a.fc2_bias is not None,
        out is not y,
        a.return_layernorm_output,
    )


def route(env, c):
    state, torch = env["FP8GlobalStateManager"], env["torch"]
    torch.is_grad_enabled = lambda: c.train
    torch.compiler.is_compiling = lambda: True
    state.fp8_graph_capturing = lambda: c.skip
    state.quantization_state = NS(skip_fp8_weight_update_tensor=object())
    env["is_cpu_offload_enabled"] = lambda: c.offload
    env["is_value_opaque_quantizer"] = lambda q: c.registered
    env["get_ub_is_fp8"] = lambda *args: c.quantOut
    m = env["LayerNormMLP"](
        64,
        128,
        checkpoint=c.checkpoint,
        fuse_wgrad_accumulation=c.fuse,
        delay_wgrad_compute=c.delay,
        sequence_parallel=True,
        tp_group=2,
        set_parallel_mode=True,
        ub_overlap_rs=True,
    )
    precision(env, m, current())
    m.fsdp_group = 1 if c.manual else None
    x = layer.Value((16, 64), "x")
    if c.quantIn:
        x = env["Float8TensorStorage"](x, m.quantizers["scaling_fwd"][0])
        x.requires_grad = True
    broken = []
    torch._dynamo.graph_break = lambda **kw: broken.append(kw)
    compiled, a, *_ = public(env, m, x)
    assert len(broken) == (0 if compiled else 1)
    assert a.checkpoint == c.checkpoint and a.fuse_wgrad_accumulation == c.fuse
    assert a.wgrad_store is (None if compiled else m.wgrad_store)
    return (compiled,)


def workspace(env, c):
    torch = env["torch"]
    torch.is_grad_enabled = lambda: True
    torch.compiler.is_compiling = lambda: c.compile
    m = env["LayerNormMLP"](64, 128)
    precision(env, m, current())
    m.is_fsdp2 = c.sharded
    old1, old2 = object(), object()
    if c.present1:
        m._fp8_workspaces["fc1_weight"] = old1
    if c.present2:
        m._fp8_workspaces["fc2_weight"] = old2
    compiled, a, *_ = public(env, m, layer.Value((16, 64), "x"), c.first if c.known else None)
    assert compiled == c.compile
    return a.cache_weight, a.fc1_weight_workspace is old1, a.fc2_weight_workspace is old2


RECIPES = dict(
    delayed="DelayedScaling",
    current="Float8CurrentScaling",
    block="Float8BlockScaling",
    mx8="MXFP8BlockScaling",
    nv4="NVFP4BlockScaling",
    custom="CustomRecipe",
)


def recipe_classes():
    source = ast.parse((ROOT / "../common/recipe/__init__.py").read_text())
    for stmt in source.body[:]:
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "pydantic.dataclasses":
            stmt.module = "dataclasses"
        if isinstance(stmt, ast.Import) and stmt.names[0].name == "os":
            source.body.remove(stmt)
    env = dict(__name__=__name__, os=NS(getenv=lambda key, default: default))
    exec(compile(source, "recipe", "exec"), env)
    env.update(
        get_device_compute_capability=lambda: (9, 0),
        check_fp8_support=lambda: (True, ""),
        check_fp8_block_scaling_support=lambda: (True, ""),
        check_mxfp8_support=lambda: (True, ""),
        check_nvfp4_support=lambda: (True, ""),
    )
    load(env, "quantization.py", ["check_recipe_support"])
    return env


def recipe_policy(env):
    recipes = recipe_classes()
    lines = [
        "\ninductive Recipe where",
        "  | " + " | ".join(RECIPES),
        "  deriving DecidableEq",
        "\ninductive Precision where",
        "  | normal | high | dequant",
        "  deriving DecidableEq",
        "\ndef admitted : Recipe → Precision → Bool → Bool",
    ]
    for name, cls in RECIPES.items():
        options = dict(qfactory=lambda: None) if name == "custom" else {}
        for (code, override), compile_ in product(
            [("normal", None), ("high", "high_precision"), ("dequant", "dequantized")],
            (False, True),
        ):
            recipes["torch"] = NS(compiler=NS(is_compiling=lambda: compile_))
            try:
                recipe = recipes[cls](backward_override=override, **options)
                recipes["check_recipe_support"](recipe)
            except (AssertionError, ValueError, RuntimeError):
                ok = False
            else:
                m = env["LayerNormMLP"](64, 128)
                precision(env, m, recipe)
                _, args, *_ = public(env, m, layer.Value((16, 64), "x"))
                assert args.backward_override == override
                ok = True
                if override is not None:
                    for side in ("impl", "fake"):
                        try:
                            env["_layernorm_mlp_forward_" + side](args)
                        except AssertionError as error:
                            assert "NVTE_BACKWARD_OVERRIDE" in str(error)
                        else:
                            raise ValueError(f"{side}: override admitted")
                    ok = False
            lines.append(f"  | .{name}, .{code}, {str(compile_).lower()} => {str(ok).lower()}")
    return "\n".join(lines)


def terms(row):
    return tuple(str(x).lower() for x in row)


def emit(label, keys, values, fields):
    flags = ["c." + key for key in keys]
    source = f"\nstructure {label} where\n" + "".join(f"  {k} : Bool\n" for k in keys)
    names = fields.split()
    if len(names) == 1:
        return source + f"\ndef {names[0]} (c : {label}) : Bool := {column(values,0,flags)}\n"
    source += f"\nstructure {label}Result where\n"
    for name in names:
        kind = "Nat" if name.endswith("Width") else "Bool"
        source += f"  {name} : {kind}\n"
    source += f"\ndef {label.lower()} (c : {label}) : {label}Result :=\n"
    return (
        source + "  ⟨" + ",\n   ".join(column(values, i, flags) for i in range(len(names))) + "⟩\n"
    )


def table(keys, run):
    return {
        k: terms(run(NS(**dict(zip(keys, k))))) for k in product((False, True), repeat=len(keys))
    }


def main():
    if not __debug__:
        raise RuntimeError("The extractor requires assertions")
    env = setup()
    lean = "import NormMLP\nnamespace NormMLP.Public\n"
    keys = "invalid delay bulkW tp odd sp ready ag rs rsD bulkD mp".split()
    admitted = table(keys, lambda c: (build(env, c) is not None,))
    lean += emit("Build", keys, admitted, "accepted")
    knobs = "tp sp ag rs rsD bulkD bulkW mp".split()
    effective = table(
        knobs,
        lambda c: build(env, NS(**vars(c), ready=True, delay=False, odd=False, invalid=False)),
    )
    lean += emit("Overlap", knobs, effective, "seq gather scatter grad bulkD bulkW fc1 fc2")
    env = setup()
    env["torch"].is_grad_enabled = lambda: True
    keys = "tp sp parallel rms bias returnB aux gathered centered".split()
    layouts = {}
    for act in layer.ACTS:
        for k, row in table(keys, lambda c: layout(env, c, act)).items():
            key = (*k, act in GATED)
            assert layouts.setdefault(key, row) == row
    lean += emit(
        "Layout", [*keys, "gated"], layouts, "fc1Width fc2Width seq beta bias1 bias2 added aux"
    )
    knobs = "checkpoint train quantIn manual quantOut offload delay fuse skip registered".split()
    env = setup()
    routes = table(knobs, lambda c: route(env, c))
    lean += emit("Dispatch", knobs, routes, "compiled")
    knobs = "known sharded compile first present1 present2".split()
    env = setup()
    caches = table(knobs, lambda c: workspace(env, c))
    lean += emit("Cache", knobs, caches, "enabled old1 old2")
    lean += recipe_policy(setup())
    print(
        f"LayerNormMLP public: {len(admitted)} admission, {len(effective)} UB,"
        f" {len(layer.ACTS)*2**len(keys)} layouts, {len(routes)} dispatch, {len(caches)} cache"
    )
    Path("ExtractedNormMLPAdmission.lean").write_text(lean + "\nend NormMLP.Public\n")


if __name__ == "__main__":
    main()
