# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check public layer coverage and compile independent source-derived proofs."""

import ast
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from abstract import ROOT

HERE = Path(__file__).resolve().parent
SUITES = HERE / "layers"
MODULES = {
    "Norms": "LayerNorm RMSNorm",
    "NormLinear": "LayerNormLinear",
    "NormMLP": "LayerNormMLP",
    "Grouped": "GroupedLinear",
    "Padding": "Fp8Padding Fp8Unpadding",
    "Rotary": "RotaryPositionEmbedding",
    "MLA": "FusedMLAQUpProjFunction FusedMLAQUpProjRopeQuant",
    "DPA": "DotProductAttention",
    "MHA": "MultiheadAttention",
    "Delta": (
        "GatedDeltaNetAttention GatedDeltaNet2Attention GatedDeltaProductAttention"
        " KimiDeltaAttention"
    ),
    "Sparse": "DSv4Attention Compressor Indexer",
    "Transformer": "TransformerLayer",
}
OPS = {
    "Activations": (
        "GELU GEGLU GLU QGELU QGEGLU ReLU ReGLU SReLU ScaledSReLU ScaledTanhSReLU SReGLU "
        "SiLU SiLUGate ClampedSwiGLU ScaledClampedQGeGLU ScaledSiTUGLU ScaledSwiGLU SiTUGLU SwiGLU"
    ),
    "Norms": "LayerNorm RMSNorm",
    "Conversions": "L2Normalization Quantize",
    "CollectiveOps": "AllGather AllReduce ReduceScatter",
    "Sequential": "Sequential",
    "ShapeOps": "AddExtraInput Identity MakeExtraOutput Reshape",
    "LinearOps": "BasicLinear Linear",
    "GroupedOps": "BatchedLinear GroupedLinear",
    "Elementwise": "Bias ConstantScale Dropout",
    "MoE": "MoeDispatch MoeCombine",
}
PARALLEL = {"MHA", "NormLinear", "NormMLP"}


def exported(file, modules=None):
    names = set()
    for stmt in ast.parse((ROOT / file).read_text()).body:
        if isinstance(stmt, ast.ImportFrom) and (modules is None or stmt.module in modules):
            for name in stmt.names:
                key = name.asname or name.name
                if key[0].isupper():
                    names.add(key)
    return names


def check_coverage():
    public = exported(
        "__init__.py",
        {"transformer_engine.pytorch." + name for name in ("module", "attention", "transformer")},
    )
    public -= {"InferenceParams", "UserBufferQuantizationMode"}
    ops = exported("ops/basic/__init__.py") | exported("ops/__init__.py", {"linear", "sequential"})
    for actual, mapping, existing in [(public, MODULES, {"Linear"}), (ops, OPS, set())]:
        mapped = [x for names in mapping.values() for x in names.split()]
        assert len(mapped) == len(set(mapped))
        diff = actual ^ (set(mapped) | existing)
        assert not diff, f"Update layer coverage for {sorted(diff)}"
    names = set(MODULES) | set(OPS)
    folders = {d.parent.name for d in SUITES.glob("*/extract.py")}
    assert names == folders, f"Update layer suites for {sorted(names ^ folders)}"
    print(
        f"Inventory: {len(public)} public layer APIs including Linear, {len(ops)} ops", flush=True
    )
    return names


def compile_module(name):
    file = Path(name + ".lean")
    if re.search(r"\b(sorry|admit|native_decide|axiom)\b", file.read_text()):
        raise ValueError(f"{file}: unchecked proof or extra axiom")
    result = subprocess.run(
        ["lean", "-DwarningAsError=true", "-o", name + ".olean", str(file)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"{name} failed\n{result.stdout}")
    for report in re.findall(r"depends on axioms:\s*\[([^\]]*)\]", result.stdout):
        extra = set(report.replace(",", " ").split()) - {
            "propext",
            "Classical.choice",
            "Quot.sound",
        }
        if extra:
            raise RuntimeError(f"{name}: unexpected axioms {extra}\n{result.stdout}")
    return result.stdout


def prove(folder, module):
    shutil.copy(folder / (module + ".lean"), ".")
    result = compile_module(module)
    if "depends on axioms:" not in result and "does not depend on any axioms" not in result:
        raise ValueError(f"{module}: add #print axioms for the main theorem")
    return result


def build(folder, module, script, *, allow_missing_extraction=False):
    start = time.monotonic()
    env = dict(os.environ, PYTHONPATH=str(HERE), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, str(folder / script)], env=env, check=True)
    spec = module + "Spec"
    if (folder / (spec + ".lean")).exists():
        shutil.copy(folder / (spec + ".lean"), ".")
        compile_module(spec)
    extracted = "Extracted" + module
    if not allow_missing_extraction or Path(extracted + ".lean").exists():
        compile_module(extracted)
    result = ""
    parallel = folder.name + "Parallel"
    if script == "correctness.py" and folder.name in PARALLEL:
        result = prove(folder, parallel)
    result += prove(folder, module)
    print(f"{module} ({time.monotonic()-start:.2f}s)\n{result}", end="", flush=True)


def check(name, kind="layer"):
    values = kind == "correctness" or (kind == "memory" and name == "Sequential")
    if values and not Path(name + ".olean").exists():
        check(name)
    if kind == "layer":
        build(SUITES / name, name, "extract.py")
    else:
        build(
            SUITES / name,
            name + kind.title(),
            kind + ".py",
            allow_missing_extraction=kind == "memory",
        )


def prepare_values(selected, correctness=False):
    imports = {
        mod
        for name in selected
        for path in (SUITES / name).glob("*.lean")
        if correctness or path.stem in (name, name + "Spec")
        for mod in re.findall(r"^import (\w+)", path.read_text(), re.MULTILINE)
    }
    if not Path("Operator.olean").exists() and {"Operator", "LinearMath"} & imports:
        subprocess.run([sys.executable, str(HERE / "extract.py")], check=True)
        for module in ("Decisions", "Policy", "LinearMath", "Queue", "Operator"):
            print(compile_module(module), end="", flush=True)
    if correctness:
        if not Path("Metadata.olean").exists():
            print(compile_module("Metadata"), end="", flush=True)
        if "Fuser" in imports:
            build(SUITES / "Norms", "Fuser", "fuser_proof.py")
        for module, folder in (
            ("NormCorrectnessSupport", "NormLinear"),
            ("OpsMeta", "Activations"),
        ):
            if module in imports:
                shutil.copy(SUITES / folder / (module + ".lean"), ".")
                print(compile_module(module), end="", flush=True)


def prepare_memory(selected):
    print(compile_module("LayerMemory"), end="", flush=True)
    if {"Linear", "NormLinear"} & selected:
        shutil.copy(SUITES / "Linear/LinearMemorySupport.lean", ".")
        print(compile_module("LinearMemorySupport"), end="", flush=True)


def check_files(names, selected, kind):
    if selected == names:
        folders = {d.parent.name for d in SUITES.glob(f"*/{kind}.py")}
        assert names == folders, f"Update {kind} suites for {sorted(names ^ folders)}"
    for name in sorted(selected):
        for file in (kind + ".py", name + kind.title() + ".lean", kind.upper() + ".md"):
            path = SUITES / name / file
            if not path.is_file():
                raise FileNotFoundError(path)


def main():
    if not __debug__:
        raise RuntimeError("The layer extractors require assertions")
    start = time.monotonic()
    names = check_coverage()
    args = sys.argv[1:]
    kind = "layer"
    if args and args[0] in ("--memory", "--correctness"):
        kind = args.pop(0)[2:]
    if kind == "memory":
        names.add("Linear")
    selected = set(args) or names
    if not selected <= names:
        raise ValueError(f"Unknown layer suites: {sorted(selected - names)}")
    if kind != "layer":
        check_files(names, selected, kind)
    if kind == "memory":
        prepare_memory(selected)
    else:
        prepare_values(selected, kind == "correctness")
    if kind == "correctness" and {"NormLinear", "NormMLP", "DPA"} & selected:
        build(HERE, "Registration", "registration.py")
    if kind == "correctness" and "DPA" in selected:
        build(SUITES / "DPA", "Softmax", "softmax.py")
        build(SUITES / "DPA", "AttentionKV", "kv.py")
    workers = int(os.environ.get("TE_LEAN_JOBS", "4"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda name: check(name, kind), sorted(selected)))
    if kind == "layer" and {"DPA", "MHA", "Transformer"} <= selected:
        print(compile_module("Composition"), end="")
    count = len(selected)
    noun = "suite" if count == 1 else "suites"
    print(f"Verified {count} {kind} {noun} in {time.monotonic()-start:.2f}s")


if __name__ == "__main__":
    main()
