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


def check(name):
    start = time.monotonic()
    folder = SUITES / name
    env = dict(os.environ, PYTHONPATH=str(HERE), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, str(folder / "extract.py")], env=env, check=True)
    spec = name + "Spec"
    if (folder / (spec + ".lean")).exists():
        shutil.copy(folder / (spec + ".lean"), ".")
        compile_module(spec)
    compile_module("Extracted" + name)
    shutil.copy(folder / (name + ".lean"), ".")
    result = compile_module(name)
    if "depends on axioms:" not in result and "does not depend on any axioms" not in result:
        raise ValueError(f"{name}: add #print axioms for the main theorem")
    print(f"{name} ({time.monotonic()-start:.2f}s)\n{result}", end="", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("The layer extractors require assertions")
    start = time.monotonic()
    names = check_coverage()
    selected = set(sys.argv[1:]) or names
    if not selected <= names:
        raise ValueError(f"Unknown layer suites: {sorted(selected - names)}")
    if not Path("Operator.olean").exists() and any(
        "import Operator" in path.read_text()
        for name in selected
        for path in (SUITES / name).glob("*.lean")
    ):
        subprocess.run([sys.executable, str(HERE / "extract.py")], check=True)
        for module in ("Decisions", "Policy", "LinearMath", "Queue", "Operator"):
            print(compile_module(module), end="", flush=True)
    workers = int(os.environ.get("TE_LEAN_JOBS", "4"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(check, sorted(selected)))
    if {"DPA", "MHA", "Transformer"} <= selected:
        print(compile_module("Composition"), end="")
    print(f"Verified {len(selected)} layer suites in {time.monotonic()-start:.2f}s")


if __name__ == "__main__":
    main()
