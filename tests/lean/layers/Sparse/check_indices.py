# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Lower one arbitrary packed query row of the CSA and HCA index builder."""

from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load


class Column:
    def __init__(self, value):
        self.text = value
        self.ndim = 2
        self.shape = ("q.total", "topK")

    def __str__(self):
        return self.text

    def __getitem__(self, key):
        assert key in ((slice(None), None), (None, slice(None)))
        return self

    def __add__(self, x):
        return Column(f"({self} + {x})")

    def __sub__(self, x):
        return Column(f"({self} - {x})")

    def __mul__(self, x):
        return Column(f"({self} * {x})")

    def __ge__(self, x):
        return Column(f"({x} ≤ {self})")

    def __lt__(self, x):
        return Column(f"({self} < {x})")

    def __le__(self, x):
        return Column(f"({self} ≤ {x})")

    def __and__(self, x):
        return Column(f"({self} ∧ {x})")

    def numel(self):
        assert self.text == "(right - left)"
        return "batch"


class Prefix:
    def __init__(self, compressed):
        self.compressed = compressed

    def __getitem__(self, key):
        if isinstance(key, slice):
            assert not self.compressed and key in (slice(1, None), slice(None, -1))
            return Column("right" if key.start == 1 else "left")
        if self.compressed:
            return Column({"row": "q.offset", "(row + 1)": "q.limit"}[str(key)])
        assert str(key) == "row"
        return Column("q.start")


def arange(*args, device):
    assert device == "gpu"
    if len(args) == 1:
        return Column({"batch": "rows", "q.total": "q.token", "cap": "i"}[args[0]])
    assert tuple(map(str, args)) == ("(q.window - 1)", "-1", "-1")
    return Column("(q.window - 1 - i)")


def repeat(rows, lengths, *, output_size):
    assert (str(rows), lengths.numel(), output_size) == ("rows", "batch", "q.total")
    return Column("row")


def cat(columns, *, dim):
    assert dim == 1
    return NS(to=lambda dtype: {"i32": NS(contiguous=lambda: columns)}[dtype])


torch = NS(
    arange=arange,
    repeat_interleave=repeat,
    where=lambda pred, x, y: f"(if {pred} then {x} else ({y}))",
    int32="i32",
    cat=cat,
)
name = "_prepare_sparse_kv_indices"
prepare = load(dict(torch=torch), "attention/sparse_attention/dsa_cudnn.py", [name])[name]
args = (
    NS(device="gpu", shape=("q.total",)),
    Prefix(False),
    Prefix(True),
    Column("q.window"),
    Column("q.ratio"),
)
local, hca = prepare(*args, None, "cap")
local2, csa = prepare(*args, Column("j"), None)
assert local == local2
Path("ExtractedSparseIndices.lean").write_text(
    f"""import SparseIndicesSpec

namespace Sparse.Indices

def pyLocal (q : Query) (i : Int) : Int := {local}
def pyHCA (q : Query) (i : Int) : Int := {hca}
def pyCSA (q : Query) (j : Int) : Int := {csa}

end Sparse.Indices
"""
)
