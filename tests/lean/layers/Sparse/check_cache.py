# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace default DSv4 rotation cache growth, device moves and table slices."""

from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load


class Dim(str):
    def __lt__(self, value):
        assert self == "t.capacity" and value == "seq"
        return grow

    def __floordiv__(self, value):
        return Dim(f"({self} / {value})")

    def __mul__(self, value):
        return Dim(f"({self} * {value})")


class Device(str):
    def __ne__(self, value):
        assert self == "t.device" and value == "device"
        return move


class Table:
    def __init__(self, size, device, sine, source):
        self.shape = (1, size, 1, "width")
        self.device = device
        self.sine = sine
        self.source = source

    def to(self, device):
        events.append("move")
        return Table(self.shape[1], device, self.sine, self.source)

    def __getitem__(self, key):
        axis, view = key
        assert axis == slice(None) and view.start is None
        return self, f"⟨{self.sine}, {view.stop}, {view.step if view.step is not None else 1}⟩"


def pair(length, device, source):
    return tuple(Table(length, device, s, source) for s in ("false", "true"))


def build(seq, ratio, width, theta, device):
    assert (seq, ratio, width, theta) == ("seq", "ratio", "width", "theta")
    events.append("build")
    return pair(seq, device, "freq"), None


env = dict(build_dsv4_rope_tables=build, canonicalize_device=lambda device: device)
forward = load(env, "attention/rope.py", ["forward"], "DSv4RotaryEmbedding")["forward"]
events = []


def branch(empty, growing, moving):
    global grow, move
    grow, move = growing, moving
    events.clear()
    cos, sin = (None, None) if empty else pair(Dim("t.capacity"), Device("t.device"), "t.values")
    inst = NS(cos=cos, sin=sin, ratio=Dim("ratio"), width="width", theta="theta")
    token, block = forward(inst, Dim("seq"), Device("device"))
    c, s = inst.cos, inst.sin
    assert (c.sine, s.sine) == ("false", "true") and c.shape == s.shape
    assert c.device == s.device and c.source == s.source

    def views(w):
        (first, cosine), (second, sine) = w
        assert first is c and second is s
        return f"(fun b => if b then {sine} else {cosine})"

    assert events in ([], ["build"], ["move", "move"])
    built, moved = ("true" if event in events else "false" for event in ("build", "move"))
    return (
        f"⟨⟨{c.shape[1]}, {c.device}, {c.source}⟩, {built}, {moved}, "
        f"{views(token)}, {views(block)}⟩"
    )


def transfer(empty):
    c, s = (None, None) if empty else pair(Dim("t.capacity"), Device("t.device"), "t.values")
    inst = NS(cos=c, sin=s)

    def generic(fn):
        if inst.cos is not None:
            inst.cos, inst.sin = fn(inst.cos), fn(inst.sin)

    def convert(tab):
        return Table(tab.shape[1], "device", tab.sine, "(fun s i => _cast (t.values s i))")

    method = load(
        dict(super=lambda: NS(_apply=generic)),
        "attention/rope.py",
        ["_apply"],
        "DSv4RotaryEmbedding",
    )["_apply"]
    assert method(inst, convert) is inst
    if empty:
        assert inst.cos is inst.sin is None
        return "none"
    c, s = inst.cos, inst.sin
    assert (c.sine, s.sine) == ("false", "true") and c.shape == s.shape
    assert c.device == s.device and c.source == s.source
    return f"some ⟨{c.shape[1]}, {c.device}, {c.source}⟩"


Path("ExtractedSparseCache.lean").write_text(
    f"""import SparseCacheSpec

namespace Sparse.Cache

def python {{α : Type}} (freq : Bool → Nat → α) (old : Option (Table α))
    (seq device ratio : Nat) : Result α :=
  match old with
  | none => {branch(True,False,False)}
  | some t =>
    if t.capacity < seq then {branch(False,True,False)}
    else if t.device ≠ device then {branch(False,False,True)}
    else {branch(False,False,False)}

def transfer {{α : Type}} (old : Option (Table α)) (device : Nat) (_cast : α → α) : Option (Table α) :=
  match old with
  | none => {transfer(True)}
  | some t => {transfer(False)}

end Sparse.Cache
"""
)
