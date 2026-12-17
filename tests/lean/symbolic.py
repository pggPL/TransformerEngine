# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Translate pure Boolean fragments and trace branches in the surrounding Python."""

import ast
import itertools
import os
from dataclasses import dataclass
from functools import lru_cache


def boolean(node, inputs):
    """Translate a pure predicate, rejecting every unbound leaf."""
    source = ast.unparse(node)
    if source in inputs:
        return inputs[source]
    if isinstance(node, ast.Constant) and type(node.value) is bool:
        return str(node.value).lower()
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return "!" + boolean(node.operand, inputs)
    if isinstance(node, ast.BoolOp):
        op = {ast.And: " && ", ast.Or: " || "}[type(node.op)]
        return "(" + op.join(boolean(x, inputs) for x in node.values) + ")"
    if isinstance(node, ast.IfExp):
        test = boolean(node.test, inputs)
        yes, no = boolean(node.body, inputs), boolean(node.orelse, inputs)
        return f"(if {test} then {yes} else {no})"
    raise ValueError(f"Unsupported predicate at line {node.lineno}: {source}")


def updates(body, target, inputs, initial=None):
    """Merge assignments to a single Boolean at each if, without path splitting."""
    value = initial
    bindings = []
    for stmt in body:
        scope = inputs if value is None else {**inputs, target: value}
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and ast.unparse(stmt.targets[0]) == target
        ):
            value = boolean(stmt.value, scope)
        elif isinstance(stmt, ast.If):
            if value is not None:
                bindings.append(f"let {target} := {value}")
                value = target
                scope[target] = target
            test = boolean(stmt.test, scope)
            yes = updates(stmt.body, target, inputs, value)
            no = updates(stmt.orelse, target, inputs, value)
            value = f"(if {test} then {yes} else {no})"
        else:
            raise ValueError(f"Unsupported update at line {stmt.lineno}: {ast.unparse(stmt)}")
    if value is None:
        raise ValueError(f"Uninitialized {target}")
    return "(" + "; ".join([*bindings, value]) + ")" if bindings else value


@dataclass(frozen=True, slots=True)
class Branch:
    key: str
    low: object
    high: object


def render(term, leaf=str):
    if not isinstance(term, Branch):
        return leaf(term)
    low, high = render(term.low, leaf), render(term.high, leaf)
    return f"(if c.{term.key} then {high} else {low})"


@lru_cache(maxsize=8192)
def select(keys, key, low, high):
    """Keep the same variable order even when fake and real read flags in different orders."""
    if low == high:
        return low
    first = min([key] + [v.key for v in (low, high) if isinstance(v, Branch)], key=keys.index)
    if first == key:
        return Branch(key, low, high)

    def split(v):
        return (v.low, v.high) if isinstance(v, Branch) and v.key == first else (v, v)

    a, b = split(low)
    c, d = split(high)
    return select(keys, first, select(keys, key, a, c), select(keys, key, b, d))


class Flag:
    """A Boolean used by truth tests. Reading its name does not split a path."""

    def __init__(self, key, decisions):
        self.key = key
        self.decisions = decisions

    def __bool__(self):
        return self.decisions.setdefault(self.key, False)

    def __eq__(self, other):
        if self is other:
            return True
        if not isinstance(other, (Flag, bool)):
            raise TypeError(f"Unexpected comparison with {other!r}")
        return bool(self) == bool(other)


def check_concrete(keys, run, terms, resolve):
    def evaluate(term, bits):
        while isinstance(term, Branch):
            term = term.high if bits[term.key] else term.low
        return resolve(term, bits) if resolve else term

    for values in itertools.product((False, True), repeat=len(keys)):
        bits = dict(zip(keys, values, strict=True))
        predicted = tuple(evaluate(term, bits) for term in terms)
        actual = tuple(run(bits))
        assert predicted == actual, (bits, predicted, actual)


def explore(keys, run, resolve=None):
    """Return one decision per result field and the number of paths executed."""
    count = 0
    keys = tuple(keys)

    def visit(prefix):
        nonlocal count
        decisions = prefix.copy()
        flags = {key: Flag(key, decisions) for key in keys}
        row = tuple(run(flags))
        assert all(type(v) in (str, bool) for v in row)
        count += 1
        # The first visit took every new test's false edge. Replay each true
        # edge with just its prefix, so later tests are free to change.
        while len(decisions) > len(prefix):
            key, value = decisions.popitem()
            assert not value
            other = visit({**decisions, key: True})
            row = tuple(select(keys, key, a, b) for a, b in zip(row, other, strict=True))
        return row

    result = visit({})
    if os.environ.get("TE_LEAN_CHECK_EXTRACTION") == "1":
        check_concrete(keys, run, result, resolve)
    return result, count
