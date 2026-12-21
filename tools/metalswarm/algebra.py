"""A small expression compiler for research agents.

Only known scalar RHSs are addressable. A proposal uses numbered inputs from the
existing expression and may change operation order or add an explicit Metal fma.
It cannot introduce identifiers, loads, constants, commands or memory writes.
The polynomial must be equal before floating-point rounding. The native tests
and learning gates still apply, including to a mathematically equivalent rewrite.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from functools import lru_cache

from .common import REPO, Invalid, require

FILES = ("shaders/opt.metal", "shaders/ppo.metal", "shaders/puffernet.metal")
DECL = re.compile(r"^(\s*(?:const\s+)?float\s+(\w+)\s*=\s*)([^;]{5,150})(;\s*(?://[^\n]*)?)$")
VALUE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?(?:\[[A-Za-z_]\w*\])?|\d+(?:\.\d+)?f?")
EXCLUDE = re.compile(
    r"seed|rng|random|action|reward|obs|terminal|trunc|done|sampl|^pre_a$|^cdf$|^score$", re.I
)


def product(a, b):
    require(len(a) * len(b) <= 128, "algebra expansion limit")
    terms = Counter()
    for first, x in a.items():
        for second, y in b.items():
            terms[tuple(sorted(first + second))] += x * y
    return terms


def compile_expr(text, inputs):
    require(
        type(text) is str and len(text) <= 180 and re.fullmatch(r"[s0-9fma+*(), \-]+", text),
        "arithmetic syntax",
    )
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except (ValueError, SyntaxError, RecursionError) as exc:
        raise Invalid("invalid expression") from exc
    require(len(list(ast.walk(tree))) <= 80, "expression limit")
    uses = Counter()

    def visit(x):
        if isinstance(x, ast.Name):
            require(x.id in inputs, "unknown operand")
            uses[x.id] += 1
            return inputs[x.id], Counter({(x.id,): 1})
        if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub):
            s, a = visit(x.operand)
            return f"(-{s})", Counter({k: -v for k, v in a.items()})
        if isinstance(x, ast.BinOp) and type(x.op) in (ast.Add, ast.Sub, ast.Mult):
            left, a = visit(x.left)
            right, b = visit(x.right)
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(x.op)]
            if op == "*":
                a = product(a, b)
            elif op == "-":
                a.subtract(b)
            else:
                a.update(b)
            return f"({left} {op} {right})", a
        if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "fma":
            require(len(x.args) == 3 and not x.keywords, "fma arity")
            (left, a), (right, b), (c, d) = map(visit, x.args)
            p = product(a, b)
            p.update(d)
            return f"fma({left}, {right}, {c})", p
        raise Invalid("only arithmetic and fma are allowed")

    source, poly = visit(tree.body)
    return source, {k: v for k, v in poly.items() if v}, uses


def parse_line(line):
    decl = DECL.fullmatch(line.rstrip("\n"))
    if not decl or EXCLUDE.search(decl[2]) or EXCLUDE.search(decl[3]):
        return None
    body = decl[3]
    if body.count("*") + body.count("+") + body.count("-") < 2 or "/" in body:
        return None
    values = {}

    def alias(m):
        v = m.group()
        if v not in values:
            values[v] = "s" + str(len(values))
        return values[v]

    original = VALUE.sub(alias, body)
    inputs = {name: value for value, name in values.items()}
    if not 2 <= len(inputs) <= 8:
        return None
    try:
        compile_expr(original, inputs)
    except Invalid:
        return None
    return {"lhs": decl[2], "inputs": inputs, "rhs": original}


@lru_cache(maxsize=1)
def catalog(root=REPO):
    sites = {}
    for name in FILES:
        for i, line in enumerate((root / name).read_text().splitlines(), 1):
            site = parse_line(line)
            if site:
                sites[f"{name}:{i}"] = site
    return sites


def rewrite(site, text):
    original, poly, counts = compile_expr(site["rhs"], site["inputs"])
    output, new, uses = compile_expr(text, site["inputs"])
    require(poly == new and counts == uses, "different expression or different loads")
    require(output != original, "no change to operation order")
    return output


def validate_changes(changes):
    require(type(changes) is list and len(changes) <= 4, "at most four expression rewrites")
    if not changes:
        return
    seen = set()
    for change in changes:
        require(type(change) is list and len(change) == 2, "rewrite pair")
        key, text = change
        require(type(key) is str and key in catalog() and key not in seen, "unknown arithmetic location")
        rewrite(catalog()[key], text)
        seen.add(key)
    require(changes == sorted(changes), "canonical rewrite order")


def apply_changes(tree, changes):
    validate_changes(changes)
    modified = set()
    for key, text in changes:
        name, line = key.rsplit(":", 1)
        file = tree / name
        require(file.resolve() == file and file.is_relative_to(tree), "unsafe arithmetic source")
        lines = file.read_text().splitlines(keepends=True)
        index = int(line) - 1
        original = lines[index]
        decl = DECL.fullmatch(original.rstrip("\n"))
        site = catalog()[key]
        require(decl and parse_line(original) == site, "arithmetic source drift")
        lines[index] = decl[1] + rewrite(site, text) + decl[4] + ("\n" if original.endswith("\n") else "")
        file.write_text("".join(lines))
        modified.add(name)
    return modified
