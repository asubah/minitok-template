"""Part A2 — Regular-expression compiler: regex -> NFA (Thompson's construction).

Grammar you must support (see spec.py for the surface syntax):

    union   := concat ('|' concat)*
    concat  := star+
    star    := atom '*'*
    atom    := LITERAL | CLASS | '(' union ')'
    CLASS   := '<letter>' | '<digit>'
    LITERAL := alnum | escaped operator char | space | '_' | '.' etc.

Design guidance:
  - Parse to an AST (or postfix) with correct precedence (* > concat > |).
  - Compile each AST node to an NFA fragment following Sipser's inductive
    construction (§1.3): one start state, one accept state per fragment.
  - Remember: postfix '*' in THIS spec means "one or more" (a+), so
    `a*` compiles as concat(a, closure(a)). Empty matches must be impossible.
"""

from __future__ import annotations

import string
from dataclasses import dataclass

from .automata import NFA, EPS


class RegexSyntaxError(ValueError):
    """Raised for malformed regular expressions."""


@dataclass
class _Node:
    kind: str  # 'literal' | 'class' | 'union' | 'concat' | 'plus'
    value: str = ""
    children: list["_Node"] | None = None


_CLASSES = {
    "letter": string.ascii_lowercase + string.ascii_uppercase,
    "digit": string.digits,
}



def parse(regex: str) -> _Node:
    """Parse a regex string into an AST. Raise RegexSyntaxError on bad input."""
    if not isinstance(regex, str) or regex == "":
        raise RegexSyntaxError("Empty regex")

    pos = 0
    n = len(regex)

    def union() -> _Node:
        nonlocal pos
        branches = [concat()]
        while pos < n and regex[pos] == "|":
            pos += 1
            branches.append(concat())
        return branches[0] if len(branches) == 1 else _Node("union", children=branches)

    def concat() -> _Node:
        parts = []
        while pos < n and regex[pos] not in ")|":
            parts.append(star())
        if not parts:
            raise RegexSyntaxError(f"Empty expression at position {pos}")
        return parts[0] if len(parts) == 1 else _Node("concat", children=parts)

    def star() -> _Node:
        nonlocal pos
        is_group = regex[pos] == "("          # '*' after a group = zero or more
        node = atom()
        kind = "star" if is_group else "plus"  # after a single atom = one or more
        while pos < n and regex[pos] == "*":
            pos += 1
            node = _Node(kind, children=[node])
        return node

    def atom() -> _Node:
        nonlocal pos
        c = regex[pos]

        if c == "(":
            pos += 1
            inner = union()
            if pos >= n or regex[pos] != ")":
                raise RegexSyntaxError("Unbalanced parentheses")
            pos += 1
            return inner

        if c == ")":
            raise RegexSyntaxError("Unbalanced parentheses")

        if c == "*":
            raise RegexSyntaxError(f"Nothing to repeat at position {pos}")

        if c == "\\":
            if pos + 1 >= n:
                raise RegexSyntaxError("Dangling escape at end of regex")
            lit = regex[pos + 1]
            pos += 2
            return _Node("literal", value=lit)

        if c == "<":
            end = regex.find(">", pos)
            name = regex[pos + 1:end] if end != -1 else ""
            if name.isalpha():                      # looks like <name>
                if name not in _CLASSES:
                    raise RegexSyntaxError(f"Unknown shorthand class <{name}>")
                pos = end + 1
                return _Node("class", value=name)
            pos += 1                                # plain '<' operator char
            return _Node("literal", value="<")

        pos += 1
        return _Node("literal", value=c)

    tree = union()
    if pos != n:                                    # leftover ')' etc.
        raise RegexSyntaxError(f"Unexpected character at position {pos}")
    return tree



class _Builder:
    def __init__(self):
        self.count = 0
        self.edges: list[tuple[int, object, int]] = []   # (src, symbol|EPS, dst)

    def state(self) -> int:
        self.count += 1
        return self.count - 1

    def edge(self, a, sym, b):
        self.edges.append((a, sym, b))

    def build(self, node: _Node) -> tuple[int, int]:
        """Return (start, accept) of the fragment for this node."""
        if node.kind == "literal":
            s, t = self.state(), self.state()
            self.edge(s, node.value, t)
            return s, t

        if node.kind == "class":
            s, t = self.state(), self.state()
            for ch in _CLASSES[node.value]:
                self.edge(s, ch, t)
            return s, t

        if node.kind == "concat":
            start, acc = self.build(node.children[0])
            for child in node.children[1:]:
                s2, a2 = self.build(child)
                self.edge(acc, EPS, s2)
                acc = a2
            return start, acc

        if node.kind == "union":
            s, t = self.state(), self.state()
            for child in node.children:
                cs, ca = self.build(child)
                self.edge(s, EPS, cs)
                self.edge(ca, EPS, t)
            return s, t

        if node.kind == "star":                      # (x)* : zero or more
            s, t = self.state(), self.state()
            cs, ca = self.build(node.children[0])
            self.edge(s, EPS, cs)
            self.edge(s, EPS, t)                     # skip: zero repetitions
            self.edge(ca, EPS, cs)                   # loop back
            self.edge(ca, EPS, t)
            return s, t
        
        if node.kind == "plus":                      # a+ : at least one a
            s, t = self.state(), self.state()
            cs, ca = self.build(node.children[0])
            self.edge(s, EPS, cs)
            self.edge(ca, EPS, cs)                   # loop back for more
            self.edge(ca, EPS, t)
            return s, t

        raise RegexSyntaxError(f"Unknown node kind {node.kind}")


def _to_nfa(b: _Builder, start: int, accept: int) -> NFA:
    """Fill the NFA dataclass directly (states 0..count-1)."""
    nfa = NFA()
    nfa.states = set(range(b.count))
    nfa.start = start
    nfa.accepts = {accept}                      # exactly one accept state
    nfa.transitions = {s: {} for s in nfa.states}
    for src, sym, dst in b.edges:
        nfa.transitions[src].setdefault(sym, set()).add(dst)
        if sym != EPS:
            nfa.alphabet.add(sym)               # alphabet excludes EPS
    return nfa


def compile_regex(regex: str) -> NFA:
    """Compile a regex string to an NFA with one start and one accept state."""
    tree = parse(regex)
    b = _Builder()
    start, accept = b.build(tree)
    return _to_nfa(b, start, accept)