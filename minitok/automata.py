"""Parts A3/A4 — Finite automata models, determinization, and the scanner.

Data model (plain Python, no external deps):

  - An NFA is a set of states with transitions
        nfa.transitions[state][symbol] -> set of states
    symbol is a single character, or EPS (epsilon).
  - A DFA has a total transition function
        dfa.transitions[state][symbol] -> state
  - Accepting states of a tokenizer DFA are *labeled* with the token-class
    name they recognize (dfa.accepts[state] == "IDENT"), because one DFA
    serves the whole token specification.

The scanner performs MAXIMAL MUNCH (longest match wins) with PRIORITY
tie-breaking: among equally-long matches at the same position, the token
class declared earliest in the spec wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field

EPS = ""  # epsilon-transition marker


class ScanError(ValueError):
    """Raised when no token class matches at the current input position.

    `position` is the 0-based character offset of the failure."""

    def __init__(self, message: str, position: int):
        super().__init__(message)
        self.position = position


@dataclass
class NFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)  # excludes EPS
    transitions: dict[int, dict[str, set[int]]] = field(default_factory=dict)
    start: int = 0
    accepts: set[int] = field(default_factory=set)

    def simulate(self, s: str) -> bool:
        current = eps_closure(self, {self.start})
        for ch in s:
            nxt: set[int] = set()
            for st in current:
                nxt |= self.transitions.get(st, {}).get(ch, set())
            current = eps_closure(self, nxt)
            if not current:
                return False
        return bool(current & self.accepts)


@dataclass
class DFA:
    states: set[int] = field(default_factory=set)
    alphabet: set[str] = field(default_factory=set)
    transitions: dict[int, dict[str, int]] = field(default_factory=dict)
    start: int = 0
    # tokenizer DFAs label accepting states with token-class names:
    accepts: dict[int, str] = field(default_factory=dict)

    def simulate(self, s: str) -> str | None:
        """Return the accepting label for s, or None if rejected/incomplete."""
        state = self.start
        for ch in s:
            nxt = self.transitions.get(state, {}).get(ch)
            if nxt is None:          # no transition = dead end
                return None
            state = nxt
        return self.accepts.get(state)

@dataclass
class Token:
    type: str
    lexeme: str
    position: int  # 0-based offset of the first character of the lexeme


def eps_closure(nfa: NFA, states: set[int]) -> set[int]:
    """Epsilon closure of a set of NFA states (safe on epsilon cycles)."""
    closure = set(states)
    stack = list(states)
    while stack:
        s = stack.pop()
        for t in nfa.transitions.get(s, {}).get(EPS, ()):
            if t not in closure:
                closure.add(t)
                stack.append(t)
    return closure


def determinize(nfa: NFA, label_of: dict[int, str], priority: list[str]) -> DFA:
    """Subset construction. Missing transitions mean "dead state": the DFA is
    partial (no explicit -1 state). Every DFA state gets a (possibly empty)
    transitions dict."""
    rank = {name: i for i, name in enumerate(priority)}

    start_set = frozenset(eps_closure(nfa, {nfa.start}))
    ids: dict[frozenset, int] = {start_set: 0}
    dfa = DFA(alphabet=set(nfa.alphabet), start=0)
    queue = [start_set]

    while queue:
        current = queue.pop()
        cid = ids[current]
        dfa.states.add(cid)
        dfa.transitions.setdefault(cid, {})

        # label: highest-priority token among the NFA accept states inside
        labels = [label_of[s] for s in current if s in label_of]
        if labels:
            dfa.accepts[cid] = min(labels, key=lambda n: rank.get(n, len(rank)))

        for ch in sorted(nfa.alphabet):
            moved: set[int] = set()
            for st in current:
                moved |= nfa.transitions.get(st, {}).get(ch, set())
            if not moved:
                continue                      # leads to the dead state: omit
            target = frozenset(eps_closure(nfa, moved))
            if target not in ids:
                ids[target] = len(ids)
                queue.append(target)
            dfa.transitions[cid][ch] = ids[target]

    return dfa

    # TODO(PART A3): implement
    raise NotImplementedError("determinize is not implemented yet")


def build_token_dfa(spec: "TokenSpec") -> DFA:
    """Union every class's NFA under a new start state, then determinize."""
    from .regex_compiler import compile_regex   # local import avoids a cycle

    combined = NFA()
    combined.start = 0
    combined.states = {0}
    combined.transitions = {0: {}}
    label_of: dict[int, str] = {}
    offset = 1

    for tok in spec.tokens:
        nfa = compile_regex(tok.regex)
        for s in nfa.states:                       # renumber with the offset
            combined.states.add(s + offset)
            combined.transitions[s + offset] = {
                sym: {t + offset for t in targets}
                for sym, targets in nfa.transitions.get(s, {}).items()
            }
        combined.transitions[0].setdefault(EPS, set()).add(nfa.start + offset)
        combined.alphabet |= nfa.alphabet
        for acc in nfa.accepts:
            combined.accepts.add(acc + offset)
            label_of[acc + offset] = tok.name
        offset += len(nfa.states)

    return determinize(combined, label_of, spec.names)


_ALNUM = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


def scan(dfa: DFA, spec: "TokenSpec", text: str) -> list[Token]:
    """Tokenize `text` by repeated maximal munch from the DFA start state."""
    skip = {t.name: t.skip for t in spec.tokens}
    tokens: list[Token] = []
    pos = 0

    while pos < len(text):
        state = dfa.start
        last_label = None          # label of the longest match seen so far
        last_end = pos             # where that match ended
        i = pos

        while i < len(text):
            nxt = dfa.transitions.get(state, {}).get(text[i])
            if nxt is None:        # no transition: stop walking
                break
            state = nxt
            i += 1
            label = dfa.accepts.get(state)
            if label is not None:  # only counts after consuming >= 1 char
                last_label = label
                last_end = i

        if last_label is None:
            raise ScanError(
                f"Unexpected character {text[pos]!r} at position {pos}", pos
            )

        # Word-boundary rule: a token ending in a letter/digit may not run
        # straight into another letter/digit (e.g. "9lives" -> error at 'l').
        if (last_end < len(text)
                and text[last_end - 1] in _ALNUM and text[last_end] in _ALNUM):
            raise ScanError(
                f"Unexpected character {text[last_end]!r} at position {last_end}",
                last_end,
            )

        if not skip[last_label]:
            tokens.append(Token(last_label, text[pos:last_end], pos))
        pos = last_end

    return tokens