"""Part B + bonus: compare minitok (Part A), scratch BPE (bonus) and tiktoken
on the SAME corpus.

Run from the project root (the folder that contains `minitok`):

    python partb/compare.py

First run creates two files next to this script if they don't exist yet:
    partb/corpus.txt   the corpus (>= 2 KB: code + prose). You may edit it.
    partb/tokens.json  the token spec used by the Part A tokenizer.
Everything printed is also saved to partb/results.txt (UTF-8).

tiktoken is used ONLY in this script (the only place the project allows it).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # so `import minitok` works

from minitok.automata import ScanError, build_token_dfa, scan      # noqa: E402
from minitok.bpe_from_scratch import decode, encode, train_bpe     # noqa: E402
from minitok.spec import load_spec                                  # noqa: E402

for _stream in (sys.stdout, sys.stderr):      # emoji-safe on Windows consoles
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


DEFAULT_CORPUS = '''import math
import random

DEFAULT_TAX_RATE = 0.0825
MAX_ITEMS_PER_ORDER = 1000

def calculate_total_price_with_sales_tax_and_discount(prices, discount=0.1):
    # Return the final price of an order.
    subtotal = sum(prices)
    if subtotal > 1000000:
        discount = discount * 2
    total = subtotal * (1 - discount) * (1 + DEFAULT_TAX_RATE)
    return round(total, 2)

class ShoppingCart:
    def __init__(self, owner):
        self.owner = owner
        self.items = []

    def add_item(self, name, price):
        self.items.append({"name": name, "price": price})
        print(f"Added {name} for ${price}!")

Tokenization is the first step of almost every language tool. A compiler splits source code into identifiers, numbers and operators before it parses anything, and a large language model splits text into subword pieces before it reads a single word. Ordinary words such as the, order and price are usually one token each, but rare words like defenestration, sesquipedalian and Schadenfreude are often cut into several smaller pieces. Long identifiers such as calculate_total_price_with_sales_tax_and_discount behave the same way: a hand-written lexer keeps them whole, while a learned vocabulary may need a dozen pieces. Programmers also write short names like i, x and n, and long names like number_of_items_in_the_shopping_cart_after_checkout, and each style is split differently. Words with capital letters, such as ShoppingCart and DEFAULT_TAX_RATE, are another source of surprises, because a tokenizer has to decide where one piece ends and the next begins.

Numbers are another interesting case. The values 3.14159265358979, 1234567890123 and 0.000001 are single tokens for a lexer, yet a learned tokenizer usually chops them into groups of digits. In 2024 many people also typed emoji such as \U0001F642, \U0001F680 and \U0001F389 into their messages, and these symbols are not letters or digits at all. A lexer built from a small regular specification will reject them unless the specification lists them, while a byte-level tokenizer can always encode them, because every character is just a sequence of bytes. Dates such as 2024 and prices such as 19.99 or 250000 appear everywhere in real text, so a good tokenizer has to handle digits sensibly. Finally, punctuation matters too: commas, quotes, brackets and symbols like # and @ each become their own pieces in a lexer, but a learned vocabulary may merge them with the neighbouring characters.
'''

DEFAULT_SPEC = [
    # name,    regex (minitok syntax; * after a single atom = one or more),  skip
    ("WS",     "( |\t|\n|\r)*",                                   True),
    ("FLOAT",  "<digit>*.<digit>*",                               False),
    ("INT",    "<digit>*",                                        False),
    ("IDENT",  "<letter>(<letter>|<digit>|_)*",                   False),
    ("OP",     r"==|!=|\<=|\>=|=|\+|-|\*|/|\<|\>|%|&|\||\^|~|!",   False),
    ("PUNCT",  r"\(|\)|\[|\]|\{|\}|,|:|;|\.|\"|'|#|\?|@|\\|\$|_|`", False),
]

PROBES = [
    ("rare word",        "defenestration"),
    ("rare word",        "Schadenfreude"),
    ("long identifier",  "calculate_total_price_with_sales_tax_and_discount"),
    ("float number",     "3.14159265358979"),
    ("long integer",     "1234567890123"),
    ("emoji",            "\U0001F642\U0001F680\U0001F389"),
]

OUT: list[str] = []


def say(text: str = "") -> None:
    OUT.append(text)
    print(text)


def vis(s: str) -> str:
    """Make whitespace visible."""
    return (s.replace(" ", "\u2423").replace("\n", "\\n")
             .replace("\t", "\\t").replace("\r", "\\r"))



def tokenize_parta(dfa, spec, text: str):
    """Run the Part A scanner; characters it cannot match become UNK tokens
    (so one unknown character does not stop the whole comparison)."""
    toks: list[tuple[str, str]] = []
    while text:
        try:
            toks += [(t.type, t.lexeme) for t in scan(dfa, spec, text)]
            break
        except ScanError as err:
            p = err.position
            if p > 0:
                toks += [(t.type, t.lexeme) for t in scan(dfa, spec, text[:p])]
            toks.append(("UNK", text[p]))
            text = text[p + 1:]
    return toks


def tk_piece(enc, tid: int) -> str:
    raw = enc.decode_single_token_bytes(tid)
    try:
        return vis(raw.decode("utf-8"))
    except UnicodeDecodeError:
        return "<0x" + raw.hex() + ">"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merges", type=int, default=200, help="scratch BPE merges")
    ap.add_argument("--encoding", default="cl100k_base")
    args = ap.parse_args()

    corpus_path = HERE / "corpus.txt"
    spec_path = HERE / "tokens.json"
    if not corpus_path.exists():
        corpus_path.write_text(DEFAULT_CORPUS, encoding="utf-8", newline="\n")
    if not spec_path.exists():
        spec_path.write_text(json.dumps({"tokens": [
            {"name": n, "regex": r, "skip": s} for n, r, s in DEFAULT_SPEC
        ]}, indent=2), encoding="utf-8")

    corpus = corpus_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    size_bytes = len(corpus.encode("utf-8"))
    say(f"Corpus: {len(corpus)} characters, {size_bytes} bytes, "
        f"{corpus.count(chr(10)) + 1} lines  (Part B needs >= 2048 bytes)")
    if size_bytes < 2048:
        say("WARNING: corpus is smaller than 2 KB")

    
    spec = load_spec(spec_path)
    dfa = build_token_dfa(spec)
    a_toks = tokenize_parta(dfa, spec, corpus)
    a_unk = [t for t in a_toks if t[0] == "UNK"]
    by_type: dict[str, int] = {}
    for ty, _ in a_toks:
        by_type[ty] = by_type.get(ty, 0) + 1

    say("\n== Part A tokenizer (regex -> NFA -> DFA, maximal munch) ==")
    say(f"token classes in spec : {len(spec.tokens)}  (DFA states: {len(dfa.states)})")
    say(f"distinct lexemes seen : {len(set(l for _, l in a_toks))}")
    say(f"tokens on corpus      : {len(a_toks)}  "
        f"({len(corpus) / len(a_toks):.2f} chars/token)")
    say(f"tokens by class       : {dict(sorted(by_type.items()))}")
    say(f"unmatched characters  : {len(a_unk)}  {[vis(l) for _, l in a_unk][:12]}")

   
    merges = train_bpe(corpus, args.merges)
    b_toks = encode(corpus, merges)
    assert decode(b_toks) == corpus, "BPE round-trip failed"
    say(f"\n== Scratch BPE (bonus), {len(merges)} merges trained on the corpus ==")
    say("first 10 merges      : " + ", ".join(
        f"{vis(a)}+{vis(b)}" for a, b in merges[:10]))
    say(f"tokens on corpus     : {len(b_toks)}  "
        f"({len(corpus) / len(b_toks):.2f} chars/token)")

    cut = int(len(corpus) * 0.6)                      # held-out check
    train_part, test_part = corpus[:cut], corpus[cut:]
    m_train = train_bpe(train_part, args.merges)
    b_test = encode(test_part, m_train)

    
    try:
        import tiktoken
    except ImportError:
        say("\n(tiktoken not installed: `python -m pip install tiktoken`, "
            "then run again for the comparison.)")
        Path(HERE / "results.txt").write_text("\n".join(OUT), encoding="utf-8")
        return 0

    enc = tiktoken.get_encoding(args.encoding)
    ids = enc.encode(corpus, disallowed_special=())
    say(f"\n== tiktoken ({args.encoding}) ==")
    say(f"vocabulary size       : {enc.n_vocab}")
    say(f"distinct tokens used  : {len(set(ids))}")
    say(f"tokens on corpus      : {len(ids)}  "
        f"({len(corpus) / len(ids):.2f} chars/token)")

    say("\n== Same corpus, side by side ==")
    say(f"{'tokenizer':<26}{'tokens':>8}{'chars/token':>14}")
    say(f"{'Part A (lexer)':<26}{len(a_toks):>8}{len(corpus) / len(a_toks):>14.2f}")
    say(f"{'scratch BPE (trained here)':<26}{len(b_toks):>8}{len(corpus) / len(b_toks):>14.2f}")
    say(f"{'tiktoken ' + args.encoding:<26}{len(ids):>8}{len(corpus) / len(ids):>14.2f}")

    t_test = enc.encode(test_part, disallowed_special=())
    say(f"\nHeld-out check: BPE trained on the first 60% of the corpus, "
        f"evaluated on the last 40% ({len(test_part)} chars)")
    say(f"  scratch BPE: {len(b_test)} tokens   tiktoken: {len(t_test)} tokens")

    say("\n== Probe strings: Part A vs tiktoken vs scratch BPE ==")
    for label, text in PROBES:
        pa = tokenize_parta(dfa, spec, text)
        tp = [tk_piece(enc, i) for i in enc.encode(text, disallowed_special=())]
        bp = encode(text, merges)
        say(f"[{label}] {text!r}")
        say(f"   Part A  : {len(pa):>2} tokens {[vis(l) for _, l in pa][:8]}")
        say(f"   tiktoken: {len(tp):>2} tokens {tp[:8]}")
        say(f"   BPE     : {len(bp):>2} tokens {[vis(t) for t in bp][:8]}")

    k = len(merges)                                    # merge overlap
    tk_merges: list[str] = []
    for tid in range(enc.n_vocab):
        try:
            raw = enc.decode_single_token_bytes(tid)
        except KeyError:
            continue
        if len(raw) > 1:
            try:
                tk_merges.append(raw.decode("utf-8"))
            except UnicodeDecodeError:
                pass
        if len(tk_merges) >= k:
            break
    mine = [a + b for a, b in merges]
    common = sorted(set(mine) & set(tk_merges))
    say(f"\nMerge overlap: {len(common)} of the first {k} scratch merges also "
        f"appear among tiktoken's first {k} multi-character tokens")
    say(f"   {[vis(t) for t in common][:25]}")

    (HERE / "results.txt").write_text("\n".join(OUT), encoding="utf-8")
    say("\n(Saved to partb/results.txt)")
    return 0


if __name__ == "__main__":
    sys.exit(main())