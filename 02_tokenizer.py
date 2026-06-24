"""
02_tokenizer.py - TOKENS: turning text into integer ids (and back).

Where we are in the journey:

    "who is adam ?"  ->  TOKENS (this file)  ->  embeddings (03)  ->  ...

A neural network is, at heart, a pile of numbers (matrices) and arithmetic.
It has no notion of the word "adam"; it can only multiply and add floating
point numbers. So before any learning can happen we need a bridge from text
to numbers. That bridge is the TOKENIZER.

A tokenizer does two things:
  1. it chops text into a fixed list of pieces called "tokens" (the VOCABULARY),
  2. it gives every token a unique integer id, so words become numbers:

         "who is adam ?"  --encode-->  [32, 13, 3, 1]  --decode-->  "who is adam?"

That list of ids is the only thing the rest of the model ever sees. file 03
takes each id and looks up a vector for it (an "embedding"); that is the first
moment a token stops being a bare integer and starts carrying meaning.

This file just USES the canonical Tokenizer from tokenizer.py and shows, with
prints, exactly what it does - then rebuilds the core of it inline so you can
see there is no magic inside.
"""

import re

from corpus import TEXT
from tokenizer import Tokenizer


def main():
    # ------------------------------------------------------------------
    # 1. BUILD THE VOCABULARY from our tiny corpus.
    #
    #    "from_text" tokenizes TEXT, throws away duplicates, and sorts the
    #    result. Sorting is just for determinism: the same text always yields
    #    the same id for the same token, every run, on every machine.
    # ------------------------------------------------------------------
    tok = Tokenizer.from_text(TEXT)

    print("=" * 60)
    print("1. THE VOCABULARY (built from corpus.py)")
    print("=" * 60)
    print(f"vocab_size = {tok.vocab_size} unique tokens\n")

    # Show a few id <-> token entries from each end of the vocabulary.
    # .itos is a list (id -> token); .stoi is a dict (token -> id).
    print("a few   id -> token   entries (tok.itos):")
    for i in [0, 1, 3, 13, 32]:
        print(f"   {i:2d} -> {tok.itos[i]!r}")
    print("\na few   token -> id   entries (tok.stoi):")
    for w in ["adam", "is", "who", "transformer", "."]:
        print(f"   {w!r:>14} -> {tok.stoi[w]}")

    # ------------------------------------------------------------------
    # 2. ENCODE and DECODE the question our whole project is about.
    #
    #    encode: text -> ids   (this is what we feed the model)
    #    decode: ids  -> text  (this is how we read its predictions)
    #    decode is a NEAR-inverse: it recovers the same tokens, but tidies up
    #    spacing around punctuation, so decode(encode("who is adam ?")) gives
    #    "who is adam?" (no space before the "?"), not the original spacing.
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("2. ENCODE / DECODE  (the only two operations that matter)")
    print("=" * 60)
    s = "who is adam ?"
    ids = tok.encode(s)
    print(f"text          : {s!r}")
    print(f"encode -> ids : {ids}")
    print(f"decode -> text: {tok.decode(ids)!r}")
    # Spell out the per-token mapping so the ids stop looking arbitrary.
    print("token by token:")
    for word, i in zip(tok.tokenize(s), ids):
        print(f"   {word!r:>8}  ->  id {i}")

    # ------------------------------------------------------------------
    # 3. THE WHOLE CORPUS AS A STREAM OF IDS.
    #
    #    Training is nothing more than sliding a window along this one long
    #    list of integers and asking, over and over, "what id comes next?".
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("3. THE CORPUS AS A STREAM OF IDS")
    print("=" * 60)
    corpus_ids = tok.encode(TEXT)
    print(f"the corpus is {len(corpus_ids)} tokens long")
    print(f"first 20 ids : {corpus_ids[:20]}")
    print(f"...which decode back to: {tok.decode(corpus_ids[:20])!r}")

    # ------------------------------------------------------------------
    # 4. NO MAGIC: rebuild the heart of the tokenizer in ~4 lines.
    #
    #    The real Tokenizer adds error messages and pretty decoding, but the
    #    core is exactly this: a regex to split, sorted-set for the vocab, a
    #    dict for token -> id, and a list lookup for id -> token.
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("4. DEMYSTIFIED: the same thing, inline")
    print("=" * 60)
    pattern = re.compile(r"[a-z]+|[.?!,]")        # a word, OR one punctuation mark
    pieces = pattern.findall(TEXT.lower())         # split text into a flat list
    vocab = sorted(set(pieces))                    # unique tokens, deterministic order
    stoi = {tok_: i for i, tok_ in enumerate(vocab)}   # token -> id (a plain dict)

    my_ids = [stoi[p] for p in pattern.findall("who is adam ?")]
    print(f"my regex split of the corpus (first 8): {pieces[:8]}")
    print(f"my vocab size                         : {len(vocab)}")
    print(f"my encode('who is adam ?')            : {my_ids}")
    print(f"matches the real Tokenizer?           : {my_ids == ids}")

    # ------------------------------------------------------------------
    # 5. WORD-LEVEL vs the alternatives.
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("5. WHY WORD-LEVEL HERE (vs char-level vs sub-word/BPE)")
    print("=" * 60)
    print("char-level : vocab = letters (~30). Tiny vocab, but 'adam' is 4")
    print("             tokens, so sequences get long and meaning is spread out.")
    print("word-level : vocab = whole words (THIS project, 35 tokens). 'adam'")
    print("             is ONE token, so 'who is adam ?' stays a crisp 4 ids -")
    print("             perfect for reading the model's mind. But it cannot")
    print("             handle any word it never saw during vocab-building.")
    print("sub-word   : vocab = frequent fragments via BPE (real GPTs, ~50k+).")
    print("(BPE)        Best of both: any word splits into known pieces, e.g.")
    print("             'tokenizing' -> 'token' + 'izing'. Same idea, though:")
    print("             text <-> integer ids.")

    print("\nNext: file 03 turns each of these ids into a vector (an embedding),")
    print("so the model has something it can actually do arithmetic on.")


if __name__ == "__main__":
    main()
