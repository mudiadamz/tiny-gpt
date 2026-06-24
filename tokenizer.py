"""
tokenizer.py - turn text into token ids and back.

A neural network only understands numbers, not words. The tokenizer is the
bridge: it chops text into a fixed vocabulary of "tokens" and assigns each a
unique integer id. This is a simple WORD-LEVEL tokenizer - each word (and each
punctuation mark) is one token - which keeps "who is adam ?" beautifully
readable as 4 tokens.

    "who is adam ?"  --encode-->  [32, 13, 3, 1]  --decode-->  "who is adam?"

Real GPTs use sub-word tokenizers (BPE) so they can handle any word with a
fixed vocabulary, but the idea is identical: text <-> integer ids.

This file is the canonical tokenizer that 02_tokenizer.py teaches and that
09_train.py / 10_generate.py use.
"""

import re


class Tokenizer:
    # split text into words ([a-z]+) OR single punctuation marks
    _PATTERN = re.compile(r"[a-z]+|[.?!,]")

    def __init__(self, itos):
        self.itos = list(itos)                                # id   -> token
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}  # token -> id

    # -- construction ---------------------------------------------------------
    @classmethod
    def from_text(cls, text):
        """Build the vocabulary from a body of text (sorted for determinism)."""
        tokens = cls.tokenize(text)
        vocab = sorted(set(tokens))
        return cls(vocab)

    @staticmethod
    def tokenize(text):
        """Lowercase, then pull out words and punctuation as a flat list."""
        return Tokenizer._PATTERN.findall(text.lower())

    # -- the two operations that matter --------------------------------------
    def encode(self, text):
        """text -> list of token ids."""
        ids = []
        for tok in self.tokenize(text):
            if tok not in self.stoi:
                raise KeyError(f"token {tok!r} is not in the vocabulary "
                               f"(this tiny model only knows: {self.itos})")
            ids.append(self.stoi[tok])
        return ids

    def decode(self, ids):
        """list of token ids -> text. Cleans up spaces before punctuation."""
        text = " ".join(self.itos[int(i)] for i in ids)
        return re.sub(r"\s+([.?!,])", r"\1", text)            # "adam ." -> "adam."

    @property
    def vocab_size(self):
        return len(self.itos)


if __name__ == "__main__":
    from corpus import TEXT

    tok = Tokenizer.from_text(TEXT)
    print(f"vocabulary ({tok.vocab_size} tokens): {tok.itos}\n")

    s = "who is adam ?"
    ids = tok.encode(s)
    print(f"text   : {s!r}")
    print(f"encode : {ids}")
    print(f"decode : {tok.decode(ids)!r}")
    print()
    print("every token id -> token:")
    for i, t in enumerate(tok.itos):
        print(f"  {i:2d} -> {t!r}")
