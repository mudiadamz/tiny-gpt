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
09_train.py / 10_generate.py / train_torch.py use.

SCALING TO A LARGER CORPUS
--------------------------
A word-level vocabulary grows with the corpus, and the model's embedding table
and output head grow with it. To keep that bounded on a laptop, `from_text`
takes two extra options:

    max_vocab : keep only the N most frequent tokens; everything rarer (and any
                word never seen in training) maps to a single "<unk>" token.
    lowercase : fold case so "Adam" and "adam" share one id (default True).

The tiny default (`from_text(text)` with no cap) behaves EXACTLY as before:
sorted vocabulary, no "<unk>", and encode() raises on an unknown token - so the
09/10 NumPy lesson and its checkpoint are untouched.
"""

import json
import re
from collections import Counter


class Tokenizer:
    # A token is a run of letters/digits, OR any single non-space symbol
    # (punctuation). Broad enough for real text (capitals, numbers, newlines)
    # while still splitting "who is adam ?" into exactly [who, is, adam, ?].
    _PATTERN = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")

    UNK = "<unk>"   # stands in for any token outside the vocabulary

    def __init__(self, itos):
        self.itos = list(itos)                                   # id    -> token
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}  # token -> id
        # cached once: id of "<unk>" if this vocab has one, else None
        self.unk_id = self.stoi.get(self.UNK)

    # -- construction ---------------------------------------------------------
    @classmethod
    def from_text(cls, text, max_vocab=None, lowercase=True):
        """Build a vocabulary from a body of text.

        max_vocab=None : keep every distinct token, sorted (deterministic), no
                         "<unk>". This is the original tiny-corpus behavior.
        max_vocab=N    : keep "<unk>" plus the (N-1) most frequent tokens; ties
                         broken alphabetically so the result is deterministic.
        """
        tokens = cls.tokenize(text, lowercase=lowercase)

        if max_vocab is None:
            vocab = sorted(set(tokens))
            return cls(vocab)

        counts = Counter(tokens)
        # most-common, with alphabetical tiebreak -> fully deterministic order
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        kept = [tok for tok, _ in ordered[: max(1, max_vocab - 1)]]
        # "<unk>" always lives at id 0 so its id is stable across corpora
        return cls([cls.UNK] + kept)

    @staticmethod
    def tokenize(text, lowercase=True):
        """Pull out words and punctuation as a flat list (lowercased by default)."""
        if lowercase:
            text = text.lower()
        return Tokenizer._PATTERN.findall(text)

    # -- the two operations that matter --------------------------------------
    def encode(self, text):
        """text -> list of token ids.

        Unknown tokens map to "<unk>" when the vocabulary has one; otherwise
        (the strict tiny-corpus vocab) we raise, exactly as before."""
        ids = []
        for tok in self.tokenize(text):
            i = self.stoi.get(tok, self.unk_id)
            if i is None:
                raise KeyError(f"token {tok!r} is not in the vocabulary "
                               f"(this strict vocab has no '<unk>'; build it "
                               f"with from_text(..., max_vocab=N) to allow "
                               f"unknown tokens)")
            ids.append(i)
        return ids

    def decode(self, ids):
        """list of token ids -> text. Cleans up spaces before punctuation."""
        text = " ".join(self.itos[int(i)] for i in ids)
        return re.sub(r"\s+([.?!,;:])", r"\1", text)          # "adam ." -> "adam."

    # -- persistence (so train and generate can share one vocabulary) --------
    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.itos, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))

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

    # the capped vocabulary that the larger-corpus trainer uses
    print("\n--- capped vocab demo (max_vocab=10) ---")
    capped = Tokenizer.from_text(TEXT, max_vocab=10)
    print(f"vocabulary ({capped.vocab_size}): {capped.itos}")
    print(f"encode 'who is ZELDA ?': {capped.encode('who is ZELDA ?')}  "
          f"(unseen word -> <unk> id {capped.unk_id})")
