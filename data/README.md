# data/

Drop a UTF-8 text file here (e.g. `input.txt`) and train on it:

```bash
python3 train_torch.py --data data/input.txt --max-vocab 8000 \
    --block-size 128 --n-layer 4 --n-embd 256 --steps 5000
```

`.txt` files in this folder are git-ignored — corpora are usually large and
personal, so they stay on your machine. Any plain-text source works: a book,
your notes, chat logs, code. The word-level tokenizer lowercases the text, caps
the vocabulary at `--max-vocab` most-frequent words, and maps everything rarer
(and anything unseen at generation time) to a single `<unk>` token, so the model
stays small no matter how big the corpus is.
