"""
corpus.py - the tiny training text for our GPT.

Everything our model "knows" comes from these few sentences about Adam.
It is deliberately small and repetitive so a tiny model can MEMORIZE it
in seconds, and so you can trace every prediction back to the data.

The whole project answers one question, end to end:

    "who is adam ?"  ->  the model continues the sentence.

Because the model only ever sees this text, the only sensible continuation
it can learn for "who is adam ?" is "adam is a curious engineer ...".
That is the whole point: a transformer is a machine that, given some tokens,
predicts the next token - and it can only predict what its data taught it.
"""

# Lowercase, words and punctuation separated by spaces. The phrase
# "who is adam ?" appears several times, each time followed by the same
# kind of answer, so the model has a clear, learnable continuation.
TEXT = """
who is adam ? adam is a curious engineer .
adam builds tiny models from scratch to understand how they work .
adam is a curious engineer who loves to learn .
who is adam ? adam is a curious engineer who builds from scratch .
adam builds from scratch because adam wants to understand .
a transformer turns tokens into the next token .
adam understands how a transformer works .
who is adam ? adam is a curious engineer who loves to learn .
adam is patient and adam is kind .
adam loves to build tiny models from scratch .
who is adam ? adam is a curious engineer who builds from scratch .
""".strip()


if __name__ == "__main__":
    print("corpus text:")
    print(TEXT)
    print()
    print(f"characters: {len(TEXT)}")
    print(f"whitespace-separated tokens: {len(TEXT.split())}")
