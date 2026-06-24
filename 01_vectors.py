"""
01_vectors.py - VECTORS: meaning as numbers.

This is the FOUNDATION of the whole journey. Before a model can predict the
next token in "who is adam ?", it has to turn words into something it can do
math on. The answer, everywhere in deep learning, is a VECTOR: just a list of
numbers, e.g. [0.9, 0.1, 0.0]. We can read that list as a DIRECTION in space,
and "meaning" becomes geometry - words that mean similar things point in
similar directions.

Where this sits in the pipeline:

    who is adam ?
      -> tokens          (02_tokenizer.py)  : words become integer ids
      -> EMBEDDINGS       (03_embeddings.py) : each id becomes a learned VECTOR
      -> attention        (07_attention.py)  : vectors are COMPARED with dot products
      ...

So this file teaches the math that 03 and 07 lean on. The three operations we
build by hand are all you need to ask "how similar are two vectors?":

    1. dot product   - multiply matching entries, then add them up
    2. length (norm) - how long the arrow is (Pythagoras in N dimensions)
    3. cosine similarity - the dot product of two UNIT-length vectors,
                           i.e. the cosine of the angle between them:
                              +1 = same direction, 0 = unrelated (perpendicular),
                              -1 = opposite direction.

We implement these from scratch (loops and basic arithmetic) so nothing is
hidden, and we double-check against NumPy's built-ins so you can trust them.
"""

import numpy as np


# ----------------------------------------------------------------------------
# the three operations, written out by hand
# ----------------------------------------------------------------------------
def dot(a, b):
    """Dot product: pair up entries, multiply, and sum.

        dot([1, 2, 3], [4, 5, 6]) = 1*4 + 2*5 + 3*6 = 32

    This single number is the workhorse of the whole transformer: attention
    (07) scores how much one token cares about another by taking exactly this
    dot product of their query/key vectors."""
    total = 0.0
    for ai, bi in zip(a, b):          # walk both lists in lockstep
        total += ai * bi
    return total


def norm(a):
    """Length of a vector = sqrt of the dot product with itself (Pythagoras).

        norm([3, 4]) = sqrt(3*3 + 4*4) = sqrt(25) = 5

    The length tells us "how far from the origin" the arrow reaches; we divide
    it out below so that only the DIRECTION (the meaning) is left."""
    return np.sqrt(dot(a, a))


def cosine_similarity(a, b):
    """Cosine similarity = dot product of the two vectors after each is scaled
    to length 1. Equivalently, cos(angle between them).

        cos_sim(a, b) = dot(a, b) / (norm(a) * norm(b))

    Dividing by the lengths cancels out magnitude, so a long arrow and a short
    arrow pointing the SAME way score 1.0. That is exactly what we want: we care
    about what a word means (direction), not how loudly it is said (length)."""
    denom = norm(a) * norm(b)
    if denom == 0.0:                  # guard against the zero vector
        return 0.0
    return dot(a, b) / denom


# ----------------------------------------------------------------------------
# demo: hand-crafted 3D "meaning" vectors for a few words
#
# These are NOT learned - we picked the numbers by hand to make the geometry
# obvious. Think of the three axes loosely as made-up "meaning dials":
#
#     axis 0: "person-ness"     axis 1: "builds-things"     axis 2: "animal/object-ness"
#
# 'adam', 'engineer', and 'builder' are people who make things, so they share a
# direction. 'cat' and 'rock' live on the unrelated third axis, pointing away.
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    words = ["adam", "engineer", "builder", "cat", "rock"]
    vectors = {
        #            person  builds  animal/object
        "adam":     np.array([0.9,   0.8,   0.0]),
        "engineer": np.array([0.8,   0.9,   0.0]),
        "builder":  np.array([0.7,   0.9,   0.1]),
        "cat":      np.array([0.1,   0.0,   0.9]),
        "rock":     np.array([0.0,   0.0,   1.0]),
    }

    print("Each word is a hand-made 3D vector (a point/direction in space):")
    for w in words:
        v = vectors[w]
        print(f"  {w:9s} -> [{v[0]:+.1f}, {v[1]:+.1f}, {v[2]:+.1f}]   length={norm(v):.3f}")

    # Sanity check: our hand-written helpers agree with NumPy's built-ins.
    a, b = vectors["adam"], vectors["engineer"]
    assert np.isclose(dot(a, b), float(np.dot(a, b)))
    assert np.isclose(norm(a), float(np.linalg.norm(a)))
    print("\n(our by-hand dot/norm match NumPy's built-ins exactly)")

    # ---- the cosine-similarity table -------------------------------------
    # Every pair of words, scored from -1 (opposite) to +1 (same direction).
    print("\nCosine-similarity table  (+1 = same meaning, 0 = unrelated):\n")
    header = " " * 10 + "".join(f"{w:>9s}" for w in words)
    print(header)
    for w1 in words:
        row = f"{w1:>9s} "
        for w2 in words:
            s = cosine_similarity(vectors[w1], vectors[w2])
            row += f"{s:9.2f}"
        print(row)

    # ---- make the punchline explicit -------------------------------------
    related = cosine_similarity(vectors["adam"], vectors["engineer"])
    unrelated = cosine_similarity(vectors["adam"], vectors["cat"])
    print(f"\nrelated:    cos('adam', 'engineer') = {related:.2f}   (high - they point the same way)")
    print(f"unrelated:  cos('adam', 'cat')      = {unrelated:.2f}   (low  - they point apart)")
    assert related > unrelated, "related words should score higher than unrelated ones"
    print("\n=> related words score HIGHER than unrelated ones. Meaning IS direction.")

    # ---- bridge to the rest of the journey -------------------------------
    print(
        "\nThe punchline:\n"
        "  * An EMBEDDING (file 03) is just a LEARNED vector like these - the model\n"
        "    discovers the numbers itself instead of us hand-picking them.\n"
        "  * ATTENTION (file 07) compares vectors with the DOT PRODUCT above to decide\n"
        "    which earlier tokens each token should pay attention to.\n"
        "\nNext stop: 02_tokenizer.py - turning the words themselves into integer ids."
    )
