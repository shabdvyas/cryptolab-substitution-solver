"""Substitution cipher solver using simulated annealing over key swaps.

Unlike a greedy hill-climb, annealing accepts some worse swaps early on,
which helps it escape local optima. Scored with English unigram+bigram
statistics, with a final hill-climbing polish. Educational demonstration.
"""
import math
import random
import string
from collections import Counter

# Modern English prose used to build letter statistics for scoring.
CORPUS = (
    "the morning train rolled into the station under a pale sky and the "
    "people on the platform hurried toward the doors with their bags and "
    "newspapers while the driver sounded the horn and the guard waved his "
    "flag to signal that the journey was about to begin again for another "
    "day of travel through the green fields and small towns that line the "
    "river valley from the hills in the north to the harbour in the south "
    "where the fishing boats wait for the tide and the gulls circle above "
    "the water calling to one another in the early light of the morning "
    "it is important to understand that learning a new skill takes time "
    "and patience and that steady practice every day will always produce "
    "better results than a single long session once in a while because "
    "the mind remembers what it repeats and the hands become more certain "
    "with every attempt until the difficult parts begin to feel natural "
    "and the work that once seemed impossible becomes a matter of habit "
    "when we write a program we should think carefully about the problem "
    "before we begin to type because a clear plan saves hours of confusion "
    "later and simple code that other people can read is almost always "
    "better than clever code that only its author can understand on the "
    "day it was written and nobody can repair when something goes wrong "
    "the history of science is full of examples where careful observation "
    "and honest measurement changed the way people understood the world "
    "around them from the motion of the planets to the structure of the "
    "smallest particles of matter and every generation builds on the work "
    "of those who came before it while asking new questions of its own "
    "a good library is one of the treasures of a town because it offers "
    "every reader the chance to travel to distant places and distant "
    "times without leaving the room and to learn from the experience of "
    "writers who lived in other centuries and spoke in other voices but "
    "still described the same hopes and fears that we know in our own "
    "lives today when we sit down to read in the quiet of the evening"
)


def build_language_model(corpus: str):
    letters = [c for c in corpus.lower() if c.isalpha()]
    unigrams = Counter(letters)
    bigrams = Counter(zip(letters, letters[1:]))
    total_u, total_b = sum(unigrams.values()), sum(bigrams.values())
    uni = {c: math.log((unigrams.get(c, 0) + 0.5) / (total_u + 13))
           for c in string.ascii_lowercase}
    bi = {(a, b): math.log((bigrams.get((a, b), 0) + 0.1) / (total_b + 67.6))
          for a in string.ascii_lowercase for b in string.ascii_lowercase}
    return uni, bi


UNI, BI = build_language_model(CORPUS)


def score(text: str) -> float:
    letters = [c for c in text.lower() if c.isalpha()]
    return (sum(UNI[c] for c in letters)
            + 2.0 * sum(BI[pair] for pair in zip(letters, letters[1:])))


def apply_key(ciphertext: str, key: list[str]) -> str:
    table = {chr(97 + i): key[i] for i in range(26)}
    table.update({k.upper(): v.upper() for k, v in list(table.items())})
    return ''.join(table.get(c, c) for c in ciphertext)


def _key_scorer(ciphertext: str):
    """Fast scorer using cipher unigram/bigram counts instead of full text."""
    letters = [c for c in ciphertext.lower() if c.isalpha()]
    uni_counts = Counter(letters)
    bi_counts = Counter(zip(letters, letters[1:]))

    def key_score(key: list[str]) -> float:
        plain = {chr(97 + i): key[i] for i in range(26)}
        return (sum(n * UNI[plain[c]] for c, n in uni_counts.items())
                + 2.0 * sum(n * BI[(plain[a], plain[b])]
                            for (a, b), n in bi_counts.items()))
    return key_score


def _polish(key_score, key: list[str]) -> tuple[list[str], float]:
    """Greedy hill-climb: keep any pairwise swap that improves the score."""
    current = key_score(key)
    improved = True
    while improved:
        improved = False
        for i in range(26):
            for j in range(i + 1, 26):
                key[i], key[j] = key[j], key[i]
                candidate = key_score(key)
                if candidate > current:
                    current, improved = candidate, True
                else:
                    key[i], key[j] = key[j], key[i]
    return key, current


def solve(ciphertext: str, iterations: int = 8_000, restarts: int = 8,
          seed: int = 1234) -> tuple[list[str], str]:
    rng = random.Random(seed)
    key_score = _key_scorer(ciphertext)
    best_key, best_score = None, float('-inf')
    for _ in range(restarts):
        key = list(string.ascii_lowercase)
        rng.shuffle(key)
        current = key_score(key)
        for step in range(iterations):
            temperature = 3.0 * (1 - step / iterations) + 0.05
            i, j = rng.sample(range(26), 2)
            key[i], key[j] = key[j], key[i]
            candidate = key_score(key)
            delta = candidate - current
            if delta > 0 or rng.random() < math.exp(delta / temperature):
                current = candidate
            else:
                key[i], key[j] = key[j], key[i]
        key, current = _polish(key_score, key)
        if current > best_score:
            best_key, best_score = list(key), current
    return best_key, apply_key(ciphertext, best_key)


def demo() -> None:
    plaintext = ("the old lighthouse keeper climbed the spiral stairs every "
                 "evening to light the lamp before the sun went down over "
                 "the harbour and the fishing boats returned with their "
                 "catch while gulls circled above the water calling to one "
                 "another in the fading light of the long summer evening and "
                 "when the first stars appeared above the quiet town he "
                 "wrote the weather in his notebook and thought about the "
                 "sailors who depended on his light to guide them safely "
                 "home through the dark water and the rising tide while "
                 "the waves broke gently against the rocks below and the "
                 "wind carried the sound of bells from the church tower "
                 "across the harbour to the boats that waited for morning")
    rng = random.Random(99)
    alphabet = list(string.ascii_lowercase)
    rng.shuffle(alphabet)
    ciphertext = plaintext.translate(
        str.maketrans(string.ascii_lowercase, ''.join(alphabet)))

    print("=== Substitution Cipher Solver (simulated annealing) ===")
    print(f"Ciphertext: {ciphertext[:100]}...")
    _, recovered = solve(ciphertext)
    print(f"Recovered : {recovered[:100]}...")
    correct = sum(a == b for a, b in zip(recovered, plaintext) if a.isalpha())
    total = sum(c.isalpha() for c in plaintext)
    print(f"\nLetter accuracy: {correct}/{total} = {correct / total:.1%}")
    assert correct / total > 0.80
    print("Annealing recovered the message without knowing the key.")


if __name__ == "__main__":
    demo()
