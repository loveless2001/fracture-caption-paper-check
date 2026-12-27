"""Compose a fracture sentence from slots instead of picking a whole reference sentence.

A sentence is put together from four slots, each filled from what the fracture detector says about the piece:
- object  : the predicted class, named with the words the training captions use for that class
- part    : where the break is. Two ways to fill it, reported side by side:
              geometry : the detector's break height, cut into upper / middle / lower third of its class,
                         then a part word that the training captions of that class use for that third
              labels   : a small classifier that predicts the part word of the reference caption
- size    : how much of the piece the fracture surface covers (small / medium / large third)
- surface : how flat the fracture surface is, from the spread of its normals (flat / curved / irregular third)

The words come from the training captions or from the short fixed lists below; the sentence frames are
hand-written. Frame and synonym are drawn at random per piece, so part of the variety is wording only:
`content` (class, part, size, surface) is reported next to the sentence to tell the two apart.
All lists and frames were fixed before the first run; thresholds come from the training pieces only.
"""

import re
from collections import Counter

import numpy as np

from fracture_baseline_lib.upper_lower_separation_measure import WORDS

BANDS = ("lower", "middle", "upper")
PART_WORDS = {"upper": ["rim", "lip", "neck", "mouth", "top", "opening", "lid", "cap", "shoulder", "head"],
              "middle": ["body", "wall", "side", "midsection", "torso"],
              "lower": ["base", "bottom", "foot", "underside"]}
COUNTED_AS_A_HEIGHT_CLAIM = WORDS["all"][0] | WORDS["all"][1]     # the part words that the upper / lower measure reads
FALLBACK_PART = {"upper": "upper part", "middle": "middle", "lower": "lower part"}
MIN_SHARE_OF_CLASS_CAPTIONS = 0.05       # a part word is used for a class only if this share of its training captions has it
SIZE_WORDS = (["a small break", "a small fracture"], ["a break", "a fracture"], ["a large break", "a wide fracture"])
SURFACE_WORDS = (["irregular", "multi-faceted"], ["slightly curved", "uneven"], ["flat", "clean, flat"])   # least flat -> flattest
FRAMES = ("The {obj} has {size} at the {part}, with {a_surface} fracture surface.",
          "The {obj}'s {part} shows {size} with {a_surface} surface.",
          "{Size} at the {part} of the {obj} exposes {a_surface} fracture surface.",
          "The {obj} is broken at the {part}: {size} with {a_surface} surface.",
          "The {part} of the {obj} has {size}, leaving {a_surface} fracture surface.",
          "The {obj} broke at the {part}, leaving {size} with {a_surface} surface.",
          "{Size} runs through the {part} of the {obj}, with {a_surface} fracture surface.",
          "The {obj} shows {size} at its {part}; the exposed surface is {surface}.")


def words_of(caption: str) -> list[str]:
    return re.findall(r"[a-z]+", caption.lower())


def vocabulary_from_training_captions(captions_by_class: dict[str, list[str]]) -> dict:
    """-> per class: the noun for the object and, per band, the part words its captions use with their counts."""
    vocabulary = {}
    for name, captions in captions_by_class.items():
        counts = Counter(word for caption in captions for word in set(words_of(caption)))
        tokens = [t.lower() for t in re.findall(r"[A-Z][a-z]+", name)]
        noun = [t for t in tokens if counts[t] >= 0.15 * len(captions)] or tokens
        parts = {band: {w: counts[w] for w in PART_WORDS[band] if counts[w] >= MIN_SHARE_OF_CLASS_CAPTIONS * len(captions)}
                 for band in BANDS}
        vocabulary[name] = {"noun": " ".join(noun), "parts": parts}
    return vocabulary


def first_part_word(caption: str) -> str:
    """The first word of the caption that names a part, or ''."""
    known = {w for group in PART_WORDS.values() for w in group}
    return next((w for w in words_of(caption) if w in known), "")


def slot_numbers(points: np.ndarray, probability: np.ndarray, guess: np.ndarray) -> dict[str, np.ndarray]:
    """What the size and surface slots are read from. points [pieces, n, 6], probability [pieces, n], guess [pieces, 4]."""
    weight = probability[..., None] / (probability.sum(axis=1)[:, None, None] + 1e-6)
    return {"height": guess[:, 3], "covered": (probability > 0.5).mean(axis=1),
            "flatness": np.linalg.norm((weight * points[..., 3:6]).sum(axis=1), axis=1)}


def third(value: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """0, 1 or 2: below the first cut, between, above the second."""
    return (value > cuts[..., 0]).astype(int) + (value > cuts[..., 1]).astype(int)


def cuts_from_training(numbers: dict[str, np.ndarray], predicted_class: np.ndarray, n_classes: int) -> dict:
    """Tercile cuts on the training pieces: of the height within each predicted class, of size and flatness over all."""
    terciles = lambda v: np.quantile(v, [1 / 3, 2 / 3]) if len(v) else np.array([0.4, 0.6])   # noqa: E731
    of_class = [numbers["height"][predicted_class == c] for c in range(n_classes)]
    return {"height": np.stack([terciles(v) for v in of_class]),
            "height_median": np.array([np.median(v) if len(v) else 0.5 for v in of_class]),
            "covered": terciles(numbers["covered"]), "flatness": terciles(numbers["flatness"])}


def compose(class_names: list[str], vocabulary: dict, predicted_class: np.ndarray, numbers: dict, cuts: dict,
            part_word_from_labels: list[str] | None = None, seed: int = 0,
            every_piece_claims: bool = False) -> tuple[list[str], list[tuple]]:
    """One sentence per piece and its content (class, part, size third, surface third).
    part_word_from_labels: the classifier's part word per piece; None fills the part from the break height.
    every_piece_claims: no middle band. The height is cut at the class median into upper / lower, and only part words
    that the upper / lower measure reads are used, so that every sentence says upper or lower."""
    rng = np.random.default_rng(seed)
    band = third(numbers["height"], cuts["height"][predicted_class])
    if every_piece_claims:
        band = np.where(numbers["height"] > cuts["height_median"][predicted_class], 2, 0)
    size, surface = third(numbers["covered"], cuts["covered"]), third(numbers["flatness"], cuts["flatness"])
    sentences, content = [], []
    for i, c in enumerate(predicted_class):
        entry = vocabulary[class_names[c]]
        if part_word_from_labels is not None:
            part = part_word_from_labels[i]
        else:
            options = entry["parts"][BANDS[band[i]]]
            if every_piece_claims:
                options = {w: n for w, n in options.items() if w in COUNTED_AS_A_HEIGHT_CLAIM}
            part = (rng.choice(list(options), p=np.array(list(options.values())) / sum(options.values())) if options
                    else FALLBACK_PART[BANDS[band[i]]])
        size_words, surface_words = rng.choice(SIZE_WORDS[size[i]]), rng.choice(SURFACE_WORDS[surface[i]])
        article = "an " if surface_words[0] in "aeiou" else "a "
        sentence = FRAMES[rng.integers(len(FRAMES))].format(
            obj=entry["noun"], part=part, size=size_words, Size=size_words[0].upper() + size_words[1:],
            surface=surface_words, a_surface=article + surface_words)
        sentences.append(sentence)
        content.append((class_names[c], str(part), int(size[i]), int(surface[i])))
    return sentences, content
