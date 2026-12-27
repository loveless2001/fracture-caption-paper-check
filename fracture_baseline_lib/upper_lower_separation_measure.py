"""One measure for 'do the words upper / lower follow the real break height?'.

separation = the chance that a piece called 'upper' is really broken higher than a piece called
'lower', over all such pairs (1 = always, 0.5 = the words say nothing, below 0.5 = the wrong way round).
"""

import re

import numpy as np
from scipy.stats import rankdata

# Words that place a break in the upper or in the lower part of an object. Both lists were fixed before any caption set was scored.
WORDS = {
    "all": ({"rim", "lip", "neck", "mouth", "top", "upper", "opening", "lid", "cap"},
            {"base", "bottom", "foot", "lower", "underside"}),
    "strict": ({"rim", "lip", "neck", "mouth", "opening"}, {"bottom", "foot", "underside"}),
}


def height_claim(caption: str, word_list: str) -> str:
    words = set(re.findall(r"[a-z]+", caption.lower()))
    upper, lower = (bool(words & group) for group in WORDS[word_list])
    return "upper" if upper and not lower else "lower" if lower and not upper else ""


# Every upper word becomes a lower word and the other way round. Fixed before the swapped captions were scored.
SWAP = {"rim": "base", "lip": "base", "neck": "base", "mouth": "base", "opening": "base", "lid": "base", "cap": "base",
        "top": "bottom", "upper": "lower", "base": "rim", "bottom": "top", "foot": "rim", "lower": "upper", "underside": "top"}


def swap_location_words(caption: str) -> str:
    """The same caption with the break moved to the other end of the object ('rim' -> 'base', 'bottom' -> 'top', ...)."""
    def other(match: re.Match) -> str:
        word = match.group(0)
        new = SWAP.get(word.lower(), word)
        return new.capitalize() if word[0].isupper() and new != word else new
    return re.sub(r"[A-Za-z]+", other, caption)


def separation(values: np.ndarray, is_upper: np.ndarray) -> float:
    """Chance that a piece with an 'upper' claim has a higher value than one with a 'lower' claim."""
    n_upper, n_lower = int(is_upper.sum()), int((~is_upper).sum())
    if not n_upper or not n_lower:
        return float("nan")
    return float((rankdata(values)[is_upper].sum() - n_upper * (n_upper + 1) / 2) / (n_upper * n_lower))


def resampled_rows(objects: list, rng, draws: int = 2000) -> list:
    """Row numbers of `draws` resamples that draw whole unbroken objects, with all their pieces.
    Pieces of one object are alike (often the very same break), so resampling single pieces gives intervals that are too narrow."""
    rows_of = {}
    for row, name in enumerate(objects):
        rows_of.setdefault(name, []).append(row)
    groups = [np.array(rows) for rows in rows_of.values()]
    return [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(draws)]


def separation_with_interval(values: np.ndarray, is_upper: np.ndarray, objects: list, rng, draws: int = 2000) -> tuple[float, list]:
    """The separation and its 95% interval from resampling the unbroken objects."""
    boot = np.array([separation(values[pick], is_upper[pick]) for pick in resampled_rows(objects, rng, draws)])
    return round(separation(values, is_upper), 3), np.nanpercentile(boot, [2.5, 97.5]).round(3).tolist()
