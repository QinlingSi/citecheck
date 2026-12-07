"""Build claim-checking examples: choose claims and perturb them into unsupported ones."""

import re
from collections.abc import Mapping

import numpy as np

SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

DRUG_CLASSES = {
    "glp1": ["semaglutide", "liraglutide", "dulaglutide", "exenatide", "tirzepatide"],
    "sglt2": ["empagliflozin", "dapagliflozin", "canagliflozin", "ertugliflozin"],
    "dpp4": ["sitagliptin", "linagliptin"],
    "sulfonylurea": ["gliclazide", "glimepiride"],
    "biguanide": ["metformin"],
    "tzd": ["pioglitazone"],
}
DRUG_CLASS = {d: c for c, ds in DRUG_CLASSES.items() for d in ds}
DRUGS = list(DRUG_CLASS)
DRUG_RE = re.compile(r"\b(" + "|".join(DRUGS) + r")\b", re.IGNORECASE)

FLIP = {
    "increased": "decreased", "decreased": "increased",
    "increase": "decrease", "decrease": "increase",
    "increases": "decreases", "decreases": "increases",
    "reduced": "increased", "reduces": "increases", "reduce": "increase",
    "higher": "lower", "lower": "higher",
    "greater": "smaller", "smaller": "greater",
    "improved": "worsened", "improves": "worsens", "improve": "worsen",
    "better": "worse", "worse": "better",
    "superior": "inferior", "inferior": "superior",
}
FLIP_RE = re.compile(r"\b(" + "|".join(FLIP) + r")\b", re.IGNORECASE)
NEG_RE = re.compile(r"\b(not|no|without|neither|nor|cannot)\b|n't\b", re.IGNORECASE)
EVAL_RE = re.compile(
    r"\b(benefit\w*|protective|protect\w*|favou?rable|promising|safe|safety|"
    r"effective\w*|efficacy|suggesting|supporting)\b",
    re.IGNORECASE,
)

NUM_RE = re.compile(r"(?<![\w.\-])(\d+(?:\.\d+)?)(?![\w.\-]|\.\d)")
AGE_RE = re.compile(r"\bage[ds]?\s*[≥≤<>=]*\s*$", re.IGNORECASE)


def split_sentences(text: str) -> list[str]:
    """Split text at whitespace after . ! or ? that precedes a capital letter."""
    return [s.strip() for s in SENT_RE.split(text) if s.strip()]


def pick_claim(sentences: list[str], min_words: int = 8, max_words: int = 60) -> str | None:
    """Return the first sentence with between min_words and max_words words."""
    for s in sentences:
        if min_words <= len(s.split()) <= max_words:
            return s
    return None


def _match_case(original: str, new: str) -> str:
    return new.capitalize() if original[0].isupper() else new


def swap_drug(claim: str, rng: np.random.Generator,
              freq: Mapping[str, int] | None = None) -> str | None:
    """Replace the first drug in a claim with another, preferably from the same class.

    Every occurrence of that drug is replaced, and the new drug is never one already
    in the claim. With ``freq``, candidates are drawn in proportion to frequency + 1,
    so rarely studied drugs are not over-represented. Returns None if no drug is found.
    """
    m = DRUG_RE.search(claim)
    if m is None:
        return None
    old = m.group(0).lower()
    found = {d.lower() for d in DRUG_RE.findall(claim)}
    same = [d for d in DRUG_CLASSES[DRUG_CLASS[old]] if d not in found]
    options = same or [d for d in DRUGS if d not in found]
    freq = freq or {}
    weights = np.array([freq.get(d, 0) + 1 for d in options], dtype=float)
    new = str(rng.choice(options, p=weights / weights.sum()))
    return re.sub(rf"\b{old}\b", lambda mm: _match_case(mm.group(0), new), claim,
                  flags=re.IGNORECASE)


def flip_direction(claim: str) -> str | None:
    """Reverse the first direction word (higher -> lower, improved -> worsened, ...).

    Claims with a negation or an evaluative word are skipped, since flipping them
    gives an unclear label or a self-contradictory sentence. The article before the
    flipped word is corrected ("an increase" -> "a decrease").
    """
    if NEG_RE.search(claim) or EVAL_RE.search(claim):
        return None
    m = FLIP_RE.search(claim)
    if m is None:
        return None
    word = m.group(0)
    new = _match_case(word, FLIP[word.lower()])
    before = claim[:m.start()]
    if re.search(r"\ban $", before) and new[0].lower() not in "aeiou":
        before = before[:-3] + "a "
    elif re.search(r"\ba $", before) and new[0].lower() in "aeiou":
        before = before[:-2] + "an "
    return before + new + claim[m.end():]


def change_number(claim: str, rng: np.random.Generator) -> str | None:
    """Halve or double the first suitable number, keeping its decimal places.

    Numbers inside names (GLP-1, SGLT2), the 2 in "type 2", years, ages and zero are
    skipped, and the new number must differ from every number already in the claim.
    """
    existing = set(NUM_RE.findall(claim))
    for m in NUM_RE.finditer(claim):
        text = m.group(1)
        before = claim[:m.start()]
        if (before.lower().endswith("type ") or AGE_RE.search(before)
                or re.fullmatch(r"(19|20)\d\d", text)):
            continue
        value = float(text)
        if value == 0:
            continue
        decimals = len(text.split(".")[1]) if "." in text else 0
        factors = [0.5, 2.0] if rng.random() < 0.5 else [2.0, 0.5]
        for f in factors:
            new = f"{value * f:.{decimals}f}"
            if float(new) != 0 and new not in existing:
                return claim[:m.start()] + new + claim[m.end():]
    return None
