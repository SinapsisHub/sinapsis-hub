"""Deterministic reference-identity classification for bank reconciliation.

These pure helpers decide whether two references denote the SAME document by
normalizing away cosmetic drift (whitespace, separators, casing, leading zeros)
and comparing the result. They let the reconciliation stage settle the clear-cut
fuzzy cases in code, reserving an LLM adjudicator for the genuinely ambiguous
drift (e.g. an alphabetic typo) it cannot decide deterministically.

Precision-first: only the unambiguous cases are settled (APPROVE / REJECT);
anything else returns NEEDS_HUMAN so a downstream judge decides. A wrong REJECT
merely sends a real match to a human (safe); a wrong APPROVE could auto-accept a
false match, so APPROVE only fires on exact normalized equality.
"""

import re

# Identity verdicts — the same vocabulary the LLM adjudicator emits.
VERDICT_APPROVE = "approve"  # same document; only cosmetic drift
VERDICT_REJECT = "reject"  # different document; a numeric value/character change
VERDICT_NEEDS_HUMAN = "needs_human"  # cannot decide deterministically -> defer

# Insignificant separators between segments (per the reconciliation policy:
# whitespace, hyphen, slash, dot, underscore).
_SEPARATORS = re.compile(r"[\s\-/._]+")
_NUMERIC_RUN = re.compile(r"\d+")
# Maximal numeric or non-numeric runs, for segment-by-segment comparison.
_RUNS = re.compile(r"\d+|\D+")


def normalize_reference(ref: object) -> str:
    """Collapse cosmetic drift so equal identifiers compare equal.

    Lowercases, removes separators/whitespace, and reduces every numeric run to
    its integer value (dropping leading zeros): ``"RVW 000123" -> "rvw123"``.

    Note: separators are removed entirely (required so ``"RVW 000123"`` matches
    ``"RVW123"``). References are assumed to use a consistent scheme; two refs
    that differ only in where a separator splits a digit run are treated as
    identical, consistent with the "separators are insignificant" policy.
    """
    collapsed = _SEPARATORS.sub("", str(ref)).lower()
    return _NUMERIC_RUN.sub(lambda m: str(int(m.group())), collapsed)


def classify_identity(bank_ref: object, erp_ref: object) -> str:
    """Decide whether two references denote the same document.

    Returns one of :data:`VERDICT_APPROVE`, :data:`VERDICT_REJECT`,
    :data:`VERDICT_NEEDS_HUMAN`:

    - APPROVE: identical after normalization (cosmetic drift only).
    - REJECT: a different identifier the rules can settle deterministically — either a
      numeric segment differs in value while the skeleton matches (substitution,
      transposition, off-by-one, added/removed non-zero digits), OR the token structure
      differs because a LETTER was inserted/removed (e.g. "INV1A89" vs "INV189"); a
      letter is part of the code, unlike a separator or a leading zero.
    - NEEDS_HUMAN: a same-structure ALPHABETIC substitution (a letter changed in place,
      e.g. "ACME" vs "ACNE") or a rare structural slot mismatch — genuinely ambiguous (a
      typo of the same code vs a different document), deferred to the LLM judge.
    """
    a = normalize_reference(bank_ref)
    b = normalize_reference(erp_ref)
    if a == b:
        return VERDICT_APPROVE

    tokens_a = _RUNS.findall(a)
    tokens_b = _RUNS.findall(b)
    # A token-count mismatch after normalization means a non-separator character was
    # inserted/removed. Numeric runs are maximal (never adjacent), so the count can only
    # change by altering the ALPHABETIC skeleton — an inserted/removed letter, e.g.
    # "INV1A89" vs "INV189" or "INV191A" vs "INV191". A letter is part of the identifier
    # (unlike a separator or a leading zero), so the documents differ -> reject.
    if len(tokens_a) != len(tokens_b):
        return VERDICT_REJECT

    numeric_value_differs = False
    for ta, tb in zip(tokens_a, tokens_b):
        ta_is_num, tb_is_num = ta.isdigit(), tb.isdigit()
        if ta_is_num != tb_is_num:
            return VERDICT_NEEDS_HUMAN  # alpha vs numeric in the same slot
        if ta_is_num:
            if ta != tb:  # leading zeros already stripped -> compares by value
                numeric_value_differs = True
        elif ta != tb:
            return VERDICT_NEEDS_HUMAN  # an alphabetic segment changed -> ambiguous

    # a != b held above, so a differing numeric segment must exist here.
    return VERDICT_REJECT if numeric_value_differs else VERDICT_NEEDS_HUMAN
