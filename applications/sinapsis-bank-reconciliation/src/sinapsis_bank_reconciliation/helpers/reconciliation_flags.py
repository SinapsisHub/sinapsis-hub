"""Reconciliation flag vocabulary and the shared verdict -> flag resolution.

These live in the helpers package (not the template module) so other code — e.g. a
webapp driving the agent — can import the flag values and resolver WITHOUT importing
``sinapsis_bank_reconciliation.templates``. Importing the templates package triggers
template auto-discovery while it is still initializing, which leaves it partially
initialized (no ``__all__``) and makes the framework skip it — so its templates
(``BankReconciliation``, ``ReconciliationSummaryTable``) fail to register.
"""

from sinapsis_bank_reconciliation.helpers.reference_identity import VERDICT_APPROVE, VERDICT_REJECT

# Values written to the output ``reconciled`` column.
RECONCILED_YES = "Y"
RECONCILED_NO = "N"

# Reconciliation flag values written to the output ``flag`` column.
FLAG_RECONCILED = "RECONCILED"
# Amounts agreed only within the (non-zero) ``amount_tolerance`` band — reconciled
# (``Y``), but flagged so a reviewer can see it was not an exact-to-the-cent match.
FLAG_RECONCILED_WITH_TOLERANCE = "RECONCILED_WITH_TOLERANCE"
FLAG_AMOUNT_MISMATCH = "AMOUNT_MISMATCH"
FLAG_NO_ERP_MATCH = "NO_ERP_MATCH"
FLAG_NO_BANK_MATCH = "NO_BANK_MATCH"
# Reference match was below the confidence threshold but the amounts agree — not
# reconciled (``N``); a human should validate before approving.
FLAG_REVIEW_NEEDED = "REVIEW_NEEDED"
# A fuzzy case judged the SAME document with agreeing amounts — high confidence,
# but (unlike an exact match) left ``N`` for a human to confirm. The flag is a
# suggestion, not an approval (nothing is reconciled until a human signs off).
FLAG_MATCH_SUGGESTED = "MATCH_SUGGESTED"

# Bank-side flags are mirrored onto the matched ERP rows with this translation.
ERP_FLAG_TRANSLATION = {FLAG_NO_ERP_MATCH: FLAG_NO_BANK_MATCH}


def resolve_identity_flag(verdict: str, amounts_agree: bool) -> str:
    """Resolve a fuzzy case's final flag from an identity verdict + the amount fact.

    The single source of truth shared by the deterministic pre-filter in
    ``BankReconciliation`` and the downstream LLM-adjudication stage (both emit the
    same ``approve``/``reject``/``needs_human`` verdict vocabulary)::

        approve + agree    -> MATCH_SUGGESTED  (same doc, amounts agree; confirm)
        approve + disagree -> AMOUNT_MISMATCH  (same doc, amount discrepancy)
        reject  + agree    -> REVIEW_NEEDED    (refs differ but amounts agree)
        reject  + disagree -> NO_ERP_MATCH     (fuzzy candidate was a false match)
        needs_human / any  -> REVIEW_NEEDED
    """
    if verdict == VERDICT_APPROVE:
        return FLAG_MATCH_SUGGESTED if amounts_agree else FLAG_AMOUNT_MISMATCH
    if verdict == VERDICT_REJECT:
        return FLAG_REVIEW_NEEDED if amounts_agree else FLAG_NO_ERP_MATCH
    return FLAG_REVIEW_NEEDED
