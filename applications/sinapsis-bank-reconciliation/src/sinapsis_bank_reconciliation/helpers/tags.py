from enum import Enum


class Tags(Enum):
    """Enumeration of tags used for categorizing bank-reconciliation templates.

    Attributes:
        BANK_RECONCILIATION (str): Represents the bank-reconciliation use case.
        RECONCILIATION (str): Represents reconciliation of two tabular sources.
        TABULAR (str): Represents tabular/DataFrame processing.
        MATCHING (str): Represents reference-matching logic.
        ADJUDICATION (str): Represents LLM adjudication of ambiguous fuzzy cases.
    """

    BANK_RECONCILIATION = "bank_reconciliation"
    RECONCILIATION = "reconciliation"
    TABULAR = "tabular"
    MATCHING = "matching"
    ADJUDICATION = "adjudication"
