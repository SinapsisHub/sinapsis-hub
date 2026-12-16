import importlib
from collections.abc import Callable
from typing import cast

_root_lib_path = "sinapsis_bank_reconciliation.templates"

_template_lookup: dict = {
    "BankReconciliation": f"{_root_lib_path}.bank_reconciliation",
    "AdjudicationCaseBuilder": f"{_root_lib_path}.adjudication_case_builder",
    "AdjudicationResolver": f"{_root_lib_path}.adjudication_resolver",
    "ReconciliationSummaryTable": f"{_root_lib_path}.reconciliation_summary_table",
}


def __getattr__(name: str) -> Callable:
    """Dynamically imports and returns a template callable.

    This function implements module-level attribute access to allow for lazy loading
    of templates defined in the lookup table.

    Args:
        name: The name of the template to retrieve.

    Returns:
        The callable template corresponding to the given name.

    Raises:
        AttributeError: If the template name is not found in the lookup table.
    """
    if name in _template_lookup:
        module = importlib.import_module(_template_lookup[name])
        return cast(Callable, getattr(module, name))
    raise AttributeError(f"template `{name}` not found in {_root_lib_path}")


__all__ = list(_template_lookup.keys())
