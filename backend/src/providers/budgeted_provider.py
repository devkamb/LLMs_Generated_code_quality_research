from typing import List, Dict, Any
from src.credits.budget import Budget, BudgetTracker

class BudgetedProvider:
    """
    Wraps any provider that exposes a `generate(messages: list[dict]) -> str`
    and applies a BudgetTracker guard.
    """
    def __init__(self, inner_provider: Any, budget: Budget):
        self.inner = inner_provider
        self._budget = BudgetTracker(budget)

    def generate(self, messages: List[Dict[str, str]]) -> str:
        # If you can estimate cost before call, pass it to can_spend().
        if not self._budget.can_spend():
            raise RuntimeError("Budget exhausted: max calls or cost reached.")
        out = self.inner.generate(messages)
        # If you can compute actual cost after call, pass it here.
        self._budget.record(cost_usd=0.0)
        return out

    # Optional passthroughs if your code expects other attrs:
    def __getattr__(self, name: str):
        return getattr(self.inner, name)
