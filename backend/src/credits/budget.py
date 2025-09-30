from dataclasses import dataclass

@dataclass
class Budget:
    max_calls: int | None = None
    max_usd: float | None = None

class BudgetTracker:
    def __init__(self, budget: Budget):
        self.budget = budget
        self.calls = 0
        self.cost_usd = 0.0

    def can_spend(self, next_cost_usd: float = 0.0) -> bool:
        if self.budget.max_calls is not None and self.calls >= self.budget.max_calls:
            return False
        if self.budget.max_usd is not None and (self.cost_usd + next_cost_usd) > self.budget.max_usd:
            return False
        return True

    def record(self, cost_usd: float = 0.0):
        self.calls += 1
        self.cost_usd += cost_usd
