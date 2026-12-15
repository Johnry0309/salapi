from dataclasses import dataclass, field
from typing import Dict
from .tracker import DENOMINATION_VALUE, TrackedCurrency


@dataclass
class TransactionState:
    """Maintains verified currency tallies, counterfeit warnings, and change math."""

    counts_by_class: Dict[str, int] = field(default_factory=dict)
    counterfeit_alerts: int = 0
    purchase_amount: float = 0.0

    def set_purchase_amount(self, amount: float) -> None:
        self.purchase_amount = max(0.0, float(amount))

    def reset(self) -> None:
        self.counts_by_class.clear()
        self.counterfeit_alerts = 0

    def ingest_verified_track(self, track: TrackedCurrency) -> str:
        readable_label = track.label.replace("_", " ")
        if not track.is_genuine:
            self.counterfeit_alerts += 1
            return f"Warning: possible counterfeit {readable_label} detected."

        self.counts_by_class[track.label] = self.counts_by_class.get(track.label, 0) + 1
        val = DENOMINATION_VALUE.get(track.label, 0.0)
        return f"Added {val:g} pesos ({readable_label}). Total is {self.total_cash():g} pesos."

    def total_cash(self) -> float:
        return round(
            sum(
                DENOMINATION_VALUE.get(cls_name, 0.0) * cnt
                for cls_name, cnt in self.counts_by_class.items()
            ),
            2,
        )

    def change_due(self) -> float:
        return round(self.total_cash() - self.purchase_amount, 2)

    def summary_prompt(self) -> str:
        total = self.total_cash()
        if self.purchase_amount <= 0:
            return f"Total cash counted: {total:g} pesos."
        diff = self.change_due()
        if diff < 0:
            return (
                f"Total cash: {total:g} pesos. "
                f"Short by {abs(diff):g} pesos for a {self.purchase_amount:g} peso purchase."
            )
        return (
            f"Total cash: {total:g} pesos. "
            f"Purchase: {self.purchase_amount:g} pesos. "
            f"Change due: {diff:g} pesos."
        )