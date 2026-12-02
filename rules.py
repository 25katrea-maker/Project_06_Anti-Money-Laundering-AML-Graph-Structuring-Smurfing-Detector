"""AML rule-audit engine built from an abstract rule hierarchy and a factory."""
from abc import ABC, abstractmethod

import pandas as pd


class AuditRule(ABC):
    """One audit rule; subclasses decide which wires it hits."""

    def __init__(self, name: str):
        """Store the rule name."""
        self.name = name

    @abstractmethod
    def apply(self, df: pd.DataFrame) -> pd.Series:
        """Return a boolean Series marking the wires that break the rule."""


class AmountBandRule(AuditRule):
    """Hits amounts inside a band, e.g. just under a reporting threshold."""

    def __init__(self, name: str, low: float, high: float):
        """Store the band limits."""
        super().__init__(name)
        self.low, self.high = low, high

    def apply(self, df):
        """Mark amounts inside the band."""
        return df["amount"].between(self.low, self.high)


class FlagRule(AuditRule):
    """Hits wires already marked by an upstream detector."""

    def __init__(self, name: str, column: str):
        """Store the flag column."""
        super().__init__(name)
        self.column = column

    def apply(self, df):
        """Mark wires whose flag is set."""
        return df[self.column].astype(bool)


class RuleFactory:
    """Creates rules from plain configuration dictionaries."""

    KINDS = {"amount_band": AmountBandRule, "flag": FlagRule}

    @classmethod
    def create(cls, kind: str, **kwargs) -> AuditRule:
        """Build the rule of the requested kind."""
        if kind not in cls.KINDS:
            raise ValueError(f"Unknown rule kind: {kind}")
        return cls.KINDS[kind](**kwargs)


DEFAULT_RULES = [
    {"kind": "amount_band", "name": "NEAR_THRESHOLD", "low": 8000, "high": 9999.99},
    {"kind": "flag", "name": "FAN_OUT_BURST", "column": "fan_out_flag"},
    {"kind": "flag", "name": "FAN_IN_BURST", "column": "fan_in_flag"},
    {"kind": "flag", "name": "CIRCULAR_FLOW", "column": "cycle_flag"},
    {"kind": "flag", "name": "AE_ANOMALY", "column": "ae_flag"},
]


class RuleAuditEngine:
    """Applies all rules and explains why each wire was flagged."""

    def __init__(self, config=DEFAULT_RULES):
        """Create the rules from the configuration."""
        self.rules = [RuleFactory.create(**item) for item in config]

    def audit(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return flagged wires with the rules each one hit."""
        hits = pd.DataFrame({rule.name: rule.apply(df) for rule in self.rules})
        reasons = hits.apply(lambda r: ";".join(r.index[r]), axis=1)
        return (df[["tx_id", "sender_acct", "receiver_acct", "amount", "timestamp"]]
                .assign(rules_hit=hits.sum(axis=1), reasons=reasons)
                .query("rules_hit > 0")
                .sort_values(["rules_hit", "amount"], ascending=False))
