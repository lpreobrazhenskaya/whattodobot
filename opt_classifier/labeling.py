from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Literal
import numpy as np
import pandas as pd

# Unified label space
# - not_opt
# - opt
# - opt_price
# - opt_ostatki
UnifiedLabel = Literal["not_opt", "opt", "opt_price", "opt_ostatki"]


@dataclass
class LabelStats:
    counts: dict


def build_unified_label(row: pd.Series) -> Optional[UnifiedLabel]:
    """Build unified label using hierarchy and business rules.

    Priority: opt > opt_price > opt_ostatki > not_opt
    - If flg_opt == 1 -> opt
    - Else if flg_opt == 0 and flg_opt_price == 1 -> opt_price
    - Else if flg_opt == 0 and flg_opt_ostatki == 1 -> opt_ostatki
    - Else if flg_opt == 0 -> not_opt
    - Else -> None (unknown)
    """
    flg_opt = row.get("flg_opt")
    flg_opt_price = row.get("flg_opt_price")
    flg_opt_ostatki = row.get("flg_opt_ostatki")

    # Normalize NaNs
    def norm(x):
        if pd.isna(x):
            return None
        try:
            xi = int(x)
            if xi not in (0, 1):
                return None
            return xi
        except Exception:
            return None

    flg_opt = norm(flg_opt)
    flg_opt_price = norm(flg_opt_price)
    flg_opt_ostatki = norm(flg_opt_ostatki)

    if flg_opt == 1:
        return "opt"
    if flg_opt == 0:
        if flg_opt_price == 1:
            return "opt_price"
        if flg_opt_ostatki == 1:
            return "opt_ostatki"
        return "not_opt"
    # Unknown
    return None


def add_unified_label(df: pd.DataFrame) -> pd.DataFrame:
    labels = df.apply(build_unified_label, axis=1)
    df = df.copy()
    df["label"] = labels
    return df


def compute_label_stats(df: pd.DataFrame) -> LabelStats:
    counts = df["label"].value_counts(dropna=True).to_dict()
    return LabelStats(counts=counts)
