from __future__ import annotations

from typing import Optional, Dict, Any
import pandas as pd


SELLER_VRF_MAP = {
    # any_vrf granular verification types
    "document": "doc",
    "documents": "doc",
    "passport": "pass",
    "drive": "drive",
}


def normalize_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    # lowercase, strip
    return text.strip().lower()


def make_aux_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build auxiliary categorical features from seller verification signals.

    - title_type: e.g. "опт" or "опт розница"
    - business_vrf: bool-like (business vs none)
    - any_vrf: normalized to small set of categories
    - logical_category_id: as categorical string
    """
    out = pd.DataFrame(index=df.index)

    # title_type
    out["title_type"] = df.get("title_type", "").fillna("").astype(str).str.lower().str.strip()

    # business_vrf
    out["business_vrf"] = df.get("business_vrf").fillna("").astype(str).str.lower().str.strip()
    out["business_vrf"] = out["business_vrf"].apply(lambda x: "business" if x == "business" else "none")

    # any_vrf
    any_vrf = df.get("any_vrf").fillna("").astype(str).str.lower().str.strip()
    out["any_vrf"] = any_vrf.map(lambda x: SELLER_VRF_MAP.get(x, "none"))

    # logical_category_id
    out["logical_category_id"] = df.get("logical_category_id").astype("Int64").astype(str)

    return out


def build_model_input(df: pd.DataFrame) -> Dict[str, Any]:
    return {
        "text": df["title"].fillna("").astype(str).map(normalize_text).tolist(),
        "aux": make_aux_features(df),
    }
