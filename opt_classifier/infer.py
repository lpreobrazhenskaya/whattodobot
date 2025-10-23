from __future__ import annotations

import argparse
import json
import joblib
import pandas as pd

from .features import build_model_input


LABELS = ["opt", "not_opt", "opt_price", "opt_ostatki"]


def main():
    parser = argparse.ArgumentParser(description="Run inference for opt classifier")
    parser.add_argument("--model", required=True, help="Path to joblib model")
    parser.add_argument("--input", required=True, help="Path to CSV/Parquet/JSONL with columns: title, title_type, business_vrf, any_vrf, logical_category_id")
    parser.add_argument("--output", required=False, help="Path to write predictions CSV")
    args = parser.parse_args()

    model = joblib.load(args.model)

    # Load data
    if args.input.endswith(".parquet"):
        df = pd.read_parquet(args.input)
    elif args.input.endswith(".csv"):
        df = pd.read_csv(args.input)
    elif args.input.endswith(".jsonl"):
        df = pd.read_json(args.input, lines=True)
    else:
        raise ValueError("Unsupported input format")

    proba = model.predict_proba(df)
    pred = model.predict(df)

    out = df.copy()
    out["pred_label"] = pred
    for i, cls in enumerate(model.clf.classes_):
        out[f"proba_{cls}"] = proba[:, i]

    if args.output:
        out.to_csv(args.output, index=False)
    else:
        print(out[["pred_label"] + [c for c in out.columns if c.startswith("proba_")]].head().to_string(index=False))


if __name__ == "__main__":
    main()
