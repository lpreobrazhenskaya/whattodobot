from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .labeling import add_unified_label, compute_label_stats
from .model import OptClassifier, TrainConfig


def load_data(input_path: str) -> pd.DataFrame:
    if input_path.endswith(".parquet"):
        return pd.read_parquet(input_path)
    if input_path.endswith(".csv"):
        return pd.read_csv(input_path)
    if input_path.endswith(".jsonl"):
        return pd.read_json(input_path, lines=True)
    raise ValueError(f"Unsupported input format: {input_path}")


def main():
    parser = argparse.ArgumentParser(description="Train opt classifier")
    parser.add_argument("--input", required=True, help="Path to input CSV/Parquet/JSONL")
    parser.add_argument("--target_dir", default="/workspace/artifacts", help="Artifacts output dir")
    parser.add_argument("--test_size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_features", type=int, default=300000)
    parser.add_argument("--ngram_max", type=int, default=5)
    args = parser.parse_args()

    df = load_data(args.input)
    df = add_unified_label(df)
    df = df[~df["label"].isna()].copy()

    stats = compute_label_stats(df)
    y = df["label"].tolist()

    # Text-first config; auxiliary features have less impact by default
    cfg = TrainConfig(
        text_max_features=args.max_features,
        text_ngram_range=(1, args.ngram_max),
        min_df=3,
        max_df=0.999,
        C=2.0,
        class_weight={
            # upweight rare classes
            "opt": 1.0,
            "not_opt": 3.0,
            "opt_price": 20.0,
            "opt_ostatki": 30.0,
        },
        random_state=args.seed,
    )

    # Stratified split
    train_df, val_df = train_test_split(df, test_size=args.test_size, random_state=args.seed, stratify=y)

    model = OptClassifier(cfg)
    model.fit(train_df, train_df["label"].tolist())
    metrics = model.evaluate(val_df, val_df["label"].tolist())

    os.makedirs(args.target_dir, exist_ok=True)
    joblib.dump(model, os.path.join(args.target_dir, "opt_classifier.joblib"))

    meta = {
        "label_counts": stats.counts,
        "val_macro_f1": metrics["macro_f1"],
        "report": metrics["report"],
        "config": {
            "text_max_features": cfg.text_max_features,
            "text_ngram_range": cfg.text_ngram_range,
            "min_df": cfg.min_df,
            "max_df": cfg.max_df,
            "C": cfg.C,
            "class_weight": cfg.class_weight,
            "random_state": cfg.random_state,
        },
    }
    with open(os.path.join(args.target_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(json.dumps({"val_macro_f1": metrics["macro_f1"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
