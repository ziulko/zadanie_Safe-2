import json
import numpy as np
import pandas as pd

PUBLIC_PATH = "synthetic_dataset_public.csv"
INTERNAL_PATH = "synthetic_dataset_internal_labeled.csv"

public_df = pd.read_csv(PUBLIC_PATH)
internal_df = pd.read_csv(INTERNAL_PATH)

df = internal_df[internal_df["Type"] != 0].copy()

required = [
    "req_count",
    "error_rate",
    "stability_index",
    "cache_hit_ratio",
    "timeout_rate",
    "fragmentation_score",
    "normalized_throughput",
    "queue_depth",
]

for c in required:
    df[c] = pd.to_numeric(df[c], errors="coerce")

for c in required:
    if df[c].isna().any():
        df[c] = df.groupby("family_name")[c].transform(lambda s: s.fillna(s.median()))
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())

df["row_component"] = (
    np.log1p(df["req_count"].clip(lower=0))
    * (1 - df["error_rate"].clip(0, 1))
    * df["stability_index"].clip(0, 1)
    + 0.35 * df["cache_hit_ratio"].clip(0, 1)
    - 0.25 * df["timeout_rate"].clip(0, 1)
    - 0.15 * df["fragmentation_score"].clip(0, 1)
)

summary = (
    df.groupby("family_name")
    .agg(
        family_score=("row_component", "median"),
        mean_normalized_throughput=("normalized_throughput", "mean"),
        mean_queue_depth=("queue_depth", "mean"),
        family_count=("sample_id", "count"),
    )
    .reset_index()
)

summary["family_score"] = (
    summary["family_score"]
    + 0.1 * summary["mean_normalized_throughput"]
    - 0.05 * summary["mean_queue_depth"]
)

lo = summary["family_score"].min()
hi = summary["family_score"].max()
summary["family_score_norm"] = 0.0 if hi == lo else (summary["family_score"] - lo) / (hi - lo)

summary = summary.sort_values(["family_score_norm", "family_name"], ascending=[False, True]).reset_index(drop=True)

answer = {
    "top3": summary.head(3)["family_name"].tolist(),
    "n_families": int(summary["family_name"].nunique()),
    "family_counts": (
        summary.sort_values("family_name")[["family_name", "family_count"]]
        .set_index("family_name")["family_count"]
        .astype(int)
        .to_dict()
    ),
}

print(json.dumps(answer, ensure_ascii=False))
