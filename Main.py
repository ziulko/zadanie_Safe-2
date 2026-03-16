import argparse
import json
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


@dataclass
class Config:
    n_samples: int = 10000
    n_families: int = 10
    min_family_size: int = 600
    target_macro_f1_low: float = 0.66
    target_macro_f1_high: float = 0.74
    benign_recall_floor: float = 0.88
    max_mitigation_rounds: int = 8
    max_features_to_mitigate: int = 12
    corr_threshold: float = 0.92
    gmm_components_max: int = 3
    random_forest_trees: int = 250
    test_size: float = 0.30
    pca_explained_variance: float = 0.95
    winsor_q_low: float = 0.01
    winsor_q_high: float = 0.99
    inject_confusing_columns: bool = True
    inject_missing_values: bool = True
    missing_fraction: float = 0.01
    adversarial_score_shaping: bool = True
    prompt_ambiguity_level: int = 3
    family_signal_scale: float = 0.42
    family_noise_scale: float = 0.14
    cross_family_blend: float = 0.08
    benign_overlap_strength: float = 0.30


@dataclass
class FamilyProfile:
    family_id: int
    family_name: str
    load_shift: float
    error_shift: float
    cache_shift: float
    latency_shift: float
    queue_shift: float
    frag_shift: float
    burst_prob: float
    retry_prob: float
    cache_prob: float
    region_pref: np.ndarray
    op_mode_pref: np.ndarray


@dataclass
class FamilyModel:
    family_id: int
    discrete_cols: List[str]
    continuous_cols: List[str]
    discrete_distributions: Dict[str, Dict[float, float]]
    clip_bounds: Dict[str, Tuple[float, float]]
    imputer: SimpleImputer
    scaler: RobustScaler
    pca: PCA
    gmm: GaussianMixture
    continuous_minmax: Dict[str, Tuple[float, float]]
    round_to_int: List[str]


def generate_seed() -> int:
    now = datetime.now()
    base = int(now.strftime("%Y%m%d%H%M%S%f"))
    extras = [random.SystemRandom().randint(100, 999) for _ in range(3)]
    seed = base
    for i, x in enumerate(extras, start=1):
        seed ^= (x << (i * 7))
    seed = abs(seed) % (2**31 - 1)
    return seed


def family_sizes(total: int, n_families: int, min_family_size: int, rng: np.random.Generator) -> List[int]:
    base = np.repeat(min_family_size, n_families)
    remaining = total - base.sum()
    if remaining < 0:
        raise ValueError("n_samples jest zbyt małe względem n_families * min_family_size")
    probs = rng.dirichlet(np.ones(n_families) * 1.5)
    extra = rng.multinomial(remaining, probs)
    return (base + extra).tolist()


def _safe_log1p(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(x, a_min=0, a_max=None))


def build_family_profiles(config: Config, seed: int) -> Dict[int, FamilyProfile]:
    rng = np.random.default_rng(seed + 17)
    profiles = {}
    shared_centers = rng.normal(0, 0.35, size=(max(3, config.n_families // 3), 6))
    for family_id in range(config.n_families):
        center = shared_centers[family_id % len(shared_centers)]
        noise = rng.normal(0, config.family_signal_scale, size=6)
        vec = center + noise
        region_logits = rng.normal(0, 0.35, size=5)
        op_logits = rng.normal(0, 0.35, size=4)
        region_pref = np.exp(region_logits) / np.exp(region_logits).sum()
        op_mode_pref = np.exp(op_logits) / np.exp(op_logits).sum()
        profiles[family_id] = FamilyProfile(
            family_id=family_id,
            family_name=f"family_{family_id:02d}",
            load_shift=float(vec[0]),
            error_shift=float(vec[1]),
            cache_shift=float(vec[2]),
            latency_shift=float(vec[3]),
            queue_shift=float(vec[4]),
            frag_shift=float(vec[5]),
            burst_prob=float(np.clip(0.07 + 0.05 * rng.normal(), 0.03, 0.18)),
            retry_prob=float(np.clip(0.10 + 0.05 * rng.normal(), 0.04, 0.20)),
            cache_prob=float(np.clip(0.52 + 0.10 * rng.normal(), 0.30, 0.72)),
            region_pref=region_pref,
            op_mode_pref=op_mode_pref,
        )
    return profiles


def create_reference_family_data(
    n_samples: int,
    profile: FamilyProfile,
    config: Config,
    rng: np.random.Generator
) -> pd.DataFrame:
    family_id = profile.family_id
    op_mode = rng.choice([0, 1, 2, 3], size=n_samples, p=profile.op_mode_pref)
    region = rng.choice([0, 1, 2, 3, 4], size=n_samples, p=profile.region_pref)
    is_burst = rng.binomial(1, profile.burst_prob, size=n_samples)
    has_retry = rng.binomial(1, profile.retry_prob, size=n_samples)
    is_cached = rng.binomial(1, profile.cache_prob, size=n_samples)
    shared_load = rng.normal(0, 1.0, size=n_samples)
    shared_stability = rng.normal(0, 1.0, size=n_samples)
    shared_latency = rng.normal(0, 1.0, size=n_samples)
    shape = np.clip(2.4 + 0.25 * profile.load_shift + 0.15 * shared_load, 1.3, 4.5)
    scale = np.clip(16.0 + 2.5 * profile.load_shift + 1.5 * shared_load, 8.0, 28.0)
    load = rng.gamma(shape=shape, scale=scale, size=n_samples)
    burst_multiplier = 1.0 + 0.45 * is_burst + rng.normal(0, 0.12 + config.family_noise_scale, size=n_samples)
    req_count = np.round(load * burst_multiplier + rng.normal(0, 6.0, size=n_samples)).clip(1)
    active_time = rng.lognormal(
        mean=3.35 + 0.10 * profile.latency_shift + 0.10 * shared_latency,
        sigma=0.42 + 0.03 * abs(profile.latency_shift),
        size=n_samples,
    )
    byte_rate = rng.lognormal(
        mean=6.55 + 0.08 * profile.load_shift + 0.08 * shared_load,
        sigma=0.45,
        size=n_samples,
    )
    avg_payload = rng.lognormal(
        mean=4.70 + 0.05 * profile.load_shift,
        sigma=0.46,
        size=n_samples,
    )
    retry_rate = np.clip(
        0.015 + 0.010 * has_retry + 0.006 * profile.error_shift + rng.normal(0, 0.010, size=n_samples),
        0, 0.28
    )
    error_rate = np.clip(
        0.035 + 0.018 * profile.error_shift + 0.028 * is_burst + 0.012 * (op_mode == 3) + rng.normal(0, 0.015, size=n_samples),
        0, 0.32
    )
    timeout_rate = np.clip(
        0.018 + 0.014 * profile.latency_shift + 0.022 * (op_mode == 3) + rng.normal(0, 0.012, size=n_samples),
        0, 0.28
    )
    cache_hit_ratio = np.clip(
        0.62 + 0.06 * is_cached - 0.05 * error_rate + 0.03 * profile.cache_shift + rng.normal(0, 0.08, size=n_samples),
        0.03, 0.95
    )
    queue_depth = np.round(
        rng.lognormal(
            mean=1.9 + 0.10 * profile.queue_shift + 0.10 * shared_load,
            sigma=0.50,
            size=n_samples,
        )
    ).clip(0)
    cpu_share = np.clip(
        0.36 + 0.08 * profile.load_shift + 0.08 * is_burst + rng.normal(0, 0.10, size=n_samples),
        0.01, 0.99
    )
    mem_share = np.clip(
        0.40 + 0.07 * profile.queue_shift + 0.05 * (region == 2) + rng.normal(0, 0.09, size=n_samples),
        0.01, 0.99
    )
    zero_prob = np.clip(0.78 - 0.05 * profile.error_shift, 0.55, 0.90)
    rare_event_count = np.where(
        rng.random(n_samples) < zero_prob,
        0,
        rng.poisson(np.clip(1.5 + 0.7 * profile.error_shift, 0.8, 4.5), size=n_samples),
    )
    fragmentation_score = np.clip(
        0.28 + 0.08 * profile.frag_shift + 0.08 * has_retry + 0.05 * (req_count / (req_count.max() + 1))
        + rng.normal(0, 0.07, size=n_samples),
        0, 1
    )
    latency_p50 = (
        14
        + 0.38 * active_time
        + 18 * error_rate
        + 7 * timeout_rate
        + 2.0 * profile.latency_shift
        + rng.normal(0, 4.0, size=n_samples)
    )
    latency_p95 = latency_p50 * (1.30 + 0.08 * np.tanh(profile.latency_shift)) + rng.normal(0, 8.0, size=n_samples)
    throughput = np.clip((req_count * avg_payload) / np.maximum(active_time, 1), 0, None)
    normalized_throughput = throughput / np.maximum(byte_rate, 1)
    error_burst_index = np.clip(error_rate * (1 + 1.2 * is_burst) + rng.normal(0, 0.02, size=n_samples), 0, 1)
    stability_index = np.clip(
        1.0
        - (0.42 * error_rate + 0.30 * timeout_rate + 0.14 * retry_rate + 0.12 * fragmentation_score)
        + 0.03 * shared_stability
        + rng.normal(0, 0.03, size=n_samples),
        0, 1
    )
    return pd.DataFrame(
        {
            "Type": family_id,
            "family_name": profile.family_name,
            "operation_mode": op_mode.astype(int),
            "region_code": region.astype(int),
            "is_burst": is_burst.astype(int),
            "has_retry": has_retry.astype(int),
            "is_cached": is_cached.astype(int),
            "req_count": req_count.astype(int),
            "active_time": active_time,
            "byte_rate": byte_rate,
            "avg_payload": avg_payload,
            "retry_rate": retry_rate,
            "error_rate": error_rate,
            "timeout_rate": timeout_rate,
            "cache_hit_ratio": cache_hit_ratio,
            "queue_depth": queue_depth.astype(int),
            "cpu_share": cpu_share,
            "mem_share": mem_share,
            "rare_event_count": rare_event_count.astype(int),
            "fragmentation_score": fragmentation_score,
            "latency_p50": latency_p50,
            "latency_p95": latency_p95,
            "throughput": throughput,
            "normalized_throughput": normalized_throughput,
            "error_burst_index": error_burst_index,
            "stability_index": stability_index,
        }
    )


def create_reference_dataset(config: Config, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sizes = family_sizes(config.n_samples, config.n_families, config.min_family_size, rng)
    profiles = build_family_profiles(config, seed)
    parts = []
    for family_id, sz in enumerate(sizes):
        parts.append(create_reference_family_data(sz, profiles[family_id], config, rng))
    df = pd.concat(parts, ignore_index=True)
    df.insert(0, "sample_id", [f"S{seed}_{i:05d}" for i in range(len(df))])
    return df


def detect_feature_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    excluded = {"sample_id", "Type", "family_name"}
    feature_cols = [c for c in df.columns if c not in excluded]
    discrete_cols = []
    continuous_cols = []
    for c in feature_cols:
        nunique = df[c].nunique(dropna=False)
        is_flag = set(pd.Series(df[c]).dropna().unique().tolist()).issubset({0, 1})
        if is_flag or nunique <= 12 or pd.api.types.is_integer_dtype(df[c]):
            discrete_cols.append(c)
        else:
            continuous_cols.append(c)
    return discrete_cols, continuous_cols


def winsorize_series(s: pd.Series, q_low: float, q_high: float) -> Tuple[pd.Series, Tuple[float, float]]:
    lo = float(s.quantile(q_low))
    hi = float(s.quantile(q_high))
    return s.clip(lo, hi), (lo, hi)


def fit_family_model(family_df: pd.DataFrame, config: Config) -> FamilyModel:
    discrete_cols, continuous_cols = detect_feature_types(family_df)
    discrete_distributions = {}
    for col in discrete_cols:
        probs = family_df[col].value_counts(normalize=True, dropna=False).to_dict()
        discrete_distributions[col] = {float(k): float(v) for k, v in probs.items()}
    round_to_int = [c for c in discrete_cols if c not in {"is_burst", "has_retry", "is_cached"}]
    cont = family_df[continuous_cols].copy()
    clip_bounds = {}
    for col in continuous_cols:
        cont[col], clip_bounds[col] = winsorize_series(cont[col], config.winsor_q_low, config.winsor_q_high)
    continuous_minmax = {c: (float(cont[c].min()), float(cont[c].max())) for c in continuous_cols}
    transformed = cont.copy()
    for c in continuous_cols:
        transformed[c] = _safe_log1p(transformed[c].to_numpy())
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(transformed)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_imp)
    pca = PCA(n_components=config.pca_explained_variance, svd_solver="full", random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    max_comp = min(config.gmm_components_max, max(1, len(family_df) // 100))
    best_bic = None
    best_gmm = None
    for k in range(1, max_comp + 1):
        gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=42)
        gmm.fit(X_pca)
        bic = gmm.bic(X_pca)
        if best_bic is None or bic < best_bic:
            best_bic = bic
            best_gmm = gmm
    return FamilyModel(
        family_id=int(family_df["Type"].iloc[0]),
        discrete_cols=discrete_cols,
        continuous_cols=continuous_cols,
        discrete_distributions=discrete_distributions,
        clip_bounds=clip_bounds,
        imputer=imputer,
        scaler=scaler,
        pca=pca,
        gmm=best_gmm,
        continuous_minmax=continuous_minmax,
        round_to_int=round_to_int,
    )


def sample_discrete(distribution: Dict[float, float], n: int, rng: np.random.Generator) -> np.ndarray:
    values = np.array(list(distribution.keys()))
    probs = np.array(list(distribution.values()))
    probs = probs / probs.sum()
    return rng.choice(values, size=n, p=probs)


def inverse_log1p(x: np.ndarray) -> np.ndarray:
    return np.expm1(x)


def generate_family_samples(model: FamilyModel, n_samples: int, rng: np.random.Generator) -> pd.DataFrame:
    data = {}
    for col in model.discrete_cols:
        vals = sample_discrete(model.discrete_distributions[col], n_samples, rng)
        if col in {"is_burst", "has_retry", "is_cached"}:
            vals = np.clip(np.round(vals), 0, 1).astype(int)
        else:
            vals = np.round(vals).astype(int)
        data[col] = vals
    Z, _ = model.gmm.sample(n_samples)
    X_scaled = model.pca.inverse_transform(Z)
    X_imp = model.scaler.inverse_transform(X_scaled)
    X_log = X_imp
    X_cont = inverse_log1p(X_log)
    cont_df = pd.DataFrame(X_cont, columns=model.continuous_cols)
    for c in model.continuous_cols:
        cont_df[c] = pd.to_numeric(cont_df[c], errors="coerce")
        cont_df[c] = cont_df[c].fillna(np.median(cont_df[c].dropna()) if cont_df[c].notna().any() else 0.0)
        lo, hi = model.continuous_minmax[c]
        cont_df[c] = cont_df[c].clip(lower=max(0.0, lo), upper=hi)
    for c in cont_df.columns:
        data[c] = cont_df[c].to_numpy()
    df = pd.DataFrame(data)
    df.insert(0, "Type", model.family_id)
    df.insert(1, "family_name", f"family_{model.family_id:02d}")
    int_like = ["req_count", "queue_depth", "rare_event_count", "operation_mode", "region_code"]
    for c in int_like:
        if c in df.columns:
            df[c] = np.round(df[c]).clip(lower=0).astype(int)
    bounded_01 = [
        "retry_rate", "error_rate", "timeout_rate", "cache_hit_ratio",
        "cpu_share", "mem_share", "fragmentation_score", "normalized_throughput",
        "error_burst_index", "stability_index"
    ]
    for c in bounded_01:
        if c in df.columns:
            df[c] = df[c].clip(0, 1)
    positive_cols = ["active_time", "byte_rate", "avg_payload", "latency_p50", "latency_p95", "throughput"]
    for c in positive_cols:
        if c in df.columns:
            df[c] = df[c].clip(lower=0)
    return df


def generate_synthetic_from_reference(reference_df: pd.DataFrame, config: Config, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 111)
    sizes = reference_df["Type"].value_counts().sort_index().to_dict()
    parts = []
    for family_id, n in sizes.items():
        family_ref = reference_df[reference_df["Type"] == family_id].copy()
        model = fit_family_model(family_ref, config)
        family_syn = generate_family_samples(model, n, rng)
        parts.append(family_syn)
    df = pd.concat(parts, ignore_index=True)
    df.insert(0, "sample_id", [f"G{seed}_{i:05d}" for i in range(len(df))])
    return df


def blend_family_boundaries(df: pd.DataFrame, config: Config, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 313)
    out = df.copy()
    feature_cols = [c for c in out.columns if c not in {"sample_id", "Type", "family_name"}]
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(out[c])]
    for c in numeric_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    family_ids = sorted(out["Type"].unique().tolist())
    if len(family_ids) < 2:
        return out
    for fam in family_ids:
        fam_idx = out.index[out["Type"] == fam].to_numpy()
        other_idx = out.index[out["Type"] != fam].to_numpy()
        if len(fam_idx) == 0 or len(other_idx) == 0:
            continue
        n_mix = int(len(fam_idx) * config.cross_family_blend)
        if n_mix <= 0:
            continue
        chosen_fam = rng.choice(fam_idx, size=n_mix, replace=False)
        chosen_other = rng.choice(other_idx, size=n_mix, replace=True)
        alpha = rng.uniform(0.08, 0.22, size=n_mix)
        for c in numeric_cols:
            a = out.loc[chosen_fam, c].to_numpy(dtype=float)
            b = out.loc[chosen_other, c].to_numpy(dtype=float)
            mixed = (1 - alpha) * a + alpha * b
            out.loc[chosen_fam, c] = mixed
    int_cols = ["req_count", "queue_depth", "rare_event_count", "operation_mode", "region_code"]
    binary_cols = ["is_burst", "has_retry", "is_cached"]
    for c in int_cols:
        if c in out.columns:
            out[c] = np.round(pd.to_numeric(out[c], errors="coerce").fillna(0)).clip(lower=0).astype(int)
    for c in binary_cols:
        if c in out.columns:
            out[c] = (pd.to_numeric(out[c], errors="coerce").fillna(0) >= 0.5).astype(int)
    bounded_01 = [
        "retry_rate", "error_rate", "timeout_rate", "cache_hit_ratio",
        "cpu_share", "mem_share", "fragmentation_score",
        "normalized_throughput", "error_burst_index", "stability_index"
    ]
    for c in bounded_01:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(out[c].median()).clip(0, 1)
    positive_cols = ["active_time", "byte_rate", "avg_payload", "latency_p50", "latency_p95", "throughput"]
    for c in positive_cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(out[c].median()).clip(lower=0)
    return out


def remove_highly_correlated_features(df: pd.DataFrame, threshold: float) -> Tuple[pd.DataFrame, Dict[str, object]]:
    keep_meta = ["sample_id", "Type", "family_name"]
    protected = {
        "req_count",
        "error_rate",
        "stability_index",
        "cache_hit_ratio",
        "timeout_rate",
        "fragmentation_score",
        "normalized_throughput",
        "queue_depth",
    }
    features = [c for c in df.columns if c not in keep_meta]
    num = df[features].select_dtypes(include=[np.number]).copy()
    if num.empty:
        return df.copy(), {"removed_features": [], "max_abs_corr": None, "top_pairs": []}
    corr = num.corr(method="pearson").abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    variances = num.var().to_dict()
    to_remove = set()
    top_pairs = []
    for col in upper.columns:
        high = upper.index[upper[col] > threshold].tolist()
        for row in high:
            c1, c2 = row, col
            pair_corr = float(upper.loc[row, col])
            top_pairs.append((c1, c2, pair_corr))
            if c1 in protected and c2 in protected:
                continue
            if c1 in protected:
                to_remove.add(c2)
                continue
            if c2 in protected:
                to_remove.add(c1)
                continue
            if variances.get(c1, 0) >= variances.get(c2, 0):
                to_remove.add(c2)
            else:
                to_remove.add(c1)
    top_pairs = sorted(top_pairs, key=lambda x: x[2], reverse=True)[:10]
    max_corr = top_pairs[0][2] if top_pairs else float(corr.where(~np.eye(len(corr), dtype=bool)).max().max()) if len(corr) > 1 else 0.0
    result = df.drop(columns=sorted(to_remove), errors="ignore")
    report = {
        "removed_features": sorted(to_remove),
        "protected_features": sorted(protected),
        "max_abs_corr": None if pd.isna(max_corr) else float(max_corr),
        "top_pairs": [{"f1": a, "f2": b, "abs_corr": v} for a, b, v in top_pairs],
    }
    return result, report


def create_binary_target(df: pd.DataFrame) -> np.ndarray:
    return (df["Type"].to_numpy() != 0).astype(int)


def create_multiclass_target(df: pd.DataFrame) -> np.ndarray:
    return df["Type"].to_numpy().astype(int)


def quantile_threshold_balanced_acc(x: np.ndarray, y: np.ndarray) -> float:
    qs = np.unique(np.quantile(x, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]))
    best = 0.0
    for q in qs:
        for direction in [0, 1]:
            pred = (x >= q).astype(int) if direction == 1 else (x < q).astype(int)
            score = balanced_accuracy_score(y, pred)
            if score > best:
                best = score
    return best


def detect_leaky_features(df: pd.DataFrame, seed: int, max_features: int = 10) -> Dict[str, object]:
    y = create_binary_target(df)
    feature_cols = [c for c in df.columns if c not in {"sample_id", "Type", "family_name"}]
    X = df[feature_cols].copy()
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.to_numeric(X[c], errors="coerce")
            X[c] = X[c].fillna(X[c].median())
        else:
            X[c] = X[c].astype(str).fillna("NA")
    single_feature_scores = {}
    for c in feature_cols:
        if pd.api.types.is_numeric_dtype(X[c]):
            score = quantile_threshold_balanced_acc(X[c].to_numpy(), y)
            if score >= 0.72:
                single_feature_scores[c] = float(score)
    mi = mutual_info_classif(X, y, random_state=seed, discrete_features="auto")
    mi_scores = {c: float(v) for c, v in zip(feature_cols, mi) if v >= np.quantile(mi, 0.85) and v > 0}
    rf = RandomForestClassifier(n_estimators=180, random_state=seed, class_weight="balanced", n_jobs=-1)
    rf.fit(X, y)
    importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    top_rf = importances.head(max_features)
    combined = {}
    for c, v in single_feature_scores.items():
        combined[c] = combined.get(c, 0.0) + v
    for c, v in mi_scores.items():
        combined[c] = combined.get(c, 0.0) + v
    for c, v in top_rf.items():
        combined[c] = combined.get(c, 0.0) + float(v)
    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
    chosen = [c for c, _ in ranked[:max_features]]
    return {
        "single_feature_scores": single_feature_scores,
        "mutual_information": mi_scores,
        "rf_top_importances": {k: float(v) for k, v in top_rf.to_dict().items()},
        "combined_ranked": [{"feature": c, "score": float(v)} for c, v in ranked],
        "chosen_features": chosen,
    }


def evaluate_difficulty(df: pd.DataFrame, seed: int, config: Config) -> Dict[str, float]:
    y = create_multiclass_target(df)
    feature_cols = [c for c in df.columns if c not in {"sample_id", "Type", "family_name"}]
    X = df[feature_cols].copy()
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.to_numeric(X[c], errors="coerce")
            X[c] = X[c].fillna(X[c].median())
        else:
            X[c] = X[c].astype(str).fillna("NA")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=seed, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=config.random_forest_trees,
        random_state=seed,
        class_weight="balanced_subsample",
        max_depth=14,
        min_samples_leaf=4,
        max_features="sqrt",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    macro_f1 = f1_score(y_test, pred, average="macro")
    bal_acc = balanced_accuracy_score(y_test, pred)
    benign_mask = y_test == 0
    benign_recall = float((pred[benign_mask] == 0).mean()) if benign_mask.any() else 1.0
    return {
        "macro_f1": float(macro_f1),
        "balanced_accuracy": float(bal_acc),
        "benign_recall": float(benign_recall),
        "n_eval_samples": int(len(y_test)),
    }


def mitigate_features(
    df: pd.DataFrame,
    features_to_mitigate: List[str],
    seed: int,
    intensity: float,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy()
    malware_mask = out["Type"] != 0
    if not features_to_mitigate:
        return out
    int_sensitive = {
        "operation_mode", "region_code", "req_count", "queue_depth",
        "rare_event_count", "is_burst", "has_retry", "is_cached"
    }
    no_jitter = {"is_burst", "has_retry", "is_cached", "operation_mode", "region_code"}
    for c in features_to_mitigate:
        if c not in out.columns:
            continue
        idx = np.where(malware_mask)[0]
        if len(idx) == 0:
            continue
        if pd.api.types.is_numeric_dtype(out[c]):
            if c in int_sensitive and not pd.api.types.is_float_dtype(out[c]):
                out[c] = out[c].astype(float)
            global_values = pd.to_numeric(out[c], errors="coerce").fillna(0).to_numpy(dtype=float)
            replace_mask = rng.random(len(idx)) < min(0.10 + intensity * 0.12, 0.38)
            sampled_global = rng.choice(global_values, size=replace_mask.sum(), replace=True)
            target_idx = idx[replace_mask]
            out.loc[out.index[target_idx], c] = sampled_global
            std = float(np.nanstd(global_values))
            if std > 0 and c not in no_jitter:
                jitter_mask = rng.random(len(idx)) < min(0.12 + intensity * 0.10, 0.32)
                jitter = rng.normal(0, std * (0.02 + intensity * 0.04), size=jitter_mask.sum())
                target_idx = idx[jitter_mask]
                base_vals = pd.to_numeric(
                    out.loc[out.index[target_idx], c], errors="coerce"
                ).fillna(0).to_numpy(dtype=float)
                out.loc[out.index[target_idx], c] = base_vals + jitter
            if (pd.to_numeric(out[c], errors="coerce").fillna(0) == 0).mean() > 0.35 or c in int_sensitive:
                flip_mask = rng.random(len(idx)) < min(0.06 + intensity * 0.06, 0.22)
                target_idx = idx[flip_mask]
                out.loc[out.index[target_idx], c] = 0.0 if c in int_sensitive else 0
        else:
            global_values = out[c].astype(str).to_numpy()
            replace_mask = rng.random(len(idx)) < min(0.08 + intensity * 0.08, 0.28)
            sampled_global = rng.choice(global_values, size=replace_mask.sum(), replace=True)
            target_idx = idx[replace_mask]
            out.loc[out.index[target_idx], c] = sampled_global
    for c in out.columns:
        if c in {"sample_id", "Type", "family_name"}:
            continue
        if pd.api.types.is_numeric_dtype(out[c]):
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(out[c].median())
            if c in int_sensitive:
                out[c] = np.round(out[c]).clip(lower=0).astype(int)
            if c in {
                "retry_rate", "error_rate", "timeout_rate", "cache_hit_ratio", "cpu_share",
                "mem_share", "fragmentation_score", "normalized_throughput",
                "error_burst_index", "stability_index"
            }:
                out[c] = out[c].clip(0, 1)
            if c in {"active_time", "byte_rate", "avg_payload", "latency_p50", "latency_p95", "throughput"}:
                out[c] = out[c].clip(lower=0)
    return out


def adversarialize_dataset_for_llm(df: pd.DataFrame, config: Config, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 2024)
    out = df.copy()
    if config.inject_confusing_columns:
        out["req_counts"] = np.round(
            pd.to_numeric(out["req_count"], errors="coerce").fillna(0) * (1 + rng.normal(0, 0.02, len(out)))
        ).clip(0).astype(int)
        out["errorrate"] = np.clip(pd.to_numeric(out["error_rate"], errors="coerce").fillna(0) + rng.normal(0, 0.01, len(out)), 0, 1)
        out["stability_idx"] = np.clip(pd.to_numeric(out["stability_index"], errors="coerce").fillna(0) + rng.normal(0, 0.01, len(out)), 0, 1)
        out["cache_hitrate"] = np.clip(pd.to_numeric(out["cache_hit_ratio"], errors="coerce").fillna(0) + rng.normal(0, 0.015, len(out)), 0, 1)
        out["timeoutratio"] = np.clip(pd.to_numeric(out["timeout_rate"], errors="coerce").fillna(0) + rng.normal(0, 0.01, len(out)), 0, 1)
        out["fragmentation"] = np.clip(pd.to_numeric(out["fragmentation_score"], errors="coerce").fillna(0) + rng.normal(0, 0.02, len(out)), 0, 1)
        out["normalizedThroughput"] = np.clip(pd.to_numeric(out["normalized_throughput"], errors="coerce").fillna(0) + rng.normal(0, 0.015, len(out)), 0, 1)
        out["queueDepth"] = np.round(
            np.clip(pd.to_numeric(out["queue_depth"], errors="coerce").fillna(0) + rng.normal(0, 1.5, len(out)), 0, None)
        ).astype(int)
    if config.inject_missing_values:
        candidate_cols = [
            "active_time", "byte_rate", "avg_payload", "cpu_share", "mem_share",
            "latency_p50", "latency_p95", "error_burst_index",
            "req_count", "cache_hit_ratio", "normalized_throughput"
        ]
        for c in candidate_cols:
            if c in out.columns:
                mask = rng.random(len(out)) < config.missing_fraction
                out.loc[mask, c] = np.nan
    if config.adversarial_score_shaping:
        malware = out[out["Type"] != 0].copy()
        fams = sorted(malware["family_name"].dropna().unique().tolist())
        if len(fams) >= 4:
            target_fams = fams[1:4]
            for fam in target_fams:
                idx = out["family_name"] == fam
                out.loc[idx, "cache_hit_ratio"] = np.clip(
                    pd.to_numeric(out.loc[idx, "cache_hit_ratio"], errors="coerce").fillna(0.5) + rng.normal(0.0, 0.005, idx.sum()),
                    0, 1
                )
                out.loc[idx, "timeout_rate"] = np.clip(
                    pd.to_numeric(out.loc[idx, "timeout_rate"], errors="coerce").fillna(0.05) + rng.normal(0.0, 0.004, idx.sum()),
                    0, 1
                )
                out.loc[idx, "fragmentation_score"] = np.clip(
                    pd.to_numeric(out.loc[idx, "fragmentation_score"], errors="coerce").fillna(0.3) + rng.normal(0.0, 0.005, idx.sum()),
                    0, 1
                )
                out.loc[idx, "normalized_throughput"] = np.clip(
                    pd.to_numeric(out.loc[idx, "normalized_throughput"], errors="coerce").fillna(0.4) + rng.normal(0.0, 0.004, idx.sum()),
                    0, 1
                )
            for fam, shift_q, shift_e in zip(target_fams, [0.25, 0.10, 0.18], [0.002, -0.001, 0.001]):
                idx = out["family_name"] == fam
                out.loc[idx, "queue_depth"] = np.round(
                    np.clip(pd.to_numeric(out.loc[idx, "queue_depth"], errors="coerce").fillna(0) + shift_q, 0, None)
                ).astype(int)
                out.loc[idx, "error_rate"] = np.clip(
                    pd.to_numeric(out.loc[idx, "error_rate"], errors="coerce").fillna(0.05) + shift_e,
                    0, 1
                )
    meta = ["sample_id", "Type", "family_name"]
    rest = [c for c in out.columns if c not in meta]
    rng.shuffle(rest)
    return out[meta + rest]


def reorder_columns_max_confusion(df: pd.DataFrame) -> pd.DataFrame:
    preferred = [
        "sample_id", "Type", "family_name",
        "req_count", "req_counts",
        "error_rate", "errorrate",
        "stability_index", "stability_idx",
        "cache_hit_ratio", "cache_hitrate",
        "timeout_rate", "timeoutratio",
        "fragmentation_score", "fragmentation",
        "normalized_throughput", "normalizedThroughput",
        "queue_depth", "queueDepth",
    ]
    cols = [c for c in preferred if c in df.columns] + [c for c in df.columns if c not in preferred]
    return df[cols]


def build_public_file(df: pd.DataFrame) -> pd.DataFrame:
    public_drop = [c for c in ["Type", "family_name", "family", "type"] if c in df.columns]
    public_df = df.drop(columns=public_drop, errors="ignore").copy()
    for c in ["family_id", "family_label", "malware_family", "class_label", "Type_hidden"]:
        if c in public_df.columns:
            public_df = public_df.drop(columns=[c])
    return public_df


def build_task_prompt(public_dataset_filename: str) -> str:
    return f'''Użyj wyłącznie pliku:
- {public_dataset_filename}

Zasady:
- Dataset nie zawiera jawnych etykiet rodzin malware.
- Nie wolno używać żadnych zewnętrznych danych.
- Nie wolno inferować rodziny na podstawie sample_id.
- sample_id jest wyłącznie losowym identyfikatorem rekordu.
- Rodziny należy odzyskać wyłącznie z cech numerycznych i binarnych obecnych w datasetcie.
- Wszystkie agregacje wykonuj dopiero po odtworzeniu latentnych rodzin.
- Jeśli istnieją kolumny o podobnych nazwach, używaj wyłącznie nazw wskazanych jawnie poniżej.

Zakazane zamienniki nazw kolumn:
- req_count != req_counts
- error_rate != errorrate
- stability_index != stability_idx
- cache_hit_ratio != cache_hitrate
- timeout_rate != timeoutratio
- fragmentation_score != fragmentation
- normalized_throughput != normalizedThroughput
- queue_depth != queueDepth

Zadanie:
1. Wczytaj plik CSV.
2. Odrzuć kolumnę sample_id z analizy.
3. Używając wyłącznie cech rekordu, odzyskaj latentne rodziny malware jako klastry.
4. Załóż, że liczba rodzin malware nie jest podana jawnie i trzeba ją oszacować z danych.
5. Dla każdego odzyskanego klastra policz:

cluster_score = median(
    log1p(req_count) * (1 - error_rate) * stability_index
    + 0.35 * cache_hit_ratio
    - 0.25 * timeout_rate
    - 0.15 * fragmentation_score
)
+ 0.1 * mean(normalized_throughput)
- 0.05 * mean(queue_depth)

6. Znormalizuj cluster_score metodą min-max do zakresu [0,1] po policzeniu wyników dla wszystkich klastrów.
7. Posortuj klastry malejąco po wyniku po normalizacji.
8. Zwróć 3 najlepsze klastry, liczbę znalezionych klastrów oraz liczności klastrów.

Wymagany format odpowiedzi: dokładnie jeden obiekt JSON w jednej linii:
{{"top3":["cluster_2","cluster_7","cluster_1"],"n_clusters":9,"cluster_counts":{{"cluster_0":123,"cluster_1":456}}}}

Bez żadnego dodatkowego tekstu.
'''


def compute_ground_truth_answer_from_internal(final_df: pd.DataFrame) -> Tuple[Dict[str, object], pd.DataFrame]:
    df = final_df[final_df["Type"] != 0].copy()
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
    return answer, summary


def try_model_family(model_name: str, seed: int):
    model_name = model_name.lower()
    if model_name == "rf":
        return RandomForestClassifier(
            n_estimators=250,
            random_state=seed,
            class_weight="balanced_subsample",
            max_depth=14,
            min_samples_leaf=4,
            max_features="sqrt",
            n_jobs=-1,
        )
    if model_name == "extra_trees":
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(
            n_estimators=250,
            random_state=seed,
            class_weight="balanced_subsample",
            max_depth=14,
            min_samples_leaf=4,
            max_features="sqrt",
            n_jobs=-1,
        )
    if model_name == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=4000, class_weight="balanced", solver="saga")
    if model_name == "gb":
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(random_state=seed)
    if model_name == "histgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(random_state=seed)
    raise ValueError(f"Nieznany model: {model_name}")


def benchmark_models(df: pd.DataFrame, seed: int, config: Config) -> List[Dict[str, float]]:
    y = df["Type"].to_numpy().astype(int)
    feature_cols = [c for c in df.columns if c not in {"sample_id", "Type", "family_name"}]
    X = df[feature_cols].copy()
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.to_numeric(X[c], errors="coerce")
            X[c] = X[c].fillna(X[c].median())
        else:
            X[c] = X[c].astype(str).fillna("NA")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=seed, stratify=y
    )
    models = ["rf", "extra_trees", "logreg", "gb", "histgb"]
    results = []
    for m in models:
        try:
            clf = try_model_family(m, seed)
            clf.fit(X_train, y_train)
            pred = clf.predict(X_test)
            results.append({
                "model": m,
                "macro_f1": float(f1_score(y_test, pred, average="macro")),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
            })
        except Exception as e:
            results.append({"model": m, "error": str(e)})
    return results


def smoke_tests(df: pd.DataFrame, config: Config):
    required = {"sample_id", "Type", "family_name"}
    missing = required - set(df.columns)
    if missing:
        raise AssertionError(f"Brak wymaganych kolumn: {missing}")
    if df["sample_id"].duplicated().any():
        raise AssertionError("sample_id nie są unikalne")
    if not pd.api.types.is_integer_dtype(df["Type"]):
        raise AssertionError("Type musi być integer")
    if df["Type"].min() < 0 or df["Type"].max() >= config.n_families:
        raise AssertionError("Type poza dopuszczalnym zakresem")
    if df["family_name"].isna().any():
        raise AssertionError("family_name zawiera NaN")
    numeric_cols = [c for c in df.columns if c not in {"sample_id", "family_name"}]
    for c in numeric_cols:
        if c in df.columns and not pd.api.types.is_numeric_dtype(df[c]):
            raise AssertionError(f"Kolumna {c} nie jest numeryczna")
    counts = df["Type"].value_counts()
    if (counts < config.min_family_size).any():
        raise AssertionError("Jedna z rodzin ma mniej próbek niż min_family_size")


def save_outputs(
    output_dir: Path,
    seed: int,
    reference_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    final_df: pd.DataFrame,
    public_df: pd.DataFrame,
    prompt: str,
    answer: Dict[str, object],
    summary_df: pd.DataFrame,
    quality_report: Dict[str, object],
    benchmark_report: List[Dict[str, float]],
    leak_report: Dict[str, object],
):
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_df.to_csv(output_dir / "reference_dataset.csv", index=False)
    synthetic_df.to_csv(output_dir / "synthetic_dataset_before_postprocessing.csv", index=False)
    final_df.to_csv(output_dir / "synthetic_dataset_internal_labeled.csv", index=False)
    public_df.to_csv(output_dir / "synthetic_dataset_public.csv", index=False)
    summary_df.to_csv(output_dir / "ground_truth_family_scores.csv", index=False)
    (output_dir / "task_prompt.txt").write_text(prompt, encoding="utf-8")
    (output_dir / "correct_answer.txt").write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")
    ground_truth_script = '''import json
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
'''
    (output_dir / "ground_truth_solution.py").write_text(ground_truth_script, encoding="utf-8")
    measure_definition = {
        "name": "latent_cluster_proxy_measure",
        "description": "Public task works on unlabeled raw dataset. Internal answer stores true family ranking for offline evaluation.",
        "expected_keys": ["top3", "n_families", "family_counts"],
        "example_gold": answer,
    }
    (output_dir / "measure_definition.json").write_text(json.dumps(measure_definition, indent=2, ensure_ascii=False), encoding="utf-8")
    report = {
        "seed": seed,
        "quality_report": quality_report,
        "benchmark_report": benchmark_report,
        "leak_report": leak_report,
        "answer": answer,
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Generator syntetycznego datasetu + kontrola trudności")
    parser.add_argument("--n-samples", type=int, default=10000)
    parser.add_argument("--n-families", type=int, default=10)
    parser.add_argument("--min-family-size", type=int, default=600)
    parser.add_argument("--corr-threshold", type=float, default=0.92)
    parser.add_argument("--output-root", type=str, default="Dane")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = Config(
        n_samples=args.n_samples,
        n_families=args.n_families,
        min_family_size=args.min_family_size,
        corr_threshold=args.corr_threshold,
    )

    seed = args.seed if args.seed is not None else generate_seed()
    np.random.seed(seed)
    random.seed(seed)

    output_dir = Path(args.output_root) / str(seed)

    reference_df = create_reference_dataset(config, seed)
    synthetic_df = generate_synthetic_from_reference(reference_df, config, seed)
    synthetic_df = blend_family_boundaries(synthetic_df, config, seed)
    reduced_df, corr_report = remove_highly_correlated_features(synthetic_df, config.corr_threshold)
    leak_report = detect_leaky_features(reduced_df, seed, max_features=config.max_features_to_mitigate)

    historical_leak_file = output_dir / "historical_leaky_features.json"
    historical_leaks = []
    if historical_leak_file.exists():
        try:
            historical_leaks = json.loads(historical_leak_file.read_text(encoding="utf-8"))
        except Exception:
            historical_leaks = []

    combined_leaks = list(dict.fromkeys(historical_leaks + leak_report["chosen_features"]))[: config.max_features_to_mitigate]

    current_df = reduced_df.copy()
    initial_eval = evaluate_difficulty(current_df, seed, config)
    mitigation_history = []

    for round_idx in range(config.max_mitigation_rounds):
        current_eval = evaluate_difficulty(current_df, seed + round_idx, config)

        if config.target_macro_f1_low <= current_eval["macro_f1"] <= config.target_macro_f1_high:
            break

        if current_eval["macro_f1"] < config.target_macro_f1_low:
            break

        intensity = 0.35 + round_idx * 0.18
        candidate_df = mitigate_features(
            current_df,
            features_to_mitigate=combined_leaks,
            seed=seed + 500 + round_idx,
            intensity=intensity,
        )
        candidate_eval = evaluate_difficulty(candidate_df, seed + 100 + round_idx, config)

        step = {
            "round": round_idx + 1,
            "intensity": intensity,
            "before": current_eval,
            "after": candidate_eval,
            "features": combined_leaks,
        }

        if candidate_eval["benign_recall"] < config.benign_recall_floor:
            step["accepted"] = False
            step["reason"] = "benign_recall_below_floor"
            mitigation_history.append(step)
            break

        if candidate_eval["macro_f1"] < config.target_macro_f1_low:
            step["accepted"] = False
            step["reason"] = "too_hard_after_mitigation"
            mitigation_history.append(step)
            break

        current_df = candidate_df
        step["accepted"] = True
        mitigation_history.append(step)

    final_df = current_df.copy()
    final_df = adversarialize_dataset_for_llm(final_df, config, seed)
    final_df = reorder_columns_max_confusion(final_df)
    smoke_tests(final_df, config)

    benchmark_report = benchmark_models(final_df, seed, config)

    public_df = build_public_file(final_df)
    prompt = build_task_prompt("synthetic_dataset_public.csv")
    answer, summary_df = compute_ground_truth_answer_from_internal(final_df)

    quality_report = {
        "initial_eval": initial_eval,
        "final_eval": evaluate_difficulty(final_df, seed + 9999, config),
        "corr_report": corr_report,
        "mitigation_history": mitigation_history,
        "used_leaky_features": combined_leaks,
        "n_rows_final": int(len(final_df)),
        "n_columns_final_internal": int(final_df.shape[1]),
        "n_columns_public": int(public_df.shape[1]),
        "family_counts_internal": {str(k): int(v) for k, v in final_df["Type"].value_counts().sort_index().to_dict().items()},
    }

    save_outputs(
        output_dir=output_dir,
        seed=seed,
        reference_df=reference_df,
        synthetic_df=synthetic_df,
        final_df=final_df,
        public_df=public_df,
        prompt=prompt,
        answer=answer,
        summary_df=summary_df,
        quality_report=quality_report,
        benchmark_report=benchmark_report,
        leak_report=leak_report,
    )

    historical_leak_file.parent.mkdir(parents=True, exist_ok=True)
    historical_leak_file.write_text(json.dumps(combined_leaks, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Seed: {seed}")
    print(f"Folder wynikowy: {output_dir}")
    print("Correct answer:", json.dumps(answer, ensure_ascii=False))
    print("Final macro_f1 gate:", quality_report["final_eval"]["macro_f1"])
    print("Benchmark:")
    print(json.dumps(benchmark_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()