"""Study-stratified Phase 5.5 empirical observation-sensitivity analysis.

Input CSVs are read from their preserved source directories. Processing uses
in-memory tables, bounded feature subsets and chunked integrity preflight. All
resampling units are trajectories/tracks; no frame is treated as an independent
biological replicate. Monte Carlo masks/noise are labelled separately.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "external"
RESULTS = ROOT / "results" / "external_validation"
FIGURES = ROOT / "figures" / "external_validation"
SEED = 41769
BOOT = 10_000
MC = 100

YANG_FILES = {
    "Yang_340kb_control_5s": ("yang_20293143/5s_340kb_Ce_Cp_None.csv", 5.0),
    "Yang_340kb_RAD21_depletion_5s": ("yang_20293143/5s_340kb_Ce_Cp_IAA.csv", 5.0),
    "Yang_340kb_no_enhancer_5s": ("yang_20293143/5s_340kb_Ce_Cp_noE_None.csv", 5.0),
    "Yang_170kb_control_5s": ("yang_20293143/5s_170kb_None.csv", 5.0),
    "Yang_170kb_control_0p5s": ("yang_20293143/0p5s_170kb_None.csv", 0.5),
}
SABATE_FILES = {
    "Sabate_Adjacent_highfreq_9s": ("sabate_16949930/Adjacent_HighFreq_QC.csv", 9.0),
    "Sabate_Adjacent_standard_30s": ("sabate_16949930/Adjacent_QC.csv", 30.0),
}
TUNN_FILE = RAW / "tunnermann_17572944" / "tracks.csv"


def rng_for(label: str) -> np.random.Generator:
    salt = int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:4], "little")
    return np.random.default_rng(np.random.SeedSequence([SEED, salt]))


def ci_mean(values: np.ndarray, label: str, n_boot: int = BOOT) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (math.nan, math.nan)
    if values.size == 1:
        return (float(values[0]), float(values[0]))
    rng = rng_for(label)
    draws = np.empty(n_boot, dtype=float)
    chunk = 500
    for start in range(0, n_boot, chunk):
        n = min(chunk, n_boot - start)
        idx = rng.integers(0, values.size, size=(n, values.size))
        draws[start:start+n] = values[idx].mean(axis=1)
    return (float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)))


def describe(x: pd.Series | np.ndarray) -> dict:
    a = pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(dtype=float)
    a = a[np.isfinite(a)]
    if not a.size:
        return {"n": 0, "mean": np.nan, "sd": np.nan, "median": np.nan, "q05": np.nan, "q25": np.nan, "q75": np.nan, "q95": np.nan}
    return {"n": int(a.size), "mean": float(np.mean(a)), "sd": float(np.std(a, ddof=1)) if a.size > 1 else np.nan,
            "median": float(np.median(a)), "q05": float(np.quantile(a, .05)), "q25": float(np.quantile(a, .25)),
            "q75": float(np.quantile(a, .75)), "q95": float(np.quantile(a, .95))}


def delimiter_for(path: Path) -> str:
    return ";" if "sabate" in str(path).lower() else ","


def read_yang(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def read_sabate(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", low_memory=False)


def euclidean_and_error(df: pd.DataFrame, fields: tuple[str, ...], distance: str, unit_scale: float = 1.0) -> dict:
    coord = df[list(fields)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    dist = pd.to_numeric(df[distance], errors="coerce").to_numpy(dtype=float)
    good = np.isfinite(coord).all(axis=1) & np.isfinite(dist)
    calc = np.linalg.norm(coord[good, 3:] - coord[good, :3], axis=1) * unit_scale
    reported = dist[good] * unit_scale
    err = calc - reported
    return {"coordinate_distance_valid_n": int(good.sum()), "geometry_mae_nm": float(np.mean(np.abs(err))) if good.any() else np.nan,
            "geometry_rmse_nm": float(np.sqrt(np.mean(err**2))) if good.any() else np.nan,
            "geometry_abs_error_q99_nm": float(np.quantile(np.abs(err), .99)) if good.any() else np.nan,
            "geometry_abs_error_max_nm": float(np.max(np.abs(err))) if good.any() else np.nan}


def cadence_summary(df: pd.DataFrame, id_col: str, time_col: str | None, frame_col: str, nominal: float) -> dict:
    diffs, durations, n_per_track = [], [], []
    for _, g in df.groupby(id_col, sort=False, observed=True):
        frame = pd.to_numeric(g[frame_col], errors="coerce").to_numpy(dtype=float)
        if time_col:
            t = pd.to_numeric(g[time_col], errors="coerce").to_numpy(dtype=float)
            good = np.isfinite(t) & np.isfinite(frame)
            t, frame = t[good], frame[good]
            order = np.argsort(t, kind="stable")
            t, frame = t[order], frame[order]
            if t.size > 1:
                dt = np.diff(t)
                diffs.extend(dt[dt > 0].tolist())
                durations.append(float(t[-1] - t[0]))
        else:
            frame = frame[np.isfinite(frame)]
            frame = np.unique(frame)
            frame.sort()
            if frame.size > 1:
                dd = np.diff(frame)
                diffs.extend((dd * nominal)[dd > 0].tolist())
                durations.append(float((frame[-1] - frame[0]) * nominal))
        n_per_track.append(len(g))
    return {"n_tracks": int(df[id_col].nunique()), "median_rows_per_track": float(np.median(n_per_track)) if n_per_track else np.nan,
            "median_duration_s": float(np.median(durations)) if durations else np.nan,
            "duration_q05_s": float(np.quantile(durations, .05)) if durations else np.nan,
            "duration_q95_s": float(np.quantile(durations, .95)) if durations else np.nan,
            "observed_dt_median_s": float(np.median(diffs)) if diffs else np.nan,
            "observed_dt_q05_s": float(np.quantile(diffs, .05)) if diffs else np.nan,
            "observed_dt_q95_s": float(np.quantile(diffs, .95)) if diffs else np.nan,
            "nominal_dt_s": nominal}


def track_correlation(df: pd.DataFrame, id_col: str, distance_col: str, signal_col: str) -> dict:
    pearson, spearman, within = [], [], []
    for _, g in df.groupby(id_col, sort=False, observed=True):
        a = pd.to_numeric(g[distance_col], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(g[signal_col], errors="coerce").to_numpy(dtype=float)
        good = np.isfinite(a) & np.isfinite(b)
        if good.sum() < 5 or np.std(a[good]) == 0 or np.std(b[good]) == 0:
            continue
        pearson.append(float(np.corrcoef(a[good], b[good])[0, 1]))
        spearman.append(float(stats.spearmanr(a[good], b[good]).statistic))
        da, db = a[good] - np.mean(a[good]), b[good] - np.mean(b[good])
        within.append(float(np.corrcoef(da, db)[0, 1]))
    return {"tracks_with_correlation": len(within), "median_track_pearson_r": float(np.nanmedian(pearson)) if pearson else np.nan,
            "median_track_spearman_rho": float(np.nanmedian(spearman)) if spearman else np.nan,
            "median_within_track_centered_r": float(np.nanmedian(within)) if within else np.nan,
            "track_spearman_q25": float(np.nanquantile(spearman, .25)) if spearman else np.nan,
            "track_spearman_q75": float(np.nanquantile(spearman, .75)) if spearman else np.nan}


def track_dynamics(df: pd.DataFrame, id_col: str, frame_col: str, distance_col: str, lags: list[int]) -> list[dict]:
    per_lag: dict[int, dict[str, list[float] | int]] = {lag: {"acf": [], "msd": [], "pairs": 0} for lag in lags}
    for _, g in df.groupby(id_col, sort=False, observed=True):
        f = pd.to_numeric(g[frame_col], errors="coerce").to_numpy(dtype=float)
        d = pd.to_numeric(g[distance_col], errors="coerce").to_numpy(dtype=float)
        good = np.isfinite(f) & np.isfinite(d)
        f, d = f[good], d[good]
        if f.size < 2:
            continue
        order = np.argsort(f, kind="stable")
        f, d = f[order], d[order]
        # Duplicate frame rows are excluded from lag matching; their number is reported separately.
        unique = ~pd.Series(f).duplicated(keep="first").to_numpy()
        f, d = f[unique], d[unique]
        lookup = {int(x): float(y) for x, y in zip(f, d)}
        mean = float(np.mean(d))
        var = float(np.mean((d - mean) ** 2))
        if var <= 0:
            continue
        for lag in lags:
            pairs = [(lookup[int(x)], lookup[int(x) + lag]) for x in f if int(x) + lag in lookup]
            if pairs:
                x, y = np.asarray(pairs, dtype=float).T
                item = per_lag[lag]
                item["acf"].append(float(np.mean((x - mean) * (y - mean)) / var))
                item["msd"].append(float(np.mean((y - x) ** 2)))
                item["pairs"] += len(pairs)
    result = []
    for lag, d in per_lag.items():
        result.append({"lag_frames": lag, "acf_mean_track_weighted": float(np.mean(d["acf"])) if d["acf"] else np.nan,
                       "msd_mean_pair_weighted_nm2": float(np.mean(d["msd"])) if d["msd"] else np.nan,
                       "tracks_supported": len(d["acf"]), "valid_pairs": int(d["pairs"])})
    return result


def make_track_event_register(df: pd.DataFrame, track_cols: list[str], frame_col: str, call_col: str, cadence: float,
                              first_hour_frame_cut: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    events, tracks = [], []
    for key, g in df.groupby(track_cols, sort=False, observed=True):
        if not isinstance(key, tuple):
            key = (key,)
        g = g.sort_values(frame_col, kind="stable")
        frame = pd.to_numeric(g[frame_col], errors="coerce").to_numpy(dtype=int)
        call = g[call_col].astype(bool).to_numpy()
        if first_hour_frame_cut is not None:
            keep = frame >= first_hour_frame_cut
            frame, call = frame[keep], call[keep]
        tracks.append({"track_key": "|".join(map(str, key)), "n_observations": len(frame), "active": bool(call.any()) if len(call) else False,
                       "positive_frames": int(call.sum()), "first_frame": int(frame[0]) if len(frame) else np.nan,
                       "last_frame": int(frame[-1]) if len(frame) else np.nan})
        if not len(frame):
            continue
        pos = np.flatnonzero(call)
        if not len(pos):
            continue
        starts, ends = [], []
        start = previous = int(pos[0])
        for ix in pos[1:]:
            ix = int(ix)
            consecutive = ix == previous + 1 and frame[ix] == frame[previous] + 1
            if not consecutive:
                starts.append(start); ends.append(previous); start = ix
            previous = ix
        starts.append(start); ends.append(previous)
        for start_ix, end_ix in zip(starts, ends):
            left = start_ix == 0
            right = end_ix == len(frame) - 1
            events.append({"track_key": "|".join(map(str, key)), "onset_frame": int(frame[start_ix]), "end_frame": int(frame[end_ix]),
                           "duration_frames": int(end_ix - start_ix + 1), "duration_s": float((end_ix - start_ix + 1) * cadence),
                           "left_censored": left, "right_censored": right,
                           "onset_observed": not left, "interval_observed_frames": int(end_ix - start_ix + 1)})
    return pd.DataFrame(events), pd.DataFrame(tracks)


def sampled_burst_metrics(df: pd.DataFrame, events: pd.DataFrame, track_cols: list[str], frame_col: str, call_col: str,
                          cadence: float, interval_s: float, phase: int, frame_origin: int = 0) -> dict:
    stride = int(round(interval_s / cadence))
    frame = pd.to_numeric(df[frame_col], errors="coerce").to_numpy(dtype=int)
    mask = (frame - frame_origin) % stride == phase
    sampled = df.loc[mask].copy()
    selected_frames: dict[str, set[int]] = {}
    redetected = []
    for key, g in sampled.groupby(track_cols, sort=False, observed=True):
        if not isinstance(key, tuple): key = (key,)
        track_key = "|".join(map(str, key))
        g = g.sort_values(frame_col, kind="stable")
        f = pd.to_numeric(g[frame_col], errors="coerce").to_numpy(dtype=int)
        c = g[call_col].astype(bool).to_numpy()
        selected_frames[track_key] = set(f[c].tolist())
        pos = np.flatnonzero(c)
        if not len(pos): continue
        start = previous = int(pos[0])
        for ix in list(map(int, pos[1:])) + [None]:
            if ix is not None and ix == previous + 1 and f[ix] - f[previous] == stride:
                previous = ix
                continue
            redetected.append({"track_key": track_key, "start": int(f[start]), "end": int(f[previous])})
            if ix is not None:
                start = previous = ix
    exact = detectable = 0
    delays = []
    ref_events_by_track: dict[str, list[tuple[int,int]]] = {}
    for e in events.itertuples(index=False):
        ref_events_by_track.setdefault(e.track_key, []).append((int(e.onset_frame), int(e.end_frame)))
        positive = selected_frames.get(e.track_key, set())
        if int(e.onset_frame) in positive:
            exact += 1
        inside = sorted(x for x in positive if int(e.onset_frame) <= x <= int(e.end_frame))
        if inside:
            detectable += 1
            delays.append((inside[0] - int(e.onset_frame)) * cadence)
    merged = 0
    detected_matches = 0
    for det in redetected:
        overlaps = [ab for ab in ref_events_by_track.get(det["track_key"], []) if not (det["end"] < ab[0] or det["start"] > ab[1])]
        if len(overlaps) > 1:
            merged += 1
        if overlaps:
            detected_matches += 1
    split = 0
    for track_key, intervals in ref_events_by_track.items():
        ds = [d for d in redetected if d["track_key"] == track_key]
        for a,b in intervals:
            if sum(not (d["end"] < a or d["start"] > b) for d in ds) > 1:
                split += 1
    positives = int(sampled[call_col].astype(bool).sum()) if len(sampled) else 0
    return {"interval_s": interval_s, "stride_frames": stride, "phase_offset_frames": phase, "frame_rows_retained": len(sampled),
            "frame_row_retention": len(sampled) / max(len(df), 1), "transcription_records_retained": len(sampled),
            "positive_frame_fraction": positives / max(len(sampled), 1), "active_tracks_retained": int(sampled.groupby(track_cols, observed=True)[call_col].any().sum()) if len(sampled) else 0,
            "reference_candidate_events": len(events), "exact_onset_count": exact, "exact_onset_retention": exact / max(len(events), 1),
            "interval_detectable_count": detectable, "interval_detectability": detectable / max(len(events), 1),
            "visibility_delay_mean_s": float(np.mean(delays)) if delays else np.nan, "visibility_delay_median_s": float(np.median(delays)) if delays else np.nan,
            "visibility_delay_q95_s": float(np.quantile(delays, .95)) if delays else np.nan,
            "redetected_candidate_events": len(redetected), "matched_redetected_events": detected_matches,
            "missed_reference_intervals": len(events) - detectable, "merged_redetected_events": merged, "split_reference_intervals": split,
            "delay_n": len(delays), "delay_values_s": delays}


def percentile_sample_without_replacement(rng: np.random.Generator, weights: np.ndarray, k: int) -> np.ndarray:
    if k <= 0: return np.empty(0, dtype=int)
    if k >= len(weights): return np.arange(len(weights))
    u = np.maximum(rng.random(len(weights)), np.finfo(float).tiny)
    key = np.log(u) / np.maximum(weights, np.finfo(float).tiny)
    return np.argpartition(key, -k)[-k:]


def tunnermann_kinetics(df: pd.DataFrame, events: pd.DataFrame, frame_cut: int = 120, cadence_s: float = 30.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Source-call inter-burst intervals and corrected-signal ACF after frame cut."""
    inter = []
    for track_key, g in events.groupby("track_key", sort=False, observed=True):
        g = g.sort_values("onset_frame")
        e = g.to_dict("records")
        for previous, current in zip(e, e[1:]):
            inter.append({"track_key":track_key,"clone":str(track_key).split("|")[0],
                          "previous_onset_frame":int(previous["onset_frame"]),"next_onset_frame":int(current["onset_frame"]),
                          "onset_to_onset_interval_s":(int(current["onset_frame"])-int(previous["onset_frame"]))*cadence_s,
                          "offset_to_next_onset_interval_s":(int(current["onset_frame"])-int(previous["end_frame"])-1)*cadence_s})
    inter_df=pd.DataFrame(inter)
    lags=[1,2,4,10]
    by_lag={lag:{"acf":[],"pairs":0} for lag in lags}
    for _,g in df.loc[df.frame>=frame_cut].groupby("track_key",sort=False,observed=True):
        frame=pd.to_numeric(g.frame,errors="coerce").to_numpy(dtype=float)
        signal=pd.to_numeric(g.corrected_intensity,errors="coerce").to_numpy(dtype=float)
        good=np.isfinite(frame)&np.isfinite(signal); frame=frame[good].astype(int); signal=signal[good]
        if len(signal)<2: continue
        unique=~pd.Series(frame).duplicated(keep="first").to_numpy(); frame,signal=frame[unique],signal[unique]
        if len(signal)<2: continue
        mean=float(np.mean(signal)); var=float(np.mean((signal-mean)**2))
        if var<=0: continue
        lookup={int(f):float(x) for f,x in zip(frame,signal)}
        for lag in lags:
            pairs=[(lookup[f],lookup[f+lag]) for f in lookup if f+lag in lookup]
            if pairs:
                x,y=np.asarray(pairs,dtype=float).T
                by_lag[lag]["acf"].append(float(np.mean((x-mean)*(y-mean))/var))
                by_lag[lag]["pairs"]+=len(pairs)
    acf_rows=[]
    for lag,item in by_lag.items():
        vals=np.asarray(item["acf"],dtype=float)
        acf_rows.append({"lag_frames":lag,"lag_seconds":lag*cadence_s,"acf_equal_track_mean":float(np.mean(vals)) if len(vals) else np.nan,
                         "tracks_supported":int(len(vals)),"valid_frame_pairs":int(item["pairs"]),
                         "signal":"corrected_intensity (arbitrary units)","frame_cut":frame_cut,
                         "definition":"within-track centered covariance divided by within-track variance; exact frame-index pairs; no gap compression"})
    return inter_df,pd.DataFrame(acf_rows)


def noise_sensitivity(df: pd.DataFrame, name: str, coord_cols: list[str], distance_col: str, scale_to_nm: float,
                      track_col: str) -> list[dict]:
    xyz = df[coord_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    distance = pd.to_numeric(df[distance_col], errors="coerce").to_numpy(dtype=float)
    good = np.isfinite(xyz).all(axis=1) & np.isfinite(distance)
    xyz = xyz[good] * scale_to_nm
    reported = distance[good] * scale_to_nm
    rel = xyz[:, 3:] - xyz[:, :3]
    base = np.linalg.norm(rel, axis=1)
    thresholds = np.array([25., 50., 100., 150., 200.])
    result = []
    for sigma in [0, 25, 50, 100, 200]:
        mc_rows = []
        reps = 1 if sigma == 0 else MC
        rng = rng_for(f"coord-noise::{name}::{sigma}")
        base_class = base[:, None] <= thresholds[None, :]
        for rep in range(reps):
            if sigma == 0:
                noisy = base
            else:
                perturb = rng.normal(0.0, sigma, size=rel.shape)
                noisy = np.linalg.norm(rel + perturb, axis=1)
            diff = noisy - base
            dis = np.mean((noisy[:, None] <= thresholds[None,:]) != base_class, axis=0)
            mc_rows.append({"mean_distance_shift_nm": float(np.mean(diff)), "mae_nm": float(np.mean(np.abs(diff))),
                            "rmse_nm": float(np.sqrt(np.mean(diff**2))), "median_distance_shift_nm": float(np.median(diff)),
                            **{f"threshold_{int(t)}nm_discordance": float(v) for t,v in zip(thresholds,dis)}})
        t = pd.DataFrame(mc_rows)
        row = {"dataset": name, "noise_sd_per_relative_axis_nm": sigma, "valid_coordinate_observations": int(good.sum()),
               "unit_noise_model": "independent zero-mean isotropic Gaussian perturbation to measured relative XYZ; not label-wise and not absolute precision",
               "monte_carlo_replicates": reps}
        for col in t.columns:
            row[f"{col}_mc_mean"] = float(t[col].mean())
            row[f"{col}_mc_sd"] = float(t[col].std(ddof=1)) if reps > 1 else 0.0
            row[f"{col}_mc_se"] = float(t[col].std(ddof=1) / np.sqrt(reps)) if reps > 1 else 0.0
        result.append(row)
    return result


def missingness_sensitivity(df: pd.DataFrame, dataset: str, track_col: str, frame_col: str, distance_col: str,
                            signal_col: str | None = None) -> list[dict]:
    d = df.loc[pd.to_numeric(df[distance_col], errors="coerce").notna()].copy().reset_index(drop=True)
    dist = pd.to_numeric(d[distance_col], errors="coerce").to_numpy(dtype=float)
    frames = pd.to_numeric(d[frame_col], errors="coerce").to_numpy(dtype=float)
    keys = d[track_col].astype(str).to_numpy()
    groups = {k: np.flatnonzero(keys == k) for k in pd.unique(keys)}
    u = np.zeros(len(d), dtype=float)
    for ix in groups.values():
        if len(ix) > 1:
            ordix = ix[np.argsort(frames[ix], kind="stable")]
            u[ordix] = np.linspace(0, 1, len(ordix))
    z = (dist - np.mean(dist)) / (np.std(dist) + 1e-12)
    n = len(d)
    baseline = {k: float(np.mean(dist[ix])) for k,ix in groups.items()}
    rows = []
    patterns = ["uniform", "window_end_biased", "distance_high_removed", "distance_low_removed"]
    for frac in [0.0, 0.2, 0.4, 0.5]:
        for pattern in patterns:
            reps = 1 if frac == 0 else MC
            rng = rng_for(f"additional-missing::{dataset}::{pattern}::{frac}")
            mc = []
            track_delta_reps = {k: [] for k in groups}
            for _ in range(reps):
                kremove = int(round(frac * n))
                if pattern == "uniform":
                    drop = rng.choice(n, size=kremove, replace=False) if kremove else np.empty(0, dtype=int)
                elif pattern == "window_end_biased":
                    weights = 1.0 + 4.0 * np.abs(2.0 * u - 1.0)
                    drop = percentile_sample_without_replacement(rng, weights, kremove)
                elif pattern == "distance_high_removed":
                    weights = np.exp(np.clip(z, -6, 6))
                    drop = percentile_sample_without_replacement(rng, weights, kremove)
                else:
                    weights = np.exp(np.clip(-z, -6, 6))
                    drop = percentile_sample_without_replacement(rng, weights, kremove)
                keep = np.ones(n, dtype=bool); keep[drop] = False
                deltas = []
                retained_tracks = 0
                for k_id,ix in groups.items():
                    kept = ix[keep[ix]]
                    if len(kept):
                        retained_tracks += 1
                        delta = float(np.mean(dist[kept]) - baseline[k_id])
                        deltas.append(delta)
                        track_delta_reps[k_id].append(delta)
                mc.append({"realized_additional_missing_fraction": float((~keep).mean()),
                           "valid_spatial_retention": float(keep.mean()), "track_retention": retained_tracks / max(len(groups),1),
                           "mean_track_distance_shift_nm": float(np.mean(deltas)) if deltas else np.nan,
                           "global_distance_mean_shift_nm": float(np.mean(dist[keep]) - np.mean(dist)) if keep.any() else np.nan})
            m = pd.DataFrame(mc)
            delta_per_track = np.array([np.mean(v) for v in track_delta_reps.values() if v], dtype=float)
            lo,hi = ci_mean(delta_per_track, f"missingness-track-bootstrap::{dataset}::{pattern}::{frac}") if len(delta_per_track) else (np.nan,np.nan)
            for metric in m.columns:
                rows.append({"dataset": dataset, "pattern": pattern, "target_additional_removal_fraction": frac,
                             "metric": metric, "mean": float(m[metric].mean()), "mc_sd": float(m[metric].std(ddof=1)) if reps > 1 else 0.0,
                             "mc_se": float(m[metric].std(ddof=1) / np.sqrt(reps)) if reps > 1 else 0.0,
                             "mc_q025": float(m[metric].quantile(.025)), "mc_q975": float(m[metric].quantile(.975)),
                             "track_bootstrap_ci_low": lo if metric == "mean_track_distance_shift_nm" else np.nan,
                             "track_bootstrap_ci_high": hi if metric == "mean_track_distance_shift_nm" else np.nan,
                             "n_original_tracks": len(groups), "n_original_valid_spatial_observations": n,
                             "monte_carlo_replicates": reps,
                             "selection_weight": {"uniform":"equal probability, exact fixed-size sample without replacement",
                                                 "window_end_biased":"weight=1+4*abs(2u-1), u=within-track normalized time, exact fixed-size weighted sample",
                                                 "distance_high_removed":"weight=exp(z_distance), z standardized within selected dataset, exact fixed-size weighted sample; hypothetical",
                                                 "distance_low_removed":"weight=exp(-z_distance), z standardized within selected dataset, exact fixed-size weighted sample; hypothetical"}[pattern]})
    return rows


def get_track_col(df: pd.DataFrame, dataset: str) -> str:
    return "identifier" if dataset.startswith("Yang") else "Track_pair" if dataset.startswith("Sabate") else "unique_id"


def add_table(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, encoding="utf-8")


def cross_study_and_applicability(baselines: list[dict], dynamics: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    evidence = []
    for b in baselines:
        name = b["dataset"]
        if name.startswith("Yang"):
            study, eligibility = "Yang et al. 2026", "A: paired spatial and continuous reporter signal; no supplied binary call"
            modalities = "enhancer/promoter XYZ and distance; raw/corrected MS2 intensity"
            unit = "complete identifier trajectory; biological replicate hierarchy unavailable in selected files"
            usable = "distance, XYZ geometry, signal-distance association, temporal spatial degradation"
            unsupported = "source-defined binary transcription calls, burst timing, active-locus fraction, event alignment"
        elif name.startswith("Sabate"):
            study, eligibility = "Sabaté et al. 2025", "B: spatial-only TAD-anchor trajectories"
            modalities = "two labeled anchor XYZ positions, distance, localization precision fields"
            unit = "Track_pair trajectory; biological replicate mapping not verified"
            usable = "distance, XYZ geometry, spatial dynamics, temporal/noise/missingness sensitivity"
            unsupported = "enhancer-promoter interpretation, transcription calls, joint spatial-transcription outcomes"
        else:
            study, eligibility = "Tünnermann et al. 2026", "C: transcription-only reporter tracks"
            modalities = "corrected reporter intensity and source spotdetected call"
            unit = "complete track nested within source clone; clone is not assumed biological replicate"
            usable = "source-call activity, track activity, observed bursts, temporal detectability"
            unsupported = "spatial distance, localization uncertainty, paired spatial-transcription outcomes"
        evidence.append({"study":study,"dataset_condition":name,"eligibility":eligibility,"rows":b.get("rows"),
                         "tracks":b.get("tracks"),"cadence_s":b.get("observed_dt_median_s",b.get("nominal_cadence_seconds")),
                         "modalities":modalities,"resampling_unit":unit,"supported_outcomes":usable,"unsupported_outcomes":unsupported,
                         "pooled_across_studies":False})
    cross = pd.DataFrame(evidence)

    synthetic_path = RESULTS.parent / "expanded_synthetic_benchmark" / "expanded" / "expanded_synthetic_features.csv"
    syn = pd.read_csv(synthetic_path) if synthetic_path.is_file() else pd.DataFrame()
    app = []
    if len(syn):
        mapping = {
            "distance_mean_nm": ("spatial_distance_mean_um", 1000.0, "nm after converting synthetic µm; fluorescent-label distances but study constructs differ"),
            "distance_acf_30s": ("spatial_acf_30s", 1.0, "dimensionless; Yang 30 s and Sabaté nearest supported lag only"),
            "positive_frame_fraction": ("transcription_positive_frame_fraction", 1.0, "source-defined Tünnermann calls versus synthetic derived calls; observation rules differ"),
            "active_track_fraction": ("transcription_active_locus_fraction", 1.0, "track/locus detection definitions differ across source and synthetic pipeline"),
        }
        for b in baselines:
            name=b["dataset"]
            for feature,(syn_col,scale,note) in mapping.items():
                empirical=np.nan; empirical_lag=np.nan
                if feature=="distance_mean_nm": empirical=b.get("distance_mean_nm",np.nan)
                elif feature=="distance_acf_30s":
                    lag=30 if not name.startswith("Sabate_Adjacent_highfreq") else 27
                    hit=[x for x in dynamics if x["dataset"]==name and abs(x["lag_seconds"]-lag)<1e-9]
                    if hit: empirical=hit[0]["acf_mean_track_weighted"]; empirical_lag=lag
                elif feature=="positive_frame_fraction" and name=="Tunnermann_all_clones": empirical=b.get("positive_frame_fraction_after_frame120",np.nan)
                elif feature=="active_track_fraction" and name=="Tunnermann_all_clones": empirical=b.get("active_track_fraction_after_frame120",np.nan)
                if not np.isfinite(empirical) or syn_col not in syn: continue
                vals=pd.to_numeric(syn[syn_col],errors="coerce").to_numpy(dtype=float)*scale
                vals=vals[np.isfinite(vals)]
                if not len(vals): continue
                q05,q50,q95=np.quantile(vals,[.05,.5,.95])
                app.append({"dataset_condition":name,"feature":feature,"empirical_value":float(empirical),"empirical_lag_s":empirical_lag,
                            "synthetic_feature":syn_col,"synthetic_q05":float(q05),"synthetic_median":float(q50),"synthetic_q95":float(q95),
                            "empirical_inside_synthetic_5_95_range":bool(q05<=empirical<=q95),"synthetic_samples":int(len(vals)),
                            "interpretation":"descriptive marginal range check only; not calibration, mechanism prediction, or biological-model adequacy",
                            "comparability_note":note})
    applicability=pd.DataFrame(app)
    cross.to_csv(RESULTS/"cross_study_evidence_matrix.csv",index=False)
    applicability.to_csv(RESULTS/"synthetic_applicability_audit.csv",index=False)
    return cross, applicability


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True); FIGURES.mkdir(parents=True, exist_ok=True)
    audit = json.loads((RESULTS / "source_file_audit.json").read_text(encoding="utf-8-sig"))
    if len(audit["valid_csv_files"]) != 8 or audit["missing_expected_files"] or not audit["within_download_budget"]:
        raise RuntimeError("external-data preflight is not complete or exceeds the acquisition cap")
    if audit["publisher_md5_mismatches"]:
        raise RuntimeError("publisher checksum mismatch; stop analysis")
    if audit["invalid_or_unreadable_files"]:
        raise RuntimeError("one or more registered source CSVs failed parsing")

    baselines, columns, temporal, dynamics, noise, missing, events_out, event_summaries = [], [], [], [], [], [], [], []
    plotted_spatial = []
    source_condition_rows = []

    for name, (rel, cadence) in {**YANG_FILES, **SABATE_FILES}.items():
        path = RAW / rel
        is_yang = name.startswith("Yang")
        df = read_yang(path) if is_yang else read_sabate(path)
        track = "identifier" if is_yang else "Track_pair"
        frame_col = "frame" if is_yang else "Frame"
        time_col = "time (s)" if is_yang else None
        dist_col = "3D_distance (nm)" if is_yang else "Distance"
        unit_factor_nm = 1.0 if is_yang else 1000.0
        dist_nm = pd.to_numeric(df[dist_col], errors="coerce") * unit_factor_nm
        df = df.copy()
        df["_distance_nm"] = dist_nm
        miss_n = df.isna().sum()
        for col in df.columns:
            ser = df[col]
            numeric = pd.to_numeric(ser, errors="coerce")
            is_numeric = numeric.notna().sum() > max(1, ser.notna().sum() * .8)
            if is_numeric and numeric.notna().any():
                rng = {"min": float(numeric.min()), "max": float(numeric.max())}
                dtype = "numeric"
            else:
                rng = {"min": None, "max": None}
                dtype = "text/categorical"
            units, interpretation = column_definition(name, col)
            columns.append({"file": path.name, "dataset": name, "column": col, "observed_dtype": str(ser.dtype), "data_type": dtype,
                            "documented_units": units, "missing_values": int(miss_n[col]), "missing_fraction": float(miss_n[col] / max(len(df),1)),
                            "n_unique_observed": int(ser.nunique(dropna=True)), "min": rng["min"], "max": rng["max"], "scientific_interpretation": interpretation})
        ddesc = describe(dist_nm)
        cadence_stats = cadence_summary(df, track, time_col, frame_col, cadence)
        if is_yang:
            geometry = euclidean_and_error(df, ("enh_x (nm)","enh_y (nm)","enh_z (nm)","pro_x (nm)","pro_y (nm)","pro_z (nm)"), dist_col)
            signal_col = "corrected_intensity (au)"
            sigdesc = describe(df[signal_col])
            cor = track_correlation(df, track, "_distance_nm", signal_col)
            onset_classification = "unavailable: no source-supplied binary transcription calls in CSV; continuous MS2 signal retained"
            nominal_burst = "not calculated; no binary source calls, source-specific LSTM predictions not reconstructed"
            corr_rows = []
            for k, g in df.groupby(track, sort=False, observed=True):
                valid = g["_distance_nm"].notna() & pd.to_numeric(g[signal_col], errors="coerce").notna()
                if valid.sum() >= 5:
                    corr = stats.spearmanr(g.loc[valid,"_distance_nm"],g.loc[valid,signal_col]).statistic
                    corr_rows.append({"dataset":name,"track":str(k),"n_paired":int(valid.sum()),"spearman_rho_distance_corrected_ms2":float(corr)})
            track_corr_path=RESULTS/f"{name}_track_signal_distance_correlations.csv"
            add_table(pd.DataFrame(corr_rows),track_corr_path)
            spatial_xy=("enh_x (nm)","enh_y (nm)","enh_z (nm)","pro_x (nm)","pro_y (nm)","pro_z (nm)")
            noise.extend(noise_sensitivity(df,name,list(spatial_xy),dist_col,1.0,track))
            missing.extend(missingness_sensitivity(df,name,track,frame_col,"_distance_nm",signal_col))
            base_cadence_frames = 1
            framevals = pd.to_numeric(df[frame_col],errors="coerce").round().astype("Int64")
            if framevals.notna().any():
                baseframe = int(framevals.min())
            else: baseframe=0
            intervals = [5,10,15,30,60,120,300] if cadence == 5 else [0.5,1,2.5,5,10,15,30,60,120,300]
        else:
            geometry = euclidean_and_error(df, ("Spot_1_X","Spot_1_Y","Spot_1_Z","Spot_2_X","Spot_2_Y","Spot_2_Z"), dist_col, 1000.0)
            signal_col = None
            sigdesc = {"n":0,"mean":np.nan,"sd":np.nan,"median":np.nan,"q05":np.nan,"q25":np.nan,"q75":np.nan,"q95":np.nan}
            cor = {"tracks_with_correlation":0,"median_track_pearson_r":np.nan,"median_track_spearman_rho":np.nan,"median_within_track_centered_r":np.nan,"track_spearman_q25":np.nan,"track_spearman_q75":np.nan}
            onset_classification = "not applicable: spatial-only TAD-anchor dataset"
            nominal_burst = "not applicable"
            spatial_xy=("Spot_1_X","Spot_1_Y","Spot_1_Z","Spot_2_X","Spot_2_Y","Spot_2_Z")
            noise.extend(noise_sensitivity(df,name,list(spatial_xy),dist_col,1000.0,track))
            missing.extend(missingness_sensitivity(df,name,track,frame_col,"_distance_nm"))
            baseframe=int(pd.to_numeric(df[frame_col],errors="coerce").min())
            if cadence == 9:
                intervals=[9,18,27,36,54,90,180,270]
            else:
                intervals=[30,60,90,120,150,300]

        baseline_distance_means = df.groupby(track, observed=True)["_distance_nm"].mean().dropna()
        valid_distance = int(df["_distance_nm"].notna().sum())
        valid_signal = int(pd.to_numeric(df[signal_col], errors="coerce").notna().sum()) if is_yang else 0
        valid_distance_signal = int((df["_distance_nm"].notna() & pd.to_numeric(df[signal_col], errors="coerce").notna()).sum()) if is_yang else 0
        row = {"dataset":name,"file":str(path.relative_to(ROOT)),"rows":len(df),"tracks":int(df[track].nunique()),
               "frame_rows":len(df),"valid_spatial_observations":valid_distance,"spatial_missing_rows":int(df["_distance_nm"].isna().sum()),
               "spatial_valid_fraction":valid_distance/max(len(df),1),"distance_unit":"nm (normalized for comparative outputs)",
               "distance_mean_nm":ddesc["mean"],"distance_sd_nm":ddesc["sd"],"distance_median_nm":ddesc["median"],
               "distance_q05_nm":ddesc["q05"],"distance_q25_nm":ddesc["q25"],"distance_q75_nm":ddesc["q75"],"distance_q95_nm":ddesc["q95"],
               "mean_track_distance_nm":float(baseline_distance_means.mean()),"median_track_distance_nm":float(baseline_distance_means.median()),
               "signal_column":signal_col,"signal_n":sigdesc["n"],"signal_mean":sigdesc["mean"],"signal_sd":sigdesc["sd"],"signal_median":sigdesc["median"],
               "transcription_event_status":onset_classification,"burst_summary_status":nominal_burst,**cadence_stats,**geometry,**cor}
        baselines.append(row)
        plotted_spatial.append((name,df[[track,frame_col,"_distance_nm"]].copy()))

        # Spatial dynamics at supported native lags; frame gaps are never compressed.
        if is_yang:
            lag_seconds = [cadence*x for x in [1,2,3,6,12,24,60] if cadence*x <= 300]
        else:
            lag_seconds = [cadence*x for x in range(1, min(int(300/cadence),30)+1)]
        lagframes=[int(round(x/cadence)) for x in lag_seconds]
        dyn=track_dynamics(df,track,frame_col,"_distance_nm",lagframes)
        for x,s in zip(dyn,lag_seconds):
            dynamics.append({"dataset":name,"observable":"distance_nm","lag_seconds":s,**x,
                             "acf_definition":"within-track centered covariance divided by within-track variance; equal-weight mean across tracks",
                             "msd_definition":"mean squared distance-magnitude change for actual frame-index pairs at the exact lag; distance MSD only"})

        # Enumerate every frame-grid phase for each compatible downsampling interval.
        baseline_track=baseline_distance_means
        fvals=pd.to_numeric(df[frame_col],errors="coerce").to_numpy(dtype=float)
        frame_ok=np.isfinite(fvals)
        frame_index=np.zeros(len(fvals),dtype=np.int64)
        frame_index[frame_ok]=np.rint(fvals[frame_ok]).astype(np.int64)
        for interval in intervals:
            stride=int(round(interval/cadence))
            if stride < 1 or abs(stride*cadence-interval)>1e-8:
                continue
            phase_effects=[]; phase_means=[]; track_phase_deltas={}
            for phase in range(stride):
                mask=frame_ok & ((frame_index-baseframe)%stride==phase)
                sampled=df.loc[mask]
                samp_valid=sampled["_distance_nm"].notna()
                sampled_dist=sampled.loc[samp_valid,"_distance_nm"]
                if is_yang:
                    trans_valid=pd.to_numeric(sampled[signal_col],errors="coerce").notna()
                    joint_valid=sampled["_distance_nm"].notna() & trans_valid
                else:
                    trans_valid=pd.Series(True,index=sampled.index)
                    joint_valid=pd.Series(False,index=sampled.index)
                per_track=sampled.loc[samp_valid].groupby(track,observed=True)["_distance_nm"].mean()
                paired=pd.concat([baseline_track.rename("base"),per_track.rename("sample")],axis=1).dropna()
                delta=(paired["sample"]-paired["base"]).to_numpy(dtype=float)
                phase_effects.extend(delta.tolist())
                phase_means.append(float(np.mean(delta)) if len(delta) else np.nan)
                for tid,val in (paired["sample"]-paired["base"]).items():
                    track_phase_deltas.setdefault(tid,[]).append(float(val))
                # The one-sample-lag dynamics are at the actual sampling interval.
                dyn_s=track_dynamics(sampled,track,frame_col,"_distance_nm",[stride])
                drow=dyn_s[0]
                temporal.append({"dataset":name,"interval_seconds":interval,"phase_offset_frames":phase,
                                 "frame_rows_retained":len(sampled),"frame_row_retention":len(sampled)/max(len(df),1),
                                 "valid_spatial_observations_retained":int(samp_valid.sum()),"spatial_retention":int(samp_valid.sum())/max(valid_distance,1),
                                 "transcription_observations_retained":int(trans_valid.sum()) if is_yang else np.nan,
                                 "transcription_record_retention":int(trans_valid.sum())/max(valid_signal,1) if is_yang else np.nan,
                                 "paired_spatial_signal_observations_retained":int(joint_valid.sum()) if is_yang else np.nan,
                                 "paired_spatial_signal_retention":int(joint_valid.sum())/max(valid_distance_signal,1) if is_yang else np.nan,
                                 "valid_transcription_baseline_observations":valid_signal if is_yang else np.nan,
                                 "valid_paired_spatial_signal_baseline_observations":valid_distance_signal if is_yang else np.nan,
                                 "mean_distance_nm":float(sampled_dist.mean()) if len(sampled_dist) else np.nan,
                                 "median_distance_nm":float(sampled_dist.median()) if len(sampled_dist) else np.nan,
                                 "paired_mean_track_distance_change_nm":float(np.mean(delta)) if len(delta) else np.nan,
                                 "paired_eligible_tracks":len(delta),"one_sample_lag_seconds":interval,
                                 "one_sample_lag_acf":drow["acf_mean_track_weighted"],"one_sample_lag_msd_nm2":drow["msd_mean_pair_weighted_nm2"],
                                 "lag_supported_tracks":drow["tracks_supported"],"lag_valid_pairs":drow["valid_pairs"],
                                 "active_locus_or_burst_metrics":"not available from Yang continuous signal" if is_yang else "not applicable for spatial-only data"})
            # Track-level paired bootstrap across all offsets, with phases averaged within each track.
            avg_track=np.array([np.mean(vals) for vals in track_phase_deltas.values() if vals],dtype=float)
            ci_lo,ci_hi=ci_mean(avg_track,f"temporal-track-bootstrap::{name}::{interval}")
            event_summaries.append({"dataset":name,"interval_seconds":interval,"phase_offsets":stride,
                                    "mean_phase_averaged_track_distance_change_nm":float(np.mean(avg_track)) if len(avg_track) else np.nan,
                                    "median_phase_averaged_track_distance_change_nm":float(np.median(avg_track)) if len(avg_track) else np.nan,
                                    "track_bootstrap_ci_low_nm":ci_lo,"track_bootstrap_ci_high_nm":ci_hi,
                                    "eligible_tracks":len(avg_track),"phase_mean_change_min_nm":float(np.nanmin(phase_means)) if np.isfinite(phase_means).any() else np.nan,
                                    "phase_mean_change_max_nm":float(np.nanmax(phase_means)) if np.isfinite(phase_means).any() else np.nan,
                                    "interpretation":"paired track-mean distance change; bootstrap unit complete trajectory; phase range is separate deterministic phase variation"})

        if is_yang:
            del df
        else:
            del df

    # Tunnermann transcription-only trajectories and source-defined spotdetected calls.
    tunn = pd.read_csv(TUNN_FILE, usecols=["unique_id","clone","frame","corrected_intensity","spotdetected"],
                       dtype={"unique_id":"int32","clone":"category","frame":"int32","corrected_intensity":"float32"}, low_memory=False)
    tunn["spotdetected"] = tunn["spotdetected"].astype(bool)
    tunn["track_key"] = tunn["clone"].astype(str) + "|" + tunn["unique_id"].astype(str)
    clone_summary=[]
    for clone,g in tunn.groupby("clone",observed=True):
        row={"clone":str(clone),"rows":len(g),"tracks":g["unique_id"].nunique(),"frame_min":int(g.frame.min()),"frame_max":int(g.frame.max()),
             "positive_frame_fraction_full":float(g.spotdetected.mean()),"active_tracks_full":int(g.groupby("track_key",observed=True).spotdetected.any().sum()),
             "active_track_fraction_full":float(g.groupby("track_key",observed=True).spotdetected.any().mean()),
             "corrected_intensity_missing":int(g.corrected_intensity.isna().sum()),"positive_frame_fraction_after_frame120":float(g.loc[g.frame>=120,"spotdetected"].mean())}
        ev,tr=make_track_event_register(g,["clone","unique_id"],"frame","spotdetected",30.0,120)
        row.update({"burst_events_after_first_120_frames":len(ev),"tracks_with_calls_after_first_hour":len(tr),
                    "burst_duration_median_s":float(ev.duration_s.median()) if len(ev) else np.nan,
                    "burst_duration_q25_s":float(ev.duration_s.quantile(.25)) if len(ev) else np.nan,
                    "burst_duration_q75_s":float(ev.duration_s.quantile(.75)) if len(ev) else np.nan,
                    "left_censored_events":int(ev.left_censored.sum()) if len(ev) else 0,"right_censored_events":int(ev.right_censored.sum()) if len(ev) else 0})
        clone_summary.append(row)
    tunn_events,tunn_tracks=make_track_event_register(tunn,["clone","unique_id"],"frame","spotdetected",30.0,120)
    tunn_intervals,tunn_signal_acf=tunnermann_kinetics(tunn,tunn_events,120,30.0)
    burst_counts=tunn_events.groupby("track_key",observed=True).size().rename("burst_count")
    track_bursts=tunn_tracks.copy()
    track_bursts["clone"]=track_bursts.track_key.astype(str).str.split("|").str[0]
    track_bursts=track_bursts.join(burst_counts,on="track_key")
    track_bursts["burst_count"]=track_bursts.burst_count.fillna(0).astype(int)
    cluster_rows=[]
    for clone,g in track_bursts.groupby("clone",observed=True):
        vals=g.burst_count.to_numpy(dtype=float)
        cluster_rows.append({"clone":clone,"tracks":len(g),"active_tracks":int((vals>0).sum()),"active_track_fraction":float((vals>0).mean()),
                             "events_total":int(vals.sum()),"events_per_track_mean":float(vals.mean()),"events_per_track_median":float(np.median(vals)),
                             "fraction_tracks_with_2plus_events":float((vals>=2).mean()),
                             "event_count_dispersion_variance_to_mean":float(np.var(vals,ddof=1)/vals.mean()) if len(vals)>1 and vals.mean()>0 else np.nan,
                             "interpretation":"descriptive clustering proxy from source-processed binary calls; track-level, not biological replicate inference"})
    tunn_cluster=pd.DataFrame(cluster_rows)
    event_summaries.append({"dataset":"Tunnermann_all_clones_after_first_120_frames","interval_seconds":30,"phase_offsets":1,
                            "reference_events":len(tunn_events),"active_tracks":int(tunn_tracks.active.sum()),"tracks":len(tunn_tracks),
                            "event_duration_median_s":float(tunn_events.duration_s.median()),"event_duration_q25_s":float(tunn_events.duration_s.quantile(.25)),
                            "event_duration_q75_s":float(tunn_events.duration_s.quantile(.75)),"left_censored_events":int(tunn_events.left_censored.sum()),
                            "right_censored_events":int(tunn_events.right_censored.sum()),
                            "interpretation":"source spotdetected calls; first 120 movie frames excluded as in the paper; observed events are track-level and boundary censored"})
    tunn_frame_min,tunn_frame_max=int(tunn.frame.min()),int(tunn.frame.max())
    # Publisher methods specify 30-s imaging and exclusion of frames 0-119; verify observed frame grid from per-track differences.
    gaps=[]; duplicate_rows=0
    for _,g in tunn.groupby("track_key",sort=False,observed=True):
        f=np.sort(g.frame.to_numpy(dtype=int)); duplicate_rows += len(f)-len(np.unique(f))
        if len(f)>1: gaps.extend(np.diff(np.unique(f)).tolist())
    base_tunn_cadence=float(stats.mode(gaps,keepdims=False).mode*30.0) if gaps else 30.0
    tunn_baseline={"dataset":"Tunnermann_all_clones","file":str(TUNN_FILE.relative_to(ROOT)),"rows":len(tunn),"tracks":int(tunn.track_key.nunique()),
                   "clone_count":int(tunn.clone.nunique()),"clone_levels":";".join(sorted(tunn.clone.astype(str).unique())),"frame_min":tunn_frame_min,"frame_max":tunn_frame_max,
                   "frame_span_seconds_at_published_30s_cadence":(tunn_frame_max-tunn_frame_min)*30,
                   "observed_frame_gap_mode":int(stats.mode(gaps,keepdims=False).mode) if gaps else np.nan,"nominal_cadence_seconds":30,
                   "row_frame_duplicates_within_track":duplicate_rows,"positive_frame_fraction_full":float(tunn.spotdetected.mean()),
                   "positive_frame_fraction_after_frame120":float(tunn.loc[tunn.frame>=120,"spotdetected"].mean()),
                   "active_track_fraction_full":float(tunn.groupby("track_key",observed=True).spotdetected.any().mean()),
                   "active_track_fraction_after_frame120":float(tunn.loc[tunn.frame>=120].groupby("track_key",observed=True).spotdetected.any().mean()),
                   "corrected_intensity_mean":float(tunn.corrected_intensity.mean()),"corrected_intensity_median":float(tunn.corrected_intensity.median()),
                   "observed_dt_median_s_from_frame_index":base_tunn_cadence,
                   "duration_note":"record has frame index but no timestamp; nominal physical duration uses article-reported 30 s cadence and observed frame range, which may exceed the article-reported nominal movie duration"}
    baselines.append(tunn_baseline)
    clone_df=pd.DataFrame(clone_summary)

    # Event detectability under cadence degradation. Sampling labels are from source calls; no interpolation.
    event_register_rows=tunn_events.to_dict(orient="records")
    evt_table=[]
    source_after=tunn.loc[tunn.frame>=120].copy()
    ev_after=tunn_events.copy()
    for interval in [30,60,90,120,150,180,300]:
        stride=int(round(interval/30.0))
        phase_rows=[]
        for phase in range(stride):
            m=sampled_burst_metrics(source_after,ev_after,["clone","unique_id"],"frame","spotdetected",30.0,interval,phase,frame_origin=0)
            phase_rows.append(m)
            evt_table.append({k:v for k,v in m.items() if k!="delay_values_s"} | {"dataset":"Tunnermann","phase_offset_seconds":phase*30,
                         "independent_groups":"complete track nested in clone; clone is experimental construct/clone label, not assumed biological replicate"})
        delays=[v for r in phase_rows for v in r["delay_values_s"]]
        events_out.append({"dataset":"Tunnermann","interval_seconds":interval,"phase_offsets":stride,
                           "exact_onset_retention_phase_mean":float(np.mean([x["exact_onset_retention"] for x in phase_rows])),
                           "interval_detectability_phase_mean":float(np.mean([x["interval_detectability"] for x in phase_rows])),
                           "redetected_events_phase_mean":float(np.mean([x["redetected_candidate_events"] for x in phase_rows])),
                           "missed_reference_intervals_phase_mean":float(np.mean([x["missed_reference_intervals"] for x in phase_rows])),
                           "visibility_delay_mean_s":float(np.mean(delays)) if delays else np.nan,
                           "visibility_delay_median_s":float(np.median(delays)) if delays else np.nan,
                           "visibility_delay_q95_s":float(np.quantile(delays,.95)) if delays else np.nan,
                           "merged_detected_events_phase_mean":float(np.mean([x["merged_redetected_events"] for x in phase_rows])),
                           "split_reference_events_phase_mean":float(np.mean([x["split_reference_intervals"] for x in phase_rows])),
                           "reference_events":len(ev_after),"reference_tracks":int(ev_after.track_key.nunique()),
                           "event_matching":"overlap of sampled positive run with reconstructed reference positive interval; sensitivity/ambiguity not interpreted as true biological onset accuracy"})

    # Source-specific time/track and condition summaries, plus dimensions and units.
    pd.DataFrame(baselines).to_csv(RESULTS/"baseline_observables.csv",index=False)
    pd.DataFrame(columns).to_csv(RESULTS/"column_dictionary.csv",index=False)
    pd.DataFrame(temporal).to_csv(RESULTS/"temporal_downsampling_by_phase.csv",index=False)
    pd.DataFrame(event_summaries).to_csv(RESULTS/"temporal_effect_summary.csv",index=False)
    pd.DataFrame(dynamics).to_csv(RESULTS/"spatial_dynamics.csv",index=False)
    pd.DataFrame(noise).to_csv(RESULTS/"coordinate_noise_sensitivity.csv",index=False)
    pd.DataFrame(missing).to_csv(RESULTS/"additional_missingness_sensitivity.csv",index=False)
    pd.DataFrame(events_out).to_csv(RESULTS/"tunnermann_event_retention.csv",index=False)
    pd.DataFrame(evt_table).to_csv(RESULTS/"tunnermann_event_retention_by_phase.csv",index=False)
    clone_df.to_csv(RESULTS/"tunnermann_clone_summaries.csv",index=False)
    tunn_events.to_csv(RESULTS/"tunnermann_source_call_event_register.csv",index=False)
    tunn_tracks.to_csv(RESULTS/"tunnermann_track_activity_summary.csv",index=False)
    tunn_intervals.to_csv(RESULTS/"tunnermann_interburst_intervals.csv",index=False)
    tunn_signal_acf.to_csv(RESULTS/"tunnermann_signal_autocorrelation.csv",index=False)
    tunn_cluster.to_csv(RESULTS/"tunnermann_burst_clustering.csv",index=False)

    cross, applicability = cross_study_and_applicability(baselines,dynamics)
    make_figures(baselines,temporal,dynamics,noise,missing,events_out)
    make_final_figures(cross,applicability)
    make_tunnermann_kinetics_figures(tunn_intervals,tunn_signal_acf)
    manifest={"phase":"5.5","analysis_timestamp_local":"2026-12-16","status":"numerical external analyses completed for supported observables; source-replication limits remain",
              "seed":SEED,"bootstrap_resamples":BOOT,"missingness_noise_mc_replicates":MC,
              "input_integrity_manifest":"results/external_validation/source_file_audit.json","preflight_recursive_discovery":"pathlib.Path.rglob('*.csv'); expected-file allowlist and .part/artifact exclusion",
              "datasets":list(baselines),"analysis_boundaries":{"yang_calls":"continuous MS2 signals; no binary calls or LSTM onset prediction reconstructed","sabate":"spatial-only TAD-anchor distances","tunnermann":"source-supplied spotdetected calls; transcript-only"},
              "synthetic_labels_used_for_experimental_data":False,"raw_data_modified":False,"figures":sorted(p.name for p in FIGURES.iterdir() if p.is_file())}
    (RESULTS/"analysis_manifest.json").write_text(json.dumps(manifest,indent=2,default=json_scalar),encoding="utf-8")
    print(f"Phase 5.5 analyses completed: {len(baselines)} dataset-condition summaries; {len(temporal)} phase-offset rows; {len(noise)} noise rows; {len(missing)} missingness metric rows; {len(events_out)} Tunnermann event summaries.")
    return 0


def json_scalar(x):
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,(np.floating,)): return float(x)
    if isinstance(x,(np.bool_,)): return bool(x)
    return str(x)


def column_definition(dataset: str, col: str) -> tuple[str,str]:
    if col == "_distance_nm":
        return "nanometres (derived, analysis-only)", "Euclidean or source-reported distance copied into a common nm analysis column; not present in the original CSV schema"
    if dataset.startswith("Yang"):
        defs={"identifier":("source trace path","identifier linking observations to an exported E-P/MS2 trace"),"time (s)":("seconds","absolute elapsed acquisition time in seconds"),"frame":("frame index","absolute acquisition frame index"),
              "3D_distance (nm)":("nanometres","Euclidean separation of enhancer and promoter fluorescent labels"),
              "enh_x (nm)":("nanometres","enhancer-label x coordinate"),"enh_y (nm)":("nanometres","enhancer-label y coordinate"),"enh_z (nm)":("nanometres","enhancer-label z coordinate"),
              "pro_x (nm)":("nanometres","promoter-label x coordinate"),"pro_y (nm)":("nanometres","promoter-label y coordinate"),"pro_z (nm)":("nanometres","promoter-label z coordinate"),
              "intensity (au)":("arbitrary units","raw nascent MS2 reporter intensity"),"corrected_intensity (au)":("arbitrary units","MS2 intensity after background subtraction and decay/photobleaching correction")}
        return defs.get(col,("not documented","unresolved source field"))
    if dataset.startswith("Sabate"):
        if col in {"Spot_1_X","Spot_1_Y","Spot_1_Z","Spot_2_X","Spot_2_Y","Spot_2_Z","Distance","precision_Distance","Precision_1_X","Precision_1_Y","Precision_1_Z","Precision_2_X","Precision_2_Y","Precision_2_Z"}:
            return "micrometres (µm)",{"Distance":"3D separation between fluorescent TAD-anchor spots","precision_Distance":"localization precision of the distance; source-provided", "Score":"weight associated with precision_Distance"}.get(col,f"coordinate or localization-precision field for {col}")
        if col=="Frame":return "frame index","frame of the paired fluorescent-spot observation"
        if col=="Score":return "source-defined weight","weight associated with precision_Distance for source analyses"
        if col=="Track_pair":return "identifier","source track-pair identifier"
        if col=="Track_1_id":return "identifier","trajectory identifier for spot 1"
        if col=="Track_1_id.1":return "identifier","trajectory identifier for spot 2; pandas-renamed duplicate source header"
        return "not documented","source column; interpretation pending"
    defs={"unique_id":("track identifier","identifier for a tracked transcription-site intensity trace"),"clone":("clone label","source clone name; exact genomic-condition mapping must be joined to article supplement"),"frame":("frame index","movie frame index; nominal physical cadence is 30 s per source article"),
          "x":("source coordinate units not stated in dataset schema","spot x coordinate"),"y":("source coordinate units not stated in dataset schema","spot y coordinate"),
          "mean_spot":("arbitrary intensity units","raw mean spot intensity"),"mean_spot_bleach":("arbitrary intensity units","mean spot intensity after bleaching correction"),
          "corrected_intensity":("arbitrary intensity units","spot intensity after removal of local background; source-defined reporter trace"),
          "mean_localbackground":("arbitrary intensity units","raw local-background mean intensity"),"mean_localbackground_bleach":("arbitrary intensity units","local background after bleaching correction"),
          "mean_completecell":("arbitrary intensity units","mean intensity over the complete cell"),"spotdetected":("boolean source call","source Trackpy/filter spot-detection call; single-frame bursts removed during source preprocessing")}
    return defs.get(col,("not documented","source column; interpretation pending"))


def make_figures(baselines,temporal,dynamics,noise,missing,events):
    plt.rcParams.update({"font.size":9,"axes.titlesize":10,"figure.dpi":120})
    # 1. Acquired dataset characteristics
    b=pd.DataFrame(baselines)
    fig,ax=plt.subplots(figsize=(9,4.8))
    names=b.dataset.tolist(); y=np.arange(len(names))
    ax.barh(y,b.rows,color=["#277da1" if n.startswith("Yang") else "#43aa8b" if n.startswith("Sabate") else "#f8961e" for n in names])
    ax.set_yticks(y,names); ax.invert_yaxis(); ax.set_xlabel("Observed CSV rows (record count)"); ax.set_title("External dataset record counts by source condition")
    fig.tight_layout(); fig.savefig(FIGURES/"01_dataset_characteristics.png",dpi=300); fig.savefig(FIGURES/"01_dataset_characteristics.svg"); plt.close(fig)
    # 2. temporal retained frame/spatial observations and paired distance deviation
    t=pd.DataFrame(temporal)
    for metric,field,title,unit in [("spatial","spatial_retention","Valid spatial observation retention","fraction"),("frame","frame_row_retention","Frame-row retention","fraction")]:
        fig,ax=plt.subplots(figsize=(8.8,5))
        for ds,g in t.groupby("dataset",sort=False):
            summary=g.groupby("interval_seconds")[field].agg(["mean","min","max"]).reset_index()
            ax.plot(summary.interval_seconds,summary["mean"],marker="o",label=ds)
            ax.fill_between(summary.interval_seconds,summary["min"],summary["max"],alpha=.1)
        ax.set_xscale("log"); ax.set_ylim(0,1.03); ax.set_xlabel("Sampling interval (s; log scale)"); ax.set_ylabel(unit); ax.set_title(title+" (line: phase mean; ribbon: phase range)"); ax.legend(fontsize=7,loc="best")
        fig.tight_layout(); fig.savefig(FIGURES/f"02_{metric}_retention_vs_cadence.png",dpi=300); fig.savefig(FIGURES/f"02_{metric}_retention_vs_cadence.svg"); plt.close(fig)
    # 3. paired track distance mean change by downsampling, with 95% track bootstrap interval
    es=pd.DataFrame([r for r in []])
    eff=pd.read_csv(RESULTS/"temporal_effect_summary.csv") if (RESULTS/"temporal_effect_summary.csv").exists() else pd.DataFrame()
    if len(eff):
        fig,ax=plt.subplots(figsize=(8.5,5))
        for ds,g in eff.groupby("dataset",sort=False):
            ax.plot(g.interval_seconds,g.mean_phase_averaged_track_distance_change_nm,marker="o",label=ds)
            ax.fill_between(g.interval_seconds,g.track_bootstrap_ci_low_nm,g.track_bootstrap_ci_high_nm,alpha=.12)
        ax.axhline(0,color="black",linewidth=.8); ax.set_xscale("log"); ax.set_xlabel("Sampling interval (s)"); ax.set_ylabel("Paired within-track mean distance change (nm)")
        ax.set_title("Temporal subsampling: distance summaries vs observed baseline\nShading: trajectory bootstrap 95% CI; phase variation separately tabulated"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(FIGURES/"03_temporal_distance_effect.png",dpi=300); fig.savefig(FIGURES/"03_temporal_distance_effect.svg"); plt.close(fig)
    # 4. spatial dynamics at actual physical lags
    d=pd.DataFrame(dynamics)
    if len(d):
        for field,label in [("acf_mean_track_weighted","Within-track distance ACF"),("msd_mean_pair_weighted_nm2","Distance-magnitude MSD (nm²)")]:
            fig,ax=plt.subplots(figsize=(8.5,5))
            for ds,g in d.groupby("dataset",sort=False):
                ax.plot(g.lag_seconds,g[field],marker="o",label=ds)
            ax.set_xlabel("Physical lag (s; exact frame pairs)"); ax.set_ylabel(label); ax.set_title(label+" by source condition"); ax.legend(fontsize=7)
            fig.tight_layout(); fig.savefig(FIGURES/f"04_{field}.png",dpi=300); fig.savefig(FIGURES/f"04_{field}.svg"); plt.close(fig)
    # 5. coordinate perturbation effect
    ndf=pd.DataFrame(noise)
    if len(ndf):
        fig,ax=plt.subplots(figsize=(8.5,5))
        for ds,g in ndf.groupby("dataset",sort=False):
            ax.errorbar(g.noise_sd_per_relative_axis_nm,g.rmse_nm_mc_mean,yerr=1.96*g.rmse_nm_mc_se,marker="o",label=ds)
        ax.set_xlabel("Added relative-coordinate noise SD per axis (nm)"); ax.set_ylabel("RMSE of perturbed vs source-derived distance (nm)")
        ax.set_title("Hypothetical added coordinate uncertainty\nBars: Monte Carlo mean ± 1.96 MC SE; original missingness preserved"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(FIGURES/"05_coordinate_noise_rmse.png",dpi=300); fig.savefig(FIGURES/"05_coordinate_noise_rmse.svg"); plt.close(fig)
    # 6. additional missingness selection sensitivity
    m=pd.DataFrame(missing)
    if len(m):
        metric=m[m.metric=="mean_track_distance_shift_nm"]
        fig,ax=plt.subplots(figsize=(9,5.2))
        for (ds,pattern),g in metric.groupby(["dataset","pattern"],sort=False):
            ax.plot(g.target_additional_removal_fraction*100,g["mean"],marker="o",label=f"{ds}: {pattern}")
        ax.axhline(0,color="black",linewidth=.8); ax.set_xlabel("Additional spatial observations removed (%)"); ax.set_ylabel("Mean per-track distance-mean shift (nm)")
        ax.set_title("Additional missingness sensitivity\nLines show mean; intervals/MC uncertainty are in the result table"); ax.legend(fontsize=6,ncol=2)
        fig.tight_layout(); fig.savefig(FIGURES/"06_missingness_sensitivity.png",dpi=300); fig.savefig(FIGURES/"06_missingness_sensitivity.svg"); plt.close(fig)
    # 7. Tunnermann event visibility and delay
    e=pd.DataFrame(events)
    if len(e):
        fig,ax=plt.subplots(figsize=(7.8,4.8))
        ax.plot(e.interval_seconds,e.interval_detectability_phase_mean,marker="o",label="Reference interval detectable")
        ax.plot(e.interval_seconds,e.exact_onset_retention_phase_mean,marker="s",label="Exact observed onset frame retained")
        ax.set_xscale("log"); ax.set_ylim(0,1.03); ax.set_xlabel("Sampling interval (s)"); ax.set_ylabel("Fraction of reconstructed reference events")
        ax.set_title("Tünnermann source-call event retention across sampling phases"); ax.legend()
        fig.tight_layout(); fig.savefig(FIGURES/"07_tunnermann_event_retention.png",dpi=300); fig.savefig(FIGURES/"07_tunnermann_event_retention.svg"); plt.close(fig)
        fig,ax=plt.subplots(figsize=(7.8,4.8))
        ax.plot(e.interval_seconds,e.visibility_delay_median_s,marker="o",label="Median visibility delay")
        ax.plot(e.interval_seconds,e.visibility_delay_q95_s,marker="s",label="95th percentile visibility delay")
        ax.set_xscale("log"); ax.set_xlabel("Sampling interval (s)"); ax.set_ylabel("Delay from observed reference onset to first sampled positive (s)")
        ax.set_title("Observed event visibility delay; not error from latent biological onset"); ax.legend()
        fig.tight_layout(); fig.savefig(FIGURES/"08_tunnermann_visibility_delay.png",dpi=300); fig.savefig(FIGURES/"08_tunnermann_visibility_delay.svg"); plt.close(fig)


def make_final_figures(cross: pd.DataFrame, applicability: pd.DataFrame) -> None:
    if len(applicability):
        fig,ax=plt.subplots(figsize=(9,5.2))
        labels=[]
        for i,row in applicability.iterrows():
            labels.append(f"{row.dataset_condition}: {row.feature}")
            ax.plot([row.synthetic_q05,row.synthetic_q95],[i,i],color="#7b2cbf",lw=4,alpha=.65)
            ax.plot(row.synthetic_median,i,"|",color="#3c096c",markersize=10)
            ax.plot(row.empirical_value,i,"o",color="#d00000",markersize=4)
        ax.set_yticks(range(len(labels)),labels,fontsize=7)
        ax.set_xlabel("Feature value (metric-specific units; see table)")
        ax.set_title("Experimental feature values against synthetic marginal ranges\nPurple: synthetic 5th–95th percentile; red: empirical; descriptive applicability only")
        fig.tight_layout(); fig.savefig(FIGURES/"09_synthetic_applicability_ranges.png",dpi=300); fig.savefig(FIGURES/"09_synthetic_applicability_ranges.svg"); plt.close(fig)
    if len(cross):
        studies=list(dict.fromkeys(cross.study))
        mat=np.array([[int("spatial" in str(x).lower() or "XYZ" in str(x)) for x in cross.modalities],
                      [int("transcription" in str(x).lower() or "MS2" in str(x)) for x in cross.modalities]])
        fig,ax=plt.subplots(figsize=(8.5,3.8))
        ax.imshow(mat,aspect="auto",cmap="YlGnBu",vmin=0,vmax=1)
        ax.set_xticks(range(len(cross)),cross.dataset_condition,rotation=55,ha="right",fontsize=7)
        ax.set_yticks([0,1],["Spatial observable","Transcription observable"])
        ax.set_title("Study-specific measurement eligibility; no cross-study pooling")
        for y in range(mat.shape[0]):
            for x in range(mat.shape[1]): ax.text(x,y,"yes" if mat[y,x] else "no",ha="center",va="center",fontsize=6)
        fig.tight_layout(); fig.savefig(FIGURES/"10_cross_study_measurement_eligibility.png",dpi=300); fig.savefig(FIGURES/"10_cross_study_measurement_eligibility.svg"); plt.close(fig)


def make_tunnermann_kinetics_figures(intervals: pd.DataFrame, acf: pd.DataFrame) -> None:
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    if len(intervals):
        values=intervals.onset_to_onset_interval_s.to_numpy(dtype=float)
        values=values[np.isfinite(values)]
        if len(values): axes[0].hist(values,bins=30,color="#f8961e",alpha=.85)
    axes[0].set_xlabel("Observed onset-to-onset interval (s)"); axes[0].set_ylabel("Inter-burst intervals")
    axes[0].set_title("Tünnermann source-call inter-burst intervals")
    if len(acf): axes[1].plot(acf.lag_seconds,acf.acf_equal_track_mean,marker="o",color="#277da1")
    axes[1].set_xlabel("Lag (s; exact frame pairs)"); axes[1].set_ylabel("Corrected-signal ACF")
    axes[1].set_title("Corrected reporter signal persistence")
    fig.suptitle("Tünnermann processed tracks; first 120 frames excluded; source calls and signal only")
    fig.tight_layout(); fig.savefig(FIGURES/"11_tunnermann_reporter_kinetics.png",dpi=300); fig.savefig(FIGURES/"11_tunnermann_reporter_kinetics.svg"); plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
