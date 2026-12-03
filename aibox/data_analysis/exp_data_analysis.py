import argparse
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns

try:
    from statsmodels.nonparametric.smoothers_lowess import lowess
    HAS_LOWESS = True
except ImportError:
    HAS_LOWESS = False
    warnings.warn("statsmodels not installed; falling back to rolling mean instead of LOESS.")

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")


# 1. CONFIGURATION

DEFAULT_RESULTS_DIR = Path(r"<insert_path_here>")

TASK_ORDER = ["grasping", "multiple_objects", "depth_navigation"]
TASK_LABELS = {
    "grasping": "Grasping",
    "multiple_objects": "Multiple Objects",
    "depth_navigation": "Depth Navigation",
}

# Optional: populate with participant IDs (e.g. {1, 2}) to enable Expert vs. Naive grouping.
# Leave empty to analyze all participants without an Expertise split.
EXPERT_IDS: set[int] = set()

PALETTE_CONDITION = {"auditory": "#0475d4", "tactile": "#fdb338"}
PALETTE_GROUP = {"Expert": "#fdb338", "Naive": "#0475d4"}
PALETTE_GROUP_FILL = {"Expert": "#f7c674", "Naive": "#3e8dcf"}
PALETTE_OKABE_ITO = {"y": "#009E73", "n": "#D55E00"}

DETECTION_FRAME_DROP_THRESHOLD = 10   # >=10 consecutive missed frames
TRACKING_POSITION_THRESHOLD = 90.0    # >90 px x-jump between consecutive detected frames

REQUIRED_NEW_TRIAL_COLS = {"move_back_signal_n", "move_back_manual_n", "belt_cmds_blocked"}


# 2. DATA LOADING (NEW SCHEMA ONLY)

def parse_semicolon_floats(val) -> np.ndarray:
    """Parses semicolon-delimited floats (e.g. '1.2;3.4') into a numpy array."""
    if pd.isna(val):
        return np.array([], dtype=float)
    if isinstance(val, (int, float)):
        return np.array([float(val)])
    cleaned = str(val).strip()
    if not cleaned:
        return np.array([], dtype=float)
    try:
        return np.array([float(x) for x in cleaned.split(";") if x.strip() != ""], dtype=float)
    except ValueError:
        return np.array([], dtype=float)


def load_new_sessions(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads all new-schema session files (*_trials.csv, *_frames.csv, *_config.json)
    found under `results_dir`. Legacy / pilot files lacking `REQUIRED_NEW_TRIAL_COLS`
    are automatically skipped.
    """
    trial_files = sorted(results_dir.rglob("participant_*_trials.csv"))
    print(f"Searching in: {results_dir}")
    print(f"Found {len(trial_files)} trial file(s) total.")

    trial_dfs = []
    frame_dfs = []
    config_rows = []
    skipped = []

    for tf in trial_files:
        # Read header first to verify this file uses the new experiment.py schema
        cols = set(pd.read_csv(tf, nrows=0).columns)
        if not REQUIRED_NEW_TRIAL_COLS.issubset(cols):
            skipped.append(tf.name)
            continue

        session_id = tf.name.replace("_trials.csv", "")
        tdf = pd.read_csv(tf, na_values=["NA", ""], keep_default_na=True, dtype={"obstacle_layout": str})
        tdf["session_id"] = session_id
        trial_dfs.append(tdf)

        # Load matching frames CSV if present
        ff = tf.with_name(f"{session_id}_frames.csv")
        if ff.exists():
            fdf = pd.read_csv(ff, na_values=["NA", ""], keep_default_na=True)
            fdf["session_id"] = session_id
            frame_dfs.append(fdf)

        # Load matching config JSON if present
        cf = tf.with_name(f"{session_id}_config.json")
        if cf.exists():
            try:
                cfg = json.loads(cf.read_text())
                config_rows.append(
                    {
                        "session_id": session_id,
                        "participant": cfg.get("participant"),
                        "script_version": cfg.get("script_version"),
                        "metric": cfg.get("metric"),
                        "calibration_source": cfg.get("calibration_source"),
                        "orders": json.dumps(cfg.get("orders")),
                        "bracelet_sha": cfg.get("bracelet_sha"),
                        "experiment_sha": cfg.get("experiment_sha"),
                    }
                )
            except Exception as exc:
                warnings.warn(f"Could not parse {cf.name}: {exc}")

    if skipped:
        print(f"Skipped {len(skipped)} legacy/pilot file(s): {skipped}")

    if not trial_dfs:
        raise FileNotFoundError(
            f"No new-schema participant_*_trials.csv files found under {results_dir}."
        )

    trials_df = pd.concat(trial_dfs, ignore_index=True)
    frames_df = pd.concat(frame_dfs, ignore_index=True) if frame_dfs else pd.DataFrame()
    configs_df = pd.DataFrame(config_rows)

    print(f"Loaded {len(trial_dfs)} new session(s): {len(trials_df)} trials, {len(frames_df)} frames.")
    return trials_df, frames_df, configs_df


# 3. FEATURE ENGINEERING & FRAME AGGREGATION

def count_consecutive_zeros(arr: np.ndarray, threshold: int = DETECTION_FRAME_DROP_THRESHOLD) -> int:
    if len(arr) == 0:
        return 0
    is_zero = (arr == 0).astype(int)
    padded = np.concatenate(([0], is_zero, [0]))
    diffs = np.diff(padded)
    run_lengths = np.where(diffs == -1)[0] - np.where(diffs == 1)[0]
    return int(np.sum(run_lengths >= threshold))


def calc_tracking_jumps(x_coords: np.ndarray, threshold: float = TRACKING_POSITION_THRESHOLD) -> int:
    valid = x_coords[~np.isnan(x_coords)]
    if len(valid) < 2:
        return 0
    return int(np.sum(np.abs(np.diff(valid)) > threshold))


def summarize_frames_per_trial(frames_df: pd.DataFrame) -> pd.DataFrame:
    """Computes frame-derived metrics (drops, confidence, jumps, latency) per trial."""
    if frames_df.empty:
        return pd.DataFrame()

    key_cols = ["session_id", "task", "condition", "block_global", "trial_in_condition"]
    rows = []

    for keys, grp in frames_df.groupby(key_cols, sort=False):
        grp = grp.sort_values("frame")
        is_tactile = keys[2] == "tactile"

        tgt_det = grp["target_detected"].dropna().to_numpy(dtype=float) if is_tactile else np.array([])
        tgt_conf = grp.loc[grp["target_detected"] == 1, "target_conf"].dropna().to_numpy(dtype=float) if is_tactile else np.array([])
        tgt_x = grp.loc[grp["target_detected"] == 1, "target_x"].to_numpy(dtype=float) if is_tactile else np.array([])

        n_frames = len(grp)
        jumps = calc_tracking_jumps(tgt_x) if is_tactile else np.nan
        tracking_rate = (1.0 - jumps / max(1, len(tgt_x))) if (is_tactile and len(tgt_x) > 0) else np.nan

        rows.append(
            {
                "session_id": keys[0],
                "task": keys[1],
                "condition": keys[2],
                "block_global": keys[3],
                "trial_in_condition": keys[4],
                "detection_drops": count_consecutive_zeros(tgt_det) if len(tgt_det) else np.nan,
                "confidence_average": float(np.mean(tgt_conf)) if len(tgt_conf) else np.nan,
                "tracking_jumps": jumps,
                "tracking_rate": tracking_rate,
                "mean_perceive_ms": float(grp["t_perceive_ms"].mean()) if grp["t_perceive_ms"].notna().any() else np.nan,
                "p95_perceive_ms": float(grp["t_perceive_ms"].quantile(0.95)) if grp["t_perceive_ms"].notna().any() else np.nan,
                "mean_nav_ms": float(grp["t_nav_ms"].mean()) if grp["t_nav_ms"].notna().any() else np.nan,
                "mb_signal_bursts_frames": int((grp["mb_signal_sent"].fillna(0) > 0).sum()) if is_tactile else np.nan,
                "mb_detector_frames": int((grp["move_back"].fillna(0) > 0).sum()) if is_tactile else np.nan,
                "n_logged_frames": n_frames,
            }
        )

    return pd.DataFrame(rows)


def engineer_features(trials_df: pd.DataFrame, frames_df: pd.DataFrame) -> pd.DataFrame:
    df = trials_df.copy()

    # Consistent aliases for plotting/analysis
    df["participant_id"] = df["participant"].astype(int)
    df["trial"] = df["trial_in_condition"].astype(int)
    df["key"] = df["outcome_key"].fillna("").astype(str)

    # Granular vs. grouped outcome labels
    outcome_map = {
        "y": "success",
        "n": "participant_fail",
        "f": "system_fail",
        "t": "wrong_target",
        "c": "aborted",
        "": "timeout",
    }
    df["outcome_detailed"] = df["key"].map(outcome_map).fillna("other")

    # Durations
    df["trial_duration"] = df["duration_s"]
    tactile_end = df["grasp_signal_s"].fillna(df["freezing_onset_s"]).fillna(df["trial_duration"])
    tactile_nav = tactile_end - df["navigation_onset_s"]
    auditory_nav = df["grasp_instr_s"] - df["first_instr_s"]
    df["navigation_duration"] = np.where(df["condition"] == "auditory", auditory_nav, tactile_nav)
    df["freezing_onset_duration"] = df["grasp_signal_s"] - df["freezing_onset_s"]

    # Detection aliases directly from new CSV columns
    df["detection_rate"] = df["target_detect_rate"]
    df["num_frames"] = df["n_frames"]

    # Obstacle layout labels (preserve custom strings if not y/f/n)
    layout_map = {"y": "with_obstacle", "f": "false_obstacle", "n": "no_obstacle"}
    df["trial_type"] = df["obstacle_layout"].map(layout_map).fillna(df["obstacle_layout"]).fillna("standard")

    # Parse move-back signal & manual timestamps
    sig_arrays = df["move_back_signal_times_s"].apply(parse_semicolon_floats)
    man_arrays = df["move_back_manual_times_s"].apply(parse_semicolon_floats)
    df["first_mb_signal_s"] = sig_arrays.apply(lambda a: float(a[0]) if len(a) else np.nan)
    df["first_mb_manual_s"] = man_arrays.apply(lambda a: float(a[0]) if len(a) else np.nan)

    # Merge frame-level summaries if frames.csv was loaded
    frame_summary = summarize_frames_per_trial(frames_df)
    if not frame_summary.empty:
        merge_cols = ["session_id", "task", "condition", "block_global", "trial_in_condition"]
        df = df.merge(frame_summary, on=merge_cols, how="left")
    else:
        for col in [
            "detection_drops", "confidence_average", "tracking_jumps", "tracking_rate",
            "mean_perceive_ms", "p95_perceive_ms", "mean_nav_ms",
            "mb_signal_bursts_frames", "mb_detector_frames", "n_logged_frames",
        ]:
            df[col] = np.nan

    # Optional Expertise grouping
    if EXPERT_IDS:
        df["group"] = np.where(df["participant_id"].isin(EXPERT_IDS), "Expert", "Naive")
    else:
        df["group"] = "All"

    df["task"] = pd.Categorical(df["task"], categories=TASK_ORDER, ordered=True)
    return df


def clean_and_audit(df: pd.DataFrame, frames_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Removes aborted/corrupted trials and runs data-integrity checks on new columns."""
    n_raw = len(df)
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    has_inf = np.isinf(df[numeric_cols]).any(axis=1)
    invalid_pid = df["participant_id"] < 0
    invalid_dur = df["trial_duration"] < 0
    is_aborted = df["outcome"].isin(["aborted"])

    bad_mask = has_inf | invalid_pid | invalid_dur | is_aborted
    if bad_mask.any():
        print(f"\nRemoved {bad_mask.sum()} aborted/invalid trial(s):")
        print(df.loc[bad_mask, ["session_id", "participant_id", "task", "condition", "trial", "outcome"]])

    cleaned = df.loc[~bad_mask].copy()
    print(f"\nClean trials retained: {len(cleaned)} / {n_raw}")

    # Integrity audit specific to new experiment.py guarantees
    blocked_total = int(cleaned["belt_cmds_blocked"].fillna(0).sum())
    print(f"Integrity check — total belt commands blocked during trials: {blocked_total}")
    if blocked_total > 0:
        warnings.warn("Non-zero belt_cmds_blocked detected inside running trials! Check belt gating.")

    if not frames_df.empty:
        valid_keys = set(
            zip(cleaned["session_id"], cleaned["task"], cleaned["condition"],
                cleaned["block_global"], cleaned["trial_in_condition"])
        )
        mask_f = frames_df.apply(
            lambda r: (r["session_id"], r["task"], r["condition"], r["block_global"], r["trial_in_condition"]) in valid_keys,
            axis=1,
        )
        frames_clean = frames_df.loc[mask_f].copy()
        frames_clean["task"] = pd.Categorical(frames_clean["task"], categories=TASK_ORDER, ordered=True)
    else:
        frames_clean = frames_df

    return cleaned, frames_clean


# 4. PLOTTING HELPERS & ANALYSES

def participant_palette(df: pd.DataFrame) -> dict[int, tuple]:
    pids = sorted(df["participant_id"].unique())
    colors = sns.color_palette("tab10", n_colors=max(1, len(pids)))
    return dict(zip(pids, colors))


def add_loess_or_trend(ax, x: np.ndarray, y: np.ndarray, color: str, fill_color: str):
    valid = ~(np.isnan(x) | np.isnan(y))
    x_v, y_v = x[valid], y[valid]
    if len(x_v) < 3:
        return

    if HAS_LOWESS:
        smoothed = lowess(y_v, x_v, frac=0.6)
        sx, sy = smoothed[:, 0], smoothed[:, 1]
    else:
        s = pd.Series(y_v, index=x_v).sort_index()
        sy = s.rolling(window=max(2, len(s) // 3), min_periods=1, center=True).mean().values
        sx = s.index.values

    ax.plot(sx, sy, color=color, linestyle="--", linewidth=1.2)
    std_err = np.nanstd(y_v - np.interp(x_v, sx, sy))
    ax.fill_between(sx, sy - std_err, sy + std_err, color=fill_color, alpha=0.25)



# 4.1 Success Rate Plots

def plot_success_by_single_task(df: pd.DataFrame, task_name: str, title_label: str, plots_dir: Path, filename: str):
    sub = df[df["task"] == task_name].copy()
    if sub.empty:
        return

    summary = (
        sub.groupby(["participant_id", "condition"], observed=True)
        .agg(
            success_count=("outcome", lambda x: (x == "success").sum()),
            total_trials=("outcome", "count"),
        )
        .reset_index()
    )
    summary["success_pct"] = (summary["success_count"] / summary["total_trials"]) * 100

    fig, ax = plt.subplots(figsize=(max(7, summary["participant_id"].nunique() * 1.4), 5))
    sns.barplot(
        data=summary,
        x="participant_id",
        y="success_pct",
        hue="condition",
        palette=PALETTE_CONDITION,
        edgecolor="black",
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=3, fontsize=9)

    ax.set_title(f"Success Percentage by Participant in {title_label} Task\n", fontsize=13)
    ax.set_xlabel("Participant ID")
    ax.set_ylabel("Success (%)\n")
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.legend(title="Condition")
    sns.despine()
    plt.tight_layout()
    fig.savefig(plots_dir / filename, dpi=600)
    plt.show()


def plot_success_across_tasks(df: pd.DataFrame, plots_dir: Path):
    print("\n--- Success Count by Task & Condition ---")
    task_summary = (
        df.groupby(["task", "condition"], observed=True)
        .agg(
            success_count=("outcome", lambda x: (x == "success").sum()),
            n=("outcome", "count"),
            grasp_sent_n=("grasp_sent", lambda x: int((x == 1).sum())),
            success_no_signal_kept=("success_no_signal", lambda x: int((x == 1).sum())),
            success_no_signal_rejected=("outcome", lambda x: int((x == "success_no_signal_rejected").sum())),
        )
        .reset_index()
    )
    task_summary["success_pct"] = (task_summary["success_count"] / task_summary["n"] * 100).round(2)
    print(task_summary.to_string(index=False))

    # Per-participant percentages first so N > 1 shows mean +/- SD across participants
    per_p = (
        df.groupby(["task", "condition", "participant_id"], observed=True)
        .agg(
            success_count=("outcome", lambda x: (x == "success").sum()),
            total_trials=("outcome", "count"),
        )
        .reset_index()
    )
    per_p["success_pct"] = (per_p["success_count"] / per_p["total_trials"]) * 100
    per_p["task_label"] = per_p["task"].map(TASK_LABELS)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.barplot(
        data=per_p,
        x="task_label",
        y="success_pct",
        hue="condition",
        palette=PALETTE_CONDITION,
        edgecolor="black",
        errorbar="sd" if per_p["participant_id"].nunique() > 1 else None,
        capsize=0.1,
        ax=ax,
    )
    if per_p["participant_id"].nunique() > 1:
        sns.stripplot(
            data=per_p,
            x="task_label",
            y="success_pct",
            hue="condition",
            palette=PALETTE_CONDITION,
            dodge=True,
            jitter=0.12,
            edgecolor="black",
            linewidth=0.6,
            size=5,
            legend=False,
            ax=ax,
        )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=3, fontsize=9)

    ax.set_title("Success Percentage by Task & Condition\n", fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("Success (%)\n")
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.legend(title="Condition")
    sns.despine()
    plt.tight_layout()
    fig.savefig(plots_dir / "success.jpeg", dpi=600)
    plt.show()



# 4.2 Detection Rate Over Trials & Normalized Frame Progress (frames.csv)

def plot_detection_rate_over_trials(df: pd.DataFrame, task_name: str, plots_dir: Path, filename: str):
    sub = df[
        (df["task"] == task_name)
        & (df["condition"] == "tactile")
        & (df["key"].isin(["y", "n"]))
        & (df["detection_rate"].notna())
    ].copy()

    if sub.empty:
        print(f"No tactile detection-rate data available for '{task_name}'.")
        return

    print(f"\nMean Tactile Detection Rate in {task_name} by outcome key:")
    print(sub.groupby("key")["detection_rate"].agg(["count", "mean", "std"]))

    max_trial = int(sub["trial"].max())
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, sharey=True)

    for ax, (k, label) in zip(axes, [("y", "Successful Trials"), ("n", "Failed Trials")]):
        k_df = sub[sub["key"] == k].sort_values("trial")
        c_line = PALETTE_OKABE_ITO[k]

        if not k_df.empty:
            binned = k_df.groupby("trial", as_index=False)["detection_rate"].mean()
            ax.plot(binned["trial"], binned["detection_rate"], marker="o", color=c_line, linewidth=1.8, label="Target Detection Rate")
            add_loess_or_trend(ax, binned["trial"].values, binned["detection_rate"].values, "black", c_line)

            if k_df["hand_detect_rate"].notna().any():
                hand_binned = k_df.groupby("trial", as_index=False)["hand_detect_rate"].mean()
                ax.plot(
                    hand_binned["trial"], hand_binned["hand_detect_rate"],
                    marker="s", linestyle=":", color="#555555", alpha=0.85, label="Hand Detection Rate",
                )
            ax.legend(loc="lower right", frameon=True, fontsize=8)

        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylabel("Detection (%)")
        ax.set_ylim(0.0, 1.1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))

    axes[-1].set_xlabel(f"\nTrial in Condition (1 - {max_trial})")
    axes[-1].set_xticks(range(1, max_trial + 1))
    fig.suptitle(f"Detection Percentage Over Trials ({TASK_LABELS.get(task_name, task_name)})", fontsize=13)
    plt.tight_layout()
    fig.savefig(plots_dir / filename, dpi=600)
    plt.show()


def plot_frame_binned_detection(
    trials_df: pd.DataFrame,
    frames_df: pd.DataFrame,
    task_name: str,
    plots_dir: Path,
    nav_only: bool = False,
):
    """
    New-schema replacement for the 50-bin normalized frame progression plot using *_frames.csv.
    """
    if frames_df.empty:
        return

    meta = trials_df[
        (trials_df["task"] == task_name)
        & (trials_df["condition"] == "tactile")
        & (trials_df["key"].isin(["y", "n"]))
    ][["session_id", "task", "condition", "block_global", "trial_in_condition", "key", "navigation_onset_s", "grasp_signal_s", "duration_s"]]

    if meta.empty:
        return

    merged = frames_df.merge(
        meta,
        on=["session_id", "task", "condition", "block_global", "trial_in_condition"],
        how="inner",
    )
    if merged.empty:
        return

    records = []
    for _, grp in merged.groupby(["session_id", "block_global", "trial_in_condition"]):
        key = grp["key"].iloc[0]
        if nav_only:
            t0 = grp["navigation_onset_s"].iloc[0]
            t1 = grp["grasp_signal_s"].iloc[0]
            if pd.isna(t0):
                continue
            t1 = grp["duration_s"].iloc[0] if pd.isna(t1) else t1
            grp = grp[(grp["t_rel_s"] >= t0) & (grp["t_rel_s"] <= t1)]
        if len(grp) < 2:
            continue

        t_min, t_max = grp["t_rel_s"].min(), grp["t_rel_s"].max()
        span = max(t_max - t_min, 1e-6)
        progress = (grp["t_rel_s"] - t_min) / span
        bins = pd.cut(progress, bins=np.linspace(0, 1, 51), labels=False, include_lowest=True) + 1

        for b, td, hd in zip(bins, grp["target_detected"], grp["hand_detected"]):
            if pd.notna(b):
                records.append({"key": key, "frame_bin": int(b), "target_detected": td, "hand_detected": hd})

    if not records:
        return

    long_df = pd.DataFrame(records)
    summary = long_df.groupby(["frame_bin", "key"], as_index=False)[["target_detected", "hand_detected"]].mean()

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, sharey=True)
    for ax, (k, label) in zip(axes, [("y", "Successful Trials"), ("n", "Failed Trials")]):
        k_df = summary[summary["key"] == k].sort_values("frame_bin")
        c = PALETTE_OKABE_ITO[k]
        if not k_df.empty:
            ax.plot(k_df["frame_bin"], k_df["target_detected"], color=c, linewidth=1.6, label="Target")
            add_loess_or_trend(ax, k_df["frame_bin"].values, k_df["target_detected"].values, c, c)
            ax.plot(k_df["frame_bin"], k_df["hand_detected"], color="#555555", linestyle=":", linewidth=1.3, label="Hand")
            ax.legend(loc="lower right", frameon=True, fontsize=8)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylabel("Detection (%)")
        ax.set_ylim(0.0, 1.12)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))

    axes[-1].set_xticks([0, 10, 20, 30, 40, 50])
    axes[-1].set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    phase = "Navigation Progress" if nav_only else "Trial Progress"
    axes[-1].set_xlabel(f"\n{phase} (50 time-normalized bins)")
    fig.suptitle(f"Frame-by-Frame Detection Over {phase} ({TASK_LABELS.get(task_name, task_name)})", fontsize=13)
    plt.tight_layout()
    suffix = "nav" if nav_only else "trial"
    fig.savefig(plots_dir / f"dr_frames_{task_name}_{suffix}.jpeg", dpi=600)
    plt.show()



# 4.3 Detection by Outcome, Correlations, & Navigation/Trial Durations

def plot_detection_by_outcome(df: pd.DataFrame, plots_dir: Path):
    sub = df[
        (df["condition"] == "tactile")
        & (df["outcome_detailed"].isin(["success", "participant_fail"]))
        & (df["detection_rate"].notna())
    ].copy()

    if sub.empty:
        return

    print("\n--- Tactile Target Detection Rate by Outcome ---")
    print(sub.groupby("outcome_detailed")["detection_rate"].agg(["count", "mean", "std"]))

    use_group = bool(EXPERT_IDS) and sub["group"].nunique() > 1
    order = ["success", "participant_fail"]

    fig, ax = plt.subplots(figsize=(7, 5))
    if use_group:
        sns.violinplot(data=sub, x="outcome_detailed", y="detection_rate", hue="group", order=order,
                       palette=PALETTE_GROUP_FILL, inner=None, alpha=0.4, cut=0, ax=ax)
        sns.boxplot(data=sub, x="outcome_detailed", y="detection_rate", hue="group", order=order,
                    width=0.18, palette=PALETTE_GROUP, boxprops=dict(edgecolor="black"), showfliers=False, ax=ax)
        sns.stripplot(data=sub, x="outcome_detailed", y="detection_rate", hue="group", order=order,
                      palette=PALETTE_GROUP, dodge=True, jitter=0.15, size=5, alpha=0.65, legend=False, ax=ax)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[:2], labels[:2], title="Expertise")
    else:
        pal = {"success": PALETTE_OKABE_ITO["y"], "participant_fail": PALETTE_OKABE_ITO["n"]}
        sns.violinplot(data=sub, x="outcome_detailed", y="detection_rate", order=order,
                       palette=pal, inner=None, alpha=0.25, cut=0, ax=ax)
        sns.boxplot(data=sub, x="outcome_detailed", y="detection_rate", order=order,
                    width=0.2, palette=pal, boxprops=dict(edgecolor="black"), showfliers=False, ax=ax)
        sns.stripplot(data=sub, x="outcome_detailed", y="detection_rate", order=order,
                      color="black", jitter=0.12, size=5, alpha=0.65, ax=ax)

    ax.set_title("Target Detection Percentage by Outcome (Tactile)\n", fontsize=13)
    ax.set_xlabel("")
    ax.set_xticklabels(["Success", "Fail"])
    ax.set_ylabel("Detections (%)\n")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    sns.despine()
    plt.tight_layout()
    fig.savefig(plots_dir / "detections.jpeg", dpi=600)
    plt.show()


def compute_correlations(df: pd.DataFrame):
    print("\n--- Correlation: Success vs. Detection Rates (Tactile, excl. system_fail) ---")
    for task_name in TASK_ORDER:
        cor_data = df[
            (df["condition"] == "tactile")
            & (df["outcome_detailed"] != "system_fail")
            & (df["task"] == task_name)
        ].copy()
        cor_data["success"] = (cor_data["outcome_detailed"] == "success").astype(int)

        def safe_pearson(col: str) -> tuple[float, float]:
            sub = cor_data[["success", col]].dropna()
            if len(sub) < 3 or sub["success"].nunique() < 2 or sub[col].nunique() < 2:
                return np.nan, np.nan
            r, p = stats.pearsonr(sub["success"], sub[col])
            return float(r), float(p)

        r_tgt, p_tgt = safe_pearson("detection_rate")
        r_hnd, p_hnd = safe_pearson("hand_detect_rate")
        print(
            f"Task: {TASK_LABELS[task_name]:<18} | "
            f"Target det r = {r_tgt: .3f} (p={p_tgt: .3f}) | "
            f"Hand det r = {r_hnd: .3f} (p={p_hnd: .3f})"
        )


def plot_durations(df: pd.DataFrame, plots_dir: Path):
    sub = df[df["outcome"] == "success"].copy()
    if sub.empty:
        return

    for metric, title, fname in [
        ("navigation_duration", "Navigation Duration per Task & Condition (Successful Trials)", "navigation_duration.jpeg"),
        ("trial_duration", "Total Trial Duration per Task & Condition (Successful Trials)", "trial_duration.jpeg"),
    ]:
        m_df = sub[sub[metric].notna()].copy()
        if m_df.empty:
            continue

        print(f"\n--- {title} ---")
        summary = (
            m_df.groupby(["task", "condition"], observed=True)[metric]
            .agg(["count", "mean", "median", "std"])
            .reset_index()
        )
        print(summary.to_string(index=False))

        # Auditory vs Tactile Mann-Whitney U test per task
        for t in TASK_ORDER:
            a = m_df[(m_df["task"] == t) & (m_df["condition"] == "auditory")][metric]
            tac = m_df[(m_df["task"] == t) & (m_df["condition"] == "tactile")][metric]
            if len(a) >= 2 and len(tac) >= 2:
                u_stat, p_val = stats.mannwhitneyu(a, tac, alternative="two-sided")
                print(f"  {TASK_LABELS[t]:<18}: Mann-Whitney U={u_stat:.1f}, p={p_val:.4f}")

        m_df["task_label"] = m_df["task"].map(TASK_LABELS)
        fig, ax = plt.subplots(figsize=(8.5, 5))
        sns.boxplot(
            data=m_df,
            x="task_label",
            y=metric,
            hue="condition",
            palette=PALETTE_CONDITION,
            showfliers=False,
            boxprops=dict(edgecolor="black", alpha=0.85),
            ax=ax,
        )
        sns.stripplot(
            data=m_df,
            x="task_label",
            y=metric,
            hue="condition",
            palette=PALETTE_CONDITION,
            dodge=True,
            jitter=0.16,
            size=5,
            alpha=0.7,
            edgecolor="black",
            linewidth=0.5,
            legend=False,
            ax=ax,
        )
        ax.set_title(f"{title}\n", fontsize=13)
        ax.set_xlabel("")
        ax.set_ylabel("Duration (s)\n")
        ax.legend(title="Condition")
        sns.despine()
        plt.tight_layout()
        fig.savefig(plots_dir / fname, dpi=600)
        plt.show()



# 4.4 New-Schema Analyses: Move-Back, Tactile Signal Health, & Runtime Timing

def analyze_depth_navigation_move_back(df: pd.DataFrame, plots_dir: Path):
    dn = df[df["task"] == "depth_navigation"].copy()
    if dn.empty:
        return

    print("\n--- Depth Navigation: Move-Back & Obstacle Summary ---")
    summary = (
        dn.groupby(["condition", "trial_type"], observed=True)
        .agg(
            trials=("outcome", "count"),
            success_n=("outcome", lambda x: int((x == "success").sum())),
            obstacle_rate_mean=("obstacle_frame_rate", "mean"),
            det_mb_episodes=("n_move_back", "mean"),
            det_mb_time_s=("move_back_s", "mean"),
            sig_mb_episodes=("move_back_signal_n", "mean"),
            manual_mb_marks=("move_back_manual_n", "mean"),
        )
        .reset_index()
    )
    print(summary.round(3).to_string(index=False))

    # Compare detector episodes vs. belt signal episodes vs. manual M marks in tactile trials
    tac = dn[dn["condition"] == "tactile"].copy()
    if tac.empty:
        return

    melted = tac.melt(
        id_vars=["participant_id", "trial", "outcome_detailed"],
        value_vars=["n_move_back", "move_back_signal_n", "move_back_manual_n"],
        var_name="source",
        value_name="episodes",
    ).dropna(subset=["episodes"])

    if melted.empty:
        return

    label_map = {
        "n_move_back": "Detector (>=0.5s)",
        "move_back_signal_n": "Belt Signal (2.0s gap)",
        "move_back_manual_n": "Manual (M key)",
    }
    melted["source_label"] = melted["source"].map(label_map)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    sns.boxplot(data=melted, x="source_label", y="episodes", color="#f7c674", showfliers=False,
                boxprops=dict(edgecolor="black"), ax=ax)
    sns.stripplot(data=melted, x="source_label", y="episodes", color="#0475d4", jitter=0.15, size=5, alpha=0.75, ax=ax)
    ax.set_title("Depth Navigation (Tactile): Move-Back Episode Counts by Source\n", fontsize=12)
    ax.set_xlabel("")
    ax.set_ylabel("Episodes per Trial\n")
    sns.despine()
    plt.tight_layout()
    fig.savefig(plots_dir / "move_back_sources.jpeg", dpi=600)
    plt.show()


def plot_timing_diagnostics(df: pd.DataFrame, frames_df: pd.DataFrame, plots_dir: Path):
    """Summarizes perception & bracelet navigation latencies from frames.csv."""
    if frames_df.empty or not frames_df["t_perceive_ms"].notna().any():
        return

    tac_f = frames_df[frames_df["condition"] == "tactile"].copy()
    if tac_f.empty:
        return

    print("\n--- Frame Timing Diagnostics (Tactile, ms) ---")
    timing_tbl = (
        tac_f.groupby("task", observed=True)
        .agg(
            frames=("t_perceive_ms", "count"),
            perceive_median_ms=("t_perceive_ms", "median"),
            perceive_p95_ms=("t_perceive_ms", lambda s: s.quantile(0.95)),
            perceive_max_ms=("t_perceive_ms", "max"),
            nav_median_ms=("t_nav_ms", "median"),
            fps_mean=("fps", "mean"),
        )
        .reset_index()
    )
    print(timing_tbl.round(1).to_string(index=False))

    tac_f["task_label"] = tac_f["task"].map(TASK_LABELS)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=tac_f, x="task_label", y="t_perceive_ms", color="#3e8dcf",
                showfliers=True, fliersize=2.5, boxprops=dict(edgecolor="black"), ax=ax)
    ax.set_title("Per-Frame Perception Latency (t_perceive_ms) by Task\n", fontsize=12)
    ax.set_xlabel("")
    ax.set_ylabel("t_perceive_ms (ms)\n")
    sns.despine()
    plt.tight_layout()
    fig.savefig(plots_dir / "timing_perceive_ms.jpeg", dpi=600)
    plt.show()


# 5. MAIN ENTRYPOINT

def main():
    parser = argparse.ArgumentParser(description="Analyze new-schema tactile guidance experiment data.")
    parser.add_argument(
        "--results_dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR if DEFAULT_RESULTS_DIR.exists() else Path.cwd(),
        help="Root directory containing participant_*_trials.csv files.",
    )
    parser.add_argument(
        "--plots_dir",
        type=Path,
        default=Path.cwd() / "plots",
        help="Directory where generated JPEG plots are saved.",
    )
    args = parser.parse_args()
    args.plots_dir.mkdir(parents=True, exist_ok=True)

    raw_trials, raw_frames, configs_df = load_new_sessions(args.results_dir)
    if not configs_df.empty:
        print("\n--- Loaded Session Configs ---")
        print(configs_df.to_string(index=False))

    engineered = engineer_features(raw_trials, raw_frames)
    data, frames_clean = clean_and_audit(engineered, raw_frames)

    # 1. Success rates
    plot_success_by_single_task(data, "grasping", "Grasping", args.plots_dir, "success_grasping.jpeg")
    plot_success_by_single_task(data, "multiple_objects", "MO", args.plots_dir, "success_mo.jpeg")
    plot_success_by_single_task(data, "depth_navigation", "DN", args.plots_dir, "success_dn.jpeg")
    plot_success_across_tasks(data, args.plots_dir)

    # 2. Detection rates across trials and within-trial frame progression
    plot_detection_rate_over_trials(data, "grasping", args.plots_dir, "dr_combined_grasping.jpeg")
    plot_detection_rate_over_trials(data, "multiple_objects", args.plots_dir, "dr_combined_mo.jpeg")
    plot_detection_rate_over_trials(data, "depth_navigation", args.plots_dir, "dr_combined_dn.jpeg")

    for task_name in TASK_ORDER:
        plot_frame_binned_detection(data, frames_clean, task_name, args.plots_dir, nav_only=False)
        plot_frame_binned_detection(data, frames_clean, task_name, args.plots_dir, nav_only=True)

    # 3. Statistical analyses & duration comparisons
    plot_detection_by_outcome(data, args.plots_dir)
    compute_correlations(data)
    plot_durations(data, args.plots_dir)

    # 4. New-schema move-back & runtime timing analyses
    analyze_depth_navigation_move_back(data, args.plots_dir)
    plot_timing_diagnostics(data, frames_clean, args.plots_dir)


if __name__ == "__main__":
    main()