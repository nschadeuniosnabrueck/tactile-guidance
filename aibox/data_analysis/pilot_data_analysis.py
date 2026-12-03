import glob
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns

# Optional: for LOESS smoothing (equivalent to ggplot2 geom_smooth(method="loess"))
try:
    from statsmodels.nonparametric.smoothers_lowess import lowess
    HAS_LOWESS = True
except ImportError:
    HAS_LOWESS = False
    warnings.warn("statsmodels not installed; falling back to rolling mean instead of LOESS.")

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")


# 1. SETUP & DATA LOADING

BASE_DIR = Path.cwd()
DATA_DIR = BASE_DIR
PLOTS_DIR = BASE_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

TASK_ORDER = ["grasping", "multiple_objects", "depth_navigation"]
TASK_LABELS = {
    "grasping": "Grasping",
    "multiple_objects": "Multiple Objects",
    "depth_navigation": "Depth Navigation",
}

# Color palettes from the original R script
PALETTE_PARTICIPANT = {1: "#fdb338", 2: "#f7c674", 3: "#0475d4", 4: "#3e8dcf"}
PALETTE_GROUP = {"Expert": "#fdb338", "Naive": "#0475d4"}
PALETTE_GROUP_FILL = {"Expert": "#f7c674", "Naive": "#3e8dcf"}
PALETTE_CONDITION = {"auditory": "#0475d4", "tactile": "#fdb338"}
PALETTE_OUTCOME_YN = {"y": "#0475d4", "n": "#fdb338"}
PALETTE_OKABE_ITO = {"y": "#009E73", "n": "#D55E00"}


def load_data(base_dir: Path = BASE_DIR) -> pd.DataFrame:
    """
    Loads all participant_*_trials.csv files in the directory.
    Falls back to legacy task-folder structure if no *_trials.csv files are found.
    """
    trial_files = sorted(base_dir.glob("participant_*_trials.csv"))
    print(f"Base directory: {base_dir}")
    print(f"Found trial files: {[f.name for f in trial_files]}")
    
    if trial_files:
        print(f"Loading {len(trial_files)} trial file(s): {[f.name for f in trial_files]}")
        dfs = [pd.read_csv(f) for f in trial_files]
        df = pd.concat(dfs, ignore_index=True)
    else:
        # Legacy fallback from original R script
        print("No 'participant_*_trials.csv' found. Falling back to legacy task folders...")
        g = pd.read_csv(base_dir / "grasping" / "combined_grasping.csv").assign(task="grasping")
        mo = pd.read_csv(base_dir / "multiple_objects" / "combined_multiple_objects.csv").assign(task="multiple_objects")
        dn = pd.read_csv(base_dir / "depth_navigation" / "combined_depth_navigation.csv").assign(task="depth_navigation")
        df = pd.concat([g, mo, dn], ignore_index=True)

    return df

data_reconstructed = load_data(Path(DATA_DIR))
print("\nSample of loaded data:")
print(data_reconstructed.sample(min(10, len(data_reconstructed)), random_state=42))


# 2. DATA PREPROCESSING

# 2.1 Data Engineering
DETECTION_FRAME_DROP_THRESHOLD = 10  # ~40fps average --> 0.25s
TRACKING_POSITION_THRESHOLD = 90     # ~15% shift on x-axis in 640x480 video


def parse_numeric_array(val, sep=","):
    """Parses bracketed or delimited strings (e.g. '[1, 2, 3]' or '1.2;3.4') into a numpy array."""
    if pd.isna(val):
        return np.array([], dtype=float)
    if isinstance(val, (int, float)):
        return np.array([float(val)])
    cleaned = str(val).replace("[", "").replace("]", "").strip()
    if not cleaned:
        return np.array([], dtype=float)
    # Support both comma and semicolon delimiters
    delimiter = ";" if ";" in cleaned and sep == "," else sep
    try:
        return np.array([float(x) for x in cleaned.split(delimiter) if x.strip() != ""], dtype=float)
    except ValueError:
        return np.array([], dtype=float)


def count_consecutive_zeros(arr: np.ndarray, threshold: int = DETECTION_FRAME_DROP_THRESHOLD) -> int:
    """Equivalent to R's: sum(rle(x == 0)$lengths >= detection_frame_drop_threshold)"""
    if len(arr) == 0:
        return 0
    is_zero = (arr == 0).astype(int)
    padded = np.concatenate(([0], is_zero, [0]))
    diffs = np.diff(padded)
    run_lengths = np.where(diffs == -1)[0] - np.where(diffs == 1)[0]
    return int(np.sum(run_lengths >= threshold))


def calc_tracking_jumps(pos_arr: np.ndarray, threshold: float = TRACKING_POSITION_THRESHOLD) -> int:
    """Computes x-coordinate jumps from flattened [x1, y1, x2, y2, ...] array."""
    if len(pos_arr) < 4:
        return 0
    x_coords = pos_arr[0::2]  # odd indices in 1-based R == even indices in 0-based Python
    return int(np.sum(np.abs(np.diff(x_coords)) > threshold))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Harmonize column names between legacy R format and new CSV format
    if "participant" in df.columns and "participant_id" not in df.columns:
        df["participant_id"] = df["participant"]
    if "outcome_key" in df.columns and "key" not in df.columns:
        df["key"] = df["outcome_key"]
    if "trial_in_condition" in df.columns and "trial" not in df.columns:
        df["trial"] = df["trial_in_condition"]
    if "condition" not in df.columns:
        df["condition"] = "tactile"

    # 2. Map outcome labels (preserving granular labels or using CSV 'outcome')
    outcome_map = {
        "y": "success",
        "n": "participant_fail",
        "f": "system_fail",      # In new CSV 'f' is mapped to 'system_fail' (was 'navigation_fail' in R)
        "t": "detection_fail",
    }
    df["outcome_detailed"] = df["key"].map(outcome_map).fillna("aborted")
    if "outcome" not in df.columns:
        df["outcome"] = df["outcome_detailed"]

    # 3. Durations
    if "duration_s" in df.columns:
        df["trial_duration"] = df["duration_s"]
    else:
        df["trial_duration"] = df["end_time"] - df["start_time"]

    # Navigation duration:
    # - Tactile condition: grasp_signal_s - navigation_onset_s (or freezing_onset_s - navigation_onset_s)
    # - Auditory condition: grasp_instr_s - first_instr_s
    # - Legacy format: grasping_time - navigation_time
    if {"grasp_signal_s", "navigation_onset_s", "grasp_instr_s", "first_instr_s"}.issubset(df.columns):
        tactile_end = df["grasp_signal_s"].fillna(df["freezing_onset_s"]).fillna(df["trial_duration"])
        tactile_nav = tactile_end - df["navigation_onset_s"]
        auditory_nav = df["grasp_instr_s"] - df["first_instr_s"]
        df["navigation_duration"] = np.where(df["condition"] == "auditory", auditory_nav, tactile_nav)
        df["freezing_onset_duration"] = df["grasp_signal_s"] - df["freezing_onset_s"]
    elif {"grasping_time", "navigation_time"}.issubset(df.columns):
        df["navigation_duration"] = df["grasping_time"] - df["navigation_time"]
        df["freezing_onset_duration"] = df["grasping_time"] - df["freezing_time"]
    else:
        df["navigation_duration"] = np.nan

    # 4. Detection, Confidence, & Tracking Rates
    # If raw per-frame string arrays exist (legacy format), parse them:
    if "detection" in df.columns:
        det_arrays = df["detection"].apply(parse_numeric_array)
        df["detection_rate"] = det_arrays.apply(lambda x: np.nanmean(x) if len(x) > 0 else np.nan)
        df["detection_drops"] = det_arrays.apply(count_consecutive_zeros)
    elif "target_detect_rate" in df.columns:
        # New CSV format already provides pre-computed detection rates
        df["detection_rate"] = df["target_detect_rate"]
        df["detection_drops"] = np.nan

    if "confidence" in df.columns:
        conf_arrays = df["confidence"].apply(parse_numeric_array)
        df["confidence_average"] = conf_arrays.apply(
            lambda x: np.nanmean(x[x > 0]) if np.any(x > 0) else np.nan
        )
    else:
        df["confidence_average"] = np.nan

    if "target_position" in df.columns:
        pos_arrays = df["target_position"].apply(parse_numeric_array)
        df["tracking_jumps"] = pos_arrays.apply(calc_tracking_jumps)
        df["num_frames"] = pos_arrays.apply(lambda x: len(x) // 2)
        df["tracking_rate"] = np.where(
            df["num_frames"] > 0, 1.0 - (df["tracking_jumps"] / df["num_frames"]), np.nan
        )
    else:
        df["num_frames"] = df.get("n_frames", np.nan)
        df["tracking_jumps"] = np.nan
        df["tracking_rate"] = np.nan

    if "target_track_id" in df.columns:
        track_arrays = df["target_track_id"].apply(parse_numeric_array)
        df["identification_jumps"] = track_arrays.apply(
            lambda x: int(np.sum(np.diff(x) != 0)) if len(x) > 1 else 0
        )
        df["identification_rate"] = np.where(
            df["num_frames"] > 0, 1.0 - (df["identification_jumps"] / df["num_frames"]), np.nan
        )
    else:
        df["identification_jumps"] = np.nan
        df["identification_rate"] = np.nan

    # Add Expertise Group (Participants 1 & 2 = Expert, 3 & 4 = Naive)
    df["group"] = np.where(df["participant_id"].isin([1, 2]), "Expert", "Naive")
    df["task"] = pd.Categorical(df["task"], categories=TASK_ORDER, ordered=True)

    return df


data_engineered = engineer_features(data_reconstructed)


# 2.2 DATA CLEANING

# Manual correction from R script: Trial 7 from participant 2 in depth_navigation is a participant fail
mask_p2_t7 = (
    (data_engineered["task"] == "depth_navigation")
    & (data_engineered["participant_id"] == 2)
    & (data_engineered["trial"] == 7)
    & (data_engineered["outcome"] == "success")
)
data_engineered.loc[mask_p2_t7, "outcome"] = "participant_fail"

# Differentiate guidance signals / obstacle layouts in depth navigation task
if "obstacle_layout" in data_engineered.columns:
    layout_map = {"y": "with_obstacle", "f": "false_obstacle", "n": "no_obstacle"}
    data_engineered["trial_type"] = data_engineered["obstacle_layout"].map(layout_map).fillna("standard")

# Outlier detection and removal
n_uncleaned = len(data_engineered)
numeric_cols = data_engineered.select_dtypes(include=[np.number]).columns

has_inf = np.isinf(data_engineered[numeric_cols]).any(axis=1)
invalid_pid = data_engineered["participant_id"] < 0
invalid_trial = (data_engineered["trial"] < 0) | (data_engineered["trial"] > 10)
invalid_duration = data_engineered["trial_duration"] < 0

outlier_mask = has_inf | invalid_pid | invalid_trial | invalid_duration
outliers = data_engineered[outlier_mask]
if not outliers.empty:
    print("\nOutliers detected:")
    print(outliers[["participant_id", "task", "condition", "trial", "trial_duration"]])

data = data_engineered[~outlier_mask].copy()
n_cleaned = len(data)
print(f"\nRows removed during cleaning: {n_uncleaned - n_cleaned} (Remaining: {n_cleaned})")


# 3. VISUALIZATIONS

N_TRIALS = 10  # 10 trials per task (per condition)


# 3.1 Success Rate Plots
def plot_success_by_single_task(df: pd.DataFrame, task_name: str, title_label: str, filename: str):
    """Replicates success_grasping, success_mo, and success_dn bar plots."""
    sub = df[df["task"] == task_name].copy()
    if sub.empty:
        return

    # Count trials per participant & condition to normalize accurately
    summary = (
        sub.groupby(["participant_id", "condition", "group"], observed=True)
        .agg(
            success_count=("outcome", lambda x: (x == "success").sum()),
            total_trials=("outcome", "count"),
        )
        .reset_index()
    )
    summary["success_pct"] = (summary["success_count"] / N_TRIALS) * 100

    fig, ax = plt.subplots(figsize=(7, 5))
    has_multiple_conditions = summary["condition"].nunique() > 1

    if has_multiple_conditions:
        sns.barplot(
            data=summary,
            x="participant_id",
            y="success_pct",
            hue="condition",
            palette=PALETTE_CONDITION,
            edgecolor="black",
            ax=ax,
        )
        ax.legend(title="Condition")
    else:
        colors = [PALETTE_GROUP[g] for g in summary["group"]]
        sns.barplot(
            data=summary,
            x="participant_id",
            y="success_pct",
            palette=colors,
            edgecolor="black",
            ax=ax,
        )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=3, fontsize=9)

    ax.set_title(f"Success Percentage by Participant in {title_label} Task\n", fontsize=13)
    ax.set_xlabel("Participant ID" if has_multiple_conditions else "")
    ax.set_ylabel("Success (%)\n")
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    sns.despine()
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / filename, dpi=600)
    plt.show()


plot_success_by_single_task(data, "grasping", "Grasping", "success_grasping.jpeg")
plot_success_by_single_task(data, "multiple_objects", "MO", "success_mo.jpeg")
plot_success_by_single_task(data, "depth_navigation", "DN", "success_dn.jpeg")


def plot_success_across_tasks(df: pd.DataFrame):
    """Replicates the combined `success_task` plot and summary tables."""
    print("\n--- Success Count by Task ---")
    task_summary = (
        df.groupby(["task", "condition"], observed=True)
        .agg(success_count=("outcome", lambda x: (x == "success").sum()), n=("outcome", "count"))
        .reset_index()
    )
    task_summary["success_pct"] = (task_summary["success_count"] / task_summary["n"] * 100).round(2)
    print(task_summary.to_string(index=False))

    print("\n--- Success Count by Task & Group ---")
    group_summary = (
        df.groupby(["task", "condition", "group"], observed=True)
        .agg(success_count=("outcome", lambda x: (x == "success").sum()), n=("outcome", "count"))
        .reset_index()
    )
    group_summary["success_pct"] = (group_summary["success_count"] / group_summary["n"] * 100).round(2)
    print(group_summary.to_string(index=False))

    # Plot by Task & Condition (or Participant)
    plot_df = (
        df.groupby(["task", "condition", "participant_id", "group"], observed=True)
        .agg(success_count=("outcome", lambda x: (x == "success").sum()))
        .reset_index()
    )
    plot_df["success_pct"] = (plot_df["success_count"] / N_TRIALS) * 100
    plot_df["task_label"] = plot_df["task"].map(TASK_LABELS)

    fig, ax = plt.subplots(figsize=(8, 5))
    if plot_df["condition"].nunique() > 1 and plot_df["participant_id"].nunique() == 1:
        # Single participant with Auditory vs Tactile conditions (like your attached CSV)
        sns.barplot(
            data=plot_df,
            x="task_label",
            y="success_pct",
            hue="condition",
            palette=PALETTE_CONDITION,
            edgecolor="black",
            ax=ax,
        )
        ax.legend(title="Condition")
    else:
        sns.barplot(
            data=plot_df,
            x="task_label",
            y="success_pct",
            hue="participant_id",
            palette=PALETTE_PARTICIPANT,
            edgecolor="black",
            ax=ax,
        )
        ax.legend(title="Participant")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=3, fontsize=9)

    ax.set_title("Success Percentage by Task\n", fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("Success (%)\n")
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 20))
    sns.despine()
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "success.jpeg", dpi=600)
    plt.show()


plot_success_across_tasks(data)


# 3.2 Detection Rate & Tracking Rate Over Time
def add_loess_or_trend(ax, x: np.ndarray, y: np.ndarray, color: str, fill_color: str):
    """Adds a dashed LOESS trendline (with shaded band) matching ggplot's geom_smooth(method='loess')."""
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


def plot_detection_rate_over_trials(df: pd.DataFrame, task_name: str, filename: str):
    """
    Plots target & hand detection rate across trial progression (Trials 1-10)
    faceted by Successful ('y') vs Failed ('n') trials for the new CSV schema.
    """
    sub = df[
        (df["task"] == task_name)
        & (df["key"].isin(["y", "n"]))
        & (df["detection_rate"].notna())
    ].copy()

    if sub.empty:
        print(f"No detection rate data available for task '{task_name}'.")
        return

    print(f"\nMean Detection Rate in {task_name} by outcome key:")
    print(sub.groupby("key")["detection_rate"].agg(["count", "mean", "std"]))

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, sharey=True)
    outcomes = [("y", "Successful Trials"), ("n", "Failed Trials")]

    for ax, (k, label) in zip(axes, outcomes):
        k_df = sub[sub["key"] == k].sort_values("trial")
        c_line = PALETTE_OKABE_ITO[k]

        if not k_df.empty:
            # Plot mean target detection rate per trial
            binned = k_df.groupby("trial", as_index=False)["detection_rate"].mean()
            ax.plot(
                binned["trial"],
                binned["detection_rate"],
                marker="o",
                color=c_line,
                linewidth=1.8,
                label="Target Detection Rate",
            )
            add_loess_or_trend(
                ax,
                binned["trial"].values,
                binned["detection_rate"].values,
                color="black",
                fill_color=c_line,
            )

            # Also plot hand_detect_rate if present in the new CSV
            if "hand_detect_rate" in k_df.columns and k_df["hand_detect_rate"].notna().any():
                hand_binned = k_df.groupby("trial", as_index=False)["hand_detect_rate"].mean()
                ax.plot(
                    hand_binned["trial"],
                    hand_binned["hand_detect_rate"],
                    marker="s",
                    linestyle=":",
                    color="#555555",
                    alpha=0.8,
                    label="Hand Detection Rate",
                )
                ax.legend(loc="lower right", frameon=True, fontsize=8)

        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylabel("Detection (%)")
        ax.set_ylim(0.0, 1.1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))

    axes[-1].set_xlabel("\nTrial in Condition (1 - 10)")
    axes[-1].set_xticks(range(1, 11))
    fig.suptitle(f"Detection Percentage Over Trials ({TASK_LABELS.get(task_name, task_name)})", fontsize=13)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / filename, dpi=600)
    plt.show()


plot_detection_rate_over_trials(data, "grasping", "dr_combined_grasping.jpeg")
plot_detection_rate_over_trials(data, "multiple_objects", "dr_combined_mo.jpeg")
plot_detection_rate_over_trials(data, "depth_navigation", "dr_combined_dn.jpeg")


# 3.3 Legacy Frame-by-Frame Binned Plots (Runs automatically if frame arrays exist)
def plot_legacy_frame_binned_detection(df_raw: pd.DataFrame, task_name: str, nav_only: bool = False):
    """
    Exact translation of the 50-bin normalized frame progression from R
    (runs when raw per-frame `detection` arrays are present in the dataset).
    """
    if "detection" not in df_raw.columns:
        return

    sub = df_raw[(df_raw["task"] == task_name) & (df_raw["key"].isin(["y", "n"]))].copy()
    records = []
    for _, row in sub.iterrows():
        det = parse_numeric_array(row["detection"])
        if len(det) == 0:
            continue
        if nav_only and {"start_time", "end_time", "navigation_time", "grasping_time"}.issubset(row.index):
            ts = np.linspace(row["start_time"], row["end_time"], len(det))
            keep = (ts >= row["navigation_time"]) & (ts <= row["grasping_time"])
            det = det[keep]
        if len(det) == 0:
            continue
        frames = np.arange(1, len(det) + 1)
        frame_norm = frames / frames.max()
        bins = pd.cut(frame_norm, bins=np.linspace(0, 1, 51), labels=False, include_lowest=True) + 1
        for b, d in zip(bins, det):
            records.append({"key": row["key"], "frame_bin": b, "detection": d})

    if not records:
        return

    long_df = pd.DataFrame(records)
    summary = long_df.groupby(["frame_bin", "key"], as_index=False)["detection"].mean()

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, sharey=True)
    for ax, (k, label) in zip(axes, [("y", "Successful Trials"), ("n", "Failed Trials")]):
        k_df = summary[summary["key"] == k]
        c = PALETTE_OKABE_ITO[k]
        ax.plot(k_df["frame_bin"], k_df["detection"], color=c, linewidth=1.5)
        add_loess_or_trend(ax, k_df["frame_bin"].values, k_df["detection"].values, c, c)
        ax.set_title(label)
        ax.set_ylabel("Detection (%)")
        ax.set_ylim(0.30, 1.15)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))

    axes[-1].set_xticks([0, 10, 20, 30, 40, 50])
    axes[-1].set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], rotation=45)
    phase = "Navigation Progress" if nav_only else "Trial Progress"
    axes[-1].set_xlabel(f"\n{phase} (Binned normalized frames)")
    fig.suptitle(f"Detection Percentage Over Time ({TASK_LABELS.get(task_name, task_name)})")
    plt.tight_layout()
    plt.show()


plot_legacy_frame_binned_detection(data_reconstructed, "grasping", nav_only=False)
plot_legacy_frame_binned_detection(data_reconstructed, "grasping", nav_only=True)


# 4. ARCHIVE / STATISTICAL ANALYSES & DISTRIBUTIONS

# 4.1 Detection Percentage by Outcome (Violin + Boxplot + Jitter)
def plot_detection_by_outcome(df: pd.DataFrame):
    sub = df[
        df["outcome_detailed"].isin(["success", "participant_fail"])
        & df["detection_rate"].notna()
    ].copy()

    if sub.empty:
        return

    print("\n--- Detection Rate Summary by Outcome ---")
    print(sub.groupby("outcome_detailed")["detection_rate"].agg(["count", "mean", "std"]))

    print("\n--- Detection Rate Summary by Outcome & Group ---")
    print(sub.groupby(["outcome_detailed", "group"])["detection_rate"].agg(["count", "mean", "std"]))

    fig, ax = plt.subplots(figsize=(7, 5))
    order = ["success", "participant_fail"]

    sns.violinplot(
        data=sub,
        x="outcome_detailed",
        y="detection_rate",
        hue="group",
        order=order,
        palette=PALETTE_GROUP_FILL,
        inner=None,
        alpha=0.4,
        cut=0,
        ax=ax,
    )
    sns.boxplot(
        data=sub,
        x="outcome_detailed",
        y="detection_rate",
        hue="group",
        order=order,
        width=0.18,
        palette=PALETTE_GROUP,
        boxprops=dict(edgecolor="black"),
        showfliers=False,
        ax=ax,
    )
    sns.stripplot(
        data=sub,
        x="outcome_detailed",
        y="detection_rate",
        hue="group",
        order=order,
        palette=PALETTE_GROUP,
        dodge=True,
        jitter=0.15,
        size=5,
        alpha=0.6,
        legend=False,
        ax=ax,
    )

    # Deduplicate legend handles
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[: len(set(labels))], labels[: len(set(labels))], title="Expertise")

    ax.set_title("Detection Percentage by Outcome\n", fontsize=13)
    ax.set_xlabel("")
    ax.set_xticklabels(["Success", "Fail"])
    ax.set_ylabel("Detections (%)\n")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    sns.despine()
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "detections.jpeg", dpi=600)
    plt.show()


plot_detection_by_outcome(data)


# 4.2 Point-Biserial / Pearson Correlations between Success and Detection Rate
def compute_correlations(df: pd.DataFrame):
    print("\n--- Correlation: Success vs. Detection Rate ---")
    for task_name in TASK_ORDER:
        cor_data = df[
            (df["outcome_detailed"] != "system_fail")
            & (df["task"] == task_name)
            & (df["detection_rate"].notna())
        ].copy()
        cor_data["success"] = (cor_data["outcome_detailed"] == "success").astype(int)

        def safe_corr(s1: pd.Series, s2: pd.Series) -> float:
            if len(s1) < 2 or s1.nunique() < 2 or s2.nunique() < 2:
                return np.nan
            return float( s1.corr(s2) )

        r_all = safe_corr(cor_data["success"], cor_data["detection_rate"])
        experts = cor_data[cor_data["participant_id"].isin([1, 2])]
        naives = cor_data[cor_data["participant_id"].isin([3, 4])]
        r_exp = safe_corr(experts["success"], experts["detection_rate"])
        r_nai = safe_corr(naives["success"], naives["detection_rate"])

        print(f"Task: {TASK_LABELS[task_name]:<18} | Overall r = {r_all: .3f} | Expert r = {r_exp: .3f} | Naive r = {r_nai: .3f}")


compute_correlations(data)


# 4.3 Navigation Duration per Participant, Task, and Condition (Successful Trials)
def plot_navigation_duration(df: pd.DataFrame):
    sub = df[(df["outcome"] == "success") & (df["navigation_duration"].notna())].copy()
    if sub.empty:
        return

    print("\n--- Navigation Duration (s) in Successful Trials by Task & Condition ---")
    nav_summary = (
        sub.groupby(["task", "condition"], observed=True)["navigation_duration"]
        .agg(["count", "mean", "std"])
        .reset_index()
    )
    print(nav_summary.to_string(index=False))

    sub["task_label"] = sub["task"].map(TASK_LABELS)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(
        data=sub,
        x="task_label",
        y="navigation_duration",
        hue="condition" if sub["condition"].nunique() > 1 else "task_label",
        palette=PALETTE_CONDITION if sub["condition"].nunique() > 1 else "Set2",
        showfliers=False,
        boxprops=dict(edgecolor="black", alpha=0.85),
        ax=ax,
    )
    sns.stripplot(
        data=sub,
        x="task_label",
        y="navigation_duration",
        hue="condition" if sub["condition"].nunique() > 1 else "task_label",
        palette=PALETTE_CONDITION if sub["condition"].nunique() > 1 else "Set2",
        dodge=sub["condition"].nunique() > 1,
        jitter=0.18,
        size=5,
        alpha=0.7,
        edgecolor="black",
        linewidth=0.5,
        legend=False,
        ax=ax,
    )

    ax.set_title("Navigation Duration per Task and Condition (Successful Trials)\n", fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("Navigation Duration (s)\n")
    sns.despine()
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "navigation_duration.jpeg", dpi=600)
    plt.show()


plot_navigation_duration(data)