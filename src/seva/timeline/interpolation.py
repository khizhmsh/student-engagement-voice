from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from seva.logging.logging_utils import get_logger


logger = get_logger(__name__)


def smooth_engagement_timeline(
    engagement_data: Dict,
    analyzer,
    min_plateau_ratio: float = 0.12,
    min_plateau_sec: float = 6.0,
) -> None:
    """
    Smooth the engagement timeline in-place and update artifacts if available.

    Args:
        engagement_data: Analyzer output dict containing timeline_path, plot_path, etc.
        analyzer: Engagement analyzer instance for optional plot regeneration.
        min_plateau_ratio: Fraction of total duration used to set smoothing window.
        min_plateau_sec: Minimum plateau length in seconds for smoothing.
    """
    if not isinstance(engagement_data, dict) or "timeline_path" not in engagement_data:
        return

    timeline_path = engagement_data["timeline_path"]
    timeline_df = pd.read_csv(timeline_path)

    time_center = None
    if "window_start" in timeline_df and "window_end" in timeline_df:
        time_center = (timeline_df["window_start"] + timeline_df["window_end"]) / 2.0
    elif "timestamp" in timeline_df:
        time_center = timeline_df["timestamp"]

    duration_sec = None
    if time_center is not None and not time_center.empty:
        duration_sec = float(time_center.max() - time_center.min())

    step_sec = None
    if time_center is not None and len(time_center) > 2:
        diffs = pd.to_numeric(time_center, errors="coerce").diff().dropna()
        diffs = diffs[diffs > 0]
        if not diffs.empty:
            step_sec = float(diffs.median())

    if duration_sec is None:
        duration_sec = float(timeline_df.get("window_end", pd.Series([0])).max())
    if step_sec is None or step_sec <= 0:
        step_sec = 1.0

    plateau_sec = max(min_plateau_sec, duration_sec * min_plateau_ratio)
    window = int(np.ceil(plateau_sec / step_sec))
    window = max(window, 3)
    if window % 2 == 0:
        window += 1

    if "engagement_score" in timeline_df:
        smooth_series = pd.to_numeric(timeline_df["engagement_score"], errors="coerce")
        smooth_series = smooth_series.rolling(window=window, center=True, min_periods=1).median()
        smooth_series = smooth_series.clip(lower=0.0, upper=1.0)
        timeline_df["engagement_score"] = smooth_series

        if "engagement_level" in timeline_df:
            timeline_df["engagement_level"] = np.clip(np.round(smooth_series * 4.0) + 1, 1, 5).astype(int)
    elif "engagement_level" in timeline_df:
        smooth_series = pd.to_numeric(timeline_df["engagement_level"], errors="coerce")
        smooth_series = smooth_series.rolling(window=window, center=True, min_periods=1).median()
        smooth_series = smooth_series.round().clip(lower=1, upper=5)
        timeline_df["engagement_level"] = smooth_series.astype(int)

    timeline_df.to_csv(timeline_path, index=False, encoding="utf-8")
    cleaned = timeline_df.replace({np.nan: None})
    engagement_data["details"] = cleaned.to_dict(orient="records")

    plot_path = engagement_data.get("plot_path")
    if plot_path and hasattr(analyzer, "_plot_timeline"):
        analyzer._plot_timeline(timeline_df, Path(plot_path))

    logger.info(
        "Engagement timeline smoothed (window=%s, min_plateau_sec=%.1f) and saved: %s",
        window,
        plateau_sec,
        timeline_path,
    )
