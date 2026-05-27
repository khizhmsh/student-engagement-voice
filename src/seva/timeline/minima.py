import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from seva.timeline.artifacts import infer_engagement_artifact


CONTEXT_SECONDS = 2.0
MAX_SIGNIFICANT_MINIMA = 10
MIN_SIGNIFICANT_PROMINENCE_RATIO = 0.08
MIN_MINIMA_MERGE_DISTANCE_SEC = 12.0
MINIMA_MERGE_DISTANCE_RATIO = 0.03
MAX_MINIMA_MERGE_DISTANCE_SEC = 60.0
MAX_MERGED_MINIMUM_DURATION_RATIO = 0.06


def add_engagement_minima(engagement_data: Dict, text_path: str) -> None:
    if not isinstance(engagement_data, dict):
        return

    warnings: List[str] = []
    text_file = Path(text_path)
    timeline_df, timeline_source = load_timeline(engagement_data, text_file, warnings)
    transcript_segments, transcript_source = load_transcript_segments(text_file, warnings)

    engagement_data["minima"] = find_local_minima(timeline_df, transcript_segments)
    engagement_data["minima_context_seconds"] = CONTEXT_SECONDS
    engagement_data["minima_sources"] = {
        "timeline": timeline_source,
        "transcript": transcript_source,
    }
    if warnings:
        engagement_data["minima_warnings"] = warnings
    else:
        engagement_data.pop("minima_warnings", None)


def load_timeline(engagement_data: dict, text_file: Path, warnings: List[str]) -> Tuple[pd.DataFrame, str]:
    details = engagement_data.get("details") if isinstance(engagement_data, dict) else None
    if isinstance(details, list) and details:
        df = pd.DataFrame(details)
        normalized = normalize_timeline(df, warnings)
        if not normalized.empty:
            return normalized, "engagement_data.details"

    timeline_path = engagement_data.get("timeline_path") if isinstance(engagement_data, dict) else None
    if timeline_path and Path(timeline_path).exists():
        try:
            df = pd.read_csv(timeline_path)
            normalized = normalize_timeline(df, warnings)
            if not normalized.empty:
                return normalized, str(timeline_path)
        except (OSError, pd.errors.ParserError) as exc:
            warnings.append(f"Could not read engagement timeline CSV: {exc}")

    inferred_timeline = infer_engagement_artifact(text_file, "timeline")
    if inferred_timeline is not None:
        try:
            df = pd.read_csv(inferred_timeline)
            normalized = normalize_timeline(df, warnings)
            if not normalized.empty:
                warnings.append(f"Timeline was inferred from transcript name: {inferred_timeline}")
                return normalized, str(inferred_timeline)
        except (OSError, pd.errors.ParserError) as exc:
            warnings.append(f"Could not read inferred engagement timeline CSV: {exc}")

    warnings.append("Engagement timeline was not found in details or timeline_path.")
    return pd.DataFrame(), "not available"


def normalize_timeline(df: pd.DataFrame, warnings: List[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    df = df.copy()
    for column in ["timestamp", "window_start", "window_end", "duration", "engagement_level", "engagement_score"]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    if "engagement_score" in df.columns and df["engagement_score"].notna().any():
        value_col = "engagement_score"
    elif "engagement_level" in df.columns and df["engagement_level"].notna().any():
        value_col = "engagement_level"
    else:
        warnings.append("Timeline does not contain engagement_level or engagement_score.")
        return pd.DataFrame()

    if "window_start" in df.columns and "window_end" in df.columns:
        start = df["window_start"]
        end = df["window_end"]
    elif "timestamp" in df.columns:
        start = df["timestamp"]
        if "duration" in df.columns:
            end = df["timestamp"] + df["duration"].fillna(0)
        else:
            end = df["timestamp"]
    else:
        warnings.append("Timeline does not contain timestamp or window boundaries.")
        return pd.DataFrame()

    normalized = pd.DataFrame(
        {
            "time_start": start,
            "time_end": end,
            "value": df[value_col],
            "value_label": value_col,
        }
    )
    normalized["time_center"] = (normalized["time_start"] + normalized["time_end"]) / 2.0
    normalized = normalized.dropna(subset=["time_center", "value"]).sort_values("time_center").reset_index(drop=True)

    if normalized.empty:
        warnings.append("Timeline has no valid numeric engagement points.")
        return pd.DataFrame()

    normalized["time_start"] = normalized["time_start"].fillna(normalized["time_center"])
    normalized["time_end"] = normalized["time_end"].fillna(normalized["time_center"])
    return normalized


def load_transcript_segments(text_file: Path, warnings: List[str]) -> Tuple[List[Dict], str]:
    json_path = text_file.with_suffix(".json")
    if json_path.exists():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            segments = [
                {
                    "start": _to_float(seg.get("start")),
                    "end": _to_float(seg.get("end")),
                    "text": str(seg.get("text", "")).strip(),
                }
                for seg in data.get("segments", [])
                if str(seg.get("text", "")).strip()
            ]
            if segments:
                return segments, str(json_path)
        except (OSError, json.JSONDecodeError) as exc:
            warnings.append(f"Could not read transcript JSON: {exc}")

    csv_path = text_file.with_name(f"{text_file.stem}_segments.csv")
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            segments = [
                {
                    "start": _to_float(row.get("start")),
                    "end": _to_float(row.get("end")),
                    "text": str(row.get("text", "")).strip(),
                }
                for _, row in df.iterrows()
                if str(row.get("text", "")).strip()
            ]
            if segments:
                return segments, str(csv_path)
        except OSError as exc:
            warnings.append(f"Could not read transcript segments CSV: {exc}")

    if text_file.exists():
        try:
            text = text_file.read_text(encoding="utf-8").strip()
            if text:
                warnings.append("Transcript has no timestamps; minima text will use the full transcript fallback.")
                return [{"start": None, "end": None, "text": text}], str(text_file)
        except OSError as exc:
            warnings.append(f"Could not read transcript TXT: {exc}")

    warnings.append("Transcript text was not found.")
    return [], "not available"


def find_local_minima(timeline_df: pd.DataFrame, transcript_segments: List[Dict]) -> List[Dict]:
    if timeline_df.empty:
        return []

    plateaus = _build_plateaus(timeline_df)
    if len(plateaus) < 2:
        return []

    values = np.array([plateau["value"] for plateau in plateaus], dtype=float)
    candidates = []

    for index, plateau in enumerate(plateaus):
        left_value = plateaus[index - 1]["value"] if index > 0 else None
        right_value = plateaus[index + 1]["value"] if index + 1 < len(plateaus) else None
        is_boundary = left_value is None or right_value is None

        if not _is_local_minimum(plateau["value"], left_value, right_value):
            continue

        prominence = _minimum_prominence(values, index)
        if prominence <= 0:
            continue

        depth = float(np.nanmax(values) - plateau["value"])
        significance = prominence + 0.25 * depth
        if is_boundary:
            significance *= 0.5

        candidates.append(
            {
                "plateau": plateau,
                "boundary": is_boundary,
                "prominence": prominence,
                "significance": significance,
            }
        )

    timeline_duration_sec = max(
        0.0,
        max(plateau["time_end"] for plateau in plateaus) - min(plateau["time_start"] for plateau in plateaus),
    )
    selected_candidates = _select_significant_minima(candidates, values, timeline_duration_sec)
    minima = []

    for candidate in selected_candidates:
        plateau = candidate["plateau"]
        text_info = _text_for_minimum(plateau, transcript_segments)
        merged_count = int(candidate.get("merged_count", 1))
        if merged_count > 1:
            text_info["text_note"] = (
                f"{text_info['text_note']}; merged {merged_count} close low points"
            )
        minima.append(
            {
                "time_center": plateau["time_center"],
                "time_start": plateau["time_start"],
                "time_end": plateau["time_end"],
                "duration": max(0.0, plateau["time_end"] - plateau["time_start"]),
                "value": plateau["value"],
                "value_label": plateau["value_label"],
                "boundary": candidate["boundary"],
                "prominence": candidate["prominence"],
                "significance": candidate["significance"],
                "merged_count": merged_count,
                "merge_distance_sec": candidate.get("merge_distance_sec", 0.0),
                "max_duration_sec": candidate.get("max_duration_sec", 0.0),
                **text_info,
            }
        )

    return minima


def _select_significant_minima(
    candidates: List[Dict],
    all_values: np.ndarray,
    timeline_duration_sec: float,
) -> List[Dict]:
    if not candidates:
        return []

    prominence_threshold = _minimum_prominence_threshold(candidates, all_values)
    significant = [
        candidate
        for candidate in candidates
        if candidate["prominence"] >= prominence_threshold
    ]

    merged = _merge_close_minima(significant, timeline_duration_sec)
    ranked = sorted(
        merged,
        key=lambda candidate: (
            -candidate["significance"],
            candidate["plateau"]["time_center"],
        ),
    )
    selected = ranked[:MAX_SIGNIFICANT_MINIMA]
    return sorted(selected, key=lambda candidate: candidate["plateau"]["time_center"])


def _merge_close_minima(candidates: List[Dict], timeline_duration_sec: float) -> List[Dict]:
    if len(candidates) < 2:
        max_duration_sec = _max_merged_minimum_duration(timeline_duration_sec)
        return [_merge_minima_group(candidates, 0.0, max_duration_sec)] if candidates else []

    max_duration_sec = _max_merged_minimum_duration(timeline_duration_sec)
    merge_distance_sec = min(_minima_merge_distance(timeline_duration_sec), max_duration_sec)
    ordered = sorted(candidates, key=lambda candidate: candidate["plateau"]["time_center"])

    groups: List[List[Dict]] = []
    current_group = [ordered[0]]
    current_start = ordered[0]["plateau"]["time_start"]
    current_end = ordered[0]["plateau"]["time_end"]

    for candidate in ordered[1:]:
        plateau = candidate["plateau"]
        previous_center = current_group[-1]["plateau"]["time_center"]
        close_to_previous = plateau["time_center"] - previous_center <= merge_distance_sec
        close_to_group = plateau["time_start"] <= current_end + merge_distance_sec
        proposed_start = min(current_start, plateau["time_start"])
        proposed_end = max(current_end, plateau["time_end"])
        within_duration_limit = proposed_end - proposed_start <= max_duration_sec

        if (close_to_previous or close_to_group) and within_duration_limit:
            current_group.append(candidate)
            current_start = proposed_start
            current_end = max(current_end, plateau["time_end"])
        else:
            groups.append(current_group)
            current_group = [candidate]
            current_start = plateau["time_start"]
            current_end = plateau["time_end"]

    groups.append(current_group)
    return [_merge_minima_group(group, merge_distance_sec, max_duration_sec) for group in groups]


def _merge_minima_group(group: List[Dict], merge_distance_sec: float, max_duration_sec: float) -> Dict:
    if len(group) == 1:
        candidate = dict(group[0])
        candidate["plateau"] = _cap_plateau_duration(candidate["plateau"], max_duration_sec)
        candidate["merged_count"] = 1
        candidate["merge_distance_sec"] = merge_distance_sec
        candidate["max_duration_sec"] = max_duration_sec
        return candidate

    best = min(
        group,
        key=lambda candidate: (
            candidate["plateau"]["value"],
            -candidate["significance"],
            candidate["plateau"]["time_center"],
        ),
    )
    merged = dict(best)
    merged_plateau = dict(best["plateau"])
    merged_plateau["time_start"] = min(candidate["plateau"]["time_start"] for candidate in group)
    merged_plateau["time_end"] = max(candidate["plateau"]["time_end"] for candidate in group)
    merged_plateau["time_center"] = best["plateau"]["time_center"]
    merged_plateau = _cap_plateau_duration(merged_plateau, max_duration_sec)

    merged["plateau"] = merged_plateau
    merged["boundary"] = any(candidate["boundary"] for candidate in group)
    merged["prominence"] = max(candidate["prominence"] for candidate in group)
    merged["significance"] = max(candidate["significance"] for candidate in group)
    merged["merged_count"] = len(group)
    merged["merge_distance_sec"] = merge_distance_sec
    merged["max_duration_sec"] = max_duration_sec
    return merged


def _max_merged_minimum_duration(timeline_duration_sec: float) -> float:
    if timeline_duration_sec <= 0:
        return 0.0
    return timeline_duration_sec * MAX_MERGED_MINIMUM_DURATION_RATIO


def _minima_merge_distance(timeline_duration_sec: float) -> float:
    distance = max(MIN_MINIMA_MERGE_DISTANCE_SEC, timeline_duration_sec * MINIMA_MERGE_DISTANCE_RATIO)
    return min(distance, MAX_MINIMA_MERGE_DISTANCE_SEC)


def _cap_plateau_duration(plateau: Dict, max_duration_sec: float) -> Dict:
    if max_duration_sec <= 0:
        return dict(plateau)

    start = float(plateau["time_start"])
    end = float(plateau["time_end"])
    if end - start <= max_duration_sec:
        return dict(plateau)

    center = float(plateau["time_center"])
    half_duration = max_duration_sec / 2.0
    capped_start = center - half_duration
    capped_end = center + half_duration

    if capped_start < start:
        capped_end += start - capped_start
        capped_start = start
    if capped_end > end:
        capped_start -= capped_end - end
        capped_end = end

    capped = dict(plateau)
    capped["time_start"] = max(start, capped_start)
    capped["time_end"] = min(end, capped_end)
    return capped


def _minimum_prominence_threshold(candidates: List[Dict], all_values: np.ndarray) -> float:
    if len(all_values) == 0:
        return float("inf")

    value_range = float(np.nanmax(all_values) - np.nanmin(all_values))
    if value_range < 1e-8:
        return float("inf")

    label = str(candidates[0]["plateau"].get("value_label", ""))
    absolute_floor = 0.25 if label == "engagement_level" else 0.03
    return max(value_range * MIN_SIGNIFICANT_PROMINENCE_RATIO, absolute_floor)


def _minimum_prominence(values: np.ndarray, index: int) -> float:
    value = float(values[index])
    left_peak = float(np.nanmax(values[: index + 1])) if index > 0 else None
    right_peak = float(np.nanmax(values[index:])) if index + 1 < len(values) else None

    if left_peak is None and right_peak is None:
        return 0.0
    if left_peak is None:
        return max(0.0, right_peak - value)
    if right_peak is None:
        return max(0.0, left_peak - value)
    return max(0.0, min(left_peak - value, right_peak - value))


def _build_plateaus(timeline_df: pd.DataFrame) -> List[Dict]:
    values = timeline_df["value"].to_numpy(dtype=float)
    tolerance = 1e-8
    plateaus: List[Dict] = []
    start_index = 0

    for index in range(1, len(values) + 1):
        at_end = index == len(values)
        changed = not at_end and not np.isclose(values[index], values[start_index], atol=tolerance, rtol=0.0)
        if not at_end and not changed:
            continue

        chunk = timeline_df.iloc[start_index:index]
        time_start = float(chunk["time_start"].min())
        time_end = float(chunk["time_end"].max())
        plateaus.append(
            {
                "time_start": time_start,
                "time_end": time_end,
                "time_center": (time_start + time_end) / 2.0,
                "value": float(values[start_index]),
                "value_label": str(chunk["value_label"].iloc[0]),
            }
        )
        start_index = index

    return plateaus


def _is_local_minimum(value: float, left_value: Optional[float], right_value: Optional[float]) -> bool:
    tolerance = 1e-8
    if left_value is None and right_value is None:
        return False
    if left_value is None:
        return value < right_value - tolerance
    if right_value is None:
        return value < left_value - tolerance
    return value < left_value - tolerance and value < right_value - tolerance


def _text_for_minimum(plateau: Dict, transcript_segments: List[Dict]) -> Dict:
    if not transcript_segments:
        return {"text": "No transcript text available.", "text_note": "missing transcript"}

    if all(seg.get("start") is None or seg.get("end") is None for seg in transcript_segments):
        return {"text": transcript_segments[0].get("text", ""), "text_note": "full transcript fallback"}

    context_start = plateau["time_start"] - CONTEXT_SECONDS
    context_end = plateau["time_end"] + CONTEXT_SECONDS

    overlapping = [
        seg
        for seg in transcript_segments
        if seg.get("start") is not None
        and seg.get("end") is not None
        and seg["end"] >= context_start
        and seg["start"] <= context_end
    ]

    if overlapping:
        return {
            "text": " ".join(seg["text"] for seg in overlapping),
            "text_note": f"segments overlapping {context_start:.1f}-{context_end:.1f}s",
        }

    nearest = _nearest_segment(plateau["time_center"], transcript_segments)
    if nearest is None:
        return {"text": "No nearby transcript segment found.", "text_note": "no nearby segment"}

    distance = _distance_to_segment(plateau["time_center"], nearest)
    return {
        "text": nearest["text"],
        "text_note": f"nearest segment, {distance:.1f}s away",
    }


def _nearest_segment(time_center: float, transcript_segments: List[Dict]) -> Optional[Dict]:
    timed_segments = [seg for seg in transcript_segments if seg.get("start") is not None and seg.get("end") is not None]
    if not timed_segments:
        return None
    return min(timed_segments, key=lambda seg: _distance_to_segment(time_center, seg))


def _distance_to_segment(time_center: float, segment: Dict) -> float:
    if segment["start"] <= time_center <= segment["end"]:
        return 0.0
    return min(abs(time_center - segment["start"]), abs(time_center - segment["end"]))


def _to_float(value) -> Optional[float]:
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None
