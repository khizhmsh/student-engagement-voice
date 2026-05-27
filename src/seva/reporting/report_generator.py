import base64
from datetime import datetime
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
import pandas as pd

from seva.logging.logging_utils import get_active_log_path, get_logger, run_logging_context
from seva.timeline.artifacts import infer_engagement_artifact
from seva.timeline.minima import CONTEXT_SECONDS, load_timeline


matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = get_logger(__name__)


def generate_report(
    text_path: str,
    engagement_data: dict,
    analyzer_name: str = None,
    report_dir: Path = None,
) -> str:
    """
    Generate a self-contained HTML report from transcript and engagement data.

    The report intentionally renders stable data surfaces only:
    engagement_data["details"] or engagement_data["timeline_path"], and
    precomputed engagement_data["minima"].
    """
    text_file = Path(text_path)
    report_data = dict(engagement_data or {})

    active_log_path = get_active_log_path()
    if not report_data.get("log_path") and active_log_path:
        report_data["log_path"] = active_log_path

    if not report_data.get("log_path"):
        with run_logging_context(text_file.stem, suffix="report") as log_context:
            report_data["log_path"] = str(log_context.log_path)
            return _generate_report(text_file, report_data, analyzer_name=analyzer_name, report_dir=report_dir)

    return _generate_report(text_file, report_data, analyzer_name=analyzer_name, report_dir=report_dir)


def get_report_path(text_path: str, analyzer_name: str = None, report_dir: Path = None) -> Path:
    text_file = Path(text_path)
    resolved_dir = Path(report_dir) if report_dir else Path("results/reports")
    suffix = _sanitize_report_tag(analyzer_name)
    name_suffix = f"_{suffix}" if suffix else ""
    return resolved_dir / f"{text_file.stem}{name_suffix}_engagement_report.html"


def _generate_report(
    text_file: Path,
    engagement_data: dict,
    analyzer_name: str = None,
    report_dir: Path = None,
) -> str:
    logger.info("Starting report generation: transcript=%s", text_file)
    resolved_dir = Path(report_dir) if report_dir else Path("results/reports")
    resolved_dir.mkdir(parents=True, exist_ok=True)
    report_path = get_report_path(str(text_file), analyzer_name, resolved_dir)

    warnings: List[str] = []
    timeline_df, timeline_source = load_timeline(engagement_data, text_file, warnings)
    minima = _load_precomputed_minima(engagement_data, warnings)
    warnings.extend(_precomputed_minima_warnings(engagement_data))
    transcript_source = _minima_transcript_source(engagement_data, minima)
    graph_data_uri = _load_or_build_graph(engagement_data, text_file, timeline_df, minima, warnings)
    warnings = list(dict.fromkeys(warnings))

    html = _render_html(
        text_file=text_file,
        engagement_data=engagement_data,
        timeline_df=timeline_df,
        timeline_source=timeline_source,
        transcript_source=transcript_source,
        minima=minima,
        graph_data_uri=graph_data_uri,
        warnings=warnings,
        analyzer_name=analyzer_name,
    )
    report_path.write_text(html, encoding="utf-8")
    for warning in warnings:
        logger.warning("Report warning: %s", warning)
    logger.info(
        "Report generated: path=%s minima=%s timeline_source=%s transcript_source=%s",
        report_path,
        len(minima),
        timeline_source,
        transcript_source,
    )
    return str(report_path)


def _sanitize_report_tag(value: str) -> str:
    if not value:
        return ""
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(value))


def _load_precomputed_minima(engagement_data: dict, warnings: List[str]) -> List[Dict]:
    raw_minima = engagement_data.get("minima") if isinstance(engagement_data, dict) else None
    if raw_minima is None:
        warnings.append("Low-engagement points were not precomputed; report will render without minima annotations.")
        return []
    if not isinstance(raw_minima, list):
        warnings.append("Precomputed low-engagement points have unexpected format.")
        return []

    minima = []
    skipped = 0
    for item in raw_minima:
        if not isinstance(item, dict):
            skipped += 1
            continue
        try:
            minima.append(
                {
                    "time_center": _required_float(item.get("time_center")),
                    "time_start": _required_float(item.get("time_start")),
                    "time_end": _required_float(item.get("time_end")),
                    "duration": float(item.get("duration", 0.0)),
                    "value": _required_float(item.get("value")),
                    "value_label": str(item.get("value_label", "")),
                    "boundary": bool(item.get("boundary", False)),
                    "prominence": float(item.get("prominence", 0.0)),
                    "significance": float(item.get("significance", 0.0)),
                    "merged_count": int(item.get("merged_count", 1)),
                    "merge_distance_sec": float(item.get("merge_distance_sec", 0.0)),
                    "max_duration_sec": float(item.get("max_duration_sec", 0.0)),
                    "text": str(item.get("text", "")),
                    "text_note": str(item.get("text_note", "")),
                }
            )
        except (TypeError, ValueError):
            skipped += 1

    if skipped:
        warnings.append(f"Skipped malformed precomputed low-engagement points: {skipped}")
    return minima


def _minima_transcript_source(engagement_data: dict, minima: List[Dict]) -> str:
    if isinstance(engagement_data, dict):
        sources = engagement_data.get("minima_sources")
        if isinstance(sources, dict) and sources.get("transcript"):
            return str(sources["transcript"])

    if minima:
        return "engagement_data.minima"
    return "not available"


def _precomputed_minima_warnings(engagement_data: dict) -> List[str]:
    if not isinstance(engagement_data, dict):
        return []

    raw_warnings = engagement_data.get("minima_warnings")
    if not isinstance(raw_warnings, list):
        return []

    return [str(warning) for warning in raw_warnings if warning]


def _required_float(value) -> float:
    if value is None or pd.isna(value):
        raise ValueError("missing numeric value")
    return float(value)


def _load_or_build_graph(
    engagement_data: dict,
    text_file: Path,
    timeline_df: pd.DataFrame,
    minima: List[Dict],
    warnings: List[str],
) -> Optional[str]:
    if not timeline_df.empty:
        return _build_graph_data_uri(timeline_df, minima)

    plot_path = engagement_data.get("plot_path") if isinstance(engagement_data, dict) else None
    if plot_path and Path(plot_path).exists():
        try:
            return _image_file_to_data_uri(Path(plot_path))
        except OSError as exc:
            warnings.append(f"Could not embed plot_path image: {exc}")

    inferred_plot = infer_engagement_artifact(text_file, "plot")
    if inferred_plot is not None:
        try:
            warnings.append(f"Plot was inferred from transcript name: {inferred_plot}")
            return _image_file_to_data_uri(inferred_plot)
        except OSError as exc:
            warnings.append(f"Could not embed inferred plot image: {exc}")

    warnings.append("Engagement graph could not be embedded because no plot or timeline was available.")
    return None


def _image_file_to_data_uri(path: Path) -> str:
    extension = path.suffix.lower()
    mime = "image/png" if extension != ".jpg" and extension != ".jpeg" else "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _build_graph_data_uri(timeline_df: pd.DataFrame, minima: List[Dict]) -> str:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(timeline_df["time_center"], timeline_df["value"], color="#1f77b4", linewidth=2.4)
    ax.scatter(timeline_df["time_center"], timeline_df["value"], color="#ff7f0e", s=18, alpha=0.7)
    ax.fill_between(timeline_df["time_center"], timeline_df["value"], timeline_df["value"].min(), alpha=0.12)

    for index, minimum in enumerate(minima, start=1):
        label = "Significant low point" if index == 1 else None
        ax.axvline(
            minimum["time_center"],
            color="#d62728",
            linestyle="--",
            linewidth=1.5,
            alpha=0.85,
            label=label,
        )
        ax.text(
            minimum["time_center"],
            timeline_df["value"].max(),
            str(index),
            color="#d62728",
            fontsize=8,
            ha="center",
            va="bottom",
            rotation=90,
        )

    ax.set_title("Voice engagement over time")
    ax.set_xlabel("Time, sec")
    ax.set_ylabel(str(timeline_df["value_label"].iloc[0]))
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(True, axis="y", alpha=0.25)
    if minima:
        ax.legend(loc="upper right")
    fig.tight_layout()

    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=160)
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _render_html(
    text_file: Path,
    engagement_data: dict,
    timeline_df: pd.DataFrame,
    timeline_source: str,
    transcript_source: str,
    minima: List[Dict],
    graph_data_uri: Optional[str],
    warnings: List[str],
    analyzer_name: str = None,
) -> str:
    summary = engagement_data.get("summary", {}) if isinstance(engagement_data, dict) else {}
    if not summary and not timeline_df.empty:
        summary = _summary_from_timeline(timeline_df)
    artifact_rows = _artifact_rows(engagement_data)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    video_name = text_file.stem
    analyzer_label = analyzer_name if analyzer_name is not None else "not available"
    duration_sec = _format_duration_seconds(summary, timeline_df)

    warning_html = "".join(f"<li>{escape(warning)}</li>" for warning in warnings)
    summary_html = "".join(
        f"<div><span>{escape(str(key))}</span><strong>{escape(str(value))}</strong></div>"
        for key, value in summary.items()
    )
    artifacts_html = "".join(
        f"<tr><td>{escape(name)}</td><td>{escape(value)}</td></tr>"
        for name, value in artifact_rows
    )
    minima_html = _render_minima_rows(minima)
    graph_html = (
        f'<img class="chart" src="{graph_data_uri}" alt="Engagement graph">'
        if graph_data_uri
        else '<div class="empty">No engagement graph available.</div>'
    )

    value_label = "not available"
    if not timeline_df.empty:
        value_label = str(timeline_df["value_label"].iloc[0])

    template_path = Path(__file__).parent / "templates" / "report_template.html"
    template = template_path.read_text(encoding="utf-8")
    warnings_section = (
        "<section class=\"warnings\"><h2>Warnings</h2><ul>" + warning_html + "</ul></section>"
        if warnings
        else ""
    )
    summary_block = summary_html or "<div><span>Status</span><strong>No summary available</strong></div>"
    artifacts_block = artifacts_html or '<tr><td colspan="2">No artifact paths available.</td></tr>'
    context_seconds = _format_context_seconds(engagement_data)

    replacements = {
        "{{title}}": f"Engagement Report - {escape(text_file.stem)}",
        "{{video_name}}": escape(video_name),
        "{{generated_at}}": escape(generated_at),
        "{{analyzer_name}}": escape(analyzer_label),
        "{{duration_sec}}": escape(duration_sec),
        "{{summary_html}}": summary_block,
        "{{warnings_section}}": warnings_section,
        "{{graph_html}}": graph_html,
        "{{context_seconds}}": context_seconds,
        "{{minima_html}}": minima_html,
        "{{artifacts_html}}": artifacts_block,
    }

    for key, value in replacements.items():
        template = template.replace(key, value)

    return template


def _render_minima_rows(minima: List[Dict]) -> str:
    if not minima:
        return '<tr><td colspan="6">No significant low points were detected.</td></tr>'

    rows = []
    for index, item in enumerate(minima, start=1):
        boundary = "boundary; " if item["boundary"] else ""
        note = f"{boundary}{item['text_note']}"
        transcript_text = escape(item["text"])
        rows.append(
            "<tr>"
            f"<td>{index}</td>"
            f"<td>{_format_seconds(item['time_center'])}</td>"
            f"<td>{_format_seconds(item['time_start'])} - {_format_seconds(item['time_end'])}</td>"
            f"<td>{escape(_format_value(item['value'], item['value_label']))}</td>"
            "<td>"
            f"<div class=\"transcript-text\" data-collapsed=\"true\">{transcript_text}</div>"
            "<button class=\"toggle-text\" type=\"button\">Show more</button>"
            "</td>"
            f"<td class=\"small\">{escape(note)}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def _artifact_rows(engagement_data: dict) -> List[Tuple[str, str]]:
    if not isinstance(engagement_data, dict):
        return []

    rows = []
    for key in ["features_path", "predictions_path", "timeline_path", "plot_path", "log_path"]:
        value = engagement_data.get(key)
        if value:
            rows.append((key, str(value)))
    return rows


def _summary_from_timeline(timeline_df: pd.DataFrame) -> Dict:
    values = timeline_df["value"].astype(float)
    duration = float(timeline_df["time_end"].max()) if not timeline_df.empty else 0.0
    return {
        "method": "report_fallback_from_timeline",
        "duration_sec": round(duration, 3),
        "num_windows": int(len(timeline_df)),
        "mean_engagement": round(float(values.mean()), 3),
        "min_engagement": round(float(values.min()), 3),
        "max_engagement": round(float(values.max()), 3),
    }


def _format_context_seconds(engagement_data: dict) -> str:
    value = CONTEXT_SECONDS
    if isinstance(engagement_data, dict):
        value = engagement_data.get("minima_context_seconds", CONTEXT_SECONDS)

    try:
        return f"{float(value):.0f}"
    except (TypeError, ValueError):
        return f"{CONTEXT_SECONDS:.0f}"


def _format_seconds(value: float) -> str:
    return f"{float(value):.1f}s"


def _format_duration_seconds(summary: Dict, timeline_df: pd.DataFrame) -> str:
    duration = None
    if isinstance(summary, dict):
        duration = summary.get("duration_sec")
    if duration is None and not timeline_df.empty:
        duration = float(timeline_df["time_end"].max())
    if duration is None:
        return "not available"
    try:
        return f"{float(duration):.1f}s"
    except (TypeError, ValueError):
        return "not available"


def _format_value(value: float, label: str) -> str:
    if label == "engagement_level":
        return f"{int(round(value))} / 5"
    if label == "engagement_score":
        return f"{float(value):.2f}"
    return f"{float(value):.3f}"
