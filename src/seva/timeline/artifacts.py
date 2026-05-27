from pathlib import Path
from typing import Optional


def infer_engagement_artifact(text_file: Path, artifact_type: str) -> Optional[Path]:
    suffix_by_type = {
        "timeline": "_engagement_timeline.csv",
        "plot": "_engagement.png",
    }
    suffix = suffix_by_type[artifact_type]

    stems = [text_file.stem]
    for ending in ["_transcription", "_transcript"]:
        if text_file.stem.endswith(ending):
            stems.append(text_file.stem[: -len(ending)])

    candidates = []
    for stem in dict.fromkeys(stems):
        candidates.append(Path("results/engagement") / f"{stem}{suffix}")
        candidates.append(text_file.parent / "engagement" / f"{stem}{suffix}")

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None
