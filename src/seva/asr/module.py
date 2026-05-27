"""
ASR module based on faster-whisper.

Supports word-level and segment-level timestamps. Logs are emitted through the
shared project logger; tqdm progress bars remain visible in the console.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd
from faster_whisper import WhisperModel
from tqdm import tqdm

from seva.logging.logging_utils import get_logger


logger = get_logger(__name__)


@dataclass
class TranscriptionSegment:
    start: float
    end: float
    text: str
    words: List[Dict]
    speaker: Optional[str] = None


class ASRModule:
    def __init__(
        self,
        model_size: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "float16",
        language: str = "ru",
        beam_size: int = 5,
        vad_filter: bool = True,
    ):
        logger.info(
            "Loading Whisper model: model=%s device=%s compute_type=%s",
            model_size,
            device,
            compute_type,
        )
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            download_root="./models/whisper",
        )
        self.language = language
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        logger.info("Whisper model loaded successfully")

    def _transcribe(
        self,
        audio_path: Union[str, Path],
        word_timestamps: bool = True,
        vad_parameters: Optional[Dict] = None,
        **kwargs,
    ) -> Dict:
        audio_path = str(audio_path)
        start_time = time.time()

        segments, info = self.model.transcribe(
            audio_path,
            language=self.language if self.language != "auto" else None,
            beam_size=self.beam_size,
            word_timestamps=word_timestamps,
            vad_filter=self.vad_filter,
            vad_parameters=vad_parameters or {"threshold": 0.5},
            **kwargs,
        )

        transcription = {
            "audio_path": audio_path,
            "language": info.language,
            "language_probability": info.language_probability,
            "duration": info.duration,
            "segments": [],
            "full_text": "",
        }

        all_words = []
        full_text_parts = []

        logger.info("Transcribing audio: path=%s duration=%.1f sec", audio_path, info.duration)

        for segment in tqdm(segments, desc="Processing ASR segments"):
            seg_dict = {
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
                "text": segment.text.strip(),
                "words": [],
            }

            if segment.words:
                for word in segment.words:
                    word_info = {
                        "word": word.word.strip(),
                        "start": round(word.start, 3),
                        "end": round(word.end, 3),
                        "probability": round(float(word.probability), 4),
                    }
                    seg_dict["words"].append(word_info)
                    all_words.append(word_info)

            full_text_parts.append(segment.text.strip())
            transcription["segments"].append(seg_dict)

        transcription["full_text"] = " ".join(full_text_parts)
        transcription["words"] = all_words
        transcription["processing_time"] = round(time.time() - start_time, 2)

        logger.info(
            "Transcription complete: segments=%s words=%s processing_time=%.2f sec",
            len(transcription["segments"]),
            len(transcription["words"]),
            transcription["processing_time"],
        )
        return transcription

    def _save_transcription(
        self,
        transcription: Dict,
        output_dir: str = "results/transcriptions",
        filename: Optional[str] = None,
    ) -> Dict[str, str]:
        if filename is None:
            base_name = Path(transcription["audio_path"]).stem
            filename = f"{base_name}_transcription"

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        json_path = output_path / f"{filename}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(transcription, f, ensure_ascii=False, indent=2)

        segments_data = []
        for seg in transcription["segments"]:
            segments_data.append(
                {
                    "start": seg["start"],
                    "end": seg["end"],
                    "duration": round(seg["end"] - seg["start"], 3),
                    "text": seg["text"],
                }
            )

        df_segments = pd.DataFrame(segments_data)
        csv_path = output_path / f"{filename}_segments.csv"
        df_segments.to_csv(csv_path, index=False, encoding="utf-8")

        txt_path = output_path / f"{filename}.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(transcription["full_text"])

        paths = {
            "json": str(json_path),
            "csv": str(csv_path),
            "txt": str(txt_path),
        }
        logger.info("Transcription files saved: %s", paths)
        return paths

    def _get_output_paths(
        self,
        audio_path: Union[str, Path],
        output_dir: str = "results",
        filename: Optional[str] = None,
    ) -> Dict[str, str]:
        if filename is None:
            base_name = Path(audio_path).stem
            filename = f"{base_name}_transcription"

        output_path = Path(output_dir)
        return {
            "json": str(output_path / f"{filename}.json"),
            "csv": str(output_path / f"{filename}_segments.csv"),
            "txt": str(output_path / f"{filename}.txt"),
        }

    def transcribe_and_save(
        self,
        audio_path: str,
        output_dir: str = "results",
        skip_if_exists: bool = True,
        **kwargs,
    ) -> Dict:
        paths = self._get_output_paths(audio_path, output_dir)
        if skip_if_exists and all(Path(p).is_file() for p in paths.values()):
            logger.info("Using existing transcription files: %s", paths)
            return paths

        transcription = self._transcribe(audio_path, **kwargs)
        return self._save_transcription(transcription, output_dir)
