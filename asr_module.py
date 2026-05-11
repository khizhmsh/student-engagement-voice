"""
ASR Module
faster-whisper
Поддерживает: русский язык, word-level + segment timestamps
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Union
from dataclasses import dataclass

import numpy as np
import pandas as pd
from faster_whisper import WhisperModel
from tqdm import tqdm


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
        model_size: str = "large-v3",      # large-v3-turbo / medium / large-v3
        device: str = "cuda",               # "cuda" или "cpu"
        compute_type: str = "float16",      # float16 / int8 / float32
        language: str = "ru",
        beam_size: int = 5,
        vad_filter: bool = True,
    ):
        print(f"Загрузка модели Whisper: {model_size} на {device}...")
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            download_root="./models/whisper"
        )
        self.language = language
        self.beam_size = beam_size
        self.vad_filter = vad_filter

        print("Модель успешно загружена!")

    def transcribe(
        self,
        audio_path: Union[str, Path],
        word_timestamps: bool = True,
        vad_parameters: Optional[Dict] = None,
        **kwargs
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
            **kwargs
        )

        transcription = {
            "audio_path": audio_path,
            "language": info.language,
            "language_probability": info.language_probability,
            "duration": info.duration,
            "segments": [],
            "full_text": ""
        }

        all_words = []
        full_text_parts = []

        print(f"Транскрибирую... (длительность аудио: {info.duration:.1f} сек)")

        for segment in tqdm(segments, desc="Обработка сегментов"):
            seg_dict = {
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
                "text": segment.text.strip(),
                "words": []
            }

            if segment.words:
                for word in segment.words:
                    word_info = {
                        "word": word.word.strip(),
                        "start": round(word.start, 3),
                        "end": round(word.end, 3),
                        "probability": round(float(word.probability), 4)
                    }
                    seg_dict["words"].append(word_info)
                    all_words.append(word_info)

            full_text_parts.append(segment.text.strip())
            transcription["segments"].append(seg_dict)

        transcription["full_text"] = " ".join(full_text_parts)
        transcription["words"] = all_words
        transcription["processing_time"] = round(time.time() - start_time, 2)

        print(f"Транскрипция завершена за {transcription['processing_time']} сек")
        return transcription

    def save_transcription(
        self,
        transcription: Dict,
        output_dir: str = "results/transcriptions",
        filename: Optional[str] = None
    ) -> Dict[str, str]:
        if filename is None:
            base_name = Path(transcription["audio_path"]).stem
            filename = f"{base_name}_transcription"

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # 1. JSON (полная информация)
        json_path = output_path / f"{filename}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(transcription, f, ensure_ascii=False, indent=2)

        # 2. CSV с сегментами
        segments_data = []
        for seg in transcription["segments"]:
            segments_data.append({
                "start": seg["start"],
                "end": seg["end"],
                "duration": round(seg["end"] - seg["start"], 3),
                "text": seg["text"]
            })

        df_segments = pd.DataFrame(segments_data)
        csv_path = output_path / f"{filename}_segments.csv"
        df_segments.to_csv(csv_path, index=False, encoding='utf-8')

        # 3. Простой TXT
        txt_path = output_path / f"{filename}.txt"
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(transcription["full_text"])

        return {
            "json": str(json_path),
            "csv": str(csv_path),
            "txt": str(txt_path)
        }

    def transcribe_and_save(
        self,
        audio_path: str,
        output_dir: str = "results",
        **kwargs
    ) -> Dict:
        transcription = self.transcribe(audio_path, **kwargs)
        paths = self.save_transcription(transcription, output_dir)
        
        print(f"\n✅ Результаты сохранены:")
        for key, path in paths.items():
            print(f"   {key.upper()}: {path}")
            
        return transcription

