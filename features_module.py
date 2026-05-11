"""
Feature Extraction Module для анализа вовлечённости и усталости по речи
Извлекает просодические и спектральные признаки по скользящим окнам
"""

import os
import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
from tqdm import tqdm


class FeatureExtractor:
    def __init__(
        self,
        window_sec: float = 3.0,      # размер окна в секундах
        hop_sec: float = 1.0,         # шаг окна (overlap = window - hop)
        sample_rate: int = 16000,
        n_mfcc: int = 13,
    ):
        self.window_sec = window_sec
        self.hop_sec = hop_sec
        self.sr = sample_rate
        self.n_mfcc = n_mfcc

    def extract_features(self, audio_path: Union[str, Path]) -> pd.DataFrame:
        audio_path = str(audio_path)
        print(f"Загрузка аудио: {audio_path}")

        # Загрузка аудио
        y, sr = librosa.load(audio_path, sr=self.sr)
        self.sr = sr  # обновляем на случай, если был другой

        total_duration = len(y) / sr
        print(f"Длительность: {total_duration:.2f} сек | SR: {sr} Hz")

        # Параметры окон
        window_samples = int(self.window_sec * sr)
        hop_samples = int(self.hop_sec * sr)

        features_list = []

        # Скользящие окна
        for start in tqdm(range(0, len(y) - window_samples + 1, hop_samples), desc="Извлечение признаков"):
            end = start + window_samples
            y_window = y[start:end]

            timestamp = start / sr  # начало окна в секундах

            # Просодические признаки
            prosodic = self._extract_prosodic(y_window, sr)

            # Спектральные признаки
            spectral = self._extract_spectral(y_window, sr)

            # Объединяем
            window_features = {
                "timestamp": round(timestamp, 3),
                "window_start": round(timestamp, 3),
                "window_end": round(end / sr, 3),
                "duration": round(self.window_sec, 2),
                **prosodic,
                **spectral
            }
            features_list.append(window_features)

        df = pd.DataFrame(features_list)
        print(f"Извлечено {len(df)} окон")
        return df

    def _extract_prosodic(self, y: np.ndarray, sr: int) -> Dict:
        features = {}

        # 1. Fundamental Frequency (F0 / Pitch)
        f0, voiced_flag, _ = librosa.pyin(
            y, 
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=sr
        )
        f0 = f0[voiced_flag]  # только voiced frames

        features["f0_mean"] = float(np.nanmean(f0)) if len(f0) > 0 else np.nan
        features["f0_std"] = float(np.nanstd(f0)) if len(f0) > 0 else np.nan
        features["f0_min"] = float(np.nanmin(f0)) if len(f0) > 0 else np.nan
        features["f0_max"] = float(np.nanmax(f0)) if len(f0) > 0 else np.nan
        features["f0_range"] = features["f0_max"] - features["f0_min"] if not np.isnan(features["f0_max"]) else np.nan

        # 2. Energy / RMS
        rms = librosa.feature.rms(y=y)[0]
        features["energy_rms_mean"] = float(np.mean(rms))
        features["energy_rms_std"] = float(np.std(rms))
        features["energy_rms_max"] = float(np.max(rms))

        # 3. Zero Crossing Rate (связан с темпом и звонкостью)
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features["zcr_mean"] = float(np.mean(zcr))

        # 4. Jitter (вариабельность F0)
        if len(f0) > 1:
            jitter = np.mean(np.abs(np.diff(f0)) / f0[:-1])
            features["jitter"] = float(jitter)
        else:
            features["jitter"] = np.nan

        # 5. Паузы (считается silence в окне)
        silence_threshold = 0.01 * np.max(np.abs(y))
        silence_ratio = np.mean(np.abs(y) < silence_threshold)
        features["pause_ratio"] = float(silence_ratio)

        return features

    def _extract_spectral(self, y: np.ndarray, sr: int) -> Dict:
        features = {}

        # MFCC
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc)
        for i in range(self.n_mfcc):
            features[f"mfcc_{i+1}_mean"] = float(np.mean(mfcc[i]))
            features[f"mfcc_{i+1}_std"] = float(np.std(mfcc[i]))

        # Spectral Centroid
        spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features["spectral_centroid_mean"] = float(np.mean(spec_cent))
        features["spectral_centroid_std"] = float(np.std(spec_cent))

        # Spectral Bandwidth
        spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        features["spectral_bandwidth_mean"] = float(np.mean(spec_bw))

        # Spectral Rolloff
        spec_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        features["spectral_rolloff_mean"] = float(np.mean(spec_rolloff))

        # Mel Spectrogram (средняя энергия по mel-бандам)
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel_spec)
        features["mel_energy_mean"] = float(np.mean(mel_db))

        return features

    def save_features(self, df: pd.DataFrame, audio_path: str, output_dir: str = "results/features"):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        base_name = Path(audio_path).stem
        save_path = output_path / f"{base_name}_features.csv"

        df.to_csv(save_path, index=False, encoding='utf-8')
        print(f"Признаки сохранены: {save_path}")
        return save_path
