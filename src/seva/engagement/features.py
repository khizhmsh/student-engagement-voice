"""
Fast feature extraction for voice engagement analysis.

The public FeatureExtractor API is intentionally kept compatible with the
previous implementation: extract_features(audio_path) returns a pandas
DataFrame with one row per sliding audio window.
"""

from math import gcd
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal
from scipy.fft import dct
from tqdm import tqdm

from seva.logging.logging_utils import get_logger


EPS = 1e-10
logger = get_logger(__name__)


class FeatureExtractor:
    def __init__(
        self,
        window_sec: float = 3.0,
        hop_sec: float = 1.0,
        sample_rate: int = 16000,
        n_mfcc: int = 13,
    ):
        self.window_sec = window_sec
        self.hop_sec = hop_sec
        self.sr = sample_rate
        self.n_mfcc = n_mfcc

    def extract_features(self, audio_path: Union[str, Path]) -> pd.DataFrame:
        audio_path = str(audio_path)
        logger.info("Loading audio for feature extraction: %s", audio_path)

        y, sr = self._load_audio(audio_path)
        self.sr = sr

        total_duration = len(y) / sr
        logger.info("Audio duration: %.2f sec | sample_rate=%s Hz", total_duration, sr)

        window_samples = max(1, int(round(self.window_sec * sr)))
        hop_samples = max(1, int(round(self.hop_sec * sr)))
        starts = self._window_starts(len(y), window_samples, hop_samples)

        features_list = []
        for start in tqdm(starts, desc="Extracting features", leave=False):
            end = min(start + window_samples, len(y))
            y_window = y[start:end]

            timestamp = start / sr
            window_end = end / sr
            actual_duration = max(0.0, window_end - timestamp)

            prosodic = self._extract_prosodic(y_window, sr)
            spectral = self._extract_spectral(y_window, sr)

            features_list.append(
                {
                    "timestamp": round(timestamp, 3),
                    "window_start": round(timestamp, 3),
                    "window_end": round(window_end, 3),
                    "duration": round(actual_duration, 3),
                    **prosodic,
                    **spectral,
                }
            )

        df = pd.DataFrame(features_list)
        logger.info("Feature extraction complete: windows=%s", len(df))
        return df

    def _load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        y, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        y = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        if len(y) == 0:
            raise ValueError(f"Audio file is empty: {audio_path}")

        target_sr = int(self.sr) if self.sr else sr
        if sr != target_sr:
            common = gcd(int(sr), int(target_sr))
            y = signal.resample_poly(y, target_sr // common, sr // common).astype(np.float32)
            sr = target_sr

        return np.ascontiguousarray(y), int(sr)

    def _window_starts(self, total_samples: int, window_samples: int, hop_samples: int) -> List[int]:
        if total_samples <= window_samples:
            return [0]

        starts = list(range(0, total_samples - window_samples + 1, hop_samples))
        final_start = total_samples - window_samples
        if starts[-1] != final_start:
            starts.append(final_start)
        return starts

    def _extract_prosodic(self, y: np.ndarray, sr: int) -> Dict[str, float]:
        features: Dict[str, float] = {}

        frames = self._frames(y, sr, frame_sec=0.030, hop_sec=0.010)
        rms = self._frame_rms(frames)
        zcr = self._frame_zcr(frames)
        f0, voiced_flag = self._estimate_f0_from_spectral_peak(frames, rms, sr)
        voiced_f0 = f0[voiced_flag]

        features["f0_mean"] = self._nan_stat(voiced_f0, np.mean)
        features["f0_std"] = self._nan_stat(voiced_f0, np.std)
        features["f0_min"] = self._nan_stat(voiced_f0, np.min)
        features["f0_max"] = self._nan_stat(voiced_f0, np.max)
        features["f0_range"] = self._safe_subtract(features["f0_max"], features["f0_min"])
        features["f0_p25"] = self._nan_percentile(voiced_f0, 25)
        features["f0_p75"] = self._nan_percentile(voiced_f0, 75)

        f0_diff = np.diff(voiced_f0) if len(voiced_f0) > 1 else np.array([], dtype=np.float32)
        abs_f0_diff = np.abs(f0_diff)
        features["f0_derivative_mean"] = self._nan_stat(f0_diff, np.mean)
        features["f0_derivative_max"] = self._nan_stat(f0_diff, np.max)
        features["f0_derivative_min"] = self._nan_stat(f0_diff, np.min)
        features["f0_derivative_std"] = self._nan_stat(f0_diff, np.std)
        features["f0_derivative_range"] = self._safe_subtract(
            features["f0_derivative_max"], features["f0_derivative_min"]
        )
        features["f0_abs_derivative_mean"] = self._nan_stat(abs_f0_diff, np.mean)
        features["f0_abs_derivative_std"] = self._nan_stat(abs_f0_diff, np.std)

        features["energy_rms_mean"] = float(np.mean(rms))
        features["energy_rms_std"] = float(np.std(rms))
        features["energy_rms_max"] = float(np.max(rms))
        features["energy_rms_median"] = float(np.median(rms))

        energy_diff = np.diff(rms) if len(rms) > 1 else np.array([], dtype=np.float32)
        features["energy_derivative_mean"] = self._nan_stat(energy_diff, np.mean)
        features["energy_derivative_std"] = self._nan_stat(energy_diff, np.std)
        features["energy_derivative_max"] = self._nan_stat(energy_diff, np.max)
        features["energy_derivative_median"] = self._nan_stat(energy_diff, np.median)
        features["energy_derivative_min"] = self._nan_stat(energy_diff, np.min)

        non_silent = self._non_silent_mask(rms)
        features["pause_ratio"] = float(1.0 - np.mean(non_silent))
        features["non_silent_ratio"] = float(np.mean(non_silent))
        features["zcr_mean"] = float(np.mean(zcr))
        features["zcr_std"] = float(np.std(zcr))

        silence_lengths = self._run_lengths(~non_silent)
        silence_mean = float(np.mean(silence_lengths)) if len(silence_lengths) else 0.0
        silence_max = float(np.max(silence_lengths)) if len(silence_lengths) else 0.0
        features["silence_mean_sec"] = silence_mean * 0.010
        features["silence_max_sec"] = silence_max * 0.010

        features.update(self._voiced_region_features(voiced_flag, f0))
        features.update(self._energy_band_features(y, sr))

        return features

    def _extract_spectral(self, y: np.ndarray, sr: int) -> Dict[str, float]:
        features: Dict[str, float] = {}

        frames = self._frames(y, sr, frame_sec=0.025, hop_sec=0.010)
        window = np.hanning(frames.shape[1]).astype(np.float32)
        windowed = frames * window
        n_fft = self._next_power_of_two(frames.shape[1])
        spectrum = np.abs(np.fft.rfft(windowed, n=n_fft, axis=1)) ** 2
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

        total_power = np.sum(spectrum, axis=1) + EPS
        centroid = np.sum(spectrum * freqs, axis=1) / total_power
        bandwidth = np.sqrt(np.sum(spectrum * (freqs - centroid[:, None]) ** 2, axis=1) / total_power)
        rolloff = self._spectral_rolloff(spectrum, freqs, total_power, threshold=0.85)

        features["spectral_centroid_mean"] = float(np.mean(centroid))
        features["spectral_centroid_std"] = float(np.std(centroid))
        features["spectral_bandwidth_mean"] = float(np.mean(bandwidth))
        features["spectral_bandwidth_std"] = float(np.std(bandwidth))
        features["spectral_rolloff_mean"] = float(np.mean(rolloff))
        features["spectral_rolloff_std"] = float(np.std(rolloff))

        mel_spec = self._mel_spectrogram(spectrum, sr, n_fft=n_fft, n_mels=40)
        log_mel = np.log(mel_spec + EPS)
        mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, : self.n_mfcc]

        for i in range(self.n_mfcc):
            features[f"mfcc_{i + 1}_mean"] = float(np.mean(mfcc[:, i]))
            features[f"mfcc_{i + 1}_std"] = float(np.std(mfcc[:, i]))

        features["mel_energy_mean"] = float(np.mean(log_mel))
        features["mel_energy_std"] = float(np.std(log_mel))

        return features

    def save_features(self, df: pd.DataFrame, audio_path: str, output_dir: str = "results/features"):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        base_name = Path(audio_path).stem
        save_path = output_path / f"{base_name}_features.csv"

        df.to_csv(save_path, index=False, encoding="utf-8")
        logger.info("Features saved: %s", save_path)
        return save_path

    def _frames(self, y: np.ndarray, sr: int, frame_sec: float, hop_sec: float) -> np.ndarray:
        frame_length = max(1, int(round(frame_sec * sr)))
        hop_length = max(1, int(round(hop_sec * sr)))

        if len(y) < frame_length:
            y = np.pad(y, (0, frame_length - len(y)))

        n_frames = 1 + (len(y) - frame_length) // hop_length
        shape = (n_frames, frame_length)
        strides = (hop_length * y.strides[0], y.strides[0])
        return np.lib.stride_tricks.as_strided(y, shape=shape, strides=strides)

    def _run_lengths(self, mask: np.ndarray) -> np.ndarray:
        lengths = []
        count = 0
        for value in mask:
            if value:
                count += 1
            elif count:
                lengths.append(count)
                count = 0
        if count:
            lengths.append(count)
        return np.asarray(lengths, dtype=np.float32)

    def _frame_rms(self, frames: np.ndarray) -> np.ndarray:
        return np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + EPS).astype(np.float32)

    def _frame_zcr(self, frames: np.ndarray) -> np.ndarray:
        signs = np.signbit(frames)
        crossings = np.logical_xor(signs[:, 1:], signs[:, :-1])
        return np.mean(crossings, axis=1).astype(np.float32)

    def _estimate_f0_from_spectral_peak(
        self, frames: np.ndarray, rms: np.ndarray, sr: int, fmin: float = 50.0, fmax: float = 500.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        window = np.hanning(frames.shape[1]).astype(np.float32)
        n_fft = self._next_power_of_two(frames.shape[1] * 2)
        spectrum = np.abs(np.fft.rfft(frames * window, n=n_fft, axis=1)) ** 2
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        band_mask = (freqs >= fmin) & (freqs <= fmax)

        if not np.any(band_mask):
            return np.full(len(frames), np.nan), np.zeros(len(frames), dtype=bool)

        band_power = spectrum[:, band_mask]
        band_freqs = freqs[band_mask]
        peak_idx = np.argmax(band_power, axis=1)
        peak_power = band_power[np.arange(len(frames)), peak_idx]
        total_power = np.sum(spectrum, axis=1) + EPS
        peak_ratio = peak_power / total_power

        rms_threshold = max(float(np.max(rms)) * 0.08, 1e-5)
        voiced_flag = (rms > rms_threshold) & (peak_ratio > 0.015)

        f0 = band_freqs[peak_idx].astype(np.float32)
        f0[~voiced_flag] = np.nan
        return f0, voiced_flag

    def _voiced_region_features(self, voiced_flag: np.ndarray, f0: np.ndarray) -> Dict[str, float]:
        regions: List[Tuple[int, int]] = []
        start = None
        for idx, is_voiced in enumerate(voiced_flag):
            if is_voiced and start is None:
                start = idx
            elif not is_voiced and start is not None:
                regions.append((start, idx))
                start = None
        if start is not None:
            regions.append((start, len(voiced_flag)))

        region_lengths = np.array([end - start for start, end in regions], dtype=np.float32)
        region_max_f0 = np.array(
            [np.nanmax(f0[start:end]) for start, end in regions if np.any(np.isfinite(f0[start:end]))],
            dtype=np.float32,
        )

        voiced_frames = float(np.sum(voiced_flag))
        unvoiced_frames = float(len(voiced_flag) - voiced_frames)

        return {
            "voiced_ratio": float(voiced_frames / max(len(voiced_flag), 1)),
            "unvoiced_ratio": float(unvoiced_frames / max(len(voiced_flag), 1)),
            "voiced_unvoiced_frame_ratio": float(voiced_frames / max(unvoiced_frames, 1.0)),
            "voiced_region_count": float(len(regions)),
            "voiced_region_mean_frames": self._nan_stat(region_lengths, np.mean),
            "voiced_region_std_frames": self._nan_stat(region_lengths, np.std),
            "voiced_region_max_frames": self._nan_stat(region_lengths, np.max),
            "voiced_region_mean_max_f0": self._nan_stat(region_max_f0, np.mean),
        }

    def _energy_band_features(self, y: np.ndarray, sr: int) -> Dict[str, float]:
        if len(y) == 0:
            y = np.zeros(1, dtype=np.float32)

        window = np.hanning(len(y)).astype(np.float32)
        n_fft = self._next_power_of_two(len(y))
        spectrum = np.abs(np.fft.rfft(y * window, n=n_fft)) ** 2
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        total = float(np.sum(spectrum) + EPS)

        bands = {
            "energy_band_lt_200": freqs < 200,
            "energy_band_200_300": (freqs >= 200) & (freqs < 300),
            "energy_band_300_500": (freqs >= 300) & (freqs < 500),
            "energy_band_500_1000": (freqs >= 500) & (freqs < 1000),
            "energy_band_1000_2000": (freqs >= 1000) & (freqs < 2000),
            "energy_band_gt_2000": freqs >= 2000,
        }

        return {name: float(np.sum(spectrum[mask]) / total) for name, mask in bands.items()}

    def _non_silent_mask(self, rms: np.ndarray) -> np.ndarray:
        if len(rms) == 0:
            return np.array([False])
        threshold = max(float(np.max(rms)) * 0.05, 1e-5)
        return rms > threshold

    def _mel_spectrogram(self, spectrum: np.ndarray, sr: int, n_fft: int, n_mels: int) -> np.ndarray:
        filters = self._mel_filterbank(sr, n_fft, n_mels)
        return np.maximum(np.dot(spectrum, filters.T), EPS)

    def _mel_filterbank(self, sr: int, n_fft: int, n_mels: int) -> np.ndarray:
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        mel_min = self._hz_to_mel(0.0)
        mel_max = self._hz_to_mel(sr / 2.0)
        mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
        hz_points = self._mel_to_hz(mel_points)

        filters = np.zeros((n_mels, len(freqs)), dtype=np.float32)
        for mel_idx in range(n_mels):
            left = hz_points[mel_idx]
            center = hz_points[mel_idx + 1]
            right = hz_points[mel_idx + 2]

            left_slope = (freqs - left) / max(center - left, EPS)
            right_slope = (right - freqs) / max(right - center, EPS)
            filters[mel_idx] = np.maximum(0.0, np.minimum(left_slope, right_slope))

            area = np.sum(filters[mel_idx])
            if area > EPS:
                filters[mel_idx] /= area

        return filters

    def _spectral_rolloff(
        self, spectrum: np.ndarray, freqs: np.ndarray, total_power: np.ndarray, threshold: float
    ) -> np.ndarray:
        cumulative = np.cumsum(spectrum, axis=1)
        targets = threshold * total_power
        indices = np.argmax(cumulative >= targets[:, None], axis=1)
        return freqs[indices]

    def _next_power_of_two(self, value: int) -> int:
        return 1 << max(1, int(value - 1).bit_length())

    def _nan_stat(self, values: np.ndarray, func) -> float:
        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]
        if len(values) == 0:
            return float("nan")
        return float(func(values))

    def _nan_percentile(self, values: np.ndarray, percentile: float) -> float:
        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]
        if len(values) == 0:
            return float("nan")
        return float(np.percentile(values, percentile))

    def _safe_subtract(self, left: float, right: float) -> float:
        if not np.isfinite(left) or not np.isfinite(right):
            return float("nan")
        return float(left - right)

    def _hz_to_mel(self, hz):
        return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)

    def _mel_to_hz(self, mel):
        return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)
