from math import gcd
from pathlib import Path
from typing import Dict, List

import matplotlib
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal

from seva.engagement.features import FeatureExtractor
from seva.engagement.interfaces import EngagementAnalyzer
from seva.logging.logging_utils import get_logger


matplotlib.use("Agg")
import matplotlib.pyplot as plt


logger = get_logger(__name__)


class HeuristicEngagementAnalyzer(EngagementAnalyzer):
    """
    Estimate voice engagement from acoustic features.

    This is a practical, no-training adaptation of the two-level approach from
    Yu, Aoki, and Woodruff (2004): acoustic features are mapped to arousal-like
    observations, then a five-state temporal model smooths them into engagement
    levels.
    """

    METHOD = "feature_proxy_engagement_heuristic"

    def __init__(
        self,
        window_sec: float = 3.0,
        hop_sec: float = 1.0,
        sample_rate: int = 16000,
        output_dir: str = "results/engagement",
        features_dir: str = "results/features",
        stats_window: int = 5,
        weight_arousal_mean: float = 1.25,
        weight_arousal_var: float = 0.85,
        weight_arousal_delta: float = 0.6,
        weight_valence_var: float = 0.5,
        weight_responsiveness: float = 0.9,
        weight_pitch_variability: float = 0.45,
        penalty_low_arousal: float = 1.2,
        penalty_constant_valence: float = 0.8,
        penalty_high_pauses: float = 1.0,
        arousal_low_threshold: float = 0.35,
        arousal_var_low_threshold: float = 0.015,
        valence_var_low_threshold: float = 0.008,
        pause_ratio_high_threshold: float = 0.45,
        smoothing_window: int = 3,
    ):
        self.window_sec = window_sec
        self.hop_sec = hop_sec
        self.sample_rate = sample_rate
        self.output_dir = Path(output_dir)
        self.features_dir = Path(features_dir)
        self.stats_window = max(1, int(stats_window))
        self.weight_arousal_mean = weight_arousal_mean
        self.weight_arousal_var = weight_arousal_var
        self.weight_arousal_delta = weight_arousal_delta
        self.weight_valence_var = weight_valence_var
        self.weight_responsiveness = weight_responsiveness
        self.weight_pitch_variability = weight_pitch_variability
        self.penalty_low_arousal = penalty_low_arousal
        self.penalty_constant_valence = penalty_constant_valence
        self.penalty_high_pauses = penalty_high_pauses
        self.arousal_low_threshold = arousal_low_threshold
        self.arousal_var_low_threshold = arousal_var_low_threshold
        self.valence_var_low_threshold = valence_var_low_threshold
        self.pause_ratio_high_threshold = pause_ratio_high_threshold
        self.smoothing_window = max(1, int(smoothing_window))
        self.extractor = FeatureExtractor(
            window_sec=window_sec,
            hop_sec=hop_sec,
            sample_rate=sample_rate,
        )

    def analyze(self, mp3_path: str) -> Dict:
        audio_path = Path(mp3_path)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.features_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Starting engagement analysis: %s", audio_path)
        features_df = self.extractor.extract_features(audio_path)
        if features_df.empty:
            raise ValueError(f"No feature windows were extracted from {audio_path}")

        features_path = self.extractor.save_features(features_df, str(audio_path), str(self.features_dir))
        timeline_df = self._build_engagement_timeline(features_df)

        timeline_path = self.output_dir / f"{audio_path.stem}_engagement_timeline.csv"
        timeline_df.to_csv(timeline_path, index=False, encoding="utf-8")
        logger.info("Engagement timeline saved: %s", timeline_path)

        plot_path = self.output_dir / f"{audio_path.stem}_engagement.png"
        self._plot_timeline(timeline_df, plot_path)
        logger.info("Engagement plot saved: %s", plot_path)

        summary = self._summary(timeline_df)
        details = self._records(timeline_df)
        logger.info(
            "Engagement analysis complete: windows=%s mean=%.3f min=%s max=%s",
            summary["num_windows"],
            summary["mean_engagement"],
            summary["min_engagement"],
            summary["max_engagement"],
        )

        return {
            "engagement": "estimated",
            "summary": summary,
            "details": details,
            "features_path": str(features_path),
            "timeline_path": str(timeline_path),
            "plot_path": str(plot_path),
        }

    def _build_engagement_timeline(self, features_df: pd.DataFrame) -> pd.DataFrame:
        arousal_score = self._arousal_score(features_df)
        valence_score = self._valence_score(features_df)

        arousal_mean, arousal_var, arousal_delta = self._rolling_stats(arousal_score)
        valence_mean, valence_var, _ = self._rolling_stats(valence_score)

        response_latency = self._series(features_df, "silence_mean_sec")
        responsiveness = 1.0 / (response_latency + 1e-3)
        pitch_variability = self._series(features_df, "f0_std")
        pause_ratio = self._series(features_df, "pause_ratio")

        engagement_score = self._engagement_score(
            arousal_mean,
            arousal_var,
            arousal_delta,
            valence_var,
            responsiveness,
            pitch_variability,
            pause_ratio,
        )
        engagement_score = self._smooth_series(engagement_score)
        engagement_level = np.clip(np.round(engagement_score * 4.0) + 1, 1, 5).astype(int)

        timeline_df = features_df[["timestamp", "window_start", "window_end", "duration"]].copy()
        timeline_df["arousal_score"] = np.round(arousal_score, 6)
        timeline_df["arousal_level"] = self._discretize_levels(arousal_score).astype(int)
        timeline_df["valence_score"] = np.round(valence_score, 6)
        timeline_df["valence_mean"] = np.round(valence_mean, 6)
        timeline_df["valence_var"] = np.round(valence_var, 6)
        timeline_df["arousal_mean"] = np.round(arousal_mean, 6)
        timeline_df["arousal_var"] = np.round(arousal_var, 6)
        timeline_df["arousal_delta"] = np.round(arousal_delta, 6)
        timeline_df["response_latency"] = np.round(response_latency, 6)
        timeline_df["responsiveness"] = np.round(responsiveness, 6)
        timeline_df["pitch_variability"] = np.round(pitch_variability, 6)
        timeline_df["pause_ratio"] = np.round(pause_ratio, 6)
        timeline_df["engagement_score"] = np.round(engagement_score, 6)
        timeline_df["engagement_level"] = engagement_level.astype(int)
        return timeline_df

    def _arousal_score(self, df: pd.DataFrame) -> np.ndarray:
        log_energy = np.log10(self._series(df, "energy_rms_mean") + 1e-8)

        components = [
            0.30 * self._robust_z(log_energy),
            0.16 * self._robust_z(self._series(df, "energy_rms_std")),
            0.16 * self._robust_z(self._series(df, "f0_range")),
            0.12 * self._robust_z(self._series(df, "f0_abs_derivative_mean")),
            0.12 * self._robust_z(self._series(df, "voiced_ratio")),
            0.08 * self._robust_z(self._series(df, "spectral_centroid_mean")),
            -0.16 * self._robust_z(self._series(df, "pause_ratio")),
        ]

        raw_score = np.sum(components, axis=0)
        raw_score = np.nan_to_num(raw_score, nan=0.0, posinf=3.0, neginf=-3.0)
        return 1.0 / (1.0 + np.exp(-raw_score))

    def _discretize_levels(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=np.float64)
        if len(scores) == 1 or float(np.nanstd(scores)) < 1e-8:
            return np.full(len(scores), 3, dtype=int)

        ranks = pd.Series(scores).rank(method="average", pct=True).to_numpy()
        levels = np.ceil(ranks * 5.0).astype(int)
        return np.clip(levels, 1, 5)

    def _viterbi_smooth(self, observations: np.ndarray) -> np.ndarray:
        observations = np.asarray(observations, dtype=int)
        if len(observations) == 0:
            return observations

        states = np.arange(1, 6)
        n_states = len(states)
        n_steps = len(observations)
        emission_weight = 1.15
        transition_weight = 0.85
        initial_weight = 0.15

        dp = np.full((n_steps, n_states), -np.inf, dtype=np.float64)
        back = np.zeros((n_steps, n_states), dtype=int)

        dp[0] = -emission_weight * (states - observations[0]) ** 2
        dp[0] += -initial_weight * (states - 3) ** 2

        for t in range(1, n_steps):
            for state_idx, state in enumerate(states):
                transition_scores = dp[t - 1] - transition_weight * (state - states) ** 2
                best_prev = int(np.argmax(transition_scores))
                back[t, state_idx] = best_prev
                dp[t, state_idx] = transition_scores[best_prev]
                dp[t, state_idx] += -emission_weight * (state - observations[t]) ** 2

        path = np.zeros(n_steps, dtype=int)
        path[-1] = int(np.argmax(dp[-1]))
        for t in range(n_steps - 2, -1, -1):
            path[t] = back[t + 1, path[t + 1]]

        return states[path]

    def _rolling_stats(self, values: np.ndarray) -> np.ndarray:
        series = pd.Series(values, dtype="float64")
        mean = series.rolling(window=self.stats_window, center=True, min_periods=1).mean().to_numpy()
        var = series.rolling(window=self.stats_window, center=True, min_periods=1).var().fillna(0.0).to_numpy()
        delta = series.diff().abs().rolling(window=self.stats_window, center=True, min_periods=1).mean().fillna(0.0).to_numpy()
        return mean, var, delta

    def _smooth_series(self, values: np.ndarray) -> np.ndarray:
        if self.smoothing_window <= 1:
            return values
        series = pd.Series(values, dtype="float64")
        return series.rolling(window=self.smoothing_window, center=True, min_periods=1).median().to_numpy()

    def _valence_score(self, df: pd.DataFrame) -> np.ndarray:
        centroid = self._series(df, "spectral_centroid_mean")
        mfcc1 = self._series(df, "mfcc_1_mean")
        zcr = self._series(df, "zcr_mean")

        components = [
            0.45 * self._robust_z(centroid),
            0.35 * self._robust_z(mfcc1),
            0.20 * self._robust_z(zcr),
        ]
        raw_score = np.sum(components, axis=0)
        raw_score = np.nan_to_num(raw_score, nan=0.0, posinf=3.0, neginf=-3.0)
        return 1.0 / (1.0 + np.exp(-raw_score))

    def _engagement_score(
        self,
        arousal_mean: np.ndarray,
        arousal_var: np.ndarray,
        arousal_delta: np.ndarray,
        valence_var: np.ndarray,
        responsiveness: np.ndarray,
        pitch_variability: np.ndarray,
        pause_ratio: np.ndarray,
    ) -> np.ndarray:
        arousal_mean_z = self._robust_z(arousal_mean)
        arousal_var_z = self._robust_z(arousal_var)
        arousal_delta_z = self._robust_z(arousal_delta)
        valence_var_z = self._robust_z(valence_var)
        responsiveness_z = self._robust_z(responsiveness)
        pitch_var_z = self._robust_z(pitch_variability)

        base = (
            self.weight_arousal_mean * arousal_mean_z
            + self.weight_arousal_var * arousal_var_z
            + self.weight_arousal_delta * arousal_delta_z
            + self.weight_valence_var * valence_var_z
            + self.weight_responsiveness * responsiveness_z
            + self.weight_pitch_variability * pitch_var_z
        )

        penalties = np.zeros_like(base)
        low_arousal = (arousal_mean < self.arousal_low_threshold) & (arousal_var < self.arousal_var_low_threshold)
        penalties = penalties + self.penalty_low_arousal * low_arousal.astype(float)

        constant_valence = valence_var < self.valence_var_low_threshold
        penalties = penalties + self.penalty_constant_valence * constant_valence.astype(float)

        high_pauses = pause_ratio > self.pause_ratio_high_threshold
        penalties = penalties + self.penalty_high_pauses * high_pauses.astype(float)

        score = base - penalties
        score = 1.0 / (1.0 + np.exp(-score))
        return np.clip(score, 0.0, 1.0)

    def _plot_timeline(self, timeline_df: pd.DataFrame, plot_path: Path) -> None:
        x = (timeline_df["window_start"] + timeline_df["window_end"]) / 2.0
        if "engagement_score" in timeline_df:
            y = timeline_df["engagement_score"]
        else:
            y = timeline_df["engagement_level"]

        if "arousal_score" in timeline_df:
            observations = timeline_df["arousal_score"]
        else:
            observations = timeline_df["arousal_level"]

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(x, y, color="#1f77b4", linewidth=2.4, label="Smoothed engagement")
        ax.scatter(x, observations, color="#ff7f0e", s=18, alpha=0.65, label="Arousal observation")
        ax.fill_between(x, y, 0, color="#1f77b4", alpha=0.12)

        ax.set_title("Voice engagement over time")
        ax.set_xlabel("Time, sec")
        ax.set_ylabel("Engagement level")
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(plot_path, dpi=160)
        plt.close(fig)

    def _summary(self, timeline_df: pd.DataFrame) -> Dict:
        if "engagement_score" in timeline_df:
            engagement = timeline_df["engagement_score"].astype(float)
            min_engagement = round(float(engagement.min()), 3)
            max_engagement = round(float(engagement.max()), 3)
        else:
            engagement = timeline_df["engagement_level"].astype(float)
            min_engagement = int(engagement.min())
            max_engagement = int(engagement.max())
        duration = float(timeline_df["window_end"].max()) if not timeline_df.empty else 0.0

        return {
            "method": self.METHOD,
            "duration_sec": round(duration, 3),
            "window_sec": self.window_sec,
            "hop_sec": self.hop_sec,
            "num_windows": int(len(timeline_df)),
            "mean_engagement": round(float(engagement.mean()), 3),
            "min_engagement": min_engagement,
            "max_engagement": max_engagement,
        }

    def _records(self, timeline_df: pd.DataFrame) -> List[Dict]:
        clean_df = timeline_df.replace({np.nan: None})
        return clean_df.to_dict(orient="records")

    def _series(self, df: pd.DataFrame, column: str) -> np.ndarray:
        if column not in df:
            return np.zeros(len(df), dtype=np.float64)
        values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=np.float64)
        finite = values[np.isfinite(values)]
        fill_value = float(np.median(finite)) if len(finite) else 0.0
        return np.nan_to_num(values, nan=fill_value, posinf=fill_value, neginf=fill_value)

    def _robust_z(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        finite = values[np.isfinite(values)]
        if len(finite) == 0:
            return np.zeros(len(values), dtype=np.float64)

        median = float(np.median(finite))
        mad = float(np.median(np.abs(finite - median)))
        scale = 1.4826 * mad
        if scale < 1e-8:
            scale = float(np.std(finite))
        if scale < 1e-8:
            return np.zeros(len(values), dtype=np.float64)

        z = (values - median) / scale
        return np.clip(np.nan_to_num(z, nan=0.0, posinf=3.0, neginf=-3.0), -3.0, 3.0)


class OpenSourceModelEngagementAnalyzer(HeuristicEngagementAnalyzer):
    """
    Engagement proxy based on a pretrained open-source speech emotion model.

    Default model:
    https://huggingface.co/superb/wav2vec2-base-superb-er

    The model predicts emotion classes rather than engagement directly, so this
    analyzer uses the total intensity of all predicted emotions as the
    engagement proxy and applies the same five-state temporal smoothing used by
    the heuristic analyzer.
    """

    METHOD = "pretrained_superb_wav2vec2_raw_emotion_intensity_sum_viterbi_5_state"

    def __init__(
        self,
        model_name: str = "superb/wav2vec2-base-superb-er",
        window_sec: float = 5.0,
        hop_sec: float = 2.5,
        sample_rate: int = 16000,
        output_dir: str = "results/engagement",
        device: str = "cpu",
        batch_size: int = 8,
        local_files_only: bool = False,
    ):
        super().__init__(
            window_sec=window_sec,
            hop_sec=hop_sec,
            sample_rate=sample_rate,
            output_dir=output_dir,
        )
        self.model_name = model_name
        self.device_name = device
        self.batch_size = max(1, int(batch_size))
        self.local_files_only = local_files_only
        self._processor = None
        self._model = None
        self._torch = None
        self._device = None

    def analyze(self, mp3_path: str) -> Dict:
        audio_path = Path(mp3_path)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Starting pretrained model engagement analysis: audio=%s model=%s",
            audio_path,
            self.model_name,
        )
        y, sr = self._load_audio(audio_path)
        windows = self._split_windows(y, sr)
        if not windows:
            raise ValueError(f"No audio windows were created from {audio_path}")

        predictions = self._predict_windows([window["audio"] for window in windows], sr)
        timeline_df = self._build_model_timeline(windows, predictions)

        timeline_path = self.output_dir / f"{audio_path.stem}_model_engagement_timeline.csv"
        timeline_df.to_csv(timeline_path, index=False, encoding="utf-8")
        logger.info("Model engagement timeline saved: %s", timeline_path)

        predictions_path = self.output_dir / f"{audio_path.stem}_emotion_predictions.csv"
        timeline_df.to_csv(predictions_path, index=False, encoding="utf-8")
        logger.info("Emotion predictions saved: %s", predictions_path)

        plot_path = self.output_dir / f"{audio_path.stem}_model_engagement.png"
        self._plot_timeline(timeline_df, plot_path)
        logger.info("Model engagement plot saved: %s", plot_path)

        summary = self._summary(timeline_df)
        summary.update(
            {
                "model_name": self.model_name,
                "model_task": "speech emotion recognition",
                "engagement_mapping": "raw_emotion_intensity_sum",
            }
        )
        details = self._records(timeline_df)

        logger.info(
            "Pretrained model engagement analysis complete: windows=%s mean=%.3f min=%s max=%s",
            summary["num_windows"],
            summary["mean_engagement"],
            summary["min_engagement"],
            summary["max_engagement"],
        )

        return {
            "engagement": "estimated_by_pretrained_model",
            "summary": summary,
            "details": details,
            "timeline_path": str(timeline_path),
            "plot_path": str(plot_path),
            "predictions_path": str(predictions_path),
        }

    def _load_model(self) -> None:
        if self._model is not None:
            return

        try:
            import torch
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        except ImportError as exc:
            raise ImportError(
                "OpenSourceModelEngagementAnalyzer requires transformers and torch. "
                "Install project requirements or run: pip install transformers torch"
            ) from exc

        if self.device_name:
            device = torch.device(self.device_name)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(
            "Loading pretrained speech emotion model: model=%s device=%s local_files_only=%s",
            self.model_name,
            device,
            self.local_files_only,
        )
        try:
            self._processor = AutoFeatureExtractor.from_pretrained(
                self.model_name,
                local_files_only=self.local_files_only,
            )
            self._model = AutoModelForAudioClassification.from_pretrained(
                self.model_name,
                local_files_only=self.local_files_only,
            ).to(device)
        except OSError as exc:
            cache_hint = (
                "The pretrained model is not available locally. Run once with "
                "local_files_only=False and network access, or pre-download the "
                "model into the Hugging Face cache."
            )
            raise RuntimeError(
                f"Could not load pretrained model '{self.model_name}'. {cache_hint}"
            ) from exc
        self._model.eval()
        self._torch = torch
        self._device = device
        logger.info("Pretrained speech emotion model loaded")

    def _load_audio(self, audio_path: Path):
        y, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        y = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if len(y) == 0:
            raise ValueError(f"Audio file is empty: {audio_path}")

        if sr != self.sample_rate:
            common = gcd(int(sr), int(self.sample_rate))
            y = signal.resample_poly(y, self.sample_rate // common, sr // common).astype(np.float32)
            sr = self.sample_rate
        return np.ascontiguousarray(y), int(sr)

    def _split_windows(self, y: np.ndarray, sr: int) -> List[Dict]:
        window_samples = max(1, int(round(self.window_sec * sr)))
        hop_samples = max(1, int(round(self.hop_sec * sr)))
        if len(y) <= window_samples:
            starts = [0]
        else:
            starts = list(range(0, len(y) - window_samples + 1, hop_samples))
            final_start = len(y) - window_samples
            if starts[-1] != final_start:
                starts.append(final_start)

        windows = []
        for start in starts:
            end = min(start + window_samples, len(y))
            windows.append(
                {
                    "audio": y[start:end],
                    "window_start": round(start / sr, 3),
                    "window_end": round(end / sr, 3),
                    "duration": round((end - start) / sr, 3),
                }
            )
        logger.info("Prepared model inference windows: windows=%s", len(windows))
        return windows

    def _predict_windows(self, audio_windows: List[np.ndarray], sr: int) -> List[Dict]:
        self._load_model()
        predictions = []

        total = len(audio_windows)
        if total == 0:
            return predictions

        next_log = 0.2
        log_step = 0.2

        with self._torch.no_grad():
            for start in range(0, total, self.batch_size):
                batch = audio_windows[start : start + self.batch_size]
                inputs = self._processor(
                    batch,
                    sampling_rate=sr,
                    padding=True,
                    return_tensors="pt",
                )
                inputs = {key: value.to(self._device) for key, value in inputs.items()}
                logits = self._model(**inputs).logits
                probabilities = self._torch.softmax(logits, dim=-1).detach().cpu().numpy()
                raw_logits = logits.detach().cpu().numpy()

                for probs, window_logits in zip(probabilities, raw_logits):
                    predictions.append(self._prediction_from_model_outputs(probs, window_logits))

                processed = min(start + len(batch), total)
                progress = processed / total
                if processed == total or progress >= next_log:
                    logger.info(
                        "Model inference progress: %s/%s windows (%.1f%%)",
                        processed,
                        total,
                        progress * 100.0,
                    )
                    next_log = min(1.0, next_log + log_step)

        logger.info("Model inference complete: predictions=%s", len(predictions))
        return predictions

    def _prediction_from_model_outputs(self, probabilities: np.ndarray, logits: np.ndarray) -> Dict:
        id2label = self._model.config.id2label
        probability_scores = {}
        logit_scores = {}
        raw_intensity_scores = {}

        for idx, (probability, logit) in enumerate(zip(probabilities, logits)):
            label = str(id2label.get(idx, idx))
            logit = float(logit)
            probability_scores[label] = float(probability)
            logit_scores[label] = logit
            # Softplus keeps raw logits additive and positive without normalizing them to sum to 1.
            raw_intensity_scores[label] = float(np.log1p(np.exp(-abs(logit))) + max(logit, 0.0))

        top_label = max(probability_scores, key=probability_scores.get)
        top_score = probability_scores[top_label]
        raw_engagement_score = float(sum(raw_intensity_scores.values()))
        return {
            "emotion_label": top_label,
            "emotion_confidence": float(top_score),
            "emotion_scores": probability_scores,
            "emotion_logits": logit_scores,
            "emotion_raw_scores": raw_intensity_scores,
            "raw_engagement_score": raw_engagement_score,
        }

    def _build_model_timeline(self, windows: List[Dict], predictions: List[Dict]) -> pd.DataFrame:
        if len(windows) != len(predictions):
            raise ValueError("Model predictions count does not match audio windows count")

        raw_engagement_scores = np.array(
            [prediction["raw_engagement_score"] for prediction in predictions],
            dtype=np.float64,
        )
        engagement_scores = self._normalize_model_scores(raw_engagement_scores)
        arousal_levels = self._discretize_levels(engagement_scores)
        engagement_levels = self._viterbi_smooth(arousal_levels)

        rows = []
        for window, prediction, raw_score, engagement_score, arousal_level, engagement_level in zip(
            windows,
            predictions,
            raw_engagement_scores,
            engagement_scores,
            arousal_levels,
            engagement_levels,
        ):
            engagement_score = round(float(engagement_score), 6)
            row = {
                "timestamp": window["window_start"],
                "window_start": window["window_start"],
                "window_end": window["window_end"],
                "duration": window["duration"],
                "arousal_score": engagement_score,
                "arousal_level": int(arousal_level),
                "engagement_level": int(engagement_level),
                "engagement_score": engagement_score,
                "engagement_raw_score": round(float(raw_score), 6),
                "emotion_label": prediction["emotion_label"],
                "emotion_confidence": round(prediction["emotion_confidence"], 6),
            }
            for label, score in prediction["emotion_scores"].items():
                safe_label = "".join(ch if ch.isalnum() else "_" for ch in label.lower()).strip("_")
                row[f"emotion_{safe_label}"] = round(score, 6)
            for label, score in prediction["emotion_logits"].items():
                safe_label = "".join(ch if ch.isalnum() else "_" for ch in label.lower()).strip("_")
                row[f"emotion_logit_{safe_label}"] = round(score, 6)
            for label, score in prediction["emotion_raw_scores"].items():
                safe_label = "".join(ch if ch.isalnum() else "_" for ch in label.lower()).strip("_")
                row[f"emotion_raw_{safe_label}"] = round(score, 6)
            rows.append(row)

        return pd.DataFrame(rows)

    def _normalize_model_scores(self, raw_scores: np.ndarray) -> np.ndarray:
        raw_scores = np.asarray(raw_scores, dtype=np.float64)
        if len(raw_scores) == 0:
            return raw_scores

        finite = raw_scores[np.isfinite(raw_scores)]
        if len(finite) == 0:
            return np.full(len(raw_scores), 0.5, dtype=np.float64)

        fill_value = float(np.median(finite))
        raw_scores = np.nan_to_num(raw_scores, nan=fill_value, posinf=fill_value, neginf=fill_value)
        low = float(np.percentile(raw_scores, 5))
        high = float(np.percentile(raw_scores, 95))
        if high - low < 1e-8:
            return np.full(len(raw_scores), 0.5, dtype=np.float64)

        normalized = (raw_scores - low) / (high - low)
        return np.clip(normalized, 0.0, 1.0)
