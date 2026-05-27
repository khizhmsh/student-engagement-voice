from pathlib import Path
import inspect

from seva.audio.utils import extract_audio, convert_to_mp3
from seva.asr.module import ASRModule
from seva.reporting.report_generator import generate_report, get_report_path
from seva.engagement.analyzer import HeuristicEngagementAnalyzer
from seva.engagement.interfaces import EngagementAnalyzer
from seva.logging.logging_utils import get_logger, run_logging_context
from seva.timeline import add_engagement_minima, smooth_engagement_timeline


logger = get_logger(__name__)

class PostProcessingPipeline:
    def __init__(self, engagement_analyzer: EngagementAnalyzer = None, interpolate: bool = False, interpolation_kind: str = "spline"):
        self.engagement_analyzer = engagement_analyzer or HeuristicEngagementAnalyzer()
        self.interpolate = interpolate
        self.interpolation_kind = interpolation_kind

    def run(
        self,
        video_path: str,
        # ASR params
        asr_model: str = "large-v3",
        asr_device: str = "cuda",
        asr_compute_type: str = "float16",
        asr_language: str = "ru",
        asr_beam_size: int = 5,
        asr_vad_filter: bool = True,
        force_transcribe: bool = False,
        audio_output_dir: str = None,
        engagement_analyzer_name: str = None,
        cache_audio: bool = True,
        cache_asr: bool = True,
        cache_engagement: bool = True,
        cache_interpolation: bool = True,
        cache_report: bool = True,
        base_output_dir: str = "results/runs",
        # Engagement analyzer params
        window_sec: float = 3.0,
        hop_sec: float = 1.0,
        sample_rate: int = 16000,
        # Interpolation
        interpolate: bool = True,
        interpolation_kind: str = "polynomial",
        **kwargs
    ):
        """
        Все параметры можно задавать из main.py через run(...)
        """
        video_path_obj = Path(video_path)
        if not video_path_obj.is_file():
            logger.error(f"Input video file does not exist: {video_path}")
            raise FileNotFoundError(f"Input video file does not exist: {video_path}")

        run_dir = Path(base_output_dir) / video_path_obj.stem
        analyzer_key = (engagement_analyzer_name or "markov").lower()
        analyzer_dir = run_dir / "engagement" / analyzer_key
        asr_dir = run_dir / "asr"
        features_dir = run_dir / "features"
        reports_dir = run_dir / "reports" / analyzer_key
        audio_dir = Path(audio_output_dir) if audio_output_dir else (run_dir / "audio")

        log_stem = video_path_obj.stem
        with run_logging_context(log_stem) as log_context:
            try:
                logger.info("Starting post-processing pipeline: %s", video_path)
                wav_path = extract_audio(
                    str(video_path_obj),
                    output_dir=str(audio_dir),
                    skip_if_exists=cache_audio,
                )
                mp3_path = convert_to_mp3(
                    wav_path,
                    output_dir=str(audio_dir),
                    skip_if_exists=cache_audio,
                )

                # Используем параметры для ASR
                asr = ASRModule(
                    model_size=asr_model,
                    device=asr_device,
                    compute_type=asr_compute_type,
                    language=asr_language,
                    beam_size=asr_beam_size,
                    vad_filter=asr_vad_filter,
                )
                text_paths = asr.transcribe_and_save(
                    mp3_path,
                    output_dir=str(asr_dir),
                    skip_if_exists=cache_asr and not force_transcribe,
                )

                # Engagement analyzer: если поддерживает параметры, создаём новый экземпляр
                analyzer = self.engagement_analyzer
                if hasattr(analyzer, "set_params"):
                    analyzer.set_params(window_sec=window_sec, hop_sec=hop_sec, sample_rate=sample_rate)
                elif hasattr(analyzer, "__init__"):
                    init_kwargs = {
                        "window_sec": window_sec,
                        "hop_sec": hop_sec,
                        "sample_rate": sample_rate,
                        "output_dir": str(analyzer_dir),
                        "features_dir": str(features_dir),
                    }
                    signature = inspect.signature(type(analyzer).__init__)
                    accepted = {
                        name
                        for name, param in signature.parameters.items()
                        if name != "self" and param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
                    }
                    filtered_kwargs = {key: value for key, value in init_kwargs.items() if key in accepted}
                    analyzer = type(analyzer)(**filtered_kwargs)

                engagement_cached = False
                engagement_data = None
                if cache_engagement:
                    engagement_data = self._load_cached_engagement(
                        mp3_path,
                        engagement_analyzer_name,
                        run_dir,
                    )
                    if engagement_data is not None:
                        engagement_cached = True

                if engagement_data is None:
                    try:
                        engagement_data = analyzer.analyze(mp3_path)
                    except MemoryError:
                        logger.exception("MemoryError during engagement analysis")
                        raise

                # Этап интерполяции
                interp_flag = self.interpolate if interpolate is None else interpolate
                interp_kind = self.interpolation_kind if interpolation_kind is None else interpolation_kind
                if (
                    interp_flag
                    and isinstance(engagement_data, dict)
                    and "timeline_path" in engagement_data
                    and (not engagement_cached or not cache_interpolation)
                ):
                    try:
                        smooth_engagement_timeline(engagement_data, analyzer)
                    except Exception:
                        logger.exception("Interpolation failed")

                if isinstance(engagement_data, dict):
                    engagement_data["log_path"] = str(log_context.log_path)
                else:
                    engagement_data = {
                        "engagement": engagement_data,
                        "log_path": str(log_context.log_path),
                    }

                try:
                    add_engagement_minima(engagement_data, text_paths["txt"])
                except Exception:
                    logger.exception("Minimum detection failed")

                report_path = None
                if cache_report:
                    candidate = get_report_path(text_paths["txt"], engagement_analyzer_name, reports_dir)
                    if candidate.exists():
                        logger.info("Using cached report: %s", candidate)
                        report_path = str(candidate)

                if report_path is None:
                    report_path = generate_report(
                        text_paths["txt"],
                        engagement_data,
                        analyzer_name=engagement_analyzer_name,
                        report_dir=reports_dir,
                    )
                logger.info("Pipeline complete. Report generated: %s", report_path)
                return {
                    'mp3_path': mp3_path,
                    'text_paths': text_paths,
                    'engagement_data': engagement_data,
                    'report_path': report_path,
                    'log_path': str(log_context.log_path),
                }
            except Exception:
                logger.exception("Pipeline failed for: %s", video_path)
                raise

    def _load_cached_engagement(self, mp3_path: str, analyzer_name: str, run_dir: Path) -> dict:
        output_dir = run_dir / "engagement"
        stem = Path(mp3_path).stem
        analyzer_key = (analyzer_name or "").lower()

        if analyzer_key == "model":
            analyzer_dir = output_dir / "model"
            timeline_path = analyzer_dir / f"{stem}_model_engagement_timeline.csv"
            plot_path = analyzer_dir / f"{stem}_model_engagement.png"
            predictions_path = analyzer_dir / f"{stem}_emotion_predictions.csv"
        else:
            analyzer_dir = output_dir / "markov"
            timeline_path = analyzer_dir / f"{stem}_engagement_timeline.csv"
            plot_path = analyzer_dir / f"{stem}_engagement.png"
            predictions_path = None

        if not timeline_path.exists():
            return None

        engagement_data = {
            "timeline_path": str(timeline_path),
            "plot_path": str(plot_path) if plot_path.exists() else None,
        }
        if predictions_path and predictions_path.exists():
            engagement_data["predictions_path"] = str(predictions_path)

        return engagement_data
