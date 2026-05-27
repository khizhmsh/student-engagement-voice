from seva.engagement.analyzer import HeuristicEngagementAnalyzer, OpenSourceModelEngagementAnalyzer
from seva.app.pipeline import PostProcessingPipeline

import argparse


class PipelineArgumentParser:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description="Run student engagement voice pipeline.")
        self.parser.add_argument("-v", "--video_path", type=str, required=True, help="Path to video file")
        self.parser.add_argument(
            "-m",
            "--asr_model",
            type=str,
            default="large-v3",
            choices=["tiny", "base", "small", "medium", "large-v3"],
            help="ASR model size",
        )
        self.parser.add_argument("-d", "--asr_device", type=str, default="cuda", choices=["cuda", "cpu"], help="ASR device")
        self.parser.add_argument("-l", "--asr_language", type=str, default="ru", choices=["en", "ru"], help="ASR language")
        self.parser.add_argument("-w", "--window_sec", type=float, default=2.0, help="Feature extractor window size (sec)")
        self.parser.add_argument("-p", "--hop_sec", type=float, default=0.5, help="Feature extractor hop size (sec)")
        self.parser.add_argument("-i", "--interpolate", action="store_true", help="Enable interpolation")
        self.parser.add_argument("--no-interpolate", dest="interpolate", action="store_false", help="Disable interpolation")
        self.parser.set_defaults(interpolate=True)
        self.parser.add_argument("-k", "--interpolation_kind", type=str, default="polynomial", help="Interpolation kind (currently ignored)")
        self.parser.add_argument(
            "-e",
            "--engagement_analyzer",
            type=str,
            default="model",
            choices=["model", "markov"],
            help="Engagement analyzer type: model, markov",
        )
        self.parser.add_argument("--force-transcribe", action="store_true", help="Force transcription even if output files already exist")
        self.parser.add_argument("--no-cache-audio", action="store_true", help="Disable audio caching")
        self.parser.add_argument("--no-cache-asr", action="store_true", help="Disable ASR caching")
        self.parser.add_argument("--no-cache-engagement", action="store_true", help="Disable engagement caching")
        self.parser.add_argument("--no-cache-interpolation", action="store_true", help="Disable interpolation caching")
        self.parser.add_argument("--no-cache-report", action="store_true", help="Disable report caching")
        self.parser.add_argument("--no-cache", action="store_true", help="Disable all caching")

    def parse_args(self):
        return self.parser.parse_args()


def main():
    arg_parser = PipelineArgumentParser()
    args = arg_parser.parse_args()
    # Select engagement analyzer
    if args.engagement_analyzer == "markov":
        from seva.engagement.analyzer import HeuristicEngagementAnalyzer

        analyzer = HeuristicEngagementAnalyzer()
    else:
        analyzer = OpenSourceModelEngagementAnalyzer(local_files_only=True)

    pipeline = PostProcessingPipeline(engagement_analyzer=analyzer)
    disable_cache = args.no_cache

    pipeline.run(
        args.video_path,
        asr_model=args.asr_model,
        asr_device=args.asr_device,
        asr_language=args.asr_language,
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        interpolate=args.interpolate,
        interpolation_kind=args.interpolation_kind,
        force_transcribe=args.force_transcribe,
        engagement_analyzer_name=args.engagement_analyzer,
        cache_audio=not (disable_cache or args.no_cache_audio),
        cache_asr=not (disable_cache or args.no_cache_asr),
        cache_engagement=not (disable_cache or args.no_cache_engagement),
        cache_interpolation=not (disable_cache or args.no_cache_interpolation),
        cache_report=not (disable_cache or args.no_cache_report),
    )


if __name__ == "__main__":
    main()
