"""Evaluate a model on SpeakerSleuth.

One entry point for every task of the paper:

    python evaluate.py --task detection --model qwen2.5-omni-7b
    python evaluate.py --task discrimination --model openrouter-gemini-2.5-pro
    python evaluate.py --task ranking --model baseline-pairwise --extractor_model wavlm
    python evaluate.py --task detection --model phi-4-mm --turns 10
    python evaluate.py --task detection --model phi-4-mm --vc extended
    python evaluate.py --task detection --model gemma-3n --modes context_with_ref audio_only_no_ref

Tasks are defined in tasks.py, the benchmark layout and its variants in benchmark.py.
Results are written to results/<model>/ as one JSON file per run.
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import benchmark
import paths
from tasks import TASKS, VC_MODELS, Task, load_human_rankings

# Model registry
MODEL_REGISTRY = {
    # Qwen models
    "qwen2.5-omni-3b": {
        "class": "QwenOmniEvaluator",
        "model_name": "Qwen/Qwen2.5-Omni-3B"
    },
    "qwen2.5-omni-7b": {
        "class": "QwenOmniEvaluator",
        "model_name": "Qwen/Qwen2.5-Omni-7B"
    },
    "qwen3-omni-30b": {
        "class": "Qwen3OmniEvaluator",
        "model_name": "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    },

    # OpenAI models
    "gpt-4o-audio": {
        "class": "GPT4OAudioEvaluator",
        "model_name": "gpt-4o-audio-preview"
    },

    # OpenRouter models (API-based)
    "openrouter-gpt4o": {
        "class": "APIEvaluator",
        "model_name": "openai/gpt-4o-audio-preview",
        "provider": "openrouter"
    },
    "openrouter-gemini-flash-2.5-lite": {
        "class": "APIEvaluator",
        "model_name": "google/gemini-2.5-flash-lite",
        "provider": "openrouter"
    },
    "openrouter-gemini-2.5-pro": {
        "class": "APIEvaluator",
        "model_name": "google/gemini-2.5-pro",
        "provider": "openrouter"
    },
    "openrouter-gemini-2.5-flash": {
        "class": "APIEvaluator",
        "model_name": "google/gemini-2.5-flash",
        "provider": "openrouter"
    },
    "openrouter-gpt-audio-mini": {
        "class": "APIEvaluator",
        "model_name": "openai/gpt-audio-mini",
        "provider": "openrouter"
    },

    # NVIDIA models
    "omnivinci": {
        "class": "OmnivinciEvaluator",
        "model_name": "nvidia/omnivinci"
    },
    "audio-flamingo-3": {
        "class": "AudioFlamingo3Evaluator",
        "model_name": "nvidia/audio-flamingo-3-hf"
    },

    # OpenBMB models
    "minicpm-o-2.6": {
        "class": "MiniCPMOEvaluator",
        "model_name": "openbmb/MiniCPM-o-2_6"
    },

    # Microsoft models
    "phi-4-mm": {
        "class": "Phi4MultiModalEvaluator",
        "model_name": "microsoft/Phi-4-multimodal-instruct"
    },

    # Google models
    "gemma-3n": {
        "class": "Gemma3NEvaluator",
        "model_name": "google/gemma-3n-e4b-it"
    },

    "baseline-pairwise": {
        "class": "AllPairwiseSimilarityEvaluator",
        "model_name": "all-pairwise-similarity"
    },
    "baseline-centroid": {
        "class": "CentroidDistanceEvaluator",
        "model_name": "centroid-distance"
    },
    "baseline-reference": {
        "class": "ReferenceComparisonEvaluator",
        "model_name": "reference-comparison"
    },
}


def get_evaluator(model_id: str, **kwargs):
    """Get evaluator instance for a model"""
    if model_id not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_id}. Available models: {list(MODEL_REGISTRY.keys())}")

    config = MODEL_REGISTRY[model_id]
    evaluator_class = config["class"]
    model_name = config["model_name"]

    # Import evaluator
    if evaluator_class == "QwenOmniEvaluator":
        from evaluators.qwen_omni import QwenOmniEvaluator
        return QwenOmniEvaluator(model_name=model_name, **kwargs)
    elif evaluator_class == "GPT4OAudioEvaluator":
        from evaluators.gpt4o_audio import GPT4OAudioEvaluator
        return GPT4OAudioEvaluator(model_name=model_name, **kwargs)
    elif evaluator_class == "OmnivinciEvaluator":
        from evaluators.omnivinci import OmnivinciEvaluator
        return OmnivinciEvaluator(model_name=model_name, **kwargs)
    elif evaluator_class == "AudioFlamingo3Evaluator":
        from evaluators.audio_flamingo3 import AudioFlamingo3Evaluator
        return AudioFlamingo3Evaluator(model_name=model_name, **kwargs)
    elif evaluator_class == "MiniCPMOEvaluator":
        from evaluators.minicpm_o import MiniCPMOEvaluator
        return MiniCPMOEvaluator(model_name=model_name, **kwargs)
    elif evaluator_class == "Phi4MultiModalEvaluator":
        from evaluators.phi4_mm import Phi4MultiModalEvaluator
        return Phi4MultiModalEvaluator(model_name=model_name, **kwargs)
    elif evaluator_class == "Gemma3NEvaluator":
        from evaluators.gemma3n import Gemma3NEvaluator
        return Gemma3NEvaluator(model_name=model_name, **kwargs)
    elif evaluator_class == "Qwen3OmniEvaluator":
        from evaluators.qwen3_omni import Qwen3OmniEvaluator
        return Qwen3OmniEvaluator(model_name=model_name, **kwargs)
    elif evaluator_class == "AllPairwiseSimilarityEvaluator":
        from evaluators.baselines import AllPairwiseSimilarityEvaluator
        return AllPairwiseSimilarityEvaluator(model_name=model_name, **kwargs)
    elif evaluator_class == "CentroidDistanceEvaluator":
        from evaluators.baselines import CentroidDistanceEvaluator
        return CentroidDistanceEvaluator(model_name=model_name, **kwargs)
    elif evaluator_class == "ReferenceComparisonEvaluator":
        from evaluators.baselines import ReferenceComparisonEvaluator
        return ReferenceComparisonEvaluator(model_name=model_name, **kwargs)
    elif evaluator_class == "APIEvaluator":
        from evaluators.api_evaluator import APIEvaluator
        # Extract provider from config if specified
        provider = config.get("provider", "openai")
        return APIEvaluator(model_name=model_name, provider=provider, **kwargs)
    else:
        raise ValueError(f"Unknown evaluator class: {evaluator_class}")


def parse_args() -> argparse.Namespace:
    task_help = "\n".join(f"  {t.name:24s} {t.paper}" for t in TASKS.values())
    parser = argparse.ArgumentParser(
        description="Evaluate a model on the SpeakerSleuth benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"tasks:\n{task_help}",
    )
    parser.add_argument("--task", type=str, required=True, choices=list(TASKS.keys()),
                        help="Task to run (see list below)")
    parser.add_argument("--model", type=str, required=True, choices=list(MODEL_REGISTRY.keys()),
                        help="Model to evaluate")

    bench = parser.add_argument_group("benchmark")
    bench.add_argument("--benchmark_dir", type=str, default=str(paths.BENCHMARK_DIR),
                       help="Benchmark root (default: benchmark/)")
    bench.add_argument("--turns", type=int, choices=sorted(benchmark.TURN_CONFIGS), default=5,
                       help="Number of target-speaker turns per dialogue (default: 5)")
    bench.add_argument("--vc", type=str, choices=benchmark.VC_VARIANTS, default="freevc",
                       help="Audio used for the inconsistent turn: 'freevc' is the primary "
                            "benchmark, 'extended' the four-VC-model benchmark (5-turn only)")
    bench.add_argument("--scenarios", type=str, nargs="+", choices=sorted(benchmark.SCENARIOS), default=None,
                       help="Restrict to these scenarios (detection and per_turn only)")
    bench.add_argument("--max_samples", type=int, default=None,
                       help="Maximum number of samples to evaluate")
    bench.add_argument("--shuffle", action="store_true",
                       help="Shuffle samples before selecting max_samples")

    run = parser.add_argument_group("run")
    run.add_argument("--modes", type=str, nargs="+", default=None,
                     help="Input conditions to run, one result file each (detection only: "
                          "audio_only_with_ref, audio_only_no_ref, context_with_ref). "
                          "The other tasks have the single condition used in the paper. "
                          "Default: the condition of the main experiments")
    run.add_argument("--output", type=str, default=None,
                     help="Output directory (default: results/<model>/)")
    run.add_argument("--device", type=str, default="auto",
                     help="Device to run on (default: auto, i.e. cuda if available, else cpu)")
    run.add_argument("--api_key", type=str, default=None, help="API key (API-based models)")
    run.add_argument("--seed", type=int, default=42, help="Random seed")
    run.add_argument("--batch_size", type=int, default=8, help="Batch size for inference")
    run.add_argument("--resume", type=str, default=None,
                     help="Incomplete result JSON of the same task and condition to continue "
                          "from (samples already in it are skipped, failed ones are retried)")

    base = parser.add_argument_group("embedding baselines")
    from models import SUPPORTED_EXTRACTORS
    base.add_argument("--threshold", type=float, default=None,
                      help="Decision threshold (detection, per_turn). Default: the paper's "
                           "value of the method (pairwise 0.4, centroid 0.3, reference 0.4)")
    base.add_argument("--extractor_model", type=str, default="ecapa-tdnn",
                      choices=SUPPORTED_EXTRACTORS,
                      help="Speaker embedding model")

    vc = parser.add_argument_group("vc_ranking inputs")
    vc.add_argument("--artifacts_dir", type=str, default=str(paths.VC_ARTIFACTS_DIR))
    vc.add_argument("--manifest", type=str, default=str(paths.VC_MANIFEST))
    vc.add_argument("--annotations_dir", type=str, default=str(paths.VC_RANKING_ANNOTATIONS_DIR))

    args = parser.parse_args()
    task = TASKS[args.task]

    if task.modes:
        args.modes = args.modes or list(task.default_modes)
        invalid = [m for m in args.modes if m not in task.modes]
        if invalid:
            parser.error(f"--modes {' '.join(invalid)} not valid for task '{task.name}'. "
                         f"Choose from: {', '.join(task.modes)}")
    elif args.modes:
        parser.error(f"task '{task.name}' has a single fixed setting; --modes does not apply")

    if args.scenarios and task.samples != "all":
        parser.error(f"--scenarios does not apply to task '{task.name}'")
    if args.vc == "extended" and args.turns != 5:
        parser.error("--vc extended exists only for the 5-turn benchmark")
    if task.name == "per_turn_discrimination" and args.model.startswith("baseline-"):
        parser.error("per_turn_discrimination is defined for audio-language models only")
    if task.name == "vc_ranking" and args.model.startswith("baseline-"):
        parser.error("vc_ranking is defined for audio-language models only")
    if args.resume and task.modes and len(args.modes) != 1:
        parser.error("--resume needs exactly one mode (one result file)")
    return args


def mode_flags(mode: str) -> Tuple[bool, bool]:
    """(use_reference, audio_only) of an input condition such as 'audio_only_with_ref'."""
    return mode.endswith("with_ref"), mode.startswith("audio_only")


def collect_vc_samples(args: argparse.Namespace) -> Tuple[List[dict], Dict[str, Dict[str, int]]]:
    """Manifest entries that have a human ranking and all four candidate clips."""
    with open(args.manifest) as f:
        manifest = json.load(f)

    human_rankings = load_human_rankings(args.annotations_dir)
    print(f"Human rankings loaded: {len(human_rankings)} samples")

    samples = []
    for entry in manifest:
        sid = entry["id"]
        if sid not in human_rankings:
            continue
        sample_dir = os.path.join(args.artifacts_dir, sid)
        if not os.path.isdir(sample_dir):
            continue
        all_exist = all(
            os.path.isfile(os.path.join(sample_dir, f"{m}.wav"))
            for m in VC_MODELS
        ) and os.path.isfile(os.path.join(sample_dir, "reference.wav"))
        if all_exist:
            samples.append(entry)

    if args.shuffle:
        random.shuffle(samples)
    return samples, human_rankings


def collect(task: Task, args: argparse.Namespace, turn_config: str):
    """Samples for a task; also returns the human rankings needed by vc_ranking."""
    if task.samples == "vc_artifacts":
        return collect_vc_samples(args)
    if task.samples == "all":
        samples = benchmark.collect_samples(args.benchmark_dir, turn_config, args.scenarios, args.shuffle)
    elif task.samples == "negative":
        samples = benchmark.collect_negative_samples(args.benchmark_dir, turn_config, args.shuffle)
    else:
        samples = benchmark.collect_pos_samples(args.benchmark_dir, turn_config, args.shuffle)
    return samples, None


def failure_key(sample) -> str:
    """Key of a sample in the list of failed samples (vc_ranking: the manifest id)."""
    if isinstance(sample, dict):
        return sample["id"]
    return benchmark.sample_key(sample)


def load_resume(task: Task, args: argparse.Namespace, turn_config: str) -> List[dict]:
    """Rows of the result file given with --resume. Exits if a run with other settings wrote
    the file. An embedding method keeps the threshold of the file unless --threshold is given."""
    with open(args.resume) as f:
        previous = json.load(f)
    if args.threshold is None:
        args.threshold = previous.get("threshold")
    header = result_header(task, args, args.modes[0] if args.modes else None, turn_config)
    different = [f"{key} is {previous.get(key)} in the file and {value} in this run"
                 for key, value in header.items()
                 if key not in ("benchmark_dir", "artifacts_dir") and previous.get(key) != value]
    if different:
        sys.exit(f"Cannot resume {args.resume}: {'; '.join(different)}")
    return previous.get("detailed_results", [])


def skip_completed(samples: List[Path], resume_results: List[dict]) -> List[Path]:
    """Drop samples already present in a partial result. Failed samples have no row in
    detailed_results and are therefore evaluated again."""
    if samples and isinstance(samples[0], dict):
        # vc_ranking: manifest entries, rows keyed by the manifest id
        done_ids = {r["sample_id"] for r in resume_results}
        remaining = [e for e in samples if e["id"] not in done_ids]
        print(f"Resuming: {len(done_ids)} already done, {len(samples) - len(remaining)} skipped, "
              f"{len(remaining)} remaining")
        return remaining
    done = {(r["dataset"], r.get("scenario", ""), r["sample_id"]) for r in resume_results}
    remaining = []
    for sample_dir in samples:
        try:
            with open(sample_dir / "metadata.json") as f:
                meta = json.load(f)
            key = (meta.get("dataset", ""), meta.get("scenario", ""), meta.get("sample_id"))
            if key not in done:
                remaining.append(sample_dir)
        except Exception:
            remaining.append(sample_dir)
    print(f"Resuming: {len(done)} already done, {len(samples) - len(remaining)} skipped, "
          f"{len(remaining)} remaining")
    return remaining


def run_batch(task: Task, evaluator, batch, mode: Optional[str], args: argparse.Namespace,
              human_rankings) -> List[Dict[str, Any]]:
    method = getattr(evaluator, task.batch_method)
    if task.name in ("detection", "discrimination", "ranking"):
        use_reference, audio_only = mode_flags(mode)
        return method(batch, use_reference=use_reference, audio_only=audio_only)
    if task.name == "per_turn":
        return method(batch, use_reference=True)
    if task.name == "per_turn_discrimination":
        return method(batch, use_reference=(mode == "with_ref"))
    return method(batch, human_rankings, args.artifacts_dir)


def result_header(task: Task, args: argparse.Namespace, mode: Optional[str],
                  turn_config: str) -> Dict[str, Any]:
    """Fields describing a run; 'turn_config' and 'vc_variant' identify the benchmark variant."""
    is_baseline = args.model.startswith("baseline-")
    header: Dict[str, Any] = {"model": args.model}
    if task.uses_threshold:
        header["extractor_model"] = args.extractor_model if is_baseline else None
        header["threshold"] = args.threshold if is_baseline else None
    header["task"] = task.result_task
    if task.name in ("detection", "discrimination", "ranking"):
        use_reference, audio_only = mode_flags(mode)
        header["mode"] = mode.upper()
        header["use_reference"] = use_reference
        header["audio_only"] = audio_only
    elif task.name == "per_turn":
        header["use_reference"] = True
    elif task.name == "per_turn_discrimination":
        header["use_reference"] = (mode == "with_ref")
    if task.samples == "vc_artifacts":
        header["artifacts_dir"] = args.artifacts_dir
    else:
        header["benchmark_dir"] = str(args.benchmark_dir)
        header["turn_config"] = turn_config
        header["vc_variant"] = args.vc
    return header


def result_path(task: Task, args: argparse.Namespace, mode: Optional[str]) -> Path:
    is_baseline = args.model.startswith("baseline-")
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = paths.RESULTS_DIR / args.model
        if task.extractor_subdir and is_baseline and args.extractor_model:
            output_dir = output_dir / args.extractor_model
    output_dir.mkdir(parents=True, exist_ok=True)

    threshold = ""
    if task.uses_threshold and is_baseline and args.threshold is not None:
        threshold = f"_t{args.threshold}"
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    return output_dir / f"{task.file_prefix}{mode or ''}{threshold}_{timestamp}.json"


def main():
    args = parse_args()
    task = TASKS[args.task]
    turn_config = benchmark.TURN_CONFIGS[args.turns]
    benchmark.configure(vc_variant=args.vc)

    print("=" * 60)
    print(f"SpeakerSleuth evaluation: {task.name}")
    print("=" * 60)
    print(f"Model: {args.model}")
    if args.model.startswith('baseline-') and args.extractor_model:
        print(f"Extractor: {args.extractor_model}")
    if task.samples == "vc_artifacts":
        print(f"Artifacts: {args.artifacts_dir}")
    else:
        print(f"Benchmark: {args.benchmark_dir} ({turn_config}, vc={args.vc})")
        if args.scenarios:
            print(f"Scenarios: {args.scenarios}")

    import numpy as np
    import torch

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    print("\nCollecting samples...")
    samples, human_rankings = collect(task, args, turn_config)
    if args.max_samples:
        samples = samples[:args.max_samples]

    if not samples:
        folder = args.artifacts_dir if task.samples == "vc_artifacts" else args.benchmark_dir
        sys.exit(f"No samples found in {folder}. See README.md for the download of the benchmark.")

    resume_results = []
    if args.resume:
        resume_results = load_resume(task, args, turn_config)
        samples = skip_completed(samples, resume_results)
        if not samples:
            print("Nothing left to evaluate: the file already holds every sample.")
            return
    print(f"Found {len(samples)} samples to evaluate")

    print(f"\nLoading {args.model}...")
    is_baseline = args.model.startswith("baseline-")
    evaluator_kwargs = {"device": args.device}
    if args.api_key:
        evaluator_kwargs["api_key"] = args.api_key
    # Threshold and extractor only concern the embedding baselines
    if is_baseline and task.uses_threshold and args.threshold is not None:
        evaluator_kwargs["threshold"] = args.threshold
    if is_baseline and task.uses_extractor and args.extractor_model:
        evaluator_kwargs["extractor_model"] = args.extractor_model
    evaluator = get_evaluator(args.model, **evaluator_kwargs)
    if is_baseline and task.uses_threshold:
        # The threshold in effect (the method's default if --threshold was not given),
        # recorded in the result header and file name
        args.threshold = evaluator.threshold

    # Each condition starts from the same random state, so its result does not depend on
    # which other conditions are run in the same invocation.
    random_state = random.getstate()

    any_failed = False
    for mode in (args.modes or [None]):
        random.setstate(random_state)
        if args.seed is not None:
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
        label = task.name.upper() + (f"_{mode.upper()}" if mode else "")
        print("\n" + "=" * 80)
        print(f"RUNNING EVALUATION: {label}")
        print("=" * 80)

        results = list(resume_results)
        failed: List[str] = []
        evaluator.pop_failures()
        start_time = time.time()

        for i in range(0, len(samples), args.batch_size):
            batch = samples[i:i + args.batch_size]
            print(f"[{i+1}-{min(i+len(batch), len(samples))}/{len(samples)}]", end=" ", flush=True)
            try:
                results.extend(run_batch(task, evaluator, batch, mode, args, human_rankings))
                failed.extend(k for k in evaluator.pop_failures() if k not in failed)
                print(task.progress(task.aggregate(results)), flush=True)
            except Exception as e:
                print(f"\n  Error evaluating batch starting at {i}: {e}")
                import traceback
                traceback.print_exc()
                # Every sample of the batch counts as failed (no rows were kept)
                evaluator.pop_failures()
                failed.extend(k for k in map(failure_key, batch) if k not in failed)
                continue

        elapsed = time.time() - start_time
        print(f"\nTime elapsed: {elapsed:.1f}s")

        aggregated = task.aggregate(results)
        # Samples without a row because the model call raised or returned None
        aggregated['failed_samples'] = len(failed)
        aggregated['failed_sample_keys'] = failed
        output_path = result_path(task, args, mode)
        output_data = result_header(task, args, mode, turn_config)
        output_data.update({
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'elapsed_seconds': elapsed,
            'aggregated': aggregated,
            'detailed_results': results,
        })
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2, default=str)
        print(f"\nResults saved to: {output_path}")

        if aggregated['total_samples'] > 0:
            task.summary(aggregated)
        else:
            print("No results to aggregate.")
        if failed:
            any_failed = True
            print(f"\nWARNING: {len(failed)} sample(s) failed (exception or no response) and are "
                  f"not in the results: {', '.join(failed[:10])}{' ...' if len(failed) > 10 else ''}")
            print(f"Re-run with --resume {output_path} to evaluate them.")

    if any_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
