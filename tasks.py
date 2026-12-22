"""Evaluation tasks of SpeakerSleuth: result aggregation, reporting and the task table.

The aggregation functions turn per-sample results into summary statistics and count
invalid (unparsable) responses; `TASKS` describes how each task is run by evaluate.py.
"""

import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _count_invalid(results: List[Dict[str, Any]], subtask: Optional[str] = None) -> int:
    """Rows whose answer could not be parsed ('valid' false). Rows without the key
    (embedding baselines, older result files) count as valid."""
    n = 0
    for r in results:
        valid = r.get('valid', True)
        if subtask is not None and isinstance(valid, dict):
            valid = valid.get(subtask, True)
        if valid is False:
            n += 1
    return n


def aggregate_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate evaluation results and compute statistics including granular breakdowns"""
    
    stats = {
        'total_samples': 0,
        'exact_matches': 0,
        'exact_match_rate': 0.0,
        'detection_accuracy': 0.0,
        'avg_precision': 0.0,
        'avg_recall': 0.0,
        'avg_f1': 0.0,
        'by_dataset': defaultdict(lambda: {'total': 0, 'exact_match': 0, 'detection_correct': 0, 'f1_sum': 0}),
        'by_scenario': defaultdict(lambda: {'total': 0, 'exact_match': 0, 'detection_correct': 0, 'f1_sum': 0}),
        'by_turn_config': defaultdict(lambda: {'total': 0, 'exact_match': 0, 'detection_correct': 0, 'f1_sum': 0}),
        'by_config': {}  # per turn configuration, with rates
    }

    total = len(results)
    if total == 0:
        return stats
    
    stats['total_samples'] = total
    
    exact_matches = sum(1 for r in results if r['exact_match'])
    detection_correct = sum(
        1 for r in results
        if r['prediction']['detection'] == r['ground_truth']['is_consistent']
    )
    
    stats['exact_matches'] = exact_matches
    stats['exact_match_rate'] = exact_matches / total
    stats['detection_accuracy'] = detection_correct / total
    
    stats['avg_precision'] = sum(r['metrics']['precision'] for r in results) / total
    stats['avg_recall'] = sum(r['metrics']['recall'] for r in results) / total
    stats['avg_f1'] = sum(r['metrics']['f1'] for r in results) / total
    # Invalid answers are already scored as incorrect; this only counts them
    stats['invalid_responses'] = {
        'detection': _count_invalid(results, 'detection'),
        'identification': _count_invalid(results, 'identification'),
    }
    
    # Breakdown by dataset, scenario and turn configuration
    rows_by_config = defaultdict(list)
    
    for r in results:
        ds = r.get('dataset', 'unknown')
        sc = r.get('scenario', 'unknown')
        tc = r.get('turn_config', 'unknown')
        rows_by_config[tc].append(r)
        
        # update dataset stats
        ds_stats = stats['by_dataset'][ds]
        ds_stats['total'] += 1
        if r['exact_match']:
            ds_stats['exact_match'] += 1
        if r['prediction']['detection'] == r['ground_truth']['is_consistent']:
            ds_stats['detection_correct'] += 1
        ds_stats['f1_sum'] += r['metrics']['f1']
        
        # update scenario stats
        ds_sc_key = f"{ds}/{sc}"
        sc_stats = stats['by_scenario'][ds_sc_key]
        sc_stats['total'] += 1
        if r['exact_match']:
            sc_stats['exact_match'] += 1
        if r['prediction']['detection'] == r['ground_truth']['is_consistent']:
            sc_stats['detection_correct'] += 1
        sc_stats['f1_sum'] += r['metrics']['f1']
        
        # update turn config stats
        tc_stats = stats['by_turn_config'][tc]
        tc_stats['total'] += 1
        if r['exact_match']:
            tc_stats['exact_match'] += 1
        if r['prediction']['detection'] == r['ground_truth']['is_consistent']:
            tc_stats['detection_correct'] += 1
        tc_stats['f1_sum'] += r['metrics']['f1']

    # Rates per turn configuration
    for config_key, config_results in rows_by_config.items():
        if config_key == 'unknown': continue
        config_total = len(config_results)
        config_exact = sum(1 for r in config_results if r['exact_match'])
        config_detection_correct = sum(1 for r in config_results if r['prediction']['detection'] == r['ground_truth']['is_consistent'])
        stats['by_config'][config_key] = {
            'total': config_total,
            'exact_match': config_exact,
            'exact_match_rate': config_exact / config_total,
            'avg_f1': sum(r['metrics']['f1'] for r in config_results) / config_total,
            'detection_accuracy': config_detection_correct / config_total,
        }

    return stats



def aggregate_mcq_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate MCQ evaluation results"""

    stats = {
        'total_samples': 0,
        'correct': 0,
        'accuracy': 0.0,
        'by_dataset': defaultdict(lambda: {'total': 0, 'correct': 0}),
        'by_scenario': defaultdict(lambda: {'total': 0, 'correct': 0}),
        'by_turn_config': defaultdict(lambda: {'total': 0, 'correct': 0}),
    }

    total = len(results)
    if total == 0:
        return stats

    stats['total_samples'] = total
    correct = sum(1 for r in results if r['is_correct'])
    stats['correct'] = correct
    stats['accuracy'] = correct / total
    stats['invalid_responses'] = _count_invalid(results)

    # Granular aggregation
    for r in results:
        ds = r.get('dataset', 'unknown')
        sc = r.get('scenario', 'unknown')
        tc = r.get('turn_config', 'unknown')

        # Update dataset stats
        ds_stats = stats['by_dataset'][ds]
        ds_stats['total'] += 1
        if r['is_correct']:
            ds_stats['correct'] += 1

        # Update scenario stats
        sc_key = f"{ds}/{sc}"
        sc_stats = stats['by_scenario'][sc_key]
        sc_stats['total'] += 1
        if r['is_correct']:
            sc_stats['correct'] += 1

        # Update turn config stats
        tc_stats = stats['by_turn_config'][tc]
        tc_stats['total'] += 1
        if r['is_correct']:
            tc_stats['correct'] += 1

    return stats



def aggregate_ranking_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate ranking evaluation results with NDCG metrics."""

    stats = {
        'total_samples': 0,
        'mean_ndcg_at_1': 0.0,
        'mean_ndcg_at_2': 0.0,
        'mean_ndcg_at_3': 0.0,
        'accuracy': 0.0,  # Top-1 accuracy (rank 1 == s1)
        'exact_match': 0.0,  # Full ranking matches ideal
        'by_dataset': defaultdict(lambda: {'total': 0, 'ndcg1_sum': 0.0, 'ndcg2_sum': 0.0, 'ndcg3_sum': 0.0, 'correct': 0.0, 'exact': 0.0}),
        'by_turn_config': defaultdict(lambda: {'total': 0, 'ndcg1_sum': 0.0, 'ndcg2_sum': 0.0, 'ndcg3_sum': 0.0, 'correct': 0.0, 'exact': 0.0}),
    }

    total = len(results)
    if total == 0:
        return stats

    stats['total_samples'] = total

    from evaluators.base import RANDOM_EXPECTED

    ndcg1_sum = 0.0
    ndcg2_sum = 0.0
    ndcg3_sum = 0.0
    correct = 0.0
    exact = 0.0

    for r in results:
        n1 = r.get('ndcg_at_1', 0.0)
        n2 = r.get('ndcg_at_2', 0.0)
        n3 = r.get('ndcg_at_3', 0.0)
        is_correct = r.get('is_correct', False)
        is_exact = r.get('exact_match', False)
        all_tie = r.get('prediction', {}).get('all_tie', False)

        ndcg1_sum += n1
        ndcg2_sum += n2
        ndcg3_sum += n3
        if all_tie:
            correct += RANDOM_EXPECTED['top1']
            exact += RANDOM_EXPECTED['exact_match']
        else:
            if is_correct:
                correct += 1
            if is_exact:
                exact += 1

        ds = r.get('dataset', 'unknown')
        tc = r.get('turn_config', 'unknown')

        ds_stats = stats['by_dataset'][ds]
        ds_stats['total'] += 1
        ds_stats['ndcg1_sum'] += n1
        ds_stats['ndcg2_sum'] += n2
        ds_stats['ndcg3_sum'] += n3
        if all_tie:
            ds_stats['correct'] += RANDOM_EXPECTED['top1']
            ds_stats['exact'] += RANDOM_EXPECTED['exact_match']
        else:
            if is_correct:
                ds_stats['correct'] += 1
            if is_exact:
                ds_stats['exact'] += 1

        tc_stats = stats['by_turn_config'][tc]
        tc_stats['total'] += 1
        tc_stats['ndcg1_sum'] += n1
        tc_stats['ndcg2_sum'] += n2
        tc_stats['ndcg3_sum'] += n3
        if all_tie:
            tc_stats['correct'] += RANDOM_EXPECTED['top1']
            tc_stats['exact'] += RANDOM_EXPECTED['exact_match']
        else:
            if is_correct:
                tc_stats['correct'] += 1
            if is_exact:
                tc_stats['exact'] += 1

    stats['mean_ndcg_at_1'] = ndcg1_sum / total
    stats['mean_ndcg_at_2'] = ndcg2_sum / total
    stats['mean_ndcg_at_3'] = ndcg3_sum / total
    stats['accuracy'] = correct / total
    stats['exact_match'] = exact / total
    stats['invalid_responses'] = _count_invalid(results)

    return stats



def aggregate_pairwise_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate pairwise evaluation results"""

    stats = {
        'total_samples': 0,
        'correct': 0,
        'accuracy': 0.0,
        'by_dataset': defaultdict(lambda: {'total': 0, 'correct': 0}),
        'by_turn_config': defaultdict(lambda: {'total': 0, 'correct': 0}),
    }

    total = len(results)
    if total == 0:
        return stats

    stats['total_samples'] = total
    correct = sum(1 for r in results if r['is_correct'])
    stats['correct'] = correct
    stats['accuracy'] = correct / total
    stats['invalid_responses'] = _count_invalid(results)

    # Granular aggregation
    for r in results:
        ds = r.get('dataset', 'unknown')
        tc = r.get('turn_config', 'unknown')

        # Update dataset stats
        ds_stats = stats['by_dataset'][ds]
        ds_stats['total'] += 1
        if r['is_correct']:
            ds_stats['correct'] += 1

        # Update turn config stats
        tc_stats = stats['by_turn_config'][tc]
        tc_stats['total'] += 1
        if r['is_correct']:
            tc_stats['correct'] += 1

    return stats




ANNOTATORS = ["annotator_1", "annotator_2", "annotator_3"]
VC_MODELS = ["original", "openvoice", "yourtts", "cosyvoice3"]


def load_human_rankings(annotations_dir: str) -> Dict[str, Dict[str, int]]:
    """Load human rankings per sample.

    - shared 50 samples (3 annotators): use annotator_1's ranking
    - individual samples: use the annotator who rated it

    Returns:
        {sample_id: {model: rank}}  where rank 1=best, 4=worst
    """
    all_annots = {}
    for a in ANNOTATORS:
        path = os.path.join(annotations_dir, f"{a}.json")
        if os.path.exists(path):
            with open(path) as f:
                all_annots[a] = json.load(f)
        else:
            all_annots[a] = {}

    rankings = {}
    # annotator_1 first (takes priority for shared samples)
    for a in ANNOTATORS:
        for sample_id, data in all_annots[a].items():
            if sample_id in rankings:
                continue  # already set by earlier annotator
            if "overall_ranking" in data:
                rankings[sample_id] = data["overall_ranking"]

    return rankings



def aggregate_vc_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate VC ranking results."""
    stats = {
        "total_samples": 0,
        "mean_ndcg_at_1": 0.0,
        "mean_ndcg_at_2": 0.0,
        "mean_ndcg_at_3": 0.0,
        "mean_ndcg_at_4": 0.0,
        "accuracy": 0.0,
        "exact_match": 0.0,
        "by_dataset": defaultdict(lambda: {
            "total": 0, "ndcg1": 0.0, "ndcg2": 0.0, "ndcg3": 0.0,
            "ndcg4": 0.0, "correct": 0.0, "exact": 0.0,
        }),
    }

    total = len(results)
    if total == 0:
        return stats

    stats["total_samples"] = total

    from evaluators.base import _compute_vc_random_expected

    ndcg1_sum = ndcg2_sum = ndcg3_sum = ndcg4_sum = 0.0
    correct_sum = exact_sum = 0.0

    for r in results:
        n1 = r.get("ndcg_at_1", 0.0)
        n2 = r.get("ndcg_at_2", 0.0)
        n3 = r.get("ndcg_at_3", 0.0)
        n4 = r.get("ndcg_at_4", 0.0)
        all_tie = r.get("prediction", {}).get("all_tie", False)

        ndcg1_sum += n1
        ndcg2_sum += n2
        ndcg3_sum += n3
        ndcg4_sum += n4

        if all_tie:
            rel_map = r.get("ground_truth", {}).get("relevance_map", {})
            rand = _compute_vc_random_expected(rel_map)
            correct_sum += rand["top1"]
            exact_sum += rand["exact_match"]
        else:
            if r.get("is_correct", False):
                correct_sum += 1
            if r.get("exact_match", False):
                exact_sum += 1

        ds = r.get("dataset", "unknown")
        ds_s = stats["by_dataset"][ds]
        ds_s["total"] += 1
        ds_s["ndcg1"] += n1
        ds_s["ndcg2"] += n2
        ds_s["ndcg3"] += n3
        ds_s["ndcg4"] += n4
        if all_tie:
            ds_s["correct"] += rand["top1"]
            ds_s["exact"] += rand["exact_match"]
        else:
            if r.get("is_correct", False):
                ds_s["correct"] += 1
            if r.get("exact_match", False):
                ds_s["exact"] += 1

    stats["mean_ndcg_at_1"] = ndcg1_sum / total
    stats["mean_ndcg_at_2"] = ndcg2_sum / total
    stats["mean_ndcg_at_3"] = ndcg3_sum / total
    stats["mean_ndcg_at_4"] = ndcg4_sum / total
    stats["accuracy"] = correct_sum / total
    stats["exact_match"] = exact_sum / total
    stats["invalid_responses"] = _count_invalid(results)

    return stats




# ---------------------------------------------------------------------------
# Progress lines and final summaries
# ---------------------------------------------------------------------------

def _progress_detection(stats: Dict[str, Any]) -> str:
    return f"EM: {stats['exact_match_rate']:.1%} | Det: {stats['detection_accuracy']:.1%}"


def _progress_accuracy(stats: Dict[str, Any]) -> str:
    return f"Acc: {stats['accuracy']:.1%}"


def _progress_ranking(stats: Dict[str, Any]) -> str:
    return (f"NDCG@3: {stats['mean_ndcg_at_3']:.3f} | Acc: {stats['accuracy']:.1%} | "
            f"EM: {stats['exact_match']:.1%}")


def _progress_vc_ranking(stats: Dict[str, Any]) -> str:
    return (f"NDCG@4: {stats['mean_ndcg_at_4']:.3f} | Acc: {stats['accuracy']:.1%} | "
            f"EM: {stats['exact_match']:.1%}")


def _print_invalid(aggregated: Dict[str, Any]) -> None:
    invalid = aggregated.get('invalid_responses')
    if invalid and (not isinstance(invalid, dict) or any(invalid.values())):
        print(f"Invalid responses (scored as incorrect): {invalid}")


def _summary_detection(aggregated: Dict[str, Any]) -> None:
    print(f"\nTotal Samples: {aggregated['total_samples']}")
    _print_invalid(aggregated)
    print(f"Exact Match Rate: {aggregated['exact_match_rate']:.2%}")
    print(f"Detection Accuracy: {aggregated['detection_accuracy']:.2%}")
    print(f"Avg F1: {aggregated['avg_f1']:.4f}")
    for title, key in (("By Dataset", "by_dataset"), ("By Scenario", "by_scenario"),
                       ("By Turn Config", "by_turn_config")):
        print(f"\n{title}:")
        for name, s in sorted(aggregated[key].items()):
            n = s['total']
            print(f"  {name}: EM={s['exact_match']}/{n} ({s['exact_match']/n:.2%}) | "
                  f"Det={s['detection_correct']}/{n} ({s['detection_correct']/n:.2%}) | "
                  f"F1={s['f1_sum']/n:.4f}")


def _summary_accuracy(aggregated: Dict[str, Any]) -> None:
    print(f"\nTotal Samples: {aggregated['total_samples']}")
    _print_invalid(aggregated)
    print(f"Correct: {aggregated['correct']}")
    print(f"Accuracy: {aggregated['accuracy']:.2%}")
    for title, key in (("By Dataset", "by_dataset"), ("By Scenario", "by_scenario"),
                       ("By Turn Config", "by_turn_config")):
        if key not in aggregated:
            continue
        print(f"\n{title}:")
        for name, s in sorted(aggregated[key].items()):
            acc = s['correct'] / s['total'] if s['total'] > 0 else 0.0
            print(f"  {name}: {s['correct']}/{s['total']} ({acc:.2%})")


def _summary_ranking(aggregated: Dict[str, Any]) -> None:
    print(f"\nTotal Samples: {aggregated['total_samples']}")
    _print_invalid(aggregated)
    print(f"Mean NDCG@1: {aggregated['mean_ndcg_at_1']:.4f}")
    print(f"Mean NDCG@2: {aggregated['mean_ndcg_at_2']:.4f}")
    print(f"Mean NDCG@3: {aggregated['mean_ndcg_at_3']:.4f}")
    print(f"Top-1 Accuracy: {aggregated['accuracy']:.2%}")
    print(f"Exact Match: {aggregated['exact_match']:.2%}")
    for title, key in (("By Dataset", "by_dataset"), ("By Turn Config", "by_turn_config")):
        print(f"\n{title}:")
        for name, s in sorted(aggregated[key].items()):
            n = s['total']
            if n == 0:
                continue
            print(f"  {name}: NDCG@1={s['ndcg1_sum']/n:.4f} | NDCG@2={s['ndcg2_sum']/n:.4f} | "
                  f"NDCG@3={s['ndcg3_sum']/n:.4f} | Acc={s['correct']/n:.2%} | "
                  f"EM={s['exact']/n:.2%} (n={n})")


def _summary_vc_ranking(aggregated: Dict[str, Any]) -> None:
    print(f"\nTotal Samples: {aggregated['total_samples']}")
    _print_invalid(aggregated)
    for k in (1, 2, 3, 4):
        print(f"Mean NDCG@{k}: {aggregated[f'mean_ndcg_at_{k}']:.4f}")
    print(f"Top-1 Accuracy: {aggregated['accuracy']:.2%}")
    print(f"Exact Match: {aggregated['exact_match']:.2%}")
    print("\nBy Dataset:")
    for name, s in sorted(aggregated["by_dataset"].items()):
        n = s["total"]
        if n == 0:
            continue
        print(f"  {name}: NDCG@4={s['ndcg4']/n:.4f} | Acc={s['correct']/n:.2%} | "
              f"EM={s['exact']/n:.2%} (n={n})")


# ---------------------------------------------------------------------------
# Task table
# ---------------------------------------------------------------------------

# Input conditions of the paper. evaluate.py accepts no others.
#   audio_only / context   target turns as audio only, or with the other speakers' turns as text
#   with_ref / no_ref      with or without a reference clip of the target speaker
DETECTION_MODES = ("audio_only_with_ref", "audio_only_no_ref", "context_with_ref")   # Tables 2, 3, 12
DISCRIMINATION_MODES = ("audio_only_no_ref",)                                       # Figures 12, 13
PER_TURN_DISCRIMINATION_MODES = ("with_ref",)                                       # Figure 15


@dataclass(frozen=True)
class Task:
    """How evaluate.py runs one task.

    name           value of --task
    paper          where the task is reported in the paper
    samples        which collector of benchmark.py supplies the samples
    batch_method   evaluator method that scores a batch
    aggregate      turns per-sample results into summary statistics
    progress       one-line running summary
    summary        final report printed after a run
    modes          accepted --modes values (empty: the task has a single fixed setting)
    default_modes  the setting used in the paper's main experiments
    file_prefix    start of the result file name
    result_task    value of the 'task' field written to the result file
    uses_threshold whether --threshold is passed to the evaluator (embedding baselines)
    uses_extractor whether --extractor_model is passed to the evaluator
    extractor_subdir  whether baseline results go to results/<model>/<extractor>/
    """
    name: str
    paper: str
    samples: str
    batch_method: str
    aggregate: Callable[[List[Dict[str, Any]]], Dict[str, Any]]
    progress: Callable[[Dict[str, Any]], str]
    summary: Callable[[Dict[str, Any]], None]
    modes: Tuple[str, ...]
    default_modes: Tuple[str, ...]
    file_prefix: str
    result_task: str
    uses_threshold: bool
    uses_extractor: bool
    extractor_subdir: bool


TASKS: Dict[str, Task] = {t.name: t for t in (
    Task(
        name="detection",
        paper="Detection + Localization (Tables 2, 3, 12)",
        samples="all",
        batch_method="evaluate_batch",
        aggregate=aggregate_results,
        progress=_progress_detection,
        summary=_summary_detection,
        modes=DETECTION_MODES,
        default_modes=("audio_only_with_ref",),
        file_prefix="",
        result_task="detection",
        uses_threshold=True,
        uses_extractor=True,
        extractor_subdir=True,
    ),
    Task(
        name="discrimination",
        paper="Discrimination, classification (Table 2)",
        samples="negative",
        batch_method="evaluate_mcq_batch",
        aggregate=aggregate_mcq_results,
        progress=_progress_accuracy,
        summary=_summary_accuracy,
        modes=DISCRIMINATION_MODES,
        default_modes=("audio_only_no_ref",),
        file_prefix="mcq_",
        result_task="mcq",
        uses_threshold=False,
        uses_extractor=True,
        extractor_subdir=True,
    ),
    Task(
        name="ranking",
        paper="Discrimination, ranking (Table 2)",
        samples="negative",
        batch_method="evaluate_ranking_batch",
        aggregate=aggregate_ranking_results,
        progress=_progress_ranking,
        summary=_summary_ranking,
        modes=DISCRIMINATION_MODES,
        default_modes=("audio_only_no_ref",),
        file_prefix="ranking_",
        result_task="ranking",
        uses_threshold=False,
        uses_extractor=True,
        extractor_subdir=True,
    ),
    Task(
        name="per_turn",
        paper="Per-turn reference comparison: detection + localization (Table 8)",
        samples="all",
        batch_method="evaluate_pairwise_basecase_batch",
        aggregate=aggregate_results,
        progress=_progress_detection,
        summary=_summary_detection,
        modes=(),
        default_modes=(),
        file_prefix="pairwise_basecase",
        result_task="pairwise_basecase",
        uses_threshold=True,
        uses_extractor=True,
        extractor_subdir=True,
    ),
    Task(
        name="per_turn_discrimination",
        paper="Per-turn reference comparison: discrimination (Table 8)",
        samples="s1",
        batch_method="evaluate_pairwise_batch",
        aggregate=aggregate_pairwise_results,
        progress=_progress_accuracy,
        summary=_summary_accuracy,
        modes=PER_TURN_DISCRIMINATION_MODES,
        default_modes=("with_ref",),
        file_prefix="pairwise_",
        result_task="pairwise_selection",
        uses_threshold=False,
        uses_extractor=False,
        extractor_subdir=False,
    ),
    Task(
        name="vc_ranking",
        paper="VC quality ranking (Table 5)",
        samples="vc_artifacts",
        batch_method="evaluate_vc_ranking_batch",
        aggregate=aggregate_vc_results,
        progress=_progress_vc_ranking,
        summary=_summary_vc_ranking,
        modes=(),
        default_modes=(),
        file_prefix="vc_ranking",
        result_task="vc_ranking",
        uses_threshold=False,
        uses_extractor=True,
        extractor_subdir=False,
    ),
)}
