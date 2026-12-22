"""Access to the SpeakerSleuth benchmark: sample discovery, metadata loading, VC variants.

Layout
------
    <benchmark_dir>/<dataset>/<scenario>/<turn_config>/<sample_id>/
        metadata.json
        audio/reference.wav, clip_<turn>.wav, clip_<turn>_<vc_model>.wav

    dataset      ami | bazinga | behavior-sd | dailytalk
    scenario     s1  fully consistent
                 s2  gender switch: one turn converted to an opposite-gender speaker
                 s3  similar speaker: one turn converted to the most similar speaker
    turn_config  5turn   primary benchmark (1,818 instances)
                 10turn  10-turn benchmark (759 instances)

VC variants (5-turn only)
-------------------------
    freevc    the inconsistent turn is the FreeVC conversion stored as clip_<turn>.wav.
              This is the primary benchmark.
    extended  the inconsistent turn is replaced by the clip of the VC model listed in
              <benchmark_dir>/extended_vc_assignment.json (FreeVC, CosyVoice3, OpenVoice
              or YourTTS). Scenario samples without an assignment are excluded, which
              gives the 1,815-instance extended benchmark.

The variant is a process-wide setting chosen once with `configure()`. Every reader of
sample audio goes through `load_metadata()` or `audio_file()`, so the choice applies to
all tasks and all evaluators.
"""

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TURN_CONFIGS = {5: "5turn", 10: "10turn"}
# Collection order of the scenarios. Batches and answer-option shuffles depend on it.
SCENARIOS = ("s1", "s3", "s2")
VC_VARIANTS = ("freevc", "extended")
ASSIGNMENT_FILE = "extended_vc_assignment.json"

_vc_variant = "freevc"
_assignment_cache: Dict[str, Dict[str, dict]] = {}


def configure(vc_variant: str = "freevc") -> None:
    """Select which audio is used for the inconsistent turn (see module docstring)."""
    global _vc_variant
    if vc_variant not in VC_VARIANTS:
        raise ValueError(f"Unknown VC variant: {vc_variant}. Choose from {VC_VARIANTS}")
    _vc_variant = vc_variant


def vc_variant() -> str:
    return _vc_variant


def _sample_key(sample_dir) -> Tuple[str, str]:
    """Split a sample directory into (benchmark root, 'dataset/scenario/turn_config/sample')."""
    parts = Path(os.path.abspath(sample_dir)).parts
    return str(Path(*parts[:-4])), "/".join(parts[-4:])


def _assignment(root: str) -> Dict[str, dict]:
    if root not in _assignment_cache:
        path = Path(root) / ASSIGNMENT_FILE
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found: the 'extended' VC variant needs the assignment file "
                f"at the benchmark root."
            )
        with open(path, "r") as f:
            _assignment_cache[root] = json.load(f)
    return _assignment_cache[root]


def _swap_map(sample_dir, variant: Optional[str] = None) -> Dict[str, str]:
    """File-name substitutions for this sample under a VC variant (default: the current one)."""
    if (variant or _vc_variant) != "extended":
        return {}
    root, key = _sample_key(sample_dir)
    entry = _assignment(root).get(key)
    if not entry:
        return {}
    return {f"clip_{entry['turn']}.wav": entry["file"]}


def audio_file(sample_dir, name: str, variant: Optional[str] = None) -> Path:
    """Path of an audio file of a sample, with the VC variant applied
    (the current one unless `variant` is given)."""
    return Path(sample_dir) / "audio" / _swap_map(sample_dir, variant).get(name, name)


def sample_key(sample_dir) -> str:
    """'dataset/scenario/turn_config/sample' of a sample directory."""
    return _sample_key(sample_dir)[1]


def sample_available(sample_dir) -> bool:
    """Whether a sample exists in the benchmark variant currently selected."""
    sample_dir = Path(sample_dir)
    if not sample_dir.exists():
        return False
    if _vc_variant == "extended":
        root, key = _sample_key(sample_dir)
        scenario = key.split("/")[1]
        if scenario != "s1" and key not in _assignment(root):
            return False
    return True


def load_metadata(sample_dir) -> dict:
    """Load a sample's metadata with every audio path pointing at the file to use.

    Audio paths are resolved by file name inside `<sample_dir>/audio/`, and the
    inconsistent turn is redirected according to the current VC variant.
    """
    sample_dir = Path(sample_dir)
    with open(sample_dir / "metadata.json", "r") as f:
        metadata = json.load(f)

    audio_dir = sample_dir / "audio"
    swap = _swap_map(sample_dir)

    def resolve(path: str) -> str:
        name = Path(path).name
        return str(audio_dir / swap.get(name, name))

    for turn in metadata.get("turns", []):
        if turn.get("audio_path"):
            turn["audio_path"] = resolve(turn["audio_path"])

    if metadata.get("audio_paths"):
        metadata["audio_paths"] = [resolve(p) for p in metadata["audio_paths"]]

    reference = metadata.get("reference_audio_path")
    if reference:
        local = audio_dir / Path(reference).name
        if not local.exists():
            local = audio_dir / "reference.wav"
        metadata["reference_audio_path"] = str(local)

    return metadata


def all_sample_dirs(benchmark_dir, scenarios=None, turn_config: Optional[str] = None) -> List[Path]:
    """Every sample directory on disk, whatever VC variant is selected.

    A sample directory is one that holds a metadata.json. The order is dataset, scenario,
    turn_config, sample, each sorted by name; if `scenarios` is given, only those folders
    are visited, in the order given. Unlike the collect_* functions below, nothing is
    left out for the 'extended' variant.
    """
    benchmark_dir = Path(benchmark_dir)
    found = []
    for dataset_dir in sorted(benchmark_dir.iterdir()):
        if not dataset_dir.is_dir():
            continue
        if scenarios is None:
            scenario_dirs = sorted(d for d in dataset_dir.iterdir() if d.is_dir())
        else:
            scenario_dirs = [dataset_dir / s for s in scenarios if (dataset_dir / s).is_dir()]
        for scenario_dir in scenario_dirs:
            for turn_dir in sorted(scenario_dir.iterdir()):
                if not turn_dir.is_dir():
                    continue
                if turn_config and turn_dir.name != turn_config:
                    continue
                for sample_dir in sorted(turn_dir.iterdir()):
                    if sample_dir.is_dir() and (sample_dir / "metadata.json").exists():
                        found.append(sample_dir)
    return found


def _sample_dirs(benchmark_dir, scenarios, turn_config: Optional[str]) -> List[Path]:
    """Sample directories in the order dataset, scenario (as given), turn_config, sample."""
    benchmark_dir = Path(benchmark_dir)
    found = []
    for dataset_dir in sorted(benchmark_dir.iterdir()):
        if not dataset_dir.is_dir():
            continue
        for scenario in scenarios:
            scenario_dir = dataset_dir / scenario
            if not scenario_dir.is_dir():
                continue
            for turn_dir in sorted(scenario_dir.iterdir()):
                if not turn_dir.is_dir():
                    continue
                if turn_config and turn_dir.name != turn_config:
                    continue
                for sample_dir in sorted(turn_dir.iterdir()):
                    if sample_dir.is_dir() and (sample_dir / "metadata.json").exists():
                        if sample_available(sample_dir):
                            found.append(sample_dir)
    return found


def collect_samples(benchmark_dir, turn_config: Optional[str] = None,
                    scenarios: Optional[List[str]] = None, shuffle: bool = False) -> List[Path]:
    """All samples: used by detection/localization and the per-turn comparison."""
    wanted = [s for s in SCENARIOS if scenarios is None or s in scenarios]
    # dataset, scenario (in SCENARIOS order), turn_config, sample
    samples = sorted(_sample_dirs(benchmark_dir, wanted, turn_config),
                     key=lambda d: (d.parent.parent.parent.name, SCENARIOS.index(d.parent.parent.name),
                                    d.parent.name, d.name))
    if shuffle:
        random.shuffle(samples)
    return samples


def collect_negative_samples(benchmark_dir, turn_config: Optional[str] = None,
                             scenarios: Optional[List[str]] = None,
                             shuffle: bool = False) -> List[Path]:
    """Samples that contain an inconsistent turn: used by discrimination and ranking.

    Defaults to s3 only, because s2 holds the same sample ids and each
    question already presents the s1, s3 and s2 versions of the turn.
    A sample is kept only if its s1, s3 and s2 versions are all available
    in the selected VC variant.
    """
    if scenarios is None:
        scenarios = ["s3"]
    samples = []
    for sample_dir in _sample_dirs(benchmark_dir, scenarios, turn_config):
        dataset_dir = sample_dir.parent.parent.parent
        counterparts = [dataset_dir / s / sample_dir.parent.name / sample_dir.name for s in SCENARIOS]
        if not all(sample_available(c) for c in counterparts):
            continue
        try:
            with open(sample_dir / "metadata.json", "r") as f:
                meta = json.load(f)
        except Exception:
            continue
        if meta.get("negative_positions"):
            samples.append(sample_dir)
    if shuffle:
        random.shuffle(samples)
    return samples


def collect_pos_samples(benchmark_dir, turn_config: Optional[str] = None,
                        shuffle: bool = False) -> List[Path]:
    """Consistent samples whose s3 and s2 counterparts both exist:
    used by the per-turn discrimination task."""
    samples = []
    for sample_dir in _sample_dirs(benchmark_dir, ["s1"], turn_config):
        dataset_dir = sample_dir.parent.parent.parent
        s3_sample = dataset_dir / "s3" / sample_dir.parent.name / sample_dir.name
        s2_sample = dataset_dir / "s2" / sample_dir.parent.name / sample_dir.name
        if not (sample_available(s3_sample) and sample_available(s2_sample)):
            continue
        try:
            with open(s3_sample / "metadata.json", "r") as f:
                s3_meta = json.load(f)
        except Exception:
            continue
        if s3_meta.get("negative_positions"):
            samples.append(sample_dir)
    if shuffle:
        random.shuffle(samples)
    return samples
