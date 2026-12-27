"""
Base evaluator interface for all multimodal LLMs
"""

import os
import zlib
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from pathlib import Path
from math import log2

from benchmark import load_metadata, sample_available, sample_key
from paths import TEMPLATES_DIR


# Relevance scores for NDCG computation (acoustic similarity to target speaker)
SOURCE_RELEVANCE = {
    "s1": 2,        # Original speaker - best match
    "s3": 1,  # Similar speaker (same gender) - moderate match
    "s2": 0,  # Gender switch - worst match
}


def compute_dcg(relevances: List[float], k: int) -> float:
    """Compute Discounted Cumulative Gain at k."""
    dcg = 0.0
    for i, rel in enumerate(relevances[:k]):
        dcg += (2 ** rel - 1) / log2(i + 2)
    return dcg


def compute_ndcg(predicted_sources: List[str], k: int = 3) -> float:
    """
    Compute NDCG@k given a predicted ranking of source types.

    Args:
        predicted_sources: Ordered list of source types, e.g. ["s1", "s2", "s3"]
        k: Cutoff position

    Returns:
        NDCG@k score (0.0 to 1.0)
    """
    if not predicted_sources:
        return 0.0

    pred_relevances = [SOURCE_RELEVANCE.get(s, 0) for s in predicted_sources]
    ideal_relevances = sorted(SOURCE_RELEVANCE.values(), reverse=True)

    dcg = compute_dcg(pred_relevances, k)
    idcg = compute_dcg(ideal_relevances, k)

    return dcg / idcg if idcg > 0 else 0.0


def _compute_random_expected_scores():
    """Precompute expected metric values for random guessing (all-tie case)."""
    from itertools import permutations
    sources = list(SOURCE_RELEVANCE.keys())
    all_perms = list(permutations(sources))
    n = len(all_perms)
    ideal = sorted(sources, key=lambda s: SOURCE_RELEVANCE[s], reverse=True)
    return {
        'ndcg_at_1': sum(compute_ndcg(list(p), k=1) for p in all_perms) / n,
        'ndcg_at_2': sum(compute_ndcg(list(p), k=2) for p in all_perms) / n,
        'ndcg_at_3': sum(compute_ndcg(list(p), k=3) for p in all_perms) / n,
        'top1': sum(1 for p in all_perms if p[0] == ideal[0]) / n,
        'exact_match': sum(1 for p in all_perms if list(p) == ideal) / n,
    }

RANDOM_EXPECTED = _compute_random_expected_scores()


# VC ranking helpers (4 models, per-sample relevance from human annotations)
VC_MODELS = ["original", "openvoice", "yourtts", "cosyvoice3"]


def compute_ndcg_with_relevances(predicted_models: List[str],
                                 relevance_map: Dict[str, float],
                                 k: int = 4) -> float:
    """Compute NDCG@k with per-sample relevance scores.

    Args:
        predicted_models: Ordered list of model names (best first)
        relevance_map: {model_name: relevance_score}
        k: Cutoff position
    """
    if not predicted_models:
        return 0.0
    pred_rels = [relevance_map.get(m, 0) for m in predicted_models]
    ideal_rels = sorted(relevance_map.values(), reverse=True)
    dcg = compute_dcg(pred_rels, k)
    idcg = compute_dcg(ideal_rels, k)
    return dcg / idcg if idcg > 0 else 0.0


def _compute_vc_random_expected(relevance_map: Dict[str, float]) -> Dict[str, float]:
    """Expected metric values for random guessing with 4 options."""
    from itertools import permutations
    models = list(relevance_map.keys())
    all_perms = list(permutations(models))
    n = len(all_perms)
    ideal = sorted(models, key=lambda m: relevance_map[m], reverse=True)
    return {
        'ndcg_at_1': sum(compute_ndcg_with_relevances(list(p), relevance_map, 1) for p in all_perms) / n,
        'ndcg_at_2': sum(compute_ndcg_with_relevances(list(p), relevance_map, 2) for p in all_perms) / n,
        'ndcg_at_3': sum(compute_ndcg_with_relevances(list(p), relevance_map, 3) for p in all_perms) / n,
        'ndcg_at_4': sum(compute_ndcg_with_relevances(list(p), relevance_map, 4) for p in all_perms) / n,
        'top1': sum(1 for p in all_perms if p[0] == ideal[0]) / n,
        'exact_match': sum(1 for p in all_perms if list(p) == ideal) / n,
    }


class BaseEvaluator(ABC):
    """Base class for all evaluators"""

    def __init__(self, model_name: str, device: str = "auto", **kwargs):
        """
        Initialize evaluator

        Args:
            model_name: Model identifier
            device: Device to run on ('auto', 'cuda', 'cpu')
            **kwargs: Additional model-specific arguments
        """
        self.model_name = model_name
        self.device = device
        self.kwargs = kwargs
        # Keys of samples whose model call failed (exception or None response); read and
        # cleared by evaluate.py with pop_failures()
        self.failed_samples = []

    def _record_failure(self, key: str) -> None:
        if not hasattr(self, 'failed_samples'):
            self.failed_samples = []
        if key not in self.failed_samples:
            self.failed_samples.append(key)

    def pop_failures(self) -> List[str]:
        failed = list(getattr(self, 'failed_samples', []))
        self.failed_samples = []
        return failed

    @staticmethod
    def _finish_reason(response) -> Optional[str]:
        """finish_reason reported by an API backend for a response (None if not reported)."""
        return getattr(response, 'finish_reason', None)

    @classmethod
    def _no_answer(cls, response) -> bool:
        """Whether there is no answer to parse: a failed call, or a response cut off by the
        token limit, whose letters and numbers may come from unfinished reasoning."""
        return response is None or cls._finish_reason(response) == 'length'

    @abstractmethod
    def load_model(self):
        """Load the model and processor"""
        pass

    def evaluate_sample(self, sample_dir: Path, use_reference: bool = False) -> Dict[str, Any]:
        """
        Evaluate a single sample (common implementation for all models)

        Args:
            sample_dir: Path to sample directory containing metadata.json and audio files
            use_reference: Whether to use reference audio if available (ablation)

        Returns:
            Dictionary with evaluation results
        """
        return self.evaluate_batch([sample_dir], use_reference=use_reference)[0]

    def evaluate_batch(self, sample_dirs: List[Path], use_reference: bool = False, audio_only: bool = False) -> List[Dict[str, Any]]:
        """
        Evaluate a batch of samples

        Args:
            sample_dirs: List of sample directories
            use_reference: Whether to use reference audio
            audio_only: Whether to use audio-only prompts (hide text context)

        Returns:
            List of evaluation results
        """
        import json
        import jinja2
        
        # Load templates
        template_env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(TEMPLATES_DIR)))
        
        clustering_template_name = 'localization.jinja' if audio_only else 'localization_context.jinja'
        clustering_template = template_env.get_template(clustering_template_name)
        
        detection_template_name = 'detection.jinja' if audio_only else 'detection_context.jinja'
        detection_template = template_env.get_template(detection_template_name)

        batch_results = []
        
        # Prepare data for batch
        clustering_prompts = []
        detection_prompts = []
        metadatas = []
        sample_paths = []
        
        for sample_dir in sample_dirs:
            sample_dir = Path(sample_dir)
            # Load metadata
            metadata = load_metadata(sample_dir)
            
            
            metadatas.append(metadata)
            sample_paths.append(sample_dir)

            # --- Render Prompts ---
            # Clustering/Localization (Dialogue Context)
            clustering_prompts.append(json.loads(clustering_template.render(
                turns=metadata.get('turns', []),
                target_speaker_name=metadata.get('target_speaker', 'Target Speaker'),
                reference_audio_path=metadata.get('reference_audio_path') if use_reference else None
            )))

            # Detection (Consistency)
            detection_prompts.append(json.loads(detection_template.render(
                turns=metadata.get('turns', []),
                target_speaker_name=metadata.get('target_speaker', 'Target Speaker'),
                reference_audio_path=metadata.get('reference_audio_path') if use_reference else None
            )))
            
        # Run Batch Inference
        print(f"  Running batch inference on {len(sample_dirs)} samples...")
        clustering_responses = self.chat_batch(clustering_prompts)
        detection_responses = self.chat_batch(detection_prompts)
        
        # Process Results
        for i, metadata in enumerate(metadatas):
            sample_id = metadata['sample_id']
            ground_truth = metadata['ground_truth']
            sample_dir = sample_paths[i]

            # A failed model call (None) on either question: no row, the sample is retried
            # with --resume
            if clustering_responses[i] is None or detection_responses[i] is None:
                self._record_failure(sample_key(sample_dir))
                continue

            # Clustering Result (None: invalid answer)
            pred_clips = self.parse_identification_response(clustering_responses[i])

            # Detection Result (None: invalid answer, counted as incorrect)
            pred_consistent = self.parse_detection_response(detection_responses[i])
            
            # Metrics; an invalid localization answer scores 0 and no exact match
            gt_clips = ground_truth['correct_clips']
            if pred_clips is None:
                metrics = {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
                exact_match = False
            else:
                metrics = self.compute_metrics(pred_clips, gt_clips)
                exact_match = set(pred_clips) == set(gt_clips)
            
            # Infer metadata from path if missing
            if 'dataset' not in metadata:
                try:
                    # Assumes structure: .../dataset/scenario/turn_config/sample_id
                    metadata['turn_config'] = sample_dir.parent.name
                    metadata['scenario'] = sample_dir.parent.parent.name
                    metadata['dataset'] = sample_dir.parent.parent.parent.name
                except:
                    pass

            batch_results.append({
                'sample_id': sample_id,
                'dataset': metadata.get('dataset', 'unknown'),
                'scenario': metadata.get('scenario', 'unknown'), 
                'turn_config': metadata.get('turn_config', 'unknown'),
                'prediction': {
                    'identification': pred_clips,
                    'detection': pred_consistent,
                },
                'ground_truth': {
                    'correct_clips': gt_clips,
                    'is_consistent': ground_truth.get('is_consistent'),
                    'total_clips': ground_truth.get('total_clips'),
                },
                'raw_response': {
                    'identification': clustering_responses[i],
                    'detection': detection_responses[i],
                },
                'valid': {
                    'identification': pred_clips is not None,
                    'detection': pred_consistent is not None,
                },
                # Whether the prompt contained a reference clip
                'reference_used': bool(use_reference and metadata.get('reference_audio_path')),
                'exact_match': exact_match,
                'metrics': metrics,
            })
            finish = {k: self._finish_reason(r) for k, r in
                      (('identification', clustering_responses[i]), ('detection', detection_responses[i]))}
            if any(v is not None for v in finish.values()):
                batch_results[-1]['finish_reason'] = finish
            
        return batch_results

    @abstractmethod
    def chat(self, conversation: List[Dict]) -> str:
        """
        Run inference with conversation format

        Args:
            conversation: List of message dicts with role and content

        Returns:
            Model response text
        """
        pass

    def chat_batch(self, conversations: List[List[Dict]]) -> List[str]:
        """
        Run batch inference
        Default implementation: loop (fallback)
        """
        return [self.chat(c) for c in conversations]

    def parse_identification_response(self, response: str) -> Optional[List[int]]:
        """
        Parse speaker identification response to extract clip numbers

        Args:
            response: Raw model response

        Returns:
            Sorted list of turn numbers (1-indexed); [] if the answer is "None" or says
            that the turns are consistent; None (invalid answer) if it is empty, a refusal
            or cut off before an answer
        """
        import re

        if self._no_answer(response):
            return None
        words = re.findall(r'[a-z]+', response.lower())

        # "None", "None of the 5 turns ...": no inconsistent turn
        if words and words[0] == 'none':
            return []

        # Pattern 1: "Clip 1, Clip 2" or "Turn 1, Turn 2"
        clip_numbers = [int(m) for m in re.findall(r'(?:clip|turn)\s+(\d+)', response.lower())]

        # Pattern 2: "1, 2, 3" or "clips: 1, 2, 3"
        if not clip_numbers:
            clip_numbers = [int(m) for m in re.findall(r'\b(\d+)\b', response)]

        if not clip_numbers:
            return [] if self._states_consistent(response) else None

        return sorted(list(set(clip_numbers)))  # Remove duplicates and sort

    @staticmethod
    def _declines(response: str) -> bool:
        """Whether a reply in which no explicit answer was found refuses to answer or asks
        for the audio."""
        import re

        text = response.lower().replace('\u2019', "'")
        return bool(re.search(
            r"\b(?:sorry|unable|cannot|can't|can not|not able)\b|"
            r"\bplease (?:play|provide|upload|share|give)\b|"
            r"\b(?:need to|will|let me) (?:now |carefully )*(?:listen|hear|analy[sz]e)\b", text))

    @classmethod
    def _states_consistent(cls, response: str) -> bool:
        """Whether an answer without turn numbers says that no turn is inconsistent."""
        import re

        text = response.lower()
        if re.search(r'\bnone\b', text):
            return True
        if cls._declines(response):
            return False
        # Cut off before the turns it announces
        if re.search(r'\bfollowing\b[^.]*\b(?:different|inconsistent)\b', text):
            return False
        return bool(re.search(r"\bsame\b|\bconsistent\b|"
                              r"\bno\b[\w\s'-]*\b(?:different|inconsisten\w+)", text))

    def parse_detection_response(self, response: str) -> Optional[bool]:
        """
        Parse detection response (YES/NO)

        Args:
            response: Raw model response

        Returns:
            True if YES, False if NO, None if unclear
        """
        import re

        if self._no_answer(response):
            return None
        # Whole words: the first word if it is yes/no, else the only one of yes/no used
        words = re.findall(r'[a-z]+', response.lower())
        if not words:
            return None
        if words[0] in ('yes', 'no'):
            return words[0] == 'yes'
        used = {w for w in words if w in ('yes', 'no')}
        if len(used) == 1:
            return used.pop() == 'yes'
        return None

    def compute_metrics(self, predicted: List[int], ground_truth: List[int]) -> Dict[str, float]:
        """
        Compute precision, recall, F1

        Args:
            predicted: Predicted clip numbers
            ground_truth: Ground truth clip numbers

        Returns:
            Dict with precision, recall, f1
        """
        if not predicted and not ground_truth:
            return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}

        if not predicted:
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

        if not ground_truth:
            return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

        predicted_set = set(predicted)
        ground_truth_set = set(ground_truth)

        true_positives = len(predicted_set & ground_truth_set)

        precision = true_positives / len(predicted_set) if predicted_set else 0.0
        recall = true_positives / len(ground_truth_set) if ground_truth_set else 0.0

        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0.0

        return {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

    def evaluate_pairwise_batch(self, sample_dirs: List[Path], use_reference: bool = False) -> List[Dict[str, Any]]:
        """
        Evaluate pairwise selection task: Given s1/s3/s2, identify the original

        Args:
            sample_dirs: List of sample directories (expects s1 scenario samples)
            use_reference: Whether to use reference audio

        Returns:
            List of evaluation results
        """
        import json
        import jinja2
        import random

        # Each candidate is compared with the reference clip; there is no variant without it.
        if not use_reference:
            raise ValueError("Per-turn discrimination compares the candidates with the reference clip")

        # Load template
        template_env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(TEMPLATES_DIR)))
        pairwise_template = template_env.get_template('per_turn_discrimination.jinja')

        batch_results = []
        pairwise_prompts = []
        metadatas_with_info = []

        for sample_dir in sample_dirs:
            sample_dir = Path(sample_dir)

            # Load s1 metadata
            pos_metadata = load_metadata(sample_dir)

            # Get dataset info from path: .../dataset/scenario/turn_config/sample_id
            dataset_name = sample_dir.parent.parent.parent.name
            turn_config = sample_dir.parent.name
            sample_name = sample_dir.name

            # Find corresponding s3 and s2
            dataset_root = sample_dir.parent.parent.parent
            s3_dir = dataset_root / "s3" / turn_config / sample_name
            s2_dir = dataset_root / "s2" / turn_config / sample_name

            # Load s3 and s2 metadata
            s3_metadata = load_metadata(s3_dir)
            s2_metadata = load_metadata(s2_dir)

            # Get negative position from s3 (s1 has empty negative_positions)
            negative_positions = s3_metadata.get('negative_positions', [])
            if not negative_positions:
                # Skip samples without negative positions
                continue

            neg_pos = negative_positions[0]  # Get first (and only) negative position
            clip_idx = neg_pos + 1  # Convert 0-indexed to 1-indexed clip number

            # Get audio paths for the negative position clip
            pos_audio = pos_metadata['audio_paths'][neg_pos]
            s3_audio = s3_metadata['audio_paths'][neg_pos]
            s2_audio = s2_metadata['audio_paths'][neg_pos]


            # Create options with scenario labels
            options_with_labels = [
                {"label": "A", "audio_path": pos_audio, "scenario": "s1"},
                {"label": "B", "audio_path": s3_audio, "scenario": "s3"},
                {"label": "C", "audio_path": s2_audio, "scenario": "s2"}
            ]

            # Shuffle to randomize positions (avoid positional bias)
            random.shuffle(options_with_labels)
            # Re-assign labels after shuffle
            for idx, opt in enumerate(options_with_labels):
               opt["label"] = chr(ord("A") + idx)

            # Find correct answer (where scenario == 's1')
            correct_option = next(opt["label"] for opt in options_with_labels if opt["scenario"] == "s1")

            # Get reference audio path
            reference_path = None
            if use_reference and pos_metadata.get('reference_audio_path'):
                ref_path = pos_metadata['reference_audio_path']
                if Path(ref_path).exists():
                    reference_path = ref_path

            # A dialogue without a reference clip cannot be compared against one
            if reference_path is None:
                continue

            # Render prompt
            pairwise_prompts.append(json.loads(pairwise_template.render(
                options=options_with_labels,
                reference_audio_path=reference_path
            )))

            # Store metadata with additional info
            metadatas_with_info.append({
                'metadata': pos_metadata,
                'sample_dir': sample_dir,
                'correct_option': correct_option,
                'options_mapping': {opt["label"]: opt["scenario"] for opt in options_with_labels},
                'clip_index': clip_idx
            })

        # Run batch inference
        print(f"  Running pairwise batch inference on {len(pairwise_prompts)} samples...")
        pairwise_responses = self.chat_batch(pairwise_prompts)

        # Process results
        for i, info in enumerate(metadatas_with_info):
            metadata = info['metadata']
            sample_dir = info['sample_dir']
            correct_option = info['correct_option']

            # Failed model call: no row, the sample is retried with --resume
            if pairwise_responses[i] is None:
                self._record_failure(sample_key(sample_dir))
                continue

            # Parse response (None: invalid answer, counted as incorrect)
            pred_option = self.parse_pairwise_response(pairwise_responses[i])

            # Check correctness
            is_correct = (pred_option == correct_option)

            # Infer dataset info
            if 'dataset' not in metadata:
                try:
                    metadata['turn_config'] = sample_dir.parent.name
                    metadata['scenario'] = sample_dir.parent.parent.name
                    metadata['dataset'] = sample_dir.parent.parent.parent.name
                except:
                    pass

            batch_results.append({
                'sample_id': metadata['sample_id'],
                'dataset': metadata.get('dataset', 'unknown'),
                'scenario': metadata.get('scenario', 'unknown'),
                'turn_config': metadata.get('turn_config', 'unknown'),
                'clip_index': info['clip_index'],
                'prediction': {
                    'selected_option': pred_option,
                    'selected_scenario': info['options_mapping'].get(pred_option, 'unknown')
                },
                'ground_truth': {
                    'correct_option': correct_option,
                    'correct_scenario': 's1'
                },
                'options_mapping': info['options_mapping'],
                'raw_response': pairwise_responses[i],
                'valid': pred_option is not None,
                'reference_used': True,
                'is_correct': is_correct
            })
            if self._finish_reason(pairwise_responses[i]) is not None:
                batch_results[-1]['finish_reason'] = self._finish_reason(pairwise_responses[i])

        return batch_results

    def parse_pairwise_response(self, response: str) -> Optional[str]:
        """
        Parse pairwise selection response (A/B/C)

        Args:
            response: Raw model response

        Returns:
            'A', 'B', or 'C', or None if unclear
        """
        import re

        if self._no_answer(response):
            return None
        response_upper = response.strip().upper()

        # Try to find A, B, or C in the response
        # Pattern 1: Just "A", "B", or "C"
        if response_upper in ['A', 'B', 'C']:
            return response_upper

        if self._declines(response):
            return None

        # Pattern 2: "Option A" ("option" in any case) or a standalone capital letter,
        # first occurrence; a lower-case "a" is the article, not an answer
        match = re.search(r'(?i:\boption\s+)([ABCabc])\b|\b([ABC])\b', response.strip())
        if match:
            return (match.group(1) or match.group(2)).upper()

        return None

    def parse_mcq_response(self, response: str, valid_options: List[str]) -> Optional[str]:
        """
        Parse MCQ response (A/B/C/D/...)

        Args:
            response: Raw model response
            valid_options: List of valid option letters (e.g., ['A', 'B', 'C', 'D'])

        Returns:
            Selected option letter, or None if unclear
        """
        import re

        if self._no_answer(response):
            return None
        response_stripped = response.strip()
        response_upper = response_stripped.upper()
        opt_set = set(valid_options)
        opt_chars = ''.join(valid_options)
        opt_pattern = r'[' + opt_chars + r']'

        # 1. Empty / whitespace only
        if not response_stripped:
            return None

        # 2. Entire response is a single option letter
        if response_upper in opt_set:
            return response_upper

        # 3. LaTeX boxed: $\boxed{C}$
        m = re.search(r'\\boxed\{(' + opt_pattern + r')\}', response_upper)
        if m:
            return m.group(1)

        # 4. Last non-empty line is a single option letter (possibly bold **X** or with period)
        lines = [l.strip() for l in response_stripped.split('\n') if l.strip()]
        if lines:
            last_clean = re.sub(r'[\*\.\s]', '', lines[-1]).upper()
            if last_clean in opt_set:
                return last_clean

        # Steps 5-8 read the original text: keywords in any case, option letters as
        # capitals or after "option" (a lower-case "a" is the article, not an answer)
        opt_ci = r'[' + opt_chars + opt_chars.lower() + r']'
        letter = r'(?:(?i:OPTION)\s*(' + opt_ci + r')|(' + opt_pattern + r'))\b'

        def found(pattern):
            return [(m.group(1) or m.group(2)).upper() for m in re.finditer(pattern, response_stripped)]

        # 5. Conclusion phrases: "answer is C", "correct answer is: C", "I choose C", "Answer: C"
        conclusion_patterns = [
            r'(?i:(?:THE\s+)?(?:CORRECT\s+)?(?:ANSWER|CHOICE)\s*(?:IS\s*:?|:))\s*\**\s*' + letter,
            r'(?i:I\s+(?:WOULD\s+|WILL\s+)?(?:CHOOSE|SELECT|PICK|GO\s+WITH))\s*\**\s*' + letter,
            r'(?i:\bANSWER\s*(?:WITH\s+ONLY\s+ONE\s+LETTER\s*)?:)\s*\**\s*()(' + opt_pattern + r')\b',
            r'(?i:\b(?:THEREFORE|THUS|HENCE|SO)\b)\s*[,:]?\s*\**\s*' + letter,
            r'(?i:\bIS)\s*:?\s*\**\s*' + letter,
        ]
        for pat in conclusion_patterns:
            matches = found(pat)
            if matches:
                return matches[-1]

        if self._declines(response_stripped):
            return None

        # 6. "Option X" -> take last occurrence
        option_matches = re.findall(r'(?i:\bOPTION)\s+(' + opt_ci + r')\b', response_stripped)
        if option_matches:
            return option_matches[-1].upper()

        # 7. Comma-separated list of options (e.g., "A, C, B") -> take first
        m = re.match(r'\s*(' + opt_pattern + r')\s*,\s*' + opt_pattern, response_stripped)
        if m:
            return m.group(1)

        # 8. Fallback: last standalone capital option letter
        matches = re.findall(r'\b(' + opt_pattern + r')\b', response_stripped)
        if matches:
            return matches[-1]

        return None

    def parse_ranking_response(self, response: str, valid_options: List[str]) -> Optional[List[str]]:
        """
        Parse ranking response to extract ordered list of option labels.

        Handles formats like:
        - "A > B > C"
        - "Option A > Option B > Option C"
        - "A = B > C" (ties)
        - "A = B = C" (all tied)
        - Long reasoning with embedded ranking

        Args:
            response: Raw model response
            valid_options: List of valid option letters (e.g., ['A', 'B', 'C'])

        Returns:
            Ordered list of option labels, e.g. ["A", "B", "C"]
            None if all options are tied (model couldn't distinguish -> random guessing)
            Empty list [] if response is empty/refusal or names no option (invalid answer)
        """
        import re

        if self._no_answer(response):
            return []
        response_stripped = response.strip()
        response_upper = response_stripped.upper()
        valid_set = set(valid_options)
        opt_chars = ''.join(valid_options)
        opt_pattern = '[' + opt_chars + ']'

        # Empty response
        if not response_stripped:
            return []

        def _parse_ranking_expr(expr):
            """Parse a ranking expression like 'A > B > C' or 'A = B > C' into ordered list.
            Returns None if all options are tied (no '>' found)."""
            expr_clean = re.sub(r'\bOPTION\s+', '', expr.upper())
            # If no '>' exists, all options are tied -> model couldn't distinguish
            if '>' not in expr_clean:
                return None
            groups = re.split(r'\s*>\s*', expr_clean)
            ranking = []
            seen = set()
            for group in groups:
                # Each group may contain ties: "A = B"
                letters = re.findall(r'\b(' + opt_pattern + r')\b', group)
                for letter in letters:
                    if letter in valid_set and letter not in seen:
                        seen.add(letter)
                        ranking.append(letter)
            return ranking

        # 1. Try to find explicit ranking pattern with > or = separators in the text
        #    Match lines like "A > B > C", "Option A > Option B = Option C", "A = B = C"
        ranking_line_pattern = (
            r'(?:OPTION\s+)?' + opt_pattern +
            r'(?:\s*[>=]\s*(?:OPTION\s+)?' + opt_pattern + r')+'
        )

        # Search all matches, take the last one (final answer after reasoning)
        all_ranking_matches = list(re.finditer(ranking_line_pattern, response_upper))
        if all_ranking_matches:
            best_match = all_ranking_matches[-1].group(0)
            ranking = _parse_ranking_expr(best_match)
            if ranking is None:
                return None  # all-tie -> random guessing
            if len(ranking) >= 2:
                return ranking

        if self._declines(response_stripped):
            return []

        # 2. Fallback: last occurrence of each option letter (from end of text), as a
        #    standalone capital or after "option" (a lower-case "a" is the article)
        opt_ci = '[' + opt_chars + opt_chars.lower() + ']'
        pattern = r'(?i:\bOPTION\s+)(' + opt_ci + r')\b|\b(' + opt_pattern + r')\b'
        matches = [(m.group(1) or m.group(2)).upper() for m in re.finditer(pattern, response_stripped)]

        # Deduplicate taking last occurrence of each
        last_positions = {}
        for i, m in enumerate(matches):
            if m in valid_set:
                last_positions[m] = i
        # Sort by position (preserves order of last occurrences)
        ranking = [m for m, _ in sorted(last_positions.items(), key=lambda x: x[1])]

        return ranking

    def evaluate_ranking_batch(self, sample_dirs: List[Path], use_reference: bool = False,
                               audio_only: bool = False) -> List[Dict[str, Any]]:
        """
        Evaluate ranking task: Given a conversation with one missing turn,
        rank all audio options by speaker consistency.

        Args:
            sample_dirs: List of sample directories (expects s3/s2 samples)
            use_reference: Whether to use reference audio
            audio_only: Whether to use audio-only prompts

        Returns:
            List of evaluation results with NDCG scores
        """
        import json
        import jinja2
        import random

        # Load ranking template
        template_env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(TEMPLATES_DIR)))
        # The paper defines ranking with audio-only input and no reference clip.
        if use_reference or not audio_only:
            raise ValueError("Ranking is defined for audio-only input without a reference clip")
        template_name = 'discrimination_ranking.jinja'
        ranking_template = template_env.get_template(template_name)

        batch_results = []
        ranking_prompts = []
        metadatas_with_info = []

        for sample_dir in sample_dirs:
            sample_dir = Path(sample_dir)

            metadata = load_metadata(sample_dir)

            negative_positions = metadata.get('negative_positions', [])
            if not negative_positions:
                continue

            for neg_pos_idx in negative_positions:
                inconsistent_turn = neg_pos_idx + 1

                dataset_name = metadata.get('dataset', 'unknown')
                scenario = metadata.get('scenario', 'unknown')
                turn_config = metadata.get('turn_config', 'unknown')

                dataset_root = sample_dir.parent.parent.parent
                pos_dir = dataset_root / "s1" / turn_config / sample_dir.name

                if not sample_available(pos_dir):
                    continue

                pos_metadata = load_metadata(pos_dir)

                current_audio = metadata['audio_paths'][neg_pos_idx]
                correct_audio = pos_metadata['audio_paths'][neg_pos_idx]


                other_scenario = "s2" if scenario == "s3" else "s3"
                other_dir = dataset_root / other_scenario / turn_config / sample_dir.name

                if not sample_available(other_dir):
                    continue

                other_metadata = load_metadata(other_dir)

                other_audio = other_metadata['audio_paths'][neg_pos_idx]

                # Create options: s1 (correct), current scenario, other scenario
                options_with_labels = [
                    {"label": "A", "audio_path": correct_audio, "source": "s1"},
                    {"label": "B", "audio_path": current_audio, "source": scenario},
                    {"label": "C", "audio_path": other_audio, "source": other_scenario}
                ]

                random.shuffle(options_with_labels)
                # Re-assign labels after shuffle
                for idx, opt in enumerate(options_with_labels):
                    opt["label"] = chr(ord("A") + idx)

                correct_option = next(opt["label"] for opt in options_with_labels if opt["source"] == "s1")

                reference_path = None
                if use_reference and pos_metadata.get('reference_audio_path'):
                    ref_path = pos_metadata['reference_audio_path']
                    if Path(ref_path).exists():
                        reference_path = ref_path

                option_labels = ", ".join([opt["label"] for opt in options_with_labels])

                ranking_prompts.append(json.loads(ranking_template.render(
                    turns=metadata.get('turns', []),
                    target_speaker_name=metadata.get('target_speaker', 'Target Speaker'),
                    reference_audio_path=reference_path,
                    inconsistent_position=inconsistent_turn,
                    options=options_with_labels,
                    option_labels=option_labels
                )))

                metadatas_with_info.append({
                    'metadata': metadata,
                    'sample_dir': sample_dir,
                    'correct_option': correct_option,
                    'options_mapping': {opt["label"]: opt["source"] for opt in options_with_labels},
                    'inconsistent_turn': inconsistent_turn,
                    'valid_options': [opt["label"] for opt in options_with_labels]
                })

        # Run batch inference
        print(f"  Running ranking batch inference on {len(ranking_prompts)} samples...")
        ranking_responses = self.chat_batch(ranking_prompts)

        # Process results
        for i, info in enumerate(metadatas_with_info):
            metadata = info['metadata']
            correct_option = info['correct_option']
            options_mapping = info['options_mapping']

            # Failed model call: no row, the sample is retried with --resume
            if ranking_responses[i] is None:
                self._record_failure(sample_key(info['sample_dir']))
                continue

            # Parse ranking response. [] (empty or no option named) is an invalid answer:
            # NDCG 0, incorrect
            predicted_labels = self.parse_ranking_response(ranking_responses[i], info['valid_options'])

            ideal_ranking = ['s1', 's3', 's2']

            if predicted_labels is None:
                # All-tie: model couldn't distinguish -> random guessing expected values
                predicted_sources = []
                ndcg_at_1 = RANDOM_EXPECTED['ndcg_at_1']
                ndcg_at_2 = RANDOM_EXPECTED['ndcg_at_2']
                ndcg_at_3 = RANDOM_EXPECTED['ndcg_at_3']
                top1_correct = False
                exact_match = False
                all_tie = True
            else:
                # Map labels to sources
                predicted_sources = [options_mapping.get(label, 'unknown') for label in predicted_labels]

                # Compute NDCG
                ndcg_at_1 = compute_ndcg(predicted_sources, k=1)
                ndcg_at_2 = compute_ndcg(predicted_sources, k=2)
                ndcg_at_3 = compute_ndcg(predicted_sources, k=3)

                # Top-1 accuracy (is rank 1 the correct answer?)
                top1_correct = (predicted_labels[0] == correct_option) if predicted_labels else False

                # Exact match (full ranking matches ideal)
                exact_match = (predicted_sources == ideal_ranking)
                all_tie = False

            batch_results.append({
                'sample_id': metadata['sample_id'],
                'dataset': metadata.get('dataset', 'unknown'),
                'scenario': metadata.get('scenario', 'unknown'),
                'turn_config': metadata.get('turn_config', 'unknown'),
                'inconsistent_turn': info['inconsistent_turn'],
                'prediction': {
                    'ranking_labels': predicted_labels if predicted_labels is not None else [],
                    'ranking_sources': predicted_sources,
                    'top1_source': predicted_sources[0] if predicted_sources else 'unknown',
                    'all_tie': all_tie,
                },
                'ground_truth': {
                    'correct_option': correct_option,
                    'correct_source': 's1',
                    'ideal_ranking': ideal_ranking,
                },
                'options_mapping': options_mapping,
                'raw_response': ranking_responses[i],
                'valid': predicted_labels is None or len(predicted_labels) > 0,
                'ndcg_at_1': ndcg_at_1,
                'ndcg_at_2': ndcg_at_2,
                'ndcg_at_3': ndcg_at_3,
                'is_correct': top1_correct,
                'exact_match': exact_match,
            })
            if self._finish_reason(ranking_responses[i]) is not None:
                batch_results[-1]['finish_reason'] = self._finish_reason(ranking_responses[i])

        return batch_results

    def evaluate_pairwise_basecase_batch(self, sample_dirs: List[Path],
                                          use_reference: bool = True) -> List[Dict[str, Any]]:
        """
        Pairwise base case evaluation: Compare reference clip against each target speaker
        clip individually. Aggregate YES/NO results for detection and localization.

        Args:
            sample_dirs: List of sample directories
            use_reference: Always True for pairwise base case

        Returns:
            List of evaluation results (same format as evaluate_batch)
        """
        import json
        import jinja2
        from collections import defaultdict

        template_env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(str(TEMPLATES_DIR))
        )
        pairwise_template = template_env.get_template('per_turn_detection.jinja')

        # Phase 1: Build all pairwise prompts
        pairwise_prompts = []
        prompt_info = []  # Track (sample_index, turn_index) for each prompt

        sample_metadatas = []
        sample_dirs_list = []

        for sample_dir in sample_dirs:
            sample_dir = Path(sample_dir)
            metadata = load_metadata(sample_dir)

            reference_path = metadata.get('reference_audio_path')
            if not reference_path or not Path(reference_path).exists():
                continue

            sample_idx = len(sample_metadatas)
            sample_metadatas.append(metadata)
            sample_dirs_list.append(sample_dir)

            for turn in metadata.get('turns', []):
                if not turn.get('is_audio', False):
                    continue
                if not turn.get('is_target', False):
                    continue

                turn_index = turn.get('index')
                test_audio_path = turn.get('audio_path')
                if not test_audio_path or not Path(test_audio_path).exists():
                    continue

                prompt = json.loads(pairwise_template.render(
                    reference_audio_path=reference_path,
                    test_audio_path=test_audio_path
                ))
                pairwise_prompts.append(prompt)
                prompt_info.append((sample_idx, turn_index))

        if not pairwise_prompts:
            return []

        # Phase 2: Batch inference
        print(f"  Running pairwise verification on {len(pairwise_prompts)} pairs...")
        pairwise_responses = self.chat_batch(pairwise_prompts)

        # Phase 3: Aggregate results per sample
        sample_pairwise = defaultdict(list)
        failed = set()
        for i, (sample_idx, turn_index) in enumerate(prompt_info):
            # A failed model call on any turn: no row for the dialogue, retried with --resume
            if pairwise_responses[i] is None:
                failed.add(sample_idx)
                continue
            is_same = self.parse_detection_response(pairwise_responses[i])
            sample_pairwise[sample_idx].append({
                'turn_index': turn_index,
                'is_same_speaker': is_same,
                'raw': pairwise_responses[i]
            })
            if self._finish_reason(pairwise_responses[i]) is not None:
                sample_pairwise[sample_idx][-1]['finish_reason'] = self._finish_reason(pairwise_responses[i])
        for sample_idx in sorted(failed):
            self._record_failure(sample_key(sample_dirs_list[sample_idx]))

        batch_results = []
        for sample_idx, pairwise_details in sample_pairwise.items():
            if sample_idx in failed:
                continue
            metadata = sample_metadatas[sample_idx]
            sample_dir = sample_dirs_list[sample_idx]

            ground_truth = metadata['ground_truth']
            gt_clips = ground_truth.get('correct_clips', [])

            # An invalid answer on any turn makes the dialogue's detection and localization
            # predictions invalid (None, counted as incorrect)
            valid = all(p['is_same_speaker'] is not None for p in pairwise_details)
            if valid:
                # Clips where the model said NO
                inconsistent_clips = sorted([
                    p['turn_index'] for p in pairwise_details
                    if p['is_same_speaker'] is False
                ])
                is_consistent = len(inconsistent_clips) == 0
                metrics = self.compute_metrics(inconsistent_clips, gt_clips)
                exact_match = set(inconsistent_clips) == set(gt_clips)
            else:
                inconsistent_clips = None
                is_consistent = None
                metrics = {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
                exact_match = False
            n_no = sum(1 for p in pairwise_details if p['is_same_speaker'] is False)

            # Infer metadata from path if missing
            if 'dataset' not in metadata:
                try:
                    metadata['turn_config'] = sample_dir.parent.name
                    metadata['scenario'] = sample_dir.parent.parent.name
                    metadata['dataset'] = sample_dir.parent.parent.parent.name
                except:
                    pass

            batch_results.append({
                'sample_id': metadata['sample_id'],
                'dataset': metadata.get('dataset', 'unknown'),
                'scenario': metadata.get('scenario', 'unknown'),
                'turn_config': metadata.get('turn_config', 'unknown'),
                'prediction': {
                    'identification': inconsistent_clips,
                    'detection': is_consistent,
                },
                'ground_truth': {
                    'correct_clips': gt_clips,
                    'is_consistent': ground_truth.get('is_consistent'),
                    'total_clips': ground_truth.get('total_clips'),
                },
                'raw_response': {
                    'identification': str(pairwise_details),
                    'detection': f"{n_no} inconsistent out of {len(pairwise_details)} pairs",
                },
                'pairwise_details': pairwise_details,
                'valid': {'identification': valid, 'detection': valid},
                'reference_used': True,
                'exact_match': exact_match,
                'metrics': metrics,
            })

        return batch_results

    def evaluate_mcq_batch(self, sample_dirs: List[Path], use_reference: bool = False,
                          audio_only: bool = False) -> List[Dict[str, Any]]:
        """
        Evaluate MCQ task: Given a conversation with one missing turn, select the correct audio

        Args:
            sample_dirs: List of sample directories (expects s3/s2 samples with negative positions)
            use_reference: Whether to use reference audio
            audio_only: Whether to use audio-only prompts (hide text context)

        Returns:
            List of evaluation results
        """
        import json
        import jinja2
        import random
        import string

        # Load template
        template_env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(TEMPLATES_DIR)))
        # The paper defines discrimination with audio-only input and no reference clip.
        if use_reference or not audio_only:
            raise ValueError("Discrimination is defined for audio-only input without a reference clip")
        template_name = 'discrimination_classification.jinja'
        mcq_template = template_env.get_template(template_name)

        batch_results = []
        mcq_prompts = []
        metadatas_with_info = []

        for sample_dir in sample_dirs:
            sample_dir = Path(sample_dir)

            # Load metadata
            metadata = load_metadata(sample_dir)


            # Get negative positions (inconsistent turns)
            negative_positions = metadata.get('negative_positions', [])
            if not negative_positions:
                # Skip samples without negative positions
                continue

            # For each negative position, create an MCQ question
            for neg_pos_idx in negative_positions:
                # neg_pos_idx is 0-indexed, clip/turn number is 1-indexed
                inconsistent_turn = neg_pos_idx + 1

                # Get dataset info
                dataset_name = metadata.get('dataset', 'unknown')
                scenario = metadata.get('scenario', 'unknown')
                turn_config = metadata.get('turn_config', 'unknown')

                # Find corresponding s1 sample (ground truth)
                # Assumes structure: .../dataset/scenario/turn_config/sample_id
                dataset_root = sample_dir.parent.parent.parent
                pos_dir = dataset_root / "s1" / turn_config / sample_dir.name

                if not sample_available(pos_dir):
                    continue

                # Load s1 metadata
                pos_metadata = load_metadata(pos_dir)

                # Get audio paths for the inconsistent position
                current_audio = metadata['audio_paths'][neg_pos_idx]
                correct_audio = pos_metadata['audio_paths'][neg_pos_idx]


                # Find other scenario (s3 or s2)
                other_scenario = "s2" if scenario == "s3" else "s3"
                other_dir = dataset_root / other_scenario / turn_config / sample_dir.name

                if not sample_available(other_dir):
                    continue

                # Load other scenario metadata
                other_metadata = load_metadata(other_dir)

                # Get audio from other scenario
                other_audio = other_metadata['audio_paths'][neg_pos_idx]

                # Create options: s1 (correct), current scenario, other scenario
                options_with_labels = [
                    {"label": "A", "audio_path": correct_audio, "source": "s1"},
                    {"label": "B", "audio_path": current_audio, "source": scenario},
                    {"label": "C", "audio_path": other_audio, "source": other_scenario}
                ]

                # Shuffle to randomize positions
                random.shuffle(options_with_labels)
                # Re-assign labels after shuffle
                for idx, opt in enumerate(options_with_labels):
                    opt["label"] = chr(ord("A") + idx)

                # Find correct answer
                correct_option = next(opt["label"] for opt in options_with_labels if opt["source"] == "s1")

                # Get reference audio path
                reference_path = None
                if use_reference and pos_metadata.get('reference_audio_path'):
                    ref_path = pos_metadata['reference_audio_path']
                    if Path(ref_path).exists():
                        reference_path = ref_path

                # Create option labels string
                option_labels = ", ".join([opt["label"] for opt in options_with_labels])

                # Render prompt
                mcq_prompts.append(json.loads(mcq_template.render(
                    turns=metadata.get('turns', []),
                    target_speaker_name=metadata.get('target_speaker', 'Target Speaker'),
                    reference_audio_path=reference_path,
                    inconsistent_position=inconsistent_turn,
                    options=options_with_labels,
                    option_labels=option_labels
                )))

                # Store metadata
                metadatas_with_info.append({
                    'metadata': metadata,
                    'sample_dir': sample_dir,
                    'correct_option': correct_option,
                    'options_mapping': {opt["label"]: opt["source"] for opt in options_with_labels},
                    'inconsistent_turn': inconsistent_turn,
                    'valid_options': [opt["label"] for opt in options_with_labels]
                })

        # Run batch inference
        print(f"  Running MCQ batch inference on {len(mcq_prompts)} samples...")
        mcq_responses = self.chat_batch(mcq_prompts)

        # Process results
        for i, info in enumerate(metadatas_with_info):
            metadata = info['metadata']
            sample_dir = info['sample_dir']
            correct_option = info['correct_option']

            # Failed model call: no row, the sample is retried with --resume
            if mcq_responses[i] is None:
                self._record_failure(sample_key(sample_dir))
                continue

            # Parse response (None: invalid answer, counted as incorrect)
            pred_option = self.parse_mcq_response(mcq_responses[i], info['valid_options'])

            # Check correctness
            is_correct = (pred_option == correct_option)

            batch_results.append({
                'sample_id': metadata['sample_id'],
                'dataset': metadata.get('dataset', 'unknown'),
                'scenario': metadata.get('scenario', 'unknown'),
                'turn_config': metadata.get('turn_config', 'unknown'),
                'inconsistent_turn': info['inconsistent_turn'],
                'prediction': {
                    'selected_option': pred_option,
                    'selected_source': info['options_mapping'].get(pred_option, 'unknown')
                },
                'ground_truth': {
                    'correct_option': correct_option,
                    'correct_source': 's1'
                },
                'options_mapping': info['options_mapping'],
                'raw_response': mcq_responses[i],
                'valid': pred_option is not None,
                'is_correct': is_correct
            })
            if self._finish_reason(mcq_responses[i]) is not None:
                batch_results[-1]['finish_reason'] = self._finish_reason(mcq_responses[i])

        return batch_results

    # ------------------------------------------------------------------
    # VC Ranking: standalone speaker-similarity ranking of 4 TTS outputs
    # ------------------------------------------------------------------
    def evaluate_vc_ranking_batch(
        self,
        manifest_entries: List[Dict[str, Any]],
        human_rankings: Dict[str, Dict[str, int]],
        artifacts_dir: str,
    ) -> List[Dict[str, Any]]:
        """Evaluate VC ranking: rank 4 TTS outputs by speaker similarity.

        Args:
            manifest_entries: list of dicts from vc_ranking/manifest.json
            human_rankings: {sample_id: {model: rank}} (rank 1=best, 4=worst)
            artifacts_dir: path to vc_ranking/artifacts/

        Returns:
            List of per-sample result dicts.
        """
        import json
        import jinja2
        import random

        template_env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(str(TEMPLATES_DIR))
        )
        vc_template = template_env.get_template("vc_quality_ranking.jinja")

        prompts = []
        infos = []

        for entry in manifest_entries:
            sample_id = entry["id"]
            sample_dir = os.path.join(artifacts_dir, sample_id)

            # Build option list
            options_raw = []
            for model in VC_MODELS:
                audio_path = os.path.join(sample_dir, f"{model}.wav")
                if not os.path.isfile(audio_path):
                    break
                options_raw.append({"model": model, "audio_path": audio_path})
            else:
                # All 4 files exist
                pass

            if len(options_raw) != 4:
                continue

            # Deterministic shuffle per sample
            rng = random.Random(zlib.crc32(sample_id.encode()))
            rng.shuffle(options_raw)

            # Assign labels A-D
            options = []
            for idx, opt in enumerate(options_raw):
                opt["label"] = chr(ord("A") + idx)
                options.append(opt)

            reference_path = os.path.join(sample_dir, "reference.wav")
            if not os.path.isfile(reference_path):
                continue

            option_labels = ", ".join(o["label"] for o in options)

            prompt = json.loads(vc_template.render(
                reference_audio_path=reference_path,
                options=options,
                option_labels=option_labels,
            ))
            prompts.append(prompt)

            # Human ground truth relevance: rank 1 → rel 3, rank 2 → 2, ...
            gt = human_rankings.get(sample_id, {})
            relevance_map = {}
            for model in VC_MODELS:
                rank = gt.get(model, 4)
                relevance_map[model] = 4 - rank  # rank1→3, rank2→2, rank3→1, rank4→0

            ideal_ranking = sorted(VC_MODELS, key=lambda m: relevance_map[m], reverse=True)

            infos.append({
                "sample_id": sample_id,
                "dataset": entry.get("dataset", "unknown"),
                "options_mapping": {o["label"]: o["model"] for o in options},
                "relevance_map": relevance_map,
                "ideal_ranking": ideal_ranking,
                "valid_options": [o["label"] for o in options],
                "gt_top1_model": ideal_ranking[0],
            })

        if not prompts:
            return []

        # Run batch inference
        responses = self.chat_batch(prompts)

        results = []
        for i, info in enumerate(infos):
            # Failed model call: no row, the sample is retried with --resume
            if responses[i] is None:
                self._record_failure(info["sample_id"])
                continue

            predicted_labels = self.parse_ranking_response(
                responses[i], info["valid_options"]
            )

            mapping = info["options_mapping"]
            rel_map = info["relevance_map"]

            if predicted_labels is None:
                # All-tie → random expected
                rand_exp = _compute_vc_random_expected(rel_map)
                results.append({
                    "sample_id": info["sample_id"],
                    "dataset": info["dataset"],
                    "prediction": {"ranking_labels": [], "ranking_models": [],
                                   "all_tie": True},
                    "ground_truth": {"ideal_ranking": info["ideal_ranking"],
                                     "relevance_map": rel_map},
                    "options_mapping": mapping,
                    "raw_response": responses[i],
                    "valid": True,
                    "ndcg_at_1": rand_exp["ndcg_at_1"],
                    "ndcg_at_2": rand_exp["ndcg_at_2"],
                    "ndcg_at_3": rand_exp["ndcg_at_3"],
                    "ndcg_at_4": rand_exp["ndcg_at_4"],
                    "is_correct": False,
                    "exact_match": False,
                })
                continue

            predicted_models = [mapping.get(l, "unknown") for l in predicted_labels]

            ndcg1 = compute_ndcg_with_relevances(predicted_models, rel_map, 1)
            ndcg2 = compute_ndcg_with_relevances(predicted_models, rel_map, 2)
            ndcg3 = compute_ndcg_with_relevances(predicted_models, rel_map, 3)
            ndcg4 = compute_ndcg_with_relevances(predicted_models, rel_map, 4)

            top1_correct = (predicted_models[0] == info["gt_top1_model"]) if predicted_models else False
            exact = predicted_models == info["ideal_ranking"]

            results.append({
                "sample_id": info["sample_id"],
                "dataset": info["dataset"],
                "prediction": {
                    "ranking_labels": predicted_labels,
                    "ranking_models": predicted_models,
                    "all_tie": False,
                },
                "ground_truth": {
                    "ideal_ranking": info["ideal_ranking"],
                    "relevance_map": rel_map,
                },
                "options_mapping": mapping,
                "raw_response": responses[i],
                # [] (empty or no option named): invalid, NDCG 0
                "valid": len(predicted_labels) > 0,
                "ndcg_at_1": ndcg1,
                "ndcg_at_2": ndcg2,
                "ndcg_at_3": ndcg3,
                "ndcg_at_4": ndcg4,
                "is_correct": top1_correct,
                "exact_match": exact,
            })

        return results
