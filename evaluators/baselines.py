
import json
import numpy as np
import soundfile as sf
from pathlib import Path
from typing import Dict, Any, List, Optional

from benchmark import audio_file, load_metadata, sample_available
from evaluators.base import BaseEvaluator, compute_ndcg
from models import (
    AllPairwiseSimilarity,
    CentroidDistance,
    ReferenceComparison,
    create_speaker_extractor
)

class BaselineEvaluator(BaseEvaluator):
    """Base class for algorithmic baselines that don't use LLMs"""

    # Threshold used when none is given (subclasses set the value of the paper)
    DEFAULT_THRESHOLD = 0.7

    def __init__(self, model_name: str, device: str = "auto", threshold: Optional[float] = None,
                 extractor_model: str = "ecapa-tdnn", **kwargs):
        """
        Args:
            model_name: Name of the baseline evaluator
            device: Device to use ("cuda", "cpu", or "auto")
            threshold: Threshold for consistency detection (None: DEFAULT_THRESHOLD)
            extractor_model: Speaker embedding model to use. Options:
                - "ecapa-tdnn" or "ecapa": ECAPA-TDNN (default)
                - "wavlm": WavLM (microsoft/wavlm-base-plus-sv)
        """
        super().__init__(model_name, device, **kwargs)
        self.threshold = float(self.DEFAULT_THRESHOLD if threshold is None else threshold)
        self.extractor_model = extractor_model
        self.extractor = None
        self.analyzer = None # To be initialized in subclasses
        self.load_model()

    def load_model(self):
        if self.extractor is None:
            self.extractor = create_speaker_extractor(
                model_name=self.extractor_model,
                device=self.device
            )

    def _load_audios_from_metadata(self, sample_dir: Path, metadata: Dict) -> tuple:
        """
        Load audio files only for turns where is_audio is True.

        Returns:
            tuple: (audios, audio_turn_indices)
                - audios: List of audio arrays
                - audio_turn_indices: List of original turn indices for each audio
        """
        audios = []
        audio_turn_indices = []

        # Get turns with audio
        turns = metadata.get('turns', [])

        for turn in turns:
            # Only process turns with audio
            if not turn.get('is_audio', True):
                continue

            turn_index = turn.get('index')

            # Try to load audio file
            audio_path = audio_file(sample_dir, f"clip_{turn_index}.wav")
            if not audio_path.exists():
                audio_path = sample_dir / f"clip_{turn_index}.wav"

            if not audio_path.exists():
                print(f"Warning: {audio_path} not found for turn {turn_index}")
                continue

            try:
                audio, sr = sf.read(str(audio_path))
                # Standardize to mono
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                audio = audio.astype(np.float32)
                # Resample to 16kHz if needed
                if sr != 16000:
                    import librosa
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                audios.append(audio)
                audio_turn_indices.append(turn_index)
            except Exception as e:
                print(f"Error loading {audio_path}: {e}")
                continue

        return audios, audio_turn_indices

    def evaluate_sample(self, sample_dir: Path, use_reference: bool = False) -> Dict[str, Any]:
        self.load_model()

        sample_dir = Path(sample_dir)
        metadata = load_metadata(sample_dir)

        sample_id = metadata['sample_id']
        ground_truth = metadata['ground_truth']

        # Load only audio turns (is_audio: true)
        audios, audio_turn_indices = self._load_audios_from_metadata(sample_dir, metadata)

        if not audios:
            # No audio to analyze
            return {
                'sample_id': sample_id,
                'dataset': metadata.get('dataset', 'unknown'),
                'scenario': metadata.get('scenario', 'unknown'),
                'turn_config': metadata.get('turn_config', 'unknown'),
                'prediction': {
                    'identification': [],
                    'detection': True,
                },
                'ground_truth': {
                    'correct_clips': ground_truth.get('correct_clips', []),
                    'is_consistent': ground_truth.get('is_consistent'),
                    'total_clips': ground_truth.get('total_clips'),
                },
                'raw_response': {
                    'identification': 'No audio available',
                    'detection': 'N/A',
                },
                'exact_match': False,
                'metrics': {'precision': 0.0, 'recall': 0.0, 'f1': 0.0},
            }

        # Run analysis
        result = self.analyzer.analyze(audios)

        # Parse results
        predicted_consistent = result['is_consistent']
        # inconsistent_turns are 0-indexed in the audio list
        # Map back to original turn indices
        inconsistent_turns_0idx = result['inconsistent_turns']
        predicted_clips = sorted([audio_turn_indices[i] for i in inconsistent_turns_0idx])
        # Turns whose clip has no embedding were left out of the comparison
        if 'skipped_clips' in result:
            result['skipped_turns'] = [audio_turn_indices[i] for i in result.pop('skipped_clips')]
        
        # Metrics
        ground_truth_clips = ground_truth['correct_clips']
        metrics = self.compute_metrics(predicted_clips, ground_truth_clips)
        exact_match = set(predicted_clips) == set(ground_truth_clips)
        
        return {
            'sample_id': sample_id,
            'dataset': metadata.get('dataset', 'unknown'),
            'scenario': metadata.get('scenario', 'unknown'),
            'turn_config': metadata.get('turn_config', 'unknown'),
            'prediction': {
                'identification': predicted_clips,
                'detection': predicted_consistent,
            },
            'ground_truth': {
                'correct_clips': ground_truth_clips,
                'is_consistent': ground_truth.get('is_consistent'),
                'total_clips': ground_truth.get('total_clips'),
            },
            'raw_response': {
                'identification': str(result),
                'detection': str(result.get('min_similarity',
                                           result.get('min_avg_similarity',
                                           result.get('max_distance', 'N/A')))),
            },
            'exact_match': exact_match,
            'metrics': metrics,
        }

    def evaluate_batch(self, sample_dirs: List[Path], use_reference: bool = False, audio_only: bool = False) -> List[Dict[str, Any]]:
        """
        Evaluate batch for baselines (just loop over evaluate_sample)
        """
        results = []
        for sample_dir in sample_dirs:
            results.append(self.evaluate_sample(Path(sample_dir), use_reference))
        return results

    def chat(self, conversation):
        pass # Not used

    def evaluate_mcq_batch(self, sample_dirs: List[Path], use_reference: bool = False,
                          audio_only: bool = False) -> List[Dict[str, Any]]:
        """
        Evaluate MCQ task for baseline methods using embedding similarity

        Strategy: For each option, compute average similarity with other audio clips
        in the sequence. The option with highest average similarity is selected.
        """
        import random

        self.load_model()
        batch_results = []

        for sample_dir in sample_dirs:
            sample_dir = Path(sample_dir)

            # Load metadata
            metadata = load_metadata(sample_dir)

            # Get negative positions
            negative_positions = metadata.get('negative_positions', [])
            if not negative_positions:
                continue

            # For each negative position
            for neg_pos_idx in negative_positions:
                inconsistent_turn = neg_pos_idx + 1

                # Get dataset info
                dataset_name = metadata.get('dataset', 'unknown')
                scenario = metadata.get('scenario', 'unknown')
                turn_config = metadata.get('turn_config', 'unknown')

                # Find corresponding s1 sample
                dataset_root = sample_dir.parent.parent.parent
                pos_dir = dataset_root / "s1" / turn_config / sample_dir.name

                if not sample_available(pos_dir):
                    continue

                # Load s1 metadata
                pos_metadata = load_metadata(pos_dir)

                # Get audio paths
                current_audio = metadata['audio_paths'][neg_pos_idx]
                correct_audio = pos_metadata['audio_paths'][neg_pos_idx]


                # Find other scenario
                other_scenario = "s2" if scenario == "s3" else "s3"
                other_dir = dataset_root / other_scenario / turn_config / sample_dir.name

                if not sample_available(other_dir):
                    continue

                other_metadata = load_metadata(other_dir)

                other_audio = other_metadata['audio_paths'][neg_pos_idx]

                # Create options
                options_with_labels = [
                    {"label": "A", "audio_path": correct_audio, "source": "s1"},
                    {"label": "B", "audio_path": current_audio, "source": scenario},
                    {"label": "C", "audio_path": other_audio, "source": other_scenario}
                ]

                random.shuffle(options_with_labels)
                correct_option = next(opt["label"] for opt in options_with_labels if opt["source"] == "s1")

                # Load context audios (only target speaker's turns, excluding inconsistent position)
                turns = metadata.get('turns', [])

                context_audios = []
                for turn in turns:
                    # Only use target speaker's audio turns
                    if not turn.get('is_audio', True):
                        continue
                    if not turn.get('is_target', False):
                        continue

                    turn_index = turn.get('index')
                    # Skip the inconsistent position
                    if turn_index == neg_pos_idx + 1:  # turn_index is 1-indexed
                        continue

                    audio_path = None
                    if 'audio_path' in turn:
                        audio_path = turn['audio_path']
                    else:
                        audio_path = audio_file(sample_dir, f"clip_{turn_index}.wav")

                    try:
                        audio, sr = sf.read(audio_path)
                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)
                        context_audios.append(audio.astype(np.float32))
                    except Exception as e:
                        print(f"Error loading context audio {audio_path}: {e}")
                        continue

                if not context_audios:
                    # Can't evaluate without context
                    continue

                # Extract embeddings for context
                context_embeddings = []
                for audio in context_audios:
                    emb = self.extractor.extract_embedding(audio, sr=sr)
                    if emb is not None:
                        context_embeddings.append(emb)

                if not context_embeddings:
                    continue

                context_embeddings = np.array(context_embeddings)

                # Evaluate each option
                option_scores = {}
                for option in options_with_labels:
                    try:
                        audio, sr = sf.read(option["audio_path"])
                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)
                        audio = audio.astype(np.float32)

                        # Extract embedding
                        option_emb = self.extractor.extract_embedding(audio, sr=sr)
                        if option_emb is None:
                            raise ValueError("embedding failed")

                        # Compute average cosine similarity with context
                        similarities = []
                        for ctx_emb in context_embeddings:
                            sim = np.dot(option_emb, ctx_emb) / (
                                np.linalg.norm(option_emb) * np.linalg.norm(ctx_emb)
                            )
                            similarities.append(sim)

                        avg_similarity = np.mean(similarities)
                        option_scores[option["label"]] = avg_similarity

                    except Exception as e:
                        print(f"Error processing option {option['label']}: {e}")
                        option_scores[option["label"]] = -1.0  # Very low score

                # Select option with highest similarity
                if option_scores:
                    pred_option = max(option_scores, key=option_scores.get)
                else:
                    pred_option = None

                is_correct = (pred_option == correct_option)

                batch_results.append({
                    'sample_id': metadata['sample_id'],
                    'dataset': dataset_name,
                    'scenario': scenario,
                    'turn_config': turn_config,
                    'inconsistent_turn': inconsistent_turn,
                    'prediction': {
                        'selected_option': pred_option,
                        'selected_source': next(
                            (opt["source"] for opt in options_with_labels if opt["label"] == pred_option),
                            'unknown'
                        )
                    },
                    'ground_truth': {
                        'correct_option': correct_option,
                        'correct_source': 's1'
                    },
                    'options_mapping': {opt["label"]: opt["source"] for opt in options_with_labels},
                    'raw_response': str(option_scores),
                    'is_correct': is_correct
                })

        return batch_results

    def evaluate_ranking_batch(self, sample_dirs: List[Path], use_reference: bool = False,
                               audio_only: bool = False) -> List[Dict[str, Any]]:
        """
        Evaluate ranking task using embedding similarity scores.
        Sort options by score descending to produce predicted ranking, then compute NDCG.
        """
        import random

        self.load_model()
        batch_results = []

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

                options_with_labels = [
                    {"label": "A", "audio_path": correct_audio, "source": "s1"},
                    {"label": "B", "audio_path": current_audio, "source": scenario},
                    {"label": "C", "audio_path": other_audio, "source": other_scenario}
                ]

                random.shuffle(options_with_labels)

                # Load context audios
                turns = metadata.get('turns', [])
                context_audios = []
                for turn in turns:
                    if not turn.get('is_audio', True):
                        continue
                    if not turn.get('is_target', False):
                        continue
                    turn_index = turn.get('index')
                    if turn_index == neg_pos_idx + 1:
                        continue

                    audio_path = turn.get('audio_path', str(audio_file(sample_dir, f"clip_{turn_index}.wav")))

                    try:
                        audio, sr = sf.read(audio_path)
                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)
                        context_audios.append(audio.astype(np.float32))
                    except Exception as e:
                        print(f"Error loading context audio {audio_path}: {e}")
                        continue

                if not context_audios:
                    continue

                context_embeddings = []
                for audio in context_audios:
                    emb = self.extractor.extract_embedding(audio, sr=sr)
                    if emb is not None:
                        context_embeddings.append(emb)

                if not context_embeddings:
                    continue

                context_embeddings = np.array(context_embeddings)

                # Score each option
                option_scores = {}
                for option in options_with_labels:
                    try:
                        audio, sr = sf.read(option["audio_path"])
                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)
                        audio = audio.astype(np.float32)

                        option_emb = self.extractor.extract_embedding(audio, sr=sr)
                        if option_emb is None:
                            raise ValueError("embedding failed")

                        similarities = []
                        for ctx_emb in context_embeddings:
                            sim = np.dot(option_emb, ctx_emb) / (
                                np.linalg.norm(option_emb) * np.linalg.norm(ctx_emb)
                            )
                            similarities.append(sim)

                        option_scores[option["label"]] = np.mean(similarities)
                    except Exception as e:
                        print(f"Error processing option {option['label']}: {e}")
                        option_scores[option["label"]] = -1.0

                # Sort by score descending to get ranking
                ranked_labels = sorted(option_scores, key=option_scores.get, reverse=True)
                options_mapping = {opt["label"]: opt["source"] for opt in options_with_labels}
                ranked_sources = [options_mapping[label] for label in ranked_labels]

                ndcg_at_1 = compute_ndcg(ranked_sources, k=1)
                ndcg_at_2 = compute_ndcg(ranked_sources, k=2)
                ndcg_at_3 = compute_ndcg(ranked_sources, k=3)

                ideal_ranking = ['s1', 's3', 's2']
                correct_option = next(opt["label"] for opt in options_with_labels if opt["source"] == "s1")
                is_correct = (ranked_labels[0] == correct_option) if ranked_labels else False
                exact_match = (ranked_sources == ideal_ranking)

                batch_results.append({
                    'sample_id': metadata['sample_id'],
                    'dataset': dataset_name,
                    'scenario': scenario,
                    'turn_config': turn_config,
                    'inconsistent_turn': inconsistent_turn,
                    'prediction': {
                        'ranking_labels': ranked_labels,
                        'ranking_sources': ranked_sources,
                        'selected_option': ranked_labels[0] if ranked_labels else None,
                        'selected_source': ranked_sources[0] if ranked_sources else 'unknown',
                    },
                    'ground_truth': {
                        'correct_option': correct_option,
                        'correct_source': 's1',
                        'ideal_ranking': ideal_ranking,
                    },
                    'options_mapping': options_mapping,
                    'raw_response': str(option_scores),
                    'is_correct': is_correct,
                    'exact_match': exact_match,
                    'ndcg_at_1': ndcg_at_1,
                    'ndcg_at_2': ndcg_at_2,
                    'ndcg_at_3': ndcg_at_3,
                })

        return batch_results

    def evaluate_pairwise_basecase_batch(self, sample_dirs: List[Path],
                                          use_reference: bool = True) -> List[Dict[str, Any]]:
        """
        Pairwise base case: Compare reference clip against each target speaker clip
        individually using embedding cosine similarity.
        """
        self.load_model()
        batch_results = []

        for sample_dir in sample_dirs:
            sample_dir = Path(sample_dir)

            metadata = load_metadata(sample_dir)

            # Load reference audio
            ref_path = metadata.get('reference_audio_path')
            if not ref_path or not Path(ref_path).exists():
                continue

            try:
                ref_audio, sr = sf.read(ref_path)
                if ref_audio.ndim > 1:
                    ref_audio = ref_audio.mean(axis=1)
                ref_audio = ref_audio.astype(np.float32)
                ref_embedding = self.extractor.extract_embedding(ref_audio, sr=sr)
            except Exception as e:
                print(f"Error loading reference audio {ref_path}: {e}")
                continue

            # Compare each target speaker clip with reference
            pairwise_details = []
            turns = metadata.get('turns', [])

            for turn in turns:
                if not turn.get('is_audio', False):
                    continue
                if not turn.get('is_target', False):
                    continue

                turn_index = turn.get('index')
                audio_path = audio_file(sample_dir, f"clip_{turn_index}.wav")
                if not audio_path.exists() and turn.get('audio_path'):
                    audio_path = Path(turn['audio_path'])
                if not audio_path.exists():
                    audio_path = sample_dir / "audio" / Path(turn.get('audio_path', '')).name

                try:
                    audio, sr = sf.read(str(audio_path))
                    if audio.ndim > 1:
                        audio = audio.mean(axis=1)
                    audio = audio.astype(np.float32)

                    clip_embedding = self.extractor.extract_embedding(audio, sr=sr)
                    similarity = float(np.dot(clip_embedding, ref_embedding) / (
                        np.linalg.norm(clip_embedding) * np.linalg.norm(ref_embedding)
                    ))

                    is_same = similarity >= self.threshold

                    pairwise_details.append({
                        'turn_index': turn_index,
                        'is_same_speaker': is_same,
                        'similarity': similarity,
                    })
                except Exception as e:
                    print(f"Error processing clip {turn_index}: {e}")
                    continue

            if not pairwise_details:
                continue

            # Aggregate
            inconsistent_clips = sorted([
                p['turn_index'] for p in pairwise_details if not p['is_same_speaker']
            ])
            is_consistent = len(inconsistent_clips) == 0

            ground_truth = metadata['ground_truth']
            gt_clips = ground_truth.get('correct_clips', [])

            metrics = self.compute_metrics(inconsistent_clips, gt_clips)
            exact_match = set(inconsistent_clips) == set(gt_clips)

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
                    'detection': f"{len(inconsistent_clips)} inconsistent out of {len(pairwise_details)} pairs",
                },
                'pairwise_details': pairwise_details,
                'exact_match': exact_match,
                'metrics': metrics,
            })

        return batch_results


class AllPairwiseSimilarityEvaluator(BaselineEvaluator):
    """
    All-pairwise-similarity evaluator.
    Computes the similarity of every pair, averages it per turn,
    and flags the turn with the lowest average similarity as inconsistent.

    MCQ: mean pairwise similarity between each option and the context turns
    """
    DEFAULT_THRESHOLD = 0.4  # tau_pair (Appendix B.2)

    def load_model(self):
        super().load_model()
        if self.analyzer is None:
            self.analyzer = AllPairwiseSimilarity(self.extractor, threshold=self.threshold)

    # MCQ uses default implementation (all pairwise similarities with context)

class CentroidDistanceEvaluator(BaselineEvaluator):
    """
    Centroid-distance evaluator.
    Computes the centroid of all embeddings and the distance of each turn to it,
    and flags the turn farthest from the centroid as inconsistent.

    MCQ: cosine similarity between each option and the centroid of the context
    """
    DEFAULT_THRESHOLD = 0.3  # tau_cent (Appendix B.2)

    def load_model(self):
        super().load_model()
        if self.analyzer is None:
            self.analyzer = CentroidDistance(self.extractor, threshold=self.threshold)

    def evaluate_mcq_batch(self, sample_dirs: List[Path], use_reference: bool = False,
                          audio_only: bool = False) -> List[Dict[str, Any]]:
        """
        MCQ evaluation using centroid distance approach
        Compute centroid of context embeddings, then find option closest to centroid
        """
        import random

        self.load_model()
        batch_results = []

        for sample_dir in sample_dirs:
            sample_dir = Path(sample_dir)

            # Load metadata
            metadata = load_metadata(sample_dir)

            negative_positions = metadata.get('negative_positions', [])
            if not negative_positions:
                continue

            for neg_pos_idx in negative_positions:
                inconsistent_turn = neg_pos_idx + 1

                dataset_name = metadata.get('dataset', 'unknown')
                scenario = metadata.get('scenario', 'unknown')
                turn_config = metadata.get('turn_config', 'unknown')

                # Find s1 sample
                dataset_root = sample_dir.parent.parent.parent
                pos_dir = dataset_root / "s1" / turn_config / sample_dir.name

                if not sample_available(pos_dir):
                    continue

                pos_metadata = load_metadata(pos_dir)

                # Get audio paths
                current_audio = metadata['audio_paths'][neg_pos_idx]
                correct_audio = pos_metadata['audio_paths'][neg_pos_idx]


                # Find other scenario
                other_scenario = "s2" if scenario == "s3" else "s3"
                other_dir = dataset_root / other_scenario / turn_config / sample_dir.name

                if not sample_available(other_dir):
                    continue

                other_metadata = load_metadata(other_dir)

                other_audio = other_metadata['audio_paths'][neg_pos_idx]

                # Create options
                options_with_labels = [
                    {"label": "A", "audio_path": correct_audio, "source": "s1"},
                    {"label": "B", "audio_path": current_audio, "source": scenario},
                    {"label": "C", "audio_path": other_audio, "source": other_scenario}
                ]

                random.shuffle(options_with_labels)
                correct_option = next(opt["label"] for opt in options_with_labels if opt["source"] == "s1")

                # Load context audios (only target speaker's turns)
                turns = metadata.get('turns', [])
                context_audios = []
                for turn in turns:
                    if not turn.get('is_audio', True):
                        continue
                    if not turn.get('is_target', False):
                        continue

                    turn_index = turn.get('index')
                    if turn_index == neg_pos_idx + 1:
                        continue

                    audio_path = turn.get('audio_path')

                    try:
                        audio, sr = sf.read(audio_path)
                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)
                        context_audios.append(audio.astype(np.float32))
                    except Exception as e:
                        continue

                if not context_audios:
                    continue

                # Extract embeddings for context
                context_embeddings = []
                for audio in context_audios:
                    emb = self.extractor.extract_embedding(audio, sr=sr)
                    if emb is not None:
                        context_embeddings.append(emb)

                if not context_embeddings:
                    continue

                context_embeddings = np.array(context_embeddings)

                # Compute centroid
                centroid = np.mean(context_embeddings, axis=0)

                # Evaluate each option against centroid
                option_scores = {}
                for option in options_with_labels:
                    try:
                        audio, sr = sf.read(option["audio_path"])
                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)
                        audio = audio.astype(np.float32)

                        option_emb = self.extractor.extract_embedding(audio, sr=sr)
                        if option_emb is None:
                            raise ValueError("embedding failed")

                        # Compute cosine similarity with centroid
                        similarity = np.dot(option_emb, centroid) / (
                            np.linalg.norm(option_emb) * np.linalg.norm(centroid)
                        )
                        option_scores[option["label"]] = similarity

                    except Exception as e:
                        option_scores[option["label"]] = -1.0

                # Select option with highest similarity to centroid
                if option_scores:
                    pred_option = max(option_scores, key=option_scores.get)
                else:
                    pred_option = None

                is_correct = (pred_option == correct_option)

                batch_results.append({
                    'sample_id': metadata['sample_id'],
                    'dataset': dataset_name,
                    'scenario': scenario,
                    'turn_config': turn_config,
                    'inconsistent_turn': inconsistent_turn,
                    'prediction': {
                        'selected_option': pred_option,
                        'selected_source': next(
                            (opt["source"] for opt in options_with_labels if opt["label"] == pred_option),
                            'unknown'
                        )
                    },
                    'ground_truth': {
                        'correct_option': correct_option,
                        'correct_source': 's1'
                    },
                    'options_mapping': {opt["label"]: opt["source"] for opt in options_with_labels},
                    'raw_response': f"centroid_similarity: {option_scores}",
                    'is_correct': is_correct
                })

        return batch_results

    def evaluate_ranking_batch(self, sample_dirs: List[Path], use_reference: bool = False,
                               audio_only: bool = False) -> List[Dict[str, Any]]:
        """
        Ranking evaluation using centroid distance (Appendix B.2): options sorted by
        cosine similarity to the centroid of the context turns, descending (i.e. by
        distance to the centroid, ascending). Same score as evaluate_mcq_batch.
        """
        import random

        self.load_model()
        batch_results = []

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

                options_with_labels = [
                    {"label": "A", "audio_path": correct_audio, "source": "s1"},
                    {"label": "B", "audio_path": current_audio, "source": scenario},
                    {"label": "C", "audio_path": other_audio, "source": other_scenario}
                ]

                random.shuffle(options_with_labels)

                # Context: the target speaker's other turns (as in evaluate_mcq_batch)
                turns = metadata.get('turns', [])
                context_audios = []
                for turn in turns:
                    if not turn.get('is_audio', True):
                        continue
                    if not turn.get('is_target', False):
                        continue

                    turn_index = turn.get('index')
                    if turn_index == neg_pos_idx + 1:
                        continue

                    audio_path = turn.get('audio_path')

                    try:
                        audio, sr = sf.read(audio_path)
                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)
                        context_audios.append(audio.astype(np.float32))
                    except Exception:
                        continue

                if not context_audios:
                    continue

                context_embeddings = []
                for audio in context_audios:
                    emb = self.extractor.extract_embedding(audio, sr=sr)
                    if emb is not None:
                        context_embeddings.append(emb)

                if not context_embeddings:
                    continue

                centroid = np.mean(np.array(context_embeddings), axis=0)

                # Score each option by cosine similarity with the centroid
                option_scores = {}
                for option in options_with_labels:
                    try:
                        audio, sr = sf.read(option["audio_path"])
                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)
                        audio = audio.astype(np.float32)

                        option_emb = self.extractor.extract_embedding(audio, sr=sr)
                        if option_emb is None:
                            raise ValueError("embedding failed")

                        similarity = np.dot(option_emb, centroid) / (
                            np.linalg.norm(option_emb) * np.linalg.norm(centroid)
                        )
                        option_scores[option["label"]] = similarity
                    except Exception as e:
                        print(f"Error processing option {option['label']}: {e}")
                        option_scores[option["label"]] = -1.0

                ranked_labels = sorted(option_scores, key=option_scores.get, reverse=True)
                options_mapping = {opt["label"]: opt["source"] for opt in options_with_labels}
                ranked_sources = [options_mapping[label] for label in ranked_labels]

                ndcg_at_1 = compute_ndcg(ranked_sources, k=1)
                ndcg_at_2 = compute_ndcg(ranked_sources, k=2)
                ndcg_at_3 = compute_ndcg(ranked_sources, k=3)

                ideal_ranking = ['s1', 's3', 's2']
                correct_option = next(opt["label"] for opt in options_with_labels if opt["source"] == "s1")
                is_correct = (ranked_labels[0] == correct_option) if ranked_labels else False
                exact_match = (ranked_sources == ideal_ranking)

                batch_results.append({
                    'sample_id': metadata['sample_id'],
                    'dataset': dataset_name,
                    'scenario': scenario,
                    'turn_config': turn_config,
                    'inconsistent_turn': inconsistent_turn,
                    'prediction': {
                        'ranking_labels': ranked_labels,
                        'ranking_sources': ranked_sources,
                        'selected_option': ranked_labels[0] if ranked_labels else None,
                        'selected_source': ranked_sources[0] if ranked_sources else 'unknown',
                    },
                    'ground_truth': {
                        'correct_option': correct_option,
                        'correct_source': 's1',
                        'ideal_ranking': ideal_ranking,
                    },
                    'options_mapping': options_mapping,
                    'raw_response': str(option_scores),
                    'is_correct': is_correct,
                    'exact_match': exact_match,
                    'ndcg_at_1': ndcg_at_1,
                    'ndcg_at_2': ndcg_at_2,
                    'ndcg_at_3': ndcg_at_3,
                })

        return batch_results

class ReferenceComparisonEvaluator(BaselineEvaluator):
    """
    Reference-comparison evaluator.
    Compares each turn directly with the reference speaker's audio.
    Without a reference clip, the first turn is used as the reference.

    MCQ: similarity of each option to the reference (first context clip if there is no reference)
    Ranking: options ordered by similarity to the reference (first context clip if there is no reference)
    """
    DEFAULT_THRESHOLD = 0.4  # tau_ref (Appendix B.2)

    def load_model(self):
        super().load_model()
        if self.analyzer is None:
            self.analyzer = ReferenceComparison(self.extractor, threshold=self.threshold)

    def evaluate_mcq_batch(self, sample_dirs: List[Path], use_reference: bool = False,
                          audio_only: bool = False) -> List[Dict[str, Any]]:
        """
        MCQ evaluation using reference comparison
        Compare each option directly with reference audio (or first context audio if no reference)
        """
        import random

        self.load_model()
        batch_results = []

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

                # Find s1 sample
                dataset_root = sample_dir.parent.parent.parent
                pos_dir = dataset_root / "s1" / turn_config / sample_dir.name

                if not sample_available(pos_dir):
                    continue

                pos_metadata = load_metadata(pos_dir)

                # Get audio paths
                current_audio = metadata['audio_paths'][neg_pos_idx]
                correct_audio = pos_metadata['audio_paths'][neg_pos_idx]


                # Find other scenario
                other_scenario = "s2" if scenario == "s3" else "s3"
                other_dir = dataset_root / other_scenario / turn_config / sample_dir.name

                if not sample_available(other_dir):
                    continue

                other_metadata = load_metadata(other_dir)

                other_audio = other_metadata['audio_paths'][neg_pos_idx]

                # Create options
                options_with_labels = [
                    {"label": "A", "audio_path": correct_audio, "source": "s1"},
                    {"label": "B", "audio_path": current_audio, "source": scenario},
                    {"label": "C", "audio_path": other_audio, "source": other_scenario}
                ]

                random.shuffle(options_with_labels)
                correct_option = next(opt["label"] for opt in options_with_labels if opt["source"] == "s1")

                # Load reference audio (from s1 sample)
                reference_embedding = None
                ref_path = pos_metadata.get('reference_audio_path')
                if ref_path:

                    if Path(ref_path).exists():
                        try:
                            ref_audio, sr = sf.read(ref_path)
                            if ref_audio.ndim > 1:
                                ref_audio = ref_audio.mean(axis=1)
                            ref_audio = ref_audio.astype(np.float32)
                            reference_embedding = self.extractor.extract_embedding(ref_audio, sr=sr)
                        except Exception as e:
                            pass

                # If no reference, use first context audio as reference
                if reference_embedding is None:
                    turns = metadata.get('turns', [])
                    for turn in turns:
                        if not turn.get('is_audio', True):
                            continue
                        if not turn.get('is_target', False):
                            continue

                        turn_index = turn.get('index')
                        if turn_index == neg_pos_idx + 1:
                            continue

                        audio_path = turn.get('audio_path')

                        try:
                            audio, sr = sf.read(audio_path)
                            if audio.ndim > 1:
                                audio = audio.mean(axis=1)
                            audio = audio.astype(np.float32)
                            reference_embedding = self.extractor.extract_embedding(audio, sr=sr)
                            break  # Use first valid audio as reference
                        except Exception as e:
                            continue

                if reference_embedding is None:
                    continue

                # Evaluate each option against reference
                option_scores = {}
                for option in options_with_labels:
                    try:
                        audio, sr = sf.read(option["audio_path"])
                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)
                        audio = audio.astype(np.float32)

                        option_emb = self.extractor.extract_embedding(audio, sr=sr)

                        # Compute cosine similarity with reference
                        similarity = np.dot(option_emb, reference_embedding) / (
                            np.linalg.norm(option_emb) * np.linalg.norm(reference_embedding)
                        )
                        option_scores[option["label"]] = similarity

                    except Exception as e:
                        option_scores[option["label"]] = -1.0

                # Select option with highest similarity to reference
                if option_scores:
                    pred_option = max(option_scores, key=option_scores.get)
                else:
                    pred_option = None

                is_correct = (pred_option == correct_option)

                batch_results.append({
                    'sample_id': metadata['sample_id'],
                    'dataset': dataset_name,
                    'scenario': scenario,
                    'turn_config': turn_config,
                    'inconsistent_turn': inconsistent_turn,
                    'prediction': {
                        'selected_option': pred_option,
                        'selected_source': next(
                            (opt["source"] for opt in options_with_labels if opt["label"] == pred_option),
                            'unknown'
                        )
                    },
                    'ground_truth': {
                        'correct_option': correct_option,
                        'correct_source': 's1'
                    },
                    'options_mapping': {opt["label"]: opt["source"] for opt in options_with_labels},
                    'raw_response': f"reference_similarity: {option_scores}",
                    'is_correct': is_correct
                })

        return batch_results

    def evaluate_ranking_batch(self, sample_dirs: List[Path], use_reference: bool = False,
                               audio_only: bool = False) -> List[Dict[str, Any]]:
        """
        Ranking evaluation using reference comparison.
        Compare each option directly with reference audio (or first context audio if no reference),
        then rank options by similarity score descending.
        """
        import random

        self.load_model()
        batch_results = []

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

                options_with_labels = [
                    {"label": "A", "audio_path": correct_audio, "source": "s1"},
                    {"label": "B", "audio_path": current_audio, "source": scenario},
                    {"label": "C", "audio_path": other_audio, "source": other_scenario}
                ]

                random.shuffle(options_with_labels)

                # Load reference embedding (from reference audio, fallback to first context audio)
                reference_embedding = None
                ref_path = pos_metadata.get('reference_audio_path')
                if ref_path:
                    if Path(ref_path).exists():
                        try:
                            ref_audio, sr = sf.read(ref_path)
                            if ref_audio.ndim > 1:
                                ref_audio = ref_audio.mean(axis=1)
                            ref_audio = ref_audio.astype(np.float32)
                            reference_embedding = self.extractor.extract_embedding(ref_audio, sr=sr)
                        except Exception:
                            pass

                if reference_embedding is None:
                    turns = metadata.get('turns', [])
                    for turn in turns:
                        if not turn.get('is_audio', True):
                            continue
                        if not turn.get('is_target', False):
                            continue
                        turn_index = turn.get('index')
                        if turn_index == neg_pos_idx + 1:
                            continue
                        audio_path = turn.get('audio_path')
                        try:
                            audio, sr = sf.read(audio_path)
                            if audio.ndim > 1:
                                audio = audio.mean(axis=1)
                            audio = audio.astype(np.float32)
                            reference_embedding = self.extractor.extract_embedding(audio, sr=sr)
                            break
                        except Exception:
                            continue

                if reference_embedding is None:
                    continue

                # Score each option by cosine similarity with reference
                option_scores = {}
                for option in options_with_labels:
                    try:
                        audio, sr = sf.read(option["audio_path"])
                        if audio.ndim > 1:
                            audio = audio.mean(axis=1)
                        audio = audio.astype(np.float32)
                        option_emb = self.extractor.extract_embedding(audio, sr=sr)
                        if option_emb is None:
                            raise ValueError("embedding failed")
                        similarity = np.dot(option_emb, reference_embedding) / (
                            np.linalg.norm(option_emb) * np.linalg.norm(reference_embedding)
                        )
                        option_scores[option["label"]] = similarity
                    except Exception as e:
                        print(f"Error processing option {option['label']}: {e}")
                        option_scores[option["label"]] = -1.0

                ranked_labels = sorted(option_scores, key=option_scores.get, reverse=True)
                options_mapping = {opt["label"]: opt["source"] for opt in options_with_labels}
                ranked_sources = [options_mapping[label] for label in ranked_labels]

                ndcg_at_1 = compute_ndcg(ranked_sources, k=1)
                ndcg_at_2 = compute_ndcg(ranked_sources, k=2)
                ndcg_at_3 = compute_ndcg(ranked_sources, k=3)

                ideal_ranking = ['s1', 's3', 's2']
                correct_option = next(opt["label"] for opt in options_with_labels if opt["source"] == "s1")
                is_correct = (ranked_labels[0] == correct_option) if ranked_labels else False
                exact_match = (ranked_sources == ideal_ranking)

                batch_results.append({
                    'sample_id': metadata['sample_id'],
                    'dataset': dataset_name,
                    'scenario': scenario,
                    'turn_config': turn_config,
                    'inconsistent_turn': inconsistent_turn,
                    'prediction': {
                        'ranking_labels': ranked_labels,
                        'ranking_sources': ranked_sources,
                        'selected_option': ranked_labels[0] if ranked_labels else None,
                        'selected_source': ranked_sources[0] if ranked_sources else 'unknown',
                    },
                    'ground_truth': {
                        'correct_option': correct_option,
                        'correct_source': 's1',
                        'ideal_ranking': ideal_ranking,
                    },
                    'options_mapping': options_mapping,
                    'raw_response': str(option_scores),
                    'is_correct': is_correct,
                    'exact_match': exact_match,
                    'ndcg_at_1': ndcg_at_1,
                    'ndcg_at_2': ndcg_at_2,
                    'ndcg_at_3': ndcg_at_3,
                })

        return batch_results

    def _load_reference_audio(self, sample_dir: Path) -> np.ndarray:
        """Load reference audio if available (mono, 16 kHz like the dialogue clips)"""
        # Check for reference audio file
        ref_path = sample_dir / "audio" / "reference.wav"
        if not ref_path.exists():
            ref_path = sample_dir / "reference.wav"

        if ref_path.exists():
            audio, sr = sf.read(str(ref_path))
            # Standardize
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio = audio.astype(np.float32)
            # The analyzer treats its input as 16 kHz; references are stored at 16, 22.05
            # or 44.1 kHz depending on the source dataset
            if sr != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            return audio

        return None

    def evaluate_sample(self, sample_dir: Path, use_reference: bool = False) -> Dict[str, Any]:
        self.load_model()

        sample_dir = Path(sample_dir)
        metadata = load_metadata(sample_dir)

        sample_id = metadata['sample_id']
        ground_truth = metadata['ground_truth']

        # Load only audio turns (is_audio: true)
        audios, audio_turn_indices = self._load_audios_from_metadata(sample_dir, metadata)

        if not audios:
            # No audio to analyze
            return {
                'sample_id': sample_id,
                'dataset': metadata.get('dataset', 'unknown'),
                'scenario': metadata.get('scenario', 'unknown'),
                'turn_config': metadata.get('turn_config', 'unknown'),
                'prediction': {
                    'identification': [],
                    'detection': True,
                },
                'ground_truth': {
                    'correct_clips': ground_truth.get('correct_clips', []),
                    'is_consistent': ground_truth.get('is_consistent'),
                    'total_clips': ground_truth.get('total_clips'),
                },
                'raw_response': {
                    'identification': 'No audio available',
                    'detection': 'N/A',
                },
                'exact_match': False,
                'metrics': {'precision': 0.0, 'recall': 0.0, 'f1': 0.0},
            }

        # Load reference audio (if used and available)
        reference_audio = self._load_reference_audio(sample_dir) if use_reference else None

        # Run analysis with reference
        result = self.analyzer.analyze(audios, reference_audio=reference_audio)

        # Parse results
        predicted_consistent = result['is_consistent']
        # inconsistent_turns are 0-indexed in the audio list
        # Map back to original turn indices
        inconsistent_turns_0idx = result['inconsistent_turns']
        predicted_clips = sorted([audio_turn_indices[i] for i in inconsistent_turns_0idx])
        # Turns whose clip has no embedding were left out of the comparison
        if 'skipped_clips' in result:
            result['skipped_turns'] = [audio_turn_indices[i] for i in result.pop('skipped_clips')]

        # Metrics
        ground_truth_clips = ground_truth['correct_clips']
        metrics = self.compute_metrics(predicted_clips, ground_truth_clips)
        exact_match = set(predicted_clips) == set(ground_truth_clips)

        return {
            'sample_id': sample_id,
            'dataset': metadata.get('dataset', 'unknown'),
            'scenario': metadata.get('scenario', 'unknown'),
            'turn_config': metadata.get('turn_config', 'unknown'),
            'prediction': {
                'identification': predicted_clips,
                'detection': predicted_consistent,
            },
            'ground_truth': {
                'correct_clips': ground_truth_clips,
                'is_consistent': ground_truth.get('is_consistent'),
                'total_clips': ground_truth.get('total_clips'),
            },
            'raw_response': {
                'identification': str(result),
                'detection': str(result.get('min_similarity',
                                           result.get('min_avg_similarity',
                                           result.get('max_distance', 'N/A')))),
            },
            'exact_match': exact_match,
            'metrics': metrics,
            # False: no usable reference clip, the first turn served as reference
            'reference_used': bool(result.get('reference_used', False)),
        }
