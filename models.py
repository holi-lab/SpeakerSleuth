import torch
import numpy as np
import math
from typing import List, Optional, Union, Dict
from abc import ABC, abstractmethod

from paths import PRETRAINED_MODELS_DIR


def _stack_with_nan(rows: List[Optional[np.ndarray]]) -> Optional[np.ndarray]:
    """Stack per-clip embeddings into (N, dim), one row per input clip in input order.
    A clip without an embedding gets a row of NaN; None if no clip has one."""
    present = [r for r in rows if r is not None]
    if not present:
        return None
    first = np.asarray(present[0])
    out = np.full((len(rows), first.size), np.nan, dtype=first.dtype)
    for i, r in enumerate(rows):
        if r is not None:
            out[i] = np.asarray(r).reshape(-1)
    return out


def _valid_rows(embeddings: np.ndarray):
    """(indices of the rows that hold an embedding, those rows)."""
    valid = [i for i in range(len(embeddings)) if np.all(np.isfinite(embeddings[i]))]
    return valid, embeddings[valid]


def _note_skipped(result: Dict, valid: List[int], n_clips: int) -> Dict:
    """Record the input indices of clips left out because they have no embedding."""
    skipped = [i for i in range(n_clips) if i not in set(valid)]
    if skipped:
        result["skipped_clips"] = skipped
    return result


class BaseSpeakerEmbeddingExtractor(ABC):
    """Base class for speaker embedding extractors"""

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.model = None

    @abstractmethod
    def extract_embedding(self, audio: np.ndarray, sr: int = 16000) -> Optional[np.ndarray]:
        """Extract speaker embedding from a single audio"""
        pass

    @abstractmethod
    def extract_embeddings_batch(self, audios: List[np.ndarray], sr: int = 16000, batch_size: int = 32) -> Optional[np.ndarray]:
        """Extract speaker embeddings from multiple audios: (N, dim), row i for audios[i].
        Rows of clips without an embedding (e.g. shorter than 0.1 s) are NaN; None if no
        clip has one."""
        pass

    def compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Cosine similarity of two embeddings

        Returns:
            Similarity score (0~1, higher = more similar)
        """
        if emb1 is None or emb2 is None:
            return 0.0

        # Cosine similarity
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        return float(similarity)

    def _preprocess_audio(self, audio: np.ndarray, sr: int = 16000, target_sr: int = 16000) -> Optional[np.ndarray]:
        """Common audio preprocessing with resampling"""
        if audio is None:
            return None

        # Ensure float32
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Ensure Mono
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # Resample if needed
        if sr != target_sr:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)

        # Check minimum length (0.1s at target_sr)
        if len(audio) < target_sr // 10:
            return None

        # Normalize audio
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val
        else:
            return None

        return audio


class EcapaTDNNExtractor(BaseSpeakerEmbeddingExtractor):
    """ECAPA-TDNN speaker-embedding extractor (SpeechBrain)"""

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        super().__init__(device)
        print(f"Loading ECAPA-TDNN model on {device}...")
        from speechbrain.pretrained import EncoderClassifier
        self.model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(PRETRAINED_MODELS_DIR / "spkrec-ecapa-voxceleb"),
            run_opts={"device": device}
        )
        print("✓ ECAPA-TDNN model loaded successfully!")

    def extract_embedding(self, audio: np.ndarray, sr: int = 16000) -> Optional[np.ndarray]:
        """
        Extract a speaker embedding from audio

        Args:
            audio: Audio array
            sr: Sample rate

        Returns:
            Speaker embedding (numpy array) or None if model not available
        """
        if self.model is None:
            return None

        audio = self._preprocess_audio(audio, sr=sr)
        if audio is None:
            return None

        # Convert to torch tensor (1, T) shape expected by SpeechBrain
        audio_tensor = torch.FloatTensor(audio).unsqueeze(0).to(self.device)

        try:
            with torch.no_grad():
                embedding = self.model.encode_batch(audio_tensor)
                # Handle possible extra dimensions
                if embedding.ndim > 1:
                    embedding = embedding.squeeze()
                embedding = embedding.cpu().numpy()
            return embedding
        except (RuntimeError, Exception):
            return None

    def extract_embeddings_batch(self, audios: List[np.ndarray], sr: int = 16000, batch_size: int = 32) -> Optional[np.ndarray]:
        """
        Extract speaker embeddings in batch

        Args:
            audios: List of audio arrays
            sr: Sample rate
            batch_size: Batch size

        Returns:
            Embeddings array (N, dim) or None
        """
        if self.model is None or not audios:
            return None

        # One clip at a time: zero-padding a batch to a common length changes the
        # embeddings of the shorter clips, even with wav_lens
        return _stack_with_nan([self.extract_embedding(audio, sr=sr) for audio in audios])


class WavLMExtractor(BaseSpeakerEmbeddingExtractor):
    """WavLM speaker-embedding extractor (microsoft/wavlm-base-plus-sv)"""

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        super().__init__(device)
        print(f"Loading WavLM model on {device}...")
        from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained('microsoft/wavlm-base-plus-sv')
        self.model = WavLMForXVector.from_pretrained('microsoft/wavlm-base-plus-sv').to(device)
        self.model.eval()
        print("✓ WavLM model loaded successfully!")

    def extract_embedding(self, audio: np.ndarray, sr: int = 16000) -> Optional[np.ndarray]:
        """Extract speaker embedding from a single audio"""
        if self.model is None or self.feature_extractor is None:
            return None

        audio = self._preprocess_audio(audio, sr=sr)
        if audio is None:
            return None

        try:
            inputs = self.feature_extractor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                embeddings = self.model(**inputs).embeddings
                embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
                embedding = embeddings[0].cpu().numpy()
            return embedding
        except Exception:
            return None

    def extract_embeddings_batch(self, audios: List[np.ndarray], sr: int = 16000, batch_size: int = 32) -> Optional[np.ndarray]:
        """Extract speaker embeddings in batch"""
        if self.model is None or self.feature_extractor is None or not audios:
            return None

        # One clip at a time: the GroupNorm of WavLM's first conv layer normalises over the
        # whole (padded) input, so a padded batch would change the embeddings of short clips
        return _stack_with_nan([self.extract_embedding(audio, sr=sr) for audio in audios])


class ReferenceComparison:
    """
    Reference comparison.
    Compares each turn directly with the reference speaker's audio.

    Detection: consistent if every turn has at least the threshold similarity to the reference
    Identification: turns whose similarity to the reference is below the threshold
    """
    def __init__(self, extractor: BaseSpeakerEmbeddingExtractor, threshold: float = 0.7):
        self.extractor = extractor
        self.threshold = threshold

    def analyze(self, audios: List[np.ndarray], reference_audio: np.ndarray = None, sr: int = 16000) -> Dict:
        """
        Analyze audio segments by comparing with reference speaker.

        Args:
            audios: List of audio segments (conversation turns)
            reference_audio: Reference speaker audio (if None, uses first turn)
            sr: Sample rate

        Returns:
            Analysis results dict
        """
        if not audios:
            return {"is_consistent": False, "inconsistent_turns": []}

        # Extract embeddings
        embeddings = self.extractor.extract_embeddings_batch(audios, sr=sr)
        if embeddings is None:
            return {"is_consistent": False, "inconsistent_turns": []}
        # Clips without an embedding take no part; indices below refer to the valid rows
        valid, embeddings = _valid_rows(embeddings)

        n = len(embeddings)
        if n < 1:
            return {"is_consistent": True, "inconsistent_turns": []}

        # Extract reference embedding
        reference_used = False
        if reference_audio is not None:
            ref_embedding = self.extractor.extract_embedding(reference_audio, sr=sr)
            reference_used = ref_embedding is not None
            if ref_embedding is None:
                # Fallback to first turn if reference extraction fails
                ref_embedding = embeddings[0]
                print("Warning: Failed to extract reference embedding, using first turn")
        else:
            # Use first turn as reference
            ref_embedding = embeddings[0]

        # Compute similarity with reference for each turn
        similarities = []
        for emb in embeddings:
            sim = self.extractor.compute_similarity(emb, ref_embedding)
            similarities.append(sim)

        # Detection: All turns must have similarity >= threshold
        min_similarity = np.min(similarities) if similarities else 0.0
        is_consistent = min_similarity >= self.threshold

        # Identification: Turns with similarity < threshold
        inconsistent_turns = [i for i, sim in enumerate(similarities) if sim < self.threshold]

        return _note_skipped({
            'is_consistent': bool(is_consistent),
            'inconsistent_turns': [valid[i] for i in inconsistent_turns],
            'similarities': [float(s) for s in similarities],
            'min_similarity': float(min_similarity),
            'reference_used': reference_used,
        }, valid, len(audios))


class AllPairwiseSimilarity:
    """
    All pairwise similarity.
    Computes the similarity of every pair, averages it per turn,
    and flags the turn with the lowest average similarity as inconsistent.

    Detection: whether the lowest mean similarity is above the threshold
    Identification: the turn with the lowest mean similarity
    """
    def __init__(self, extractor: BaseSpeakerEmbeddingExtractor, threshold: float = 0.7):
        self.extractor = extractor
        self.threshold = threshold

    def analyze(self, audios: List[np.ndarray], sr: int = 16000) -> Dict:
        """
        Analyze audio segments using all pairwise similarity approach.
        """
        embeddings = self.extractor.extract_embeddings_batch(audios, sr=sr)
        if embeddings is None:
            return {"is_consistent": False, "inconsistent_turns": []}
        # Clips without an embedding take no part; indices below refer to the valid rows
        valid, embeddings = _valid_rows(embeddings)

        n = len(embeddings)
        if n < 2:
            return {"is_consistent": True, "inconsistent_turns": []}

        # Similarity of every pair
        similarities = []
        for i in range(n):
            row_sims = []
            for j in range(n):
                if i != j:
                    sim = self.extractor.compute_similarity(embeddings[i], embeddings[j])
                    row_sims.append(sim)
                else:
                    # Exclude self-comparisons (from the mean)
                    pass
            similarities.append(row_sims)

        # Mean similarity of each turn to all other turns
        avg_similarities = [np.mean(sims) if sims else 0.0 for sims in similarities]

        # Identification: every turn below the threshold
        inconsistent_turns = [i for i, avg_sim in enumerate(avg_similarities) if avg_sim < self.threshold]

        # Detection: consistent if no turn is inconsistent
        is_consistent = len(inconsistent_turns) == 0

        # For reporting
        min_avg_sim = np.min(avg_similarities) if avg_similarities else 0.0

        return _note_skipped({
            'is_consistent': bool(is_consistent),
            'inconsistent_turns': [valid[i] for i in inconsistent_turns],
            'avg_similarities': [float(s) for s in avg_similarities],
            'min_avg_similarity': float(min_avg_sim)
        }, valid, len(audios))


class CentroidDistance:
    """
    Centroid distance.
    Computes the centroid of all embeddings and the distance of each turn to it.

    Detection: whether the largest distance is below the threshold
    Identification: the turn farthest from the centroid
    """
    def __init__(self, extractor: BaseSpeakerEmbeddingExtractor, threshold: float = 0.3):
        self.extractor = extractor
        self.threshold = threshold

    def analyze(self, audios: List[np.ndarray], sr: int = 16000) -> Dict:
        """
        Analyze audio segments using centroid distance approach.
        """
        embeddings = self.extractor.extract_embeddings_batch(audios, sr=sr)
        if embeddings is None:
            return {"is_consistent": False, "inconsistent_turns": []}
        # Clips without an embedding take no part; indices below refer to the valid rows
        valid, embeddings = _valid_rows(embeddings)

        n = len(embeddings)
        if n < 2:
            return {"is_consistent": True, "inconsistent_turns": []}

        # Centroid
        centroid = np.mean(embeddings, axis=0)

        # Distance of each turn to the centroid (cosine distance = 1 - cosine similarity)
        distances = []
        for emb in embeddings:
            sim = self.extractor.compute_similarity(emb, centroid)
            dist = 1.0 - sim  # cosine distance
            distances.append(dist)

        # Identification: every turn beyond the threshold
        inconsistent_turns = [i for i, dist in enumerate(distances) if dist > self.threshold]

        # Detection: consistent if no turn is inconsistent
        is_consistent = len(inconsistent_turns) == 0

        # For reporting
        max_distance = np.max(distances) if distances else 0.0

        return _note_skipped({
            'is_consistent': bool(is_consistent),
            'inconsistent_turns': [valid[i] for i in inconsistent_turns],
            'distances': [float(d) for d in distances],
            'max_distance': float(max_distance)
        }, valid, len(audios))


# Names accepted by create_speaker_extractor
SUPPORTED_EXTRACTORS = ("ecapa-tdnn", "ecapa", "wavlm")


# Factory function to create speaker embedding extractors
def create_speaker_extractor(model_name: str = "ecapa-tdnn", device: str = "auto") -> BaseSpeakerEmbeddingExtractor:
    """
    Factory function to create speaker embedding extractor by model name.

    Args:
        model_name: Model name. Options:
            - "ecapa-tdnn" or "ecapa": ECAPA-TDNN (SpeechBrain)
            - "wavlm": WavLM (microsoft/wavlm-base-plus-sv)
        device: Device to use ("cuda", "cpu", or "auto")

    Returns:
        Speaker embedding extractor instance
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model_name = model_name.lower()

    if model_name in ["ecapa-tdnn", "ecapa"]:
        return EcapaTDNNExtractor(device=device)
    elif model_name == "wavlm":
        return WavLMExtractor(device=device)
    else:
        raise ValueError(f"Unknown speaker embedding model '{model_name}'. "
                         f"Supported: {', '.join(SUPPORTED_EXTRACTORS)}")

