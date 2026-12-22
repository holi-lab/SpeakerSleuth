"""Project-relative locations. Run commands from the repository root."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

TEMPLATES_DIR = PROJECT_ROOT / "templates"
BENCHMARK_DIR = PROJECT_ROOT / "benchmark"
RESULTS_DIR = PROJECT_ROOT / "results"
PRETRAINED_MODELS_DIR = PROJECT_ROOT / "pretrained_models"   # ECAPA-TDNN download location

# VC quality ranking (--task vc_ranking)
VC_RANKING_DIR = PROJECT_ROOT / "vc_ranking"
VC_ARTIFACTS_DIR = VC_RANKING_DIR / "artifacts"
VC_MANIFEST = VC_RANKING_DIR / "manifest.json"
VC_RANKING_ANNOTATIONS_DIR = VC_RANKING_DIR / "human_rankings"
