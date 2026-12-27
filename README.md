# SpeakerSleuth

Code for the ACL 2026 paper **"SpeakerSleuth: Can Large Audio-Language Models Judge Speaker
Consistency across Multi-turn Dialogues?"**

[Paper (ACL Anthology)](https://aclanthology.org/2026.acl-long.944/) · [Project page](https://holi-lab.github.io/SpeakerSleuth/)

SpeakerSleuth tests whether large audio-language models (LALMs) can judge if a speaker's
voice stays the same across the turns of a dialogue.

| Task | Question | Output |
|---|---|---|
| Detection | Are all turns of the target speaker from the same speaker? | yes / no |
| Localization | Which turn is inconsistent? | turn numbers or none |
| Discrimination | Which of three candidates fits the masked turn best? | one choice (classification) or an ordering (ranking) |

## Repository layout

```
evaluate.py      entry point for every evaluation task (--task)
tasks.py         task table and result aggregation
benchmark.py     sample discovery, metadata loading, benchmark variants
models.py        speaker-embedding extractors and embedding methods
evaluators/      one backend per model family, plus the embedding baselines
templates/       prompt templates
scripts/         run scripts for the experiments of the paper
vc_ranking/      VC quality-ranking task: sample list and human rankings
requirements/    package versions, one file per environment
benchmark/       the benchmark (downloaded, see below)
```

Run every command from the repository root.

## Benchmark

The benchmark is a gated Hugging Face dataset,
[onmywavea/SpeakerSleuth](https://huggingface.co/datasets/onmywavea/SpeakerSleuth).

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('onmywavea/SpeakerSleuth', repo_type='dataset', allow_patterns='*.tar', local_dir='.')"
for f in benchmark/*.tar vc_ranking/*.tar; do tar -xf "$f" -C "$(dirname "$f")" && rm "$f"; done
```

This fills `benchmark/` and `vc_ranking/artifacts/`:

```
benchmark/<dataset>/<scenario>/<turn_config>/<sample_id>/
    metadata.json
    audio/reference.wav, clip_<turn>.wav, clip_<turn>_<vc_model>.wav
```

| Folder | Meaning |
|---|---|
| `ami`, `bazinga`, `behavior-sd`, `dailytalk` | source dataset |
| `s1` | S1, fully consistent |
| `s2` | S2, one turn converted to an opposite-gender speaker |
| `s3` | S3, one turn converted to the most similar speaker |
| `5turn` / `10turn` | 5-turn (primary) / 10-turn benchmark |

| Benchmark | Option | Instances |
|---|---|---|
| Primary (5-turn, FreeVC) | default | 1,818 |
| 10-turn | `--turns 10` | 759 |
| Extended (four VC models) | `--vc extended` | 1,815 |

The extended benchmark uses the primary samples; `benchmark/extended_vc_assignment.json`
names which VC model (FreeVC, CosyVoice3, OpenVoice, YourTTS) supplies each inconsistent turn.

The `vc_ranking` task uses the candidate clips in `vc_ranking/artifacts/<id>/`
(`reference.wav`, `original.wav`, `openvoice.wav`, `yourtts.wav`, `cosyvoice3.wav`), with `<id>`
as listed in `vc_ranking/manifest.json`.

## Setup

The models need different library versions. Create one environment per file:

| Requirements | Python | Models (`--model`) |
|---|---|---|
| `requirements/qwen_gemma.txt` | 3.10 | `qwen2.5-omni-3b`, `qwen2.5-omni-7b`, `qwen3-omni-30b`, `gemma-3n` |
| `requirements/main.txt` | 3.11 | `phi-4-mm`, `omnivinci`, `minicpm-o-2.6`, `baseline-*`, API models |
| `requirements/audioflamingo.txt` | 3.12 | `audio-flamingo-3` |

```bash
conda create -n speakersleuth python=3.11 && conda activate speakersleuth
pip install -r requirements/main.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir
```

`flash-attn` is installed after `main.txt` and `qwen_gemma.txt`, as above. `audioflamingo.txt`
does not need it.

API models read their key from the environment: `OPENROUTER_API_KEY` for `openrouter-*`,
`OPENAI_API_KEY` for `gpt-4o-audio`.

| Model | `--model` |
|---|---|
| GPT-4o-audio | `openrouter-gpt4o` |
| Gemini-2.5-Pro / Flash / Flash-Lite | `openrouter-gemini-2.5-pro`, `openrouter-gemini-2.5-flash`, `openrouter-gemini-flash-2.5-lite` |
| Qwen2.5-Omni-3B / 7B | `qwen2.5-omni-3b`, `qwen2.5-omni-7b` |
| Qwen3-Omni-30B-A3B | `qwen3-omni-30b` |
| MiniCPM-o-2.6 | `minicpm-o-2.6` |
| Gemma-3n-E4B | `gemma-3n` |
| Phi-4-multimodal | `phi-4-mm` |
| OmniVinci | `omnivinci` |
| Audio-Flamingo-3 | `audio-flamingo-3` |
| Pairwise / Centroid / Reference | `baseline-pairwise`, `baseline-centroid`, `baseline-reference` (`--extractor_model ecapa-tdnn` or `wavlm`) |

## Evaluation

```bash
python evaluate.py --task detection --model qwen2.5-omni-7b
python evaluate.py --task discrimination --model openrouter-gemini-2.5-pro
python evaluate.py --task ranking --model baseline-pairwise --extractor_model wavlm
python evaluate.py --task detection --model phi-4-mm --turns 10
python evaluate.py --task detection --model phi-4-mm --vc extended
python evaluate.py --task detection --model gemma-3n --modes context_with_ref audio_only_no_ref
python evaluate.py --task detection --model qwen2.5-omni-7b --max_samples 20   # quick check
python evaluate.py --help
```

| `--task` | Runs | Default condition |
|---|---|---|
| `detection` | Detection and Localization | `audio_only_with_ref` |
| `discrimination` | Discrimination, classification | `audio_only_no_ref` |
| `ranking` | Discrimination, ranking | `audio_only_no_ref` |
| `per_turn` | each turn compared with the reference separately | reference given |
| `per_turn_discrimination` | candidates compared with the reference only | `with_ref` |
| `vc_ranking` | ranking four voice-cloned clips against human rankings | – |

Detection has three input conditions, selected with `--modes`: `audio_only_with_ref`,
`audio_only_no_ref` (no reference clip) and `context_with_ref` (the other speakers' turns
as text). Each writes its own result file.

Results are written to `results/<model>/` (embedding baselines: `results/<model>/<extractor>/`),
one JSON file per run with per-sample outputs and aggregated metrics. If model calls fail,
complete the file with `--resume <file>`. Other options: `--device`, `--batch_size`, `--seed`,
`--threshold` (embedding methods); see `python evaluate.py --help`.

### Run scripts

| Script | Experiments |
|---|---|
| `scripts/run_main.sh MODEL` | detection, discrimination, ranking on the primary benchmark |
| `scripts/run_ablations.sh MODEL` | textual context and no-reference conditions |
| `scripts/run_extended.sh MODEL [10turn\|4vc\|per_turn\|vc_ranking\|all]` | 10-turn, extended, per-turn and VC-ranking experiments |

Extra arguments are passed to `evaluate.py`. `DRY_RUN=1` prints the commands without
running them; `PYTHON=/path/to/env/bin/python` selects the interpreter.

## License

The code in this repository is released under the MIT License (see `LICENSE`).

The benchmark audio is not covered by that license. It is derived from AMI (CC BY 4.0),
Behavior-SD (CC BY 4.0), DailyTalk (CC BY-SA 4.0) and Bazinga (TV-series audio, shared by
its authors for research purposes only), and is distributed for non-commercial research
use under the terms of each source.

## Citation

```bibtex
@inproceedings{lee-etal-2026-speakersleuth,
    title = "{S}peaker{S}leuth: Can Large Audio-Language Models Judge Speaker Consistency across Multi-turn Dialogues?",
    author = "Lee, Jonggeun and Pyo, Junseong and Seo, Gyuhyeon and Jo, Yohan",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.944/",
    pages = "20612--20636"
}
```
