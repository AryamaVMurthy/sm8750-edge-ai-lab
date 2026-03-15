# SM8750 Edge AI Lab

Public snapshot of the `SM8750` Qualcomm QIDK bring-up work for:
- `VLM`: `FastVLM-0.5B`
- `LLM`: `Gemma3-1B-IT`, `gemma-3-270m-it`
- `Embedding / RAG`: `embeddinggemma-300m`
- `STT`: Whisper Tiny via WhisperKit on Android

This repo packages the source changes, verified benchmark logs, and runbooks from the working device sessions on `2026-03-15`.

## Repo Integrity

The public repo does not ship upstream prebuilt LiteRT-LM binary bundles.

- `third_party/litert-lm/prebuilt/` contains build metadata and a manifest only.
- Broken Git LFS pointers were removed so `git clone` and GitHub ZIP download work without Git LFS.
- If you need those prebuilts, fetch them from the upstream LiteRT-LM release flow or rebuild them locally.

## Verified Backend Matrix

| Model / pipeline | CPU | GPU | NPU | Notes |
| --- | --- | --- | --- | --- |
| `FastVLM-0.5B` | PASS | FAIL | PASS | End-to-end VLM works on CPU and NPU. GPU decode logits are invalid. |
| `Gemma3-1B-IT` | PASS with caveat | FAIL | PASS (hybrid) | CPU executes and answers general prompts, but exact-output prompts are inconsistent. NPU uses the main transformer on Qualcomm NPU with aux/embedder on CPU. |
| `gemma-3-270m-it` | PASS | BLOCKED | PASS (hybrid) | Small Gemma lane is working end to end on CPU and hybrid NPU. |
| `embeddinggemma-300m` retrieval | PASS | PASS | FAIL | Retrieval pipeline is verified on CPU and GPU. |
| Whisper Tiny STT | PASS | n/a | PASS (hybrid) | Android WhisperKit path works on CPU and Qualcomm NPU. |

The detailed matrix with linked evidence is in [verified_backend_matrix_20260315.md](docs/reports/verified_backend_matrix_20260315.md).

## What Is In This Repo

- `android-app/`: Android app and WhisperKit STT integration.
- `third_party/litert/`: LiteRT runtime source snapshot with Qualcomm GPU/NPU related edits.
- `third_party/litert-lm/`: LiteRT-LM runtime source snapshot with FastVLM and Gemma execution changes.
- `scripts/`: device run helpers, model download helpers, and FastVLM evaluation scripts.
- `benchmarks/`: raw verification logs and XML results that back the matrix.
- `docs/reports/`: human-readable reports for LiteRT and Whisper STT status.
- `docs/runbooks/`: concrete instructions for the verified `CPU` and `NPU` paths.

## Start Here

1. Read the [verified backend matrix](docs/reports/verified_backend_matrix_20260315.md).
2. Use the [SM8750 runbook](docs/runbooks/sm8750_verified_runs.md) for the working CPU/NPU flows.
3. Check the raw logs in:
   - [benchmarks/litert_matrix_20260314/logs](benchmarks/litert_matrix_20260314/logs)
   - [benchmarks/stt_matrix_20260315](benchmarks/stt_matrix_20260315)

## Models

Model binaries are intentionally not checked into this public repo. Download them separately:

- `litert-community/FastVLM-0.5B`
- `litert-community/Gemma3-1B-IT`
- `litert-community/gemma-3-270m-it`
- `litert-community/embeddinggemma-300m`
- `argmaxinc/whisperkit-litert`
- `qualcomm/Whisper_Tiny_En`

For FastVLM, this repo already includes a pinned downloader helper:
- [scripts/download_pinned_model.sh](scripts/download_pinned_model.sh)

## Truthful Constraints

- No model is currently verified on all three of `CPU + GPU + NPU`.
- The accepted Qualcomm `NPU` lanes here are hybrid when required: the main model path runs on NPU, while unsupported helper pieces remain on CPU.
- The repo includes failures and caveats, not just passes, because the bring-up work is meant to be reproducible and inspectable.
