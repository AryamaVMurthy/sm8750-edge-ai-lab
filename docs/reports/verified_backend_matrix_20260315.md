# Verified Backend Matrix for SM8750

Date: `2026-03-15`

Device:
- Qualcomm QIDK `SM8750`
- connected `adb` target: `b360f38e`

## Summary

| Model / pipeline | CPU | GPU | NPU | Evidence |
| --- | --- | --- | --- | --- |
| `FastVLM-0.5B` | PASS | FAIL | PASS | [fastvlm_cpu_timed_fresh.log](../../benchmarks/litert_matrix_20260314/logs/fastvlm_cpu_timed_fresh.log), [fastvlm_gpu_cpu_sampler_logits.log](../../benchmarks/litert_matrix_20260314/logs/fastvlm_gpu_cpu_sampler_logits.log), [fastvlm_npu_recheck_20260315.log](../../benchmarks/litert_matrix_20260314/logs/fastvlm_npu_recheck_20260315.log) |
| `Gemma3-1B-IT` | PASS with caveat | FAIL | PASS (hybrid) | [gemma1b_cpu_expected_digit4_recheck_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma1b_cpu_expected_digit4_recheck_20260315.log), [gemma1b_cpu_expected4_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma1b_cpu_expected4_20260315.log), [gemma1b_gpu_cpu_sampler_logits.log](../../benchmarks/litert_matrix_20260314/logs/gemma1b_gpu_cpu_sampler_logits.log), [gemma1b_npu_expected4_recheck_quoted_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma1b_npu_expected4_recheck_quoted_20260315.log) |
| `gemma-3-270m-it` | PASS | BLOCKED | PASS (hybrid) | [gemma270_cpu_expected_ok_refresh_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma270_cpu_expected_ok_refresh_20260315.log), [gemma270_official_qualcomm_npu_auxcpu_embeddercpu_promptlookupoff_expected_OK_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma270_official_qualcomm_npu_auxcpu_embeddercpu_promptlookupoff_expected_OK_20260315.log), [gemma270_official_qualcomm_npu_auxcpu_embeddercpu_promptlookupoff_capital_japan_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma270_official_qualcomm_npu_auxcpu_embeddercpu_promptlookupoff_capital_japan_20260315.log) |
| `embeddinggemma-300m` retrieval | PASS | PASS | FAIL | [embedding_retrieval_cpu_fresh.log](../../benchmarks/litert_matrix_20260314/logs/embedding_retrieval_cpu_fresh.log), [embedding_retrieval_gpu_fresh.log](../../benchmarks/litert_matrix_20260314/logs/embedding_retrieval_gpu_fresh.log), [embedding_retrieval_npu_q8_retry_clean.log](../../benchmarks/litert_matrix_20260314/logs/embedding_retrieval_npu_q8_retry_clean.log) |
| Whisper Tiny STT | PASS | n/a | PASS (hybrid) | [whisperkit_cpu_connected_strict_20260315.log](../../benchmarks/stt_matrix_20260315/logs/whisperkit_cpu_connected_strict_20260315.log), [whisperkit_npu_connected_strict_20260315.log](../../benchmarks/stt_matrix_20260315/logs/whisperkit_npu_connected_strict_20260315.log), [whisperkit_connected_strict_20260315.xml](../../benchmarks/stt_matrix_20260315/results/whisperkit_connected_strict_20260315.xml) |

## Working Lanes

### FastVLM-0.5B

- CPU is verified and produces a correct one-sentence description:
  - [fastvlm_cpu_timed_fresh.log](../../benchmarks/litert_matrix_20260314/logs/fastvlm_cpu_timed_fresh.log)
- NPU is verified on the connected device:
  - [fastvlm_npu_recheck_20260315.log](../../benchmarks/litert_matrix_20260314/logs/fastvlm_npu_recheck_20260315.log)

### Gemma3-1B-IT

- CPU executes and passes some control prompts:
  - [gemma1b_cpu_expected_ok_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma1b_cpu_expected_ok_20260315.log)
  - [gemma1b_cpu_general_capital_japan_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma1b_cpu_general_capital_japan_20260315.log)
- CPU is not semantically clean enough for strict qualification:
  - [gemma1b_cpu_expected4_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma1b_cpu_expected4_20260315.log)
- NPU hybrid path is verified:
  - [gemma1b_npu_expected4_recheck_quoted_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma1b_npu_expected4_recheck_quoted_20260315.log)

### gemma-3-270m-it

- CPU pass:
  - [gemma270_cpu_expected_ok_refresh_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma270_cpu_expected_ok_refresh_20260315.log)
- NPU hybrid pass:
  - [gemma270_official_qualcomm_npu_auxcpu_embeddercpu_promptlookupoff_expected_OK_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma270_official_qualcomm_npu_auxcpu_embeddercpu_promptlookupoff_expected_OK_20260315.log)

### embeddinggemma-300m retrieval

- CPU pass:
  - [embedding_retrieval_cpu_fresh.log](../../benchmarks/litert_matrix_20260314/logs/embedding_retrieval_cpu_fresh.log)
- GPU pass:
  - [embedding_retrieval_gpu_fresh.log](../../benchmarks/litert_matrix_20260314/logs/embedding_retrieval_gpu_fresh.log)

### Whisper Tiny STT

- CPU and NPU instrumented tests both pass:
  - [stt_matrix_20260315_workspace.md](stt_matrix_20260315_workspace.md)
  - [stt_matrix_20260315_workspace.html](stt_matrix_20260315_workspace.html)

## Important Caveats

- `NPU` for Gemma and Whisper is hybrid, not pure-NPU.
- `GPU` for `Gemma3-1B-IT` and `FastVLM-0.5B` is currently broken by invalid decode logits.
- `embeddinggemma-300m` NPU is not qualified.
- No model in this repo is verified on all three of `CPU + GPU + NPU`.
