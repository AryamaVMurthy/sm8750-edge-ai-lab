# LiteRT Matrix Logs

This directory contains the raw LiteRT-LM and retrieval verification logs used for the `SM8750` backend matrix.

Primary index:
- [../../docs/reports/verified_backend_matrix_20260315.md](../../docs/reports/verified_backend_matrix_20260315.md)

Most important logs:
- `FastVLM-0.5B`
  - `logs/fastvlm_cpu_timed_fresh.log`
  - `logs/fastvlm_npu_recheck_20260315.log`
  - `logs/fastvlm_gpu_cpu_sampler_logits.log`
- `Gemma3-1B-IT`
  - `logs/gemma1b_cpu_expected_digit4_recheck_20260315.log`
  - `logs/gemma1b_npu_expected4_recheck_quoted_20260315.log`
  - `logs/gemma1b_gpu_cpu_sampler_logits.log`
- `gemma-3-270m-it`
  - `logs/gemma270_cpu_expected_ok_refresh_20260315.log`
  - `logs/gemma270_official_qualcomm_npu_auxcpu_embeddercpu_promptlookupoff_expected_OK_20260315.log`
- `embeddinggemma-300m`
  - `logs/embedding_retrieval_cpu_fresh.log`
  - `logs/embedding_retrieval_gpu_fresh.log`
