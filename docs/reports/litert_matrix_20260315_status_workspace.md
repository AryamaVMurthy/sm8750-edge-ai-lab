# LiteRT Matrix Status

Date: 2026-03-15
Device target: Qualcomm SM8750P QIDK
Primary workspace: `/home/aryamavmurthy/work/VLM_App`
Device connection:
- live `adb` transport is present now:
  - `b360f38e device 3-1 product:sun model:Sun_for_arm64 device:sun`
- the earlier USB disconnect / re-enumeration failure is now historical:
  - kernel logs previously showed `usb 3-1: USB disconnect, device number 9`
  - followed by repeated descriptor/address failures with `error -71`
  - the board has since re-enumerated and current transport is healthy

## What Is Fully Done

- Fresh Android LiteRT-LM runtime built and pushed:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/device_bin/litert_lm_advanced_main`
  - `/data/local/tmp/litert_matrix_20260314/bin/litert_lm_advanced_main`
- Clean runtime bundle staged and pushed:
  - host: `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/device_runtime_bundle`
  - device: `/data/local/tmp/litert_matrix_20260314/runtime_clean`
- Latest QNN 2.4x stack actually used in-device for the new Gemma validation:
  - local QAIRT bundle: `2.43.0`
  - device runtime bundle: `/data/local/tmp/litert_matrix_20260314/runtime_clean/dispatch_libs`
- Repo-grounded documentation retrieval is working:
  - DeepWiki indexed `google-ai-edge/LiteRT`
  - DeepWiki indexed `google-ai-edge/LiteRT-LM`
  - Context7 resolved LiteRT docs
- Current public Gemma3-1B generic artifact is verified byte-for-byte against the
  latest Hugging Face LFS object:
  - local file:
    - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/src_models/gemma3-1b-it-int4.litertlm`
  - local sha256:
    - `1325ae366d31950f137c9c357b9fa89448b176d76998180c08ceaca78bba98be`
  - upstream LFS sha256 for `gemma3-1b-it-int4.litertlm`:
    - `1325ae366d31950f137c9c357b9fa89448b176d76998180c08ceaca78bba98be`
- Verified benchmark or functional passes already collected for:
  - `FastVLM-0.5B` on CPU and NPU
  - `Gemma3-1B-IT` on CPU benchmark and NPU hybrid
  - `embeddinggemma-300m` retrieval on CPU and GPU

## Backend Matrix

| Model | CPU | GPU | NPU | Status |
| --- | --- | --- | --- | --- |
| `embeddinggemma-300m` retrieval | PASS | PASS | FAIL | CPU/GPU retrieval runs are valid. NPU generic/q8 paths still fail. |
| `Gemma3-1B-IT` | PASS* | FAIL | PASS* | CPU executes and passes simple control prompts, but it is not yet a clean semantic pass lane: `Reply exactly with OK` passes while `Reply with exactly one character: 4` returns blank and `2+2` returns `6`. GPU decode logits are NaN. NPU now has a verified hybrid pass: main transformer on Qualcomm NPU, `TF_LITE_AUX` on CPU/XNNPACK, `TF_LITE_EMBEDDER` on CPU/XNNPACK, and prompt embedding lookup manager explicitly disabled. |
| `FastVLM-0.5B` | PASS | FAIL | PASS | CPU and NPU are valid. Pure GPU LLM decode logits are NaN. |
| `gemma-3-270m-it` | PASS | BLOCKED | PASS* | CPU is verified on-device with the generic Q8 bundle. NPU now has a verified hybrid pass on `SM8750`: main `TF_LITE_PREFILL_DECODE` transformer on Qualcomm NPU, `TF_LITE_AUX` on CPU/XNNPACK, `TF_LITE_EMBEDDER` on CPU/XNNPACK, and prompt embedding lookup manager explicitly disabled. |

## Verified Pass Lanes

### FastVLM-0.5B

- CPU pass:
  - log: `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/fastvlm_cpu_timed_fresh.log`
  - output: `A man sits on a bench, his hand to his mouth, lost in thought.`
  - peak private footprint: `1585.83 MB`
  - max resident / physical footprint: `1623.89 MB`
  - host wall time: `4.65 s`
- NPU pass:
  - log: `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/fastvlm_npu_functional.log`
  - fresh connected-device recheck:
    - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/fastvlm_npu_recheck_20260315.log`
  - output: `A man sits alone on a bench, in thought, with a bare tree and a clear blue sky in the background.`
  - prefill latency: `269481 us`
  - prefill TPS: `1424.96`
  - decode latency: `278135 us`
  - decode TPS: `93.48`

### Gemma3-1B-IT

- CPU pass:
  - log: `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_cpu_benchmark_fresh.log`
  - executor init: `1687.94 ms`
  - TTFT: `0.26 s`
  - prefill: `244.557343 ms` for 64 tokens
  - prefill throughput: `261.70 tok/s`
  - decode: `619.093437 ms` for 32 tokens
  - decode throughput: `51.69 tok/s`
  - peak private footprint: `1840.7 MB`
  - max resident / physical footprint: `1884.88 MB`
  - caveat:
    - the current public generic bundle is already what is staged locally; this is not a stale-file problem
    - fresh connected-device control prompt pass:
      - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_cpu_expected_digit4_recheck_20260315.log`
      - output: `4`
    - control prompt pass:
      - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_cpu_expected_ok_20260315.log`
      - output: `OK.`
    - control prompt failure:
      - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_cpu_generic_probe_reply4.log`
      - output: blank response for `Reply with exactly one character: 4`
    - arithmetic failure:
      - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_cpu_expected4_20260315.log`
      - output: `6`
    - conclusion:
      - CPU is benchmark-valid and not obviously corrupted, but it is not yet a trustworthy semantic qualification lane
- NPU hybrid pass:
  - verification log:
    - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_npu_auxcpu_embeddercpu_promptlookupoff_expected4.log`
  - fresh connected-device recheck:
    - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_npu_expected4_recheck_quoted_20260315.log`
  - supporting functional log:
    - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_npu_auxcpu_embeddercpu_promptlookupoff.log`
  - env gates used:
    - `LITERT_LM_NPU_AUX_BACKEND=cpu`
    - `LITERT_LM_NPU_EMBEDDER_BACKEND=cpu`
    - `LITERT_LM_DISABLE_PROMPT_EMBEDDING_LOOKUP_MANAGER=1`
  - output:
    - `2+2 -> 4`
  - prefill latency: `20844 us`
  - prefill throughput: `6140.86 tok/s`
  - decode latency: `25943 us` for `2` tokens
  - decode throughput: `77.09 tok/s`
  - note:
    - this is a verified working Gemma `3 1B IT` path on `SM8750P` with `QNN 2.43.0`, but it is a hybrid lane rather than a pure all-NPU lane.
    - after reconnect, the lane still passes when `ADSP_LIBRARY_PATH` is exported as a quoted semicolon-separated value that includes `/data/local/tmp/vlm_phase1/hexagon-v79`

### EmbeddingGemma Retrieval

- CPU pass:
  - log: `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/embedding_retrieval_cpu_fresh.log`
  - embed: `412.958541 ms`
  - search: `8.575625 ms`
  - total: `854.327343 ms`
  - host wall time: `0.99 s`
- GPU pass:
  - log: `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/embedding_retrieval_gpu_fresh.log`
  - embed: `141.445104 ms`
  - search: `3.697448 ms`
  - total: `2540.583749 ms`
  - host wall time: `2.72 s`

## Verified Failures

### Gemma3-1B-IT GPU

- fresh diagnostic:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_gpu_cpu_sampler_logits.log`
- result:
  - decode logits are all `nan`
  - output collapses to repeated `<pad>`
- stronger retest:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_gpu_cpu_sampler_logits_f32.log`
- result:
  - even with `--force_f32=true --conv_type=float`
  - `allow_src_quantized_fc_conv_ops=false`
  - decode logits are still all `nan`
- conclusion:
  - this is not just a sampler problem
  - this is not fixed by forcing the float conv/dequantized path
  - the OpenCL GPU LLM decode path is numerically invalid for this model on the current runtime/device combination
- explicit OpenCL-only isolation:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_gpu_opencl_runtime_dir_20260315.log`
- result:
  - LiteRT runtime-library-dir forcing worked and registered `GPU OpenCL` directly instead of the generic GPU accelerator
  - this path never reached decode; it stopped during repeated delegated subgraph initialization
  - the board later dropped from `adb`, consistent with the OpenCL-isolated path being able to destabilize the device during heavy graph bring-up
- WebGPU diagnostic:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_gpu_webgpu_20260315_b.log`
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_gpu_webgpu_logcat_20260315_b.log`
- result:
  - LiteRT registered `GPU WebGPU`
  - the selected adapter is `Adreno (TM) 830`, backend `Vulkan`
  - Gemma 1B WebGPU progressed through delegated subgraph initialization without an immediate app-level decode failure
  - device logs show extreme global memory pressure during this run:
    - `lowmemorykiller` reported `critical` and `super critical` pressure
    - thrashing rose above `3000%`
    - repeated `No processes to kill with adj score >= 0`
- conclusion:
  - Gemma 1B GPU is currently blocked by two separate failure modes on this SM8750P target:
    - OpenCL path: numerically invalid decode when it reaches execution, and board instability on the isolated heavy-init path
    - WebGPU path: device-wide memory-thrashing during graph initialization, even with `max_num_tokens=128`

### FastVLM-0.5B GPU

- fresh diagnostic:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/fastvlm_gpu_cpu_sampler_logits.log`
- result:
  - decode logits are all `nan`
  - output collapses to repeated `!`
- conclusion:
  - the pure GPU language-model decode path is producing invalid logits
  - the earlier `!` output is a symptom of NaN logits, not just bad token postprocessing

### Gemma3-1B-IT NPU Historical Failures

- original public package failure:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_npu_functional.log`
- reduced AUX / hostcompiled AUX attempts still failed:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_npu_auxmaskrope.log`
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_npu_auxmaskrope_envfix.log`
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_npu_auxmaskrope_hostcompiled.log`
- generic Gemma on-device NPU compile still failed:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_generic_on_npu_clean.log`
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_generic_on_npu_signedpd.log`
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_generic_on_npu_signedpd_noplatform.log`
- superseded-by:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_npu_auxcpu_embeddercpu_promptlookupoff_expected4.log`
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_npu_expected4_recheck_quoted_20260315.log`
- reconnect-era env-shape failure:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_npu_expected4_recheck_20260315.log`
- result:
  - the first post-reconnect retry failed with `failed to call device create, 14001`
  - root cause was the device-shell env shape, not the model
  - the recovered run uses a quoted semicolon-separated `ADSP_LIBRARY_PATH`

### New QNN 2.34 Runtime Experiment

- alternate runtime bundle prepared:
  - host: `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/runtime_qnn_2_34/dispatch_libs`
  - device: `/data/local/tmp/litert_matrix_20260314/runtime_qnn_2_34/dispatch_libs`
- source AARs downloaded in this session:
  - `qnn-runtime-2.34.0.aar`
  - `qnn-litert-delegate-2.34.0.aar`
- retest log:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_npu_qnn234_original.log`
- result:
  - current LiteRT dispatch rejects the `2.34.0` QNN runtime before model init
  - hard error:
    - `Qnn System library version 1.4.0 is mismatched. The minimum supported version is 1.7.0.`
- conclusion:
  - swapping in older Qualcomm runtime libs alone is not sufficient
  - if the precompiled Gemma artifact truly expects the older Qualcomm stack, it would also need a matching older LiteRT/dispatch build

### EmbeddingGemma Retrieval NPU

- generic mixed-precision NPU failure:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/embedding_retrieval_npu_mixed.log`
- q8 NPU failure:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/embedding_retrieval_npu_q8.log`
- q8 retry with clean bundle:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/embedding_retrieval_npu_q8_retry_clean.log`
- host-side Qualcomm compile failure:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/embedding_apply_host.log`
- important artifact fact:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/src_models/embeddinggemma-300M_seq512_mixed-precision.qualcomm.sm8750.tflite` is `0` bytes
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/results/embedding_compile_sm8750/embeddinggemma-300M_seq512_mixed-precision.qualcomm.sm8750.compiled.tflite` is `0` bytes
- conclusion:
  - there is no usable local SM8750 precompiled embedding artifact in this workspace
  - the current `seq512` SM8750 file in `src_models/` is still `0` bytes because the
    repo is gated and the provided HF token is not authorized to fetch the real artifact

### Small SLM `gemma-3-270m-it`

- CPU is verified on-device on the generic Q8 bundle:
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma270_cpu_expected_ok_20260315.log`
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma270_cpu_expected_ok_refresh_20260315.log`
  - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma270_cpu_general_capital_japan_20260315.log`
- the LiteRT community generic and Qualcomm-specific bundles are still gated:
  - metadata is visible
  - actual file download is still rejected with `403 GatedRepo` for the provided HF token
- this is no longer a hard blocker for bring-up:
  - the existing local generic Gemma 270 `.litertlm` was unpacked
  - its `TF_LITE_PREFILL_DECODE` transformer was statically quantized to `wi8/ai16`
  - the statically quantized transformer was host-compiled for Qualcomm `SM8750`
  - a new hostcompiled `.litertlm` was rebuilt successfully from:
    - original metadata: `/tmp/gemma270_dump_source/LlmMetadataProto.pbtext`
    - original tokenizer: `/tmp/gemma270_dump_source/Section1_SP_Tokenizer.spiece`
    - compiled transformer:
      `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/gemma270_hostcompile_20260315/gemma270_prefill_decode_static_wi8_ai16.qualcomm.sm8750.tflite`
    - packaged bundle:
      `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/gemma270_npu_package_20260315/gemma3-270m-it_q8_ekv1280_staticwi8ai16_sm8750_hostcompiled.litertlm`
- local verification evidence for the new NPU artifact:
  - static quantization succeeded with `3992` calibration-stat entries:
    - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/gemma270_static_quant_20260315/quantize.log`
  - Qualcomm host compile succeeded and serialized a model of size `558999616` bytes:
    - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/gemma270_hostcompile_20260315/apply_plugin.log`
  - the compiled `.tflite` still exposes the expected `prefill_256` and `decode` signatures
- NPU is now verified on the connected `SM8750` device in the following hybrid lane:
  - main `TF_LITE_PREFILL_DECODE` transformer on Qualcomm NPU
  - `TF_LITE_AUX` on CPU/XNNPACK
  - `TF_LITE_EMBEDDER` on CPU/XNNPACK
  - `LITERT_LM_DISABLE_PROMPT_EMBEDDING_LOOKUP_MANAGER=1`
- decisive on-device logs:
  - dispatch restored on the rebuilt runner and warmup progressed past the old stub-op failure:
    - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma270_official_qualcomm_npu_auxcpu_hostcache_rebuilt_runner_dumpplan_20260315.log`
  - Tiny Gemma 270 host KV cache update fix applied for `kv_cache_{k,v}_17`:
    - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma270_official_qualcomm_npu_auxcpu_hostcache_after_kv17_patch_20260315.log`
  - strict hybrid NPU control pass with exit `0`:
    - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma270_official_qualcomm_npu_auxcpu_embeddercpu_promptlookupoff_expected_OK_20260315.log`
  - hybrid NPU factual sanity pass:
    - `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma270_official_qualcomm_npu_auxcpu_embeddercpu_promptlookupoff_capital_japan_20260315.log`
- fresh benchmark snippets from the strict hybrid NPU control pass:
  - total prefill latency: `20334 us`
  - total decode latency: `31530 us`
  - prefill embedder / rope / mask / LLM / cache-update latency: `1101 / 565 / 2201 / 15626 / 805 us`
  - decode embedder / rope / mask / LLM / cache-update / sampling latency: `80 / 51 / 2384 / 26573 / 531 / 1889 us`
- fresh model outputs:
  - strict control prompt `Reply exactly with OK` -> `OK`
  - factual prompt `What is the capital of Japan? Answer with one word.` -> `Tokyo`
- root-cause progression that led to the pass:
  - old failure: unresolved stub-op during warmup prefill
  - after rebuilt runner: host KV cache update type mismatch on `kv_cache_v_17`
  - after cache-utils patch: prompt embedding lookup manager tried to initialize `decode_embedder` and rejected non-float32 output
  - final passing lane: aux CPU + embedder CPU + prompt lookup manager disabled

## Root Cause Summary

### GPU

Both failing pure-GPU model families now have direct evidence of NaN logits on decode:

- Gemma: `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/gemma1b_gpu_cpu_sampler_logits.log`
- FastVLM: `/home/aryamavmurthy/work/VLM_App/benchmarks/litert_matrix_20260314/logs/fastvlm_gpu_cpu_sampler_logits.log`

This means the remaining GPU issue is in the OpenCL-backed LLM decode path itself, not merely in token sampling, prompt formatting, or output printing.

### NPU

There are two independent NPU blockers:

1. Current LiteRT/QNN stack rejects older Qualcomm runtime AARs on API version:
   - minimum QNN System API required by current build is `1.7.0`
   - public `qnn-runtime:2.34.0` AAR exposes `1.4.0`

2. Current local/public model artifacts still fail on the present stack:
   - pure Gemma NPU precompiled paths fail on AUX/context issues
   - Embedding NPU paths fail on unsupported lowering / op validation
   - Small-SLM NPU for `gemma-3-270m-it` is currently blocked by gated artifact access

Gemma `3 1B IT` now also has one verified hybrid NPU success path on the present stack:

- main transformer on Qualcomm NPU
- `TF_LITE_AUX` on CPU/XNNPACK
- `TF_LITE_EMBEDDER` on CPU/XNNPACK
- prompt embedding lookup manager disabled explicitly

## What Is Left

- Continue only on paths that are still technically plausible:
  - recover the physical `adb` transport first; the current host state is blocked by
    USB disconnect / enumeration failures and no more on-device evidence can be trusted
    until the device reappears
  - re-qualify Gemma CPU with better backend-health prompts now that the generic bundle
    has been proven upstream-exact
  - turn the new Gemma NPU hybrid functional pass into a fuller benchmark/profiling bundle
  - either obtain gated access to `litert-community/gemma-3-270m-it` and
    `litert-community/embeddinggemma-300m`, or build an alternate small-SLM path from
    `google/gemma-3-270m-it`
    - if taking the alternate build path, first install the missing conversion stack
      (`ai_edge_torch`, `torch`, `sentencepiece`, `mediapipe`)
  - obtain a real SM8750 precompiled embedding artifact or prove a host-compiled q8
    fallback can run
  - root-cause or replace the pure GPU LLM decode path, which still emits NaN logits
- Produce final organized HTML/markdown summary once the remaining active experiments are exhausted

## Most Important Honest Conclusion

On this SM8750P device, with the current local LiteRT/LiteRT-LM source tree and the artifacts available in this workspace, there is still no verified model from the requested set that passes on all three pure backends `CPU + GPU + NPU`.

The strongest verified pass set right now is:

- `FastVLM-0.5B`: CPU, NPU
- `Gemma3-1B-IT`: CPU benchmark lane, NPU hybrid lane
- `embeddinggemma-300m` retrieval: CPU, GPU
- `gemma-3-270m-it`: blocked by missing artifact
