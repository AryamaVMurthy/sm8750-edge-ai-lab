# SM8750 Verified Runbook

This runbook records the concrete entry points for the `CPU` and `NPU` paths that were actually verified on `2026-03-15`.

## Preconditions

- Android 15 device connected over `adb`
- Qualcomm QIDK `SM8750`
- Android NDK available for LiteRT-LM Android builds
- Qualcomm QAIRT / QNN `2.4x` installed locally

## 1. Whisper STT on Android

Build and install the app:

```bash
cd android-app
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Run the verified WhisperKit STT instrumentation suite:

```bash
cd android-app
./gradlew :app:connectedDebugAndroidTest \
  -Pandroid.testInstrumentationRunnerArguments.class=com.qidk.fastvlm.speech.WhisperKitSttInstrumentedTest
```

Evidence:
- [whisperkit_connected_strict_20260315.xml](../../benchmarks/stt_matrix_20260315/results/whisperkit_connected_strict_20260315.xml)

## 2. FastVLM on Qualcomm NPU

Download the pinned public FastVLM model:

```bash
./scripts/download_pinned_model.sh --model-name FastVLM-0.5B.qualcomm.sm8750.litertlm
```

Build the Android LiteRT-LM runner:

```bash
cd third_party/litert-lm
bazel build --config=android_arm64 \
  //runtime/engine:litert_lm_advanced_main \
  --override_repository="litert=$(cd ../litert && pwd)"
```

Run the verified NPU path:

```bash
cd ../../
./scripts/run_fastvlm_litert_npu_adb.sh \
  --model artifacts/models/FastVLM-0.5B.qualcomm.sm8750.litertlm \
  --image IMAGES/bench.jpg \
  --prompt "Describe this image in one sentence." \
  --benchmark 1
```

Evidence:
- [fastvlm_npu_recheck_20260315.log](../../benchmarks/litert_matrix_20260314/logs/fastvlm_npu_recheck_20260315.log)

## 3. Gemma3-1B-IT on CPU

Build the Android LiteRT-LM runner:

```bash
cd third_party/litert-lm
bazel build --config=android_arm64 \
  //runtime/engine:litert_lm_advanced_main \
  --override_repository="litert=$(cd ../litert && pwd)"
```

Representative CPU probe:

```bash
adb shell '/data/local/tmp/litert_matrix_20260314/bin/litert_lm_advanced_main \
  --backend=cpu \
  --model_path=/data/local/tmp/graphpilot_edge/gemma3-1b-it-int4.litertlm \
  --input_prompt="What is the capital of Japan? Answer briefly." \
  --max_num_tokens=1280'
```

Evidence:
- [gemma1b_cpu_general_capital_japan_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma1b_cpu_general_capital_japan_20260315.log)
- [gemma1b_cpu_expected_digit4_recheck_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma1b_cpu_expected_digit4_recheck_20260315.log)

## 4. Gemma3-1B-IT on Qualcomm NPU Hybrid

Required environment gates:

```bash
export LITERT_LM_NPU_AUX_BACKEND=cpu
export LITERT_LM_NPU_EMBEDDER_BACKEND=cpu
export LITERT_LM_DISABLE_PROMPT_EMBEDDING_LOOKUP_MANAGER=1
```

Representative verified command shape:

```bash
adb shell 'export ADSP_LIBRARY_PATH="/data/local/tmp/vlm_phase1;/data/local/tmp/vlm_phase1/hexagon-v79;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"; \
  export LITERT_LM_NPU_AUX_BACKEND=cpu; \
  export LITERT_LM_NPU_EMBEDDER_BACKEND=cpu; \
  export LITERT_LM_DISABLE_PROMPT_EMBEDDING_LOOKUP_MANAGER=1; \
  /data/local/tmp/litert_matrix_20260314/bin/litert_lm_advanced_main \
    --backend=npu \
    --model_path=/data/local/tmp/graphpilot_edge/Gemma3-1B-IT_q4_ekv1280_sm8750.litertlm \
    --litert_dispatch_lib_dir=/data/local/tmp/litert_matrix_20260314/runtime_clean/dispatch_libs \
    --input_prompt="Reply with exactly one character: 4" \
    --expected_output=4 \
    --max_num_tokens=1280'
```

Evidence:
- [gemma1b_npu_expected4_recheck_quoted_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma1b_npu_expected4_recheck_quoted_20260315.log)

## 5. gemma-3-270m-it on CPU and Qualcomm NPU Hybrid

Representative CPU probe:

```bash
adb shell '/data/local/tmp/litert_matrix_20260314/bin/litert_lm_advanced_main \
  --backend=cpu \
  --model_path=/data/local/tmp/litert_matrix_20260314/models/gemma3-270m-it-q8.litertlm \
  --input_prompt="Reply exactly with OK." \
  --expected_output=OK \
  --max_num_tokens=32'
```

Representative NPU hybrid probe:

```bash
adb shell 'export LITERT_LM_NPU_AUX_BACKEND=cpu; \
  export LITERT_LM_NPU_EMBEDDER_BACKEND=cpu; \
  export LITERT_LM_DISABLE_PROMPT_EMBEDDING_LOOKUP_MANAGER=1; \
  /data/local/tmp/litert_matrix_20260314/bin/litert_lm_advanced_main \
    --backend=npu \
    --model_path=/data/local/tmp/litert_matrix_20260314/models/gemma3-270m-it-q8.qualcomm.sm8750.litertlm \
    --litert_dispatch_lib_dir=/data/local/tmp/litert_matrix_20260314/runtime_clean/dispatch_libs \
    --input_prompt="Reply exactly with OK." \
    --expected_output=OK \
    --max_num_tokens=32'
```

Evidence:
- [gemma270_cpu_expected_ok_refresh_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma270_cpu_expected_ok_refresh_20260315.log)
- [gemma270_official_qualcomm_npu_auxcpu_embeddercpu_promptlookupoff_expected_OK_20260315.log](../../benchmarks/litert_matrix_20260314/logs/gemma270_official_qualcomm_npu_auxcpu_embeddercpu_promptlookupoff_expected_OK_20260315.log)

## 6. EmbeddingGemma Retrieval

This repo includes the verified logs for the CPU and GPU retrieval runs:

- [embedding_retrieval_cpu_fresh.log](../../benchmarks/litert_matrix_20260314/logs/embedding_retrieval_cpu_fresh.log)
- [embedding_retrieval_gpu_fresh.log](../../benchmarks/litert_matrix_20260314/logs/embedding_retrieval_gpu_fresh.log)

The exact harness was experimental and is not promoted to a stable script in this snapshot. The NPU retrieval path is not yet qualified.
