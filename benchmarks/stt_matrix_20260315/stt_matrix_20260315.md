# Whisper STT Matrix for SM8750

Date: 2026-03-15

Device:
- Qualcomm QIDK `SM8750`
- `adb`: `b360f38e`

Model bundles:
- CPU: `whisperkit-litert/openai_whisper-tiny.en`
- NPU: `qualcomm/Whisper_Tiny_En`

Verification commands:
- Unit: `./gradlew :app:testDebugUnitTest --tests com.qidk.fastvlm.core.speech.WhisperKitTranscriptAccumulatorTest --tests com.qidk.fastvlm.core.speech.WhisperKitSttProfileTest`
- Device: `./gradlew :app:connectedDebugAndroidTest -Pandroid.testInstrumentationRunnerArguments.class=com.qidk.fastvlm.speech.WhisperKitSttInstrumentedTest`

## Matrix

| Lane | Status | Transcript | Load ms | Init ms | Transcribe ms | Execution topology | Evidence |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| CPU | PASS | `And so my fella` | 6 | 241 | 353 | WhisperKit internals attempt GPUv2 delegate paths, restore failed GPU plan, and complete on XNNPACK CPU partitions. | `logs/whisperkit_cpu_connected_strict_20260315.log` |
| NPU | PASS | `And so my fella` | 1 | 4354 | 321 | `mel_spectrogram` attempts GPUv2 and restores original plan; encoder and text decoder run on `TfLiteQnnDelegate` / HTP; helper subgraphs run on XNNPACK CPU. | `logs/whisperkit_npu_connected_strict_20260315.log` |

## Critical fixes made

1. Replaced network-dependent model initialization with a strict offline seeded-bundle path.
2. Fixed a native crash caused by double-closing WhisperKit streaming teardown.
3. Fixed transcript contamination by ignoring non-transcript callback events.

## Raw artifacts

- Device suite XML: `results/whisperkit_connected_strict_20260315.xml`
- CPU log: `logs/whisperkit_cpu_connected_strict_20260315.log`
- NPU log: `logs/whisperkit_npu_connected_strict_20260315.log`
- Host-seeded model bundles:
  - `models/openai_whisper-tiny.en`
  - `models/Whisper_Tiny_En`

## Code touched

- `android-app/app/build.gradle.kts`
- `android-app/app/src/main/java/com/qidk/fastvlm/core/speech/WhisperKitSttProfile.kt`
- `android-app/app/src/main/java/com/qidk/fastvlm/core/speech/WhisperKitSttEngine.kt`
- `android-app/app/src/test/java/com/qidk/fastvlm/core/speech/WhisperKitSttProfileTest.kt`
- `android-app/app/src/test/java/com/qidk/fastvlm/core/speech/WhisperKitTranscriptAccumulatorTest.kt`
- `android-app/app/src/androidTest/java/com/qidk/fastvlm/speech/WhisperKitSttInstrumentedTest.kt`

## Notes

- This is a real offline on-device run. The device currently has no usable network route, so the final implementation uses preseeded local bundles under `/data/local/tmp/vlm_phase1/whisperkit_models`.
- The NPU lane is valid for your earlier acceptance criterion: the main STT compute path is on NPU, but the full pipeline is hybrid, not pure-NPU.
- The CPU lane is functionally correct, but WhisperKit still attempts GPU delegate setup internally before restoring to CPU/XNNPACK. That behavior is upstream library behavior, not an app-side hidden fallback added here.
