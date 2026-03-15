# STT CPU and NPU Design

**Date:** 2026-03-15

## Goal

Add a fully explicit speech-to-text stack for the SM8750 device with two qualified lanes:

- `CPU`: existing `whisper.cpp`-based Whisper path
- `NPU`: TensorFlow Lite / LiteRT Whisper path using Qualcomm QNN delegate

The system must not use silent fallback. Backend selection, provisioning, failure, and benchmark reporting must all be explicit and user-visible.

## Current State

- The app already has a working `whisper.cpp` speech engine for CPU in:
  - `android-app/app/src/main/java/com/qidk/fastvlm/core/speech/WhisperSttEngine.kt`
  - `android-app/app/src/main/assets/whisper_stt.json`
  - `android-app/app/src/androidTest/java/com/qidk/fastvlm/speech/WhisperSttInstrumentedTest.kt`
- The current LiteRT-LM audio executor is not a direct STT path for Qualcomm NPU. It is oriented around audio embeddings for multimodal LLM input, and its local backend gate only accepts CPU/GPU.
- Public current STT artifacts and runtime direction exist for Android:
  - Qualcomm AI Hub Whisper Tiny / Base for Snapdragon 8 Elite class devices
  - `argmaxinc/whisperkit-litert` TFLite component models
  - `WhisperKitAndroid` sample app using `qnn-runtime` and `qnn-litert-delegate`

## Recommended Approach

Use a dual-backend STT architecture:

1. Keep `whisper.cpp` as the dedicated `CPU` backend.
2. Add a separate dedicated `TFLite/QNN` backend for `NPU`.
3. Put both behind one app-level STT interface with strict backend selection.
4. Reuse existing PCM capture, WAV fixture handling, and provisioning progress UI.
5. Verify both lanes with the same fixture-based and microphone-based tests.

This is the fastest path to an end-to-end result because the CPU lane already exists and the NPU lane can be qualified independently without destabilizing the current path.

## Architecture

### Backend Model

Introduce an explicit STT backend enum, for example:

- `WHISPER_CPP_CPU`
- `WHISPER_TFLITE_CPU`
- `WHISPER_TFLITE_NPU`

Only configured backends may run. If a backend cannot initialize, fail with a precise error that includes the selected backend and remediation. Do not silently reroute NPU requests to CPU.

### Engine Interface

Split the current single `WhisperSttEngine` implementation into a small interface plus concrete engines:

- `SttEngine`
- `WhisperCppSttEngine`
- `WhisperTfliteSttEngine`

The interface should cover:

- `ensureInitialized`
- `warmup`
- `transcribe`
- `release`
- backend and benchmark metadata access

### Provisioning

Provisioning becomes backend-specific:

- `whisper.cpp` config stays `.bin`
- TFLite/QNN config points at a model bundle directory with:
  - `MelSpectrogram.tflite`
  - `AudioEncoder.tflite`
  - `TextDecoder.tflite`
  - tokenizer / config metadata required by the chosen runtime

Checksums and expected files must be validated up front. Missing or malformed bundles must fail before runtime init.

### Execution

CPU:

- Continue using the existing `whisper.cpp` JNI path.

NPU:

- Use a dedicated TFLite/LiteRT-based runtime path configured with the Qualcomm QNN LiteRT delegate.
- Backend selection must be explicit in logs and benchmark output.
- Initial qualification target is batch transcription from WAV fixtures.
- After batch qualification, enable microphone transcription with the same engine.

## Data Flow

1. Audio capture or WAV input provides 16 kHz mono PCM.
2. STT backend receives normalized float samples.
3. Selected engine performs mel frontend + encoder + decoder path.
4. Transcript returns as normalized text.
5. Benchmark data is recorded:
   - model init time
   - warmup time
   - transcription latency
   - audio duration
   - backend used
   - model artifact used

## Error Handling

The app must fail fast and visibly for:

- unsupported backend selection
- missing delegate/runtime libraries
- missing model bundle files
- checksum mismatch
- runtime initialization failure
- empty transcript from a nominally successful run

All failures should include remediation text. No implicit fallback to CPU is allowed if NPU fails.

## Testing and Verification

### CPU

- Keep the existing instrumented WAV transcription test.
- Add explicit backend assertions so the run proves it used `whisper.cpp`.

### NPU

- Add an instrumented WAV transcription test for the TFLite/QNN backend.
- Add a benchmark/report output file under `benchmarks/` with latency and transcript.
- Verify the connected device path with `adb` and raw logs.

### End-to-End

For both backends:

- model provisioning
- initialization
- warmup
- WAV transcription
- microphone transcription

## Success Criteria

The feature is complete only when:

- CPU STT works on device end to end
- NPU STT works on device end to end
- neither lane uses silent fallback
- both lanes have organized logs and benchmark output
- the final report clearly states what backend was used, what model bundle was used, and the measured timings
