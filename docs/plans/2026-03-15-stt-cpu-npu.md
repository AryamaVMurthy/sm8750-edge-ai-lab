# STT CPU and NPU Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add explicit, end-to-end speech-to-text support on the SM8750 device for `CPU` and `NPU`, verify both lanes on device, and publish organized benchmark artifacts.

**Architecture:** Keep the existing `whisper.cpp` engine as the dedicated CPU implementation and add a second explicit TFLite/QNN implementation for NPU. Route both through a shared backend-selected STT interface with fail-fast provisioning and organized benchmark reporting.

**Tech Stack:** Android Kotlin, existing `whisper.cpp` JNI bridge, TensorFlow Lite / LiteRT, Qualcomm QNN LiteRT delegate, Android instrumentation tests, `adb`.

---

### Task 1: Add backend configuration tests

**Files:**
- Create: `android-app/app/src/test/java/com/qidk/fastvlm/core/speech/SttBackendConfigTest.kt`
- Modify: `android-app/app/src/main/java/com/qidk/fastvlm/core/speech/WhisperModelConfig.kt`

**Step 1: Write the failing test**

Add tests that require:

- explicit backend enum parsing
- `.bin` artifacts only for `whisper.cpp`
- `.tflite` bundle directory config only for TFLite/QNN
- rejection of missing backend metadata

**Step 2: Run test to verify it fails**

Run:

```bash
./gradlew :android-app:app:testDebugUnitTest --tests com.qidk.fastvlm.core.speech.SttBackendConfigTest
```

Expected: FAIL because backend-aware config validation does not exist yet.

**Step 3: Write minimal implementation**

Add backend-aware STT config types and validation without changing runtime behavior yet.

**Step 4: Run test to verify it passes**

Run the same test command and confirm it passes.

**Step 5: Commit**

```bash
git add android-app/app/src/main/java/com/qidk/fastvlm/core/speech/WhisperModelConfig.kt android-app/app/src/test/java/com/qidk/fastvlm/core/speech/SttBackendConfigTest.kt
git commit -m "feat: add explicit stt backend config"
```

### Task 2: Extract a shared STT engine interface

**Files:**
- Create: `android-app/app/src/main/java/com/qidk/fastvlm/core/speech/SttEngine.kt`
- Modify: `android-app/app/src/main/java/com/qidk/fastvlm/core/speech/WhisperSttEngine.kt`
- Create: `android-app/app/src/test/java/com/qidk/fastvlm/core/speech/WhisperCppSttEngineTest.kt`

**Step 1: Write the failing test**

Add tests that require the current whisper.cpp engine to conform to a common interface and preserve its current normalization behavior.

**Step 2: Run test to verify it fails**

Run:

```bash
./gradlew :android-app:app:testDebugUnitTest --tests com.qidk.fastvlm.core.speech.WhisperCppSttEngineTest
```

Expected: FAIL because the shared interface and backend metadata are missing.

**Step 3: Write minimal implementation**

Extract a `SttEngine` interface and adapt the current engine into `WhisperCppSttEngine`.

**Step 4: Run test to verify it passes**

Run the same test command and confirm it passes.

**Step 5: Commit**

```bash
git add android-app/app/src/main/java/com/qidk/fastvlm/core/speech/SttEngine.kt android-app/app/src/main/java/com/qidk/fastvlm/core/speech/WhisperSttEngine.kt android-app/app/src/test/java/com/qidk/fastvlm/core/speech/WhisperCppSttEngineTest.kt
git commit -m "refactor: extract shared stt engine interface"
```

### Task 3: Add TFLite/QNN provisioning validation

**Files:**
- Create: `android-app/app/src/main/java/com/qidk/fastvlm/core/speech/TfliteWhisperModelManager.kt`
- Create: `android-app/app/src/test/java/com/qidk/fastvlm/core/speech/TfliteWhisperModelManagerTest.kt`

**Step 1: Write the failing test**

Add tests that require:

- required TFLite bundle files are present
- checksum and size validation is explicit
- missing files fail with actionable remediation

**Step 2: Run test to verify it fails**

Run:

```bash
./gradlew :android-app:app:testDebugUnitTest --tests com.qidk.fastvlm.core.speech.TfliteWhisperModelManagerTest
```

Expected: FAIL because the TFLite bundle manager does not exist yet.

**Step 3: Write minimal implementation**

Create a TFLite bundle manager that stages and validates the NPU bundle without fallback.

**Step 4: Run test to verify it passes**

Run the same test command and confirm it passes.

**Step 5: Commit**

```bash
git add android-app/app/src/main/java/com/qidk/fastvlm/core/speech/TfliteWhisperModelManager.kt android-app/app/src/test/java/com/qidk/fastvlm/core/speech/TfliteWhisperModelManagerTest.kt
git commit -m "feat: add tflite whisper bundle provisioning"
```

### Task 4: Add the TFLite/QNN STT engine

**Files:**
- Create: `android-app/app/src/main/java/com/qidk/fastvlm/core/speech/TfliteWhisperSttEngine.kt`
- Modify: `android-app/app/build.gradle.kts`
- Create: `android-app/app/src/test/java/com/qidk/fastvlm/core/speech/TfliteWhisperSttEngineConfigTest.kt`

**Step 1: Write the failing test**

Add tests that require:

- explicit NPU backend selection
- explicit CPU-via-TFLite selection
- failure if QNN runtime prerequisites are missing

**Step 2: Run test to verify it fails**

Run:

```bash
./gradlew :android-app:app:testDebugUnitTest --tests com.qidk.fastvlm.core.speech.TfliteWhisperSttEngineConfigTest
```

Expected: FAIL because the engine and dependency wiring do not exist yet.

**Step 3: Write minimal implementation**

Add the TFLite/QNN engine and required Gradle dependencies.

**Step 4: Run test to verify it passes**

Run the same test command and confirm it passes.

**Step 5: Commit**

```bash
git add android-app/app/build.gradle.kts android-app/app/src/main/java/com/qidk/fastvlm/core/speech/TfliteWhisperSttEngine.kt android-app/app/src/test/java/com/qidk/fastvlm/core/speech/TfliteWhisperSttEngineConfigTest.kt
git commit -m "feat: add tflite qnn stt engine"
```

### Task 5: Route the app through explicit backend selection

**Files:**
- Modify: `android-app/app/src/main/java/com/qidk/fastvlm/ui/MainViewModel.kt`
- Modify: `android-app/app/src/main/java/com/qidk/fastvlm/core/speech/WhisperModelManager.kt`
- Create: `android-app/app/src/test/java/com/qidk/fastvlm/ui/MainViewModelSttBackendTest.kt`

**Step 1: Write the failing test**

Add tests that require the app to select the configured STT backend explicitly and reject unsupported configurations.

**Step 2: Run test to verify it fails**

Run:

```bash
./gradlew :android-app:app:testDebugUnitTest --tests com.qidk.fastvlm.ui.MainViewModelSttBackendTest
```

Expected: FAIL because the app still hardcodes the single whisper.cpp engine.

**Step 3: Write minimal implementation**

Introduce backend selection and wire CPU and NPU engines through the shared interface.

**Step 4: Run test to verify it passes**

Run the same test command and confirm it passes.

**Step 5: Commit**

```bash
git add android-app/app/src/main/java/com/qidk/fastvlm/ui/MainViewModel.kt android-app/app/src/main/java/com/qidk/fastvlm/core/speech/WhisperModelManager.kt android-app/app/src/test/java/com/qidk/fastvlm/ui/MainViewModelSttBackendTest.kt
git commit -m "feat: route app stt through explicit backend selection"
```

### Task 6: Add instrumented CPU and NPU transcription tests

**Files:**
- Modify: `android-app/app/src/androidTest/java/com/qidk/fastvlm/speech/WhisperSttInstrumentedTest.kt`
- Create: `android-app/app/src/androidTest/java/com/qidk/fastvlm/speech/TfliteWhisperSttInstrumentedTest.kt`

**Step 1: Write the failing test**

Require:

- CPU WAV transcription still works
- NPU WAV transcription works with the staged model bundle
- logs include backend identity and measured timings

**Step 2: Run test to verify it fails**

Run:

```bash
./gradlew :android-app:app:connectedDebugAndroidTest -Pandroid.testInstrumentationRunnerArguments.class=com.qidk.fastvlm.speech.TfliteWhisperSttInstrumentedTest
```

Expected: FAIL before the NPU path is fully wired and staged.

**Step 3: Write minimal implementation**

Finish on-device wiring, fixture staging, and result logging.

**Step 4: Run test to verify it passes**

Run the CPU and NPU instrumented tests and confirm both pass.

**Step 5: Commit**

```bash
git add android-app/app/src/androidTest/java/com/qidk/fastvlm/speech/WhisperSttInstrumentedTest.kt android-app/app/src/androidTest/java/com/qidk/fastvlm/speech/TfliteWhisperSttInstrumentedTest.kt
git commit -m "test: add on-device cpu and npu stt qualification"
```

### Task 7: Capture organized benchmarks and final report

**Files:**
- Create: `benchmarks/stt_matrix_20260315/...`
- Modify: `docs/reports/` or `docs/plans/` report target as needed

**Step 1: Write the failing check**

Define the exact artifacts that must exist:

- CPU transcript log
- NPU transcript log
- timing summary
- backend identity summary

**Step 2: Run check to verify it fails**

Run a simple existence check before generating artifacts.

**Step 3: Write minimal implementation**

Add benchmark capture commands and a final markdown report.

**Step 4: Run check to verify it passes**

Confirm all expected logs and reports exist and are populated.

**Step 5: Commit**

```bash
git add benchmarks/stt_matrix_20260315 docs/reports
git commit -m "docs: add cpu and npu stt benchmark results"
```

Plan complete and saved to `docs/plans/2026-03-15-stt-cpu-npu.md`. Two execution options:

**1. Subagent-Driven (this session)** - I dispatch fresh subagent per task, review between tasks, fast iteration

**2. Parallel Session (separate)** - Open new session with executing-plans, batch execution with checkpoints

**Which approach?**
