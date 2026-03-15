# Model Bootstrap And Camera Orientation Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add an explicit `Load Models` startup flow with real progress reporting for both models and fix the upside-down camera preview/capture path.

**Architecture:** Keep the existing activity, screen, and view model structure. Add a small shared provisioning progress model, aggregate progress in a pure tracker, and route real download callbacks from the model managers into the startup UI.

**Tech Stack:** Kotlin, Android ViewModel, Jetpack Compose, CameraX, OkHttp, JUnit4, Truth

---

### Task 1: Add failing tests for the new bootstrap behavior

**Files:**
- Create: `android-app/app/src/test/java/com/qidk/fastvlm/core/bootstrap/ModelLoadProgressTrackerTest.kt`
- Create: `android-app/app/src/test/java/com/qidk/fastvlm/core/camera/CameraOrientationProfileTest.kt`

**Step 1: Write the failing tests**

- Cover aggregate progress across FastVLM and Whisper.
- Cover cached-artifact behavior so a ready model contributes its full byte size.
- Cover post-download loading phases so no fake progress is introduced.
- Cover the default camera orientation profile.

**Step 2: Run test to verify it fails**

Run: `cd android-app && ./gradlew --no-daemon :app:testDebugUnitTest --tests com.qidk.fastvlm.core.bootstrap.ModelLoadProgressTrackerTest --tests com.qidk.fastvlm.core.camera.CameraOrientationProfileTest`

Expected: FAIL because the new tracker/profile classes do not exist yet.

### Task 2: Add provisioning progress primitives and orientation profile

**Files:**
- Create: `android-app/app/src/main/java/com/qidk/fastvlm/core/bootstrap/ModelLoadProgressTracker.kt`
- Create: `android-app/app/src/main/java/com/qidk/fastvlm/core/model/ProvisioningProgress.kt`
- Create: `android-app/app/src/main/java/com/qidk/fastvlm/core/camera/CameraOrientationProfile.kt`

**Step 1: Write minimal implementation**

- Add shared provisioning target/phase/progress models.
- Add an aggregate tracker that computes truthful byte progress across both models.
- Add one shared default orientation profile used by preview and preprocessing.

**Step 2: Run tests to verify they pass**

Run: `cd android-app && ./gradlew --no-daemon :app:testDebugUnitTest --tests com.qidk.fastvlm.core.bootstrap.ModelLoadProgressTrackerTest --tests com.qidk.fastvlm.core.camera.CameraOrientationProfileTest`

Expected: PASS

### Task 3: Wire real bootstrap progress into runtime initialization

**Files:**
- Modify: `android-app/app/src/main/java/com/qidk/fastvlm/core/model/ModelManager.kt`
- Modify: `android-app/app/src/main/java/com/qidk/fastvlm/core/speech/WhisperModelManager.kt`
- Modify: `android-app/app/src/main/java/com/qidk/fastvlm/core/bridge/FastVlmNativeBridge.kt`
- Modify: `android-app/app/src/main/java/com/qidk/fastvlm/core/orchestrator/VqaOrchestrator.kt`
- Modify: `android-app/app/src/main/java/com/qidk/fastvlm/core/speech/WhisperSttEngine.kt`

**Step 1: Add progress callbacks**

- Emit byte progress from both model downloaders.
- Emit explicit runtime initialization phases from the VLM and Whisper initializers.
- Route the shared orientation profile into preview preprocessing.

**Step 2: Run focused unit tests**

Run: `cd android-app && ./gradlew --no-daemon :app:testDebugUnitTest --tests com.qidk.fastvlm.core.bootstrap.ModelLoadProgressTrackerTest --tests com.qidk.fastvlm.core.camera.CameraOrientationProfileTest`

Expected: PASS

### Task 4: Add the startup CTA and progress UI

**Files:**
- Modify: `android-app/app/src/main/java/com/qidk/fastvlm/ui/AppUiState.kt`
- Modify: `android-app/app/src/main/java/com/qidk/fastvlm/ui/MainViewModel.kt`
- Modify: `android-app/app/src/main/java/com/qidk/fastvlm/ui/MainScreen.kt`

**Step 1: Write the minimal UI/state changes**

- Stop automatic model bootstrap on launch.
- Add `loadModels()` to the view model.
- Show a visible `Load Models` button until both models are ready.
- Show aggregate progress plus explicit loading text.
- Keep hold-to-speak disabled until bootstrap is complete.

**Step 2: Run tests and assemble**

Run: `cd android-app && ./gradlew --no-daemon :app:testDebugUnitTest :app:assembleDebug`

Expected: PASS / BUILD SUCCESSFUL

### Task 5: Install and verify on device

**Files:**
- No source changes

**Step 1: Install**

Run: `cd android-app && ./gradlew --no-daemon :app:installDebug`

**Step 2: Verify**

- Confirm device is connected with `adb devices -l`.
- Launch app.
- Confirm camera preview is no longer upside down.
- Confirm `Load Models` button is visible on first entry.
- Confirm progress updates while the models provision and load.
