# Model Bootstrap And Camera Orientation Design

**Date:** 2026-03-14

## Goal

Make first-run model provisioning explicit and user-driven with a `Load Models` action, surface truthful progress while FastVLM and Whisper are being downloaded and loaded, and remove the camera upside-down behavior by eliminating mismatched rotation compensation.

## Selected Approach

Use a single startup bootstrap flow in the existing `MainViewModel` and keep the camera preview active while the models are not ready. The user taps one `Load Models` button, the app provisions FastVLM and Whisper sequentially, and the UI shows aggregate progress from the real download byte counts plus explicit loading/warmup phases after downloads finish.

For orientation, move preview rotation and preprocessing rotation into one shared profile and set both to zero for the default device path. The current implementation compensates twice with hard-coded `180` degree rotations, which matches the upside-down symptom reported from the device.

## Data Flow

1. `MainScreen` shows a bootstrap card while models are not ready.
2. `MainViewModel.loadModels()` invokes VLM init, Whisper init, Whisper warmup, and TTS init in order.
3. `ModelManager` and `WhisperModelManager` emit byte-based provisioning updates.
4. `ModelLoadProgressTracker` aggregates those updates into a single overall progress snapshot for the UI.
5. When bootstrap completes, the hold-to-speak path becomes enabled.

## Error Handling

- Keep fail-fast behavior for bad checksums, missing storage, network failure, or runtime init failure.
- Keep errors user-visible in the existing error surface.
- Do not fabricate percentage estimates for runtime warmup; after downloads finish, keep the bar truthful and pair it with explicit loading text.

## Testing

- Add unit tests for aggregate model progress behavior, including cached-artifact and post-download loading phases.
- Add a unit test for the default camera orientation profile so preview and preprocessing compensation stay aligned.
