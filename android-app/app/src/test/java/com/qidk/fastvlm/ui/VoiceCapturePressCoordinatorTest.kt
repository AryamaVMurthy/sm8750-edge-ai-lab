package com.qidk.fastvlm.ui

import com.google.common.truth.Truth.assertThat
import org.junit.Test

class VoiceCapturePressCoordinatorTest {

  @Test
  fun releaseBeforeRecorderStarts_isDeferredUntilStartCompletes() {
    val coordinator = VoiceCapturePressCoordinator()

    coordinator.onStartRequested()
    val deferred = coordinator.onReleaseRequestedWhileRecorderInactive()

    assertThat(deferred).isTrue()
    assertThat(coordinator.onRecorderStarted()).isTrue()
    assertThat(coordinator.onRecorderStarted()).isFalse()
  }

  @Test
  fun releaseWithoutPendingStart_isNotDeferred() {
    val coordinator = VoiceCapturePressCoordinator()

    val deferred = coordinator.onReleaseRequestedWhileRecorderInactive()

    assertThat(deferred).isFalse()
  }

  @Test
  fun resetClearsPendingDeferredRelease() {
    val coordinator = VoiceCapturePressCoordinator()

    coordinator.onStartRequested()
    coordinator.onReleaseRequestedWhileRecorderInactive()
    coordinator.reset()

    assertThat(coordinator.onRecorderStarted()).isFalse()
  }
}
