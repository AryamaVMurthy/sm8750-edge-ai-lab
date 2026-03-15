package com.qidk.fastvlm.ui

import com.google.common.truth.Truth.assertThat
import org.junit.Test

class RequestInteractionGuardTest {
  @Test
  fun hasActiveRequest_staysTrueWhenUiStateDropsRunningButRequestClockIsActive() {
    val uiState = AppUiState(isRunning = false, activeRequestId = null)

    val result =
      RequestInteractionGuard.hasActiveRequest(
        uiState = uiState,
        requestStartMs = 1_234L,
        nativeActiveRequestId = -1L,
      )

    assertThat(result).isTrue()
  }

  @Test
  fun hasActiveRequest_staysTrueWhenNativeRequestIdIsStillTracked() {
    val uiState = AppUiState(isRunning = false, activeRequestId = null)

    val result =
      RequestInteractionGuard.hasActiveRequest(
        uiState = uiState,
        requestStartMs = 0L,
        nativeActiveRequestId = 42L,
      )

    assertThat(result).isTrue()
  }

  @Test
  fun canStartVoiceCapture_requiresIdleReadyState() {
    val readyUiState =
      AppUiState(
        modelsReady = true,
        speechReady = true,
        cameraReady = true,
      )

    assertThat(
      RequestInteractionGuard.canStartVoiceCapture(
        uiState = readyUiState,
        cameraPermissionGranted = true,
        audioPermissionGranted = true,
      ),
    ).isTrue()

    assertThat(
      RequestInteractionGuard.canStartVoiceCapture(
        uiState = readyUiState.copy(isRunning = true),
        cameraPermissionGranted = true,
        audioPermissionGranted = true,
      ),
    ).isFalse()

    assertThat(
      RequestInteractionGuard.canStartVoiceCapture(
        uiState = readyUiState.copy(isSpeaking = true),
        cameraPermissionGranted = true,
        audioPermissionGranted = true,
      ),
    ).isFalse()
  }
}
