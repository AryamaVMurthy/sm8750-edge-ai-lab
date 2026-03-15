package com.qidk.fastvlm.ui

internal object RequestInteractionGuard {
  fun hasActiveRequest(
    uiState: AppUiState,
    requestStartMs: Long,
    nativeActiveRequestId: Long,
  ): Boolean {
    return uiState.isRunning ||
      uiState.activeRequestId != null ||
      requestStartMs > 0L ||
      nativeActiveRequestId > 0L
  }

  fun canStartVoiceCapture(
    uiState: AppUiState,
    cameraPermissionGranted: Boolean,
    audioPermissionGranted: Boolean,
  ): Boolean {
    return cameraPermissionGranted &&
      audioPermissionGranted &&
      uiState.cameraReady &&
      uiState.modelsReady &&
      uiState.speechReady &&
      !uiState.isInitializing &&
      !uiState.isRecordingVoice &&
      !uiState.isTranscribingVoice &&
      !uiState.isRunning &&
      !uiState.isSpeaking
  }
}
