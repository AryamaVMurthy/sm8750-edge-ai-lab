package com.qidk.fastvlm.ui

internal class VoiceCapturePressCoordinator {
  private var startInFlight = false
  private var deferredReleasePending = false

  fun onStartRequested() {
    startInFlight = true
    deferredReleasePending = false
  }

  fun onRecorderStarted(): Boolean {
    startInFlight = false
    val shouldStopImmediately = deferredReleasePending
    deferredReleasePending = false
    return shouldStopImmediately
  }

  fun onStartFailed() {
    startInFlight = false
    deferredReleasePending = false
  }

  fun onReleaseRequestedWhileRecorderInactive(): Boolean {
    if (!startInFlight) {
      return false
    }
    deferredReleasePending = true
    return true
  }

  fun reset() {
    startInFlight = false
    deferredReleasePending = false
  }
}
