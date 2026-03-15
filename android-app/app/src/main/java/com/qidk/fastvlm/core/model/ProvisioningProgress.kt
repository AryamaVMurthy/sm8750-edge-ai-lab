package com.qidk.fastvlm.core.model

enum class ProvisioningTarget {
  FASTVLM,
  WHISPER,
}

enum class ProvisioningPhase {
  CHECKING_CACHE,
  DOWNLOADING,
  VERIFYING,
  ACTIVATING,
  INITIALIZING_RUNTIME,
  WARMING_UP,
  READY,
}

data class ProvisioningProgress(
  val target: ProvisioningTarget,
  val phase: ProvisioningPhase,
  val bytesDownloaded: Long = 0L,
  val bytesTotal: Long = 0L,
  val detail: String,
)
