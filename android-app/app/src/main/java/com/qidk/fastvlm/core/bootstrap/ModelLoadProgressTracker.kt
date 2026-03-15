package com.qidk.fastvlm.core.bootstrap

import com.qidk.fastvlm.core.model.ProvisioningPhase
import com.qidk.fastvlm.core.model.ProvisioningProgress
import com.qidk.fastvlm.core.model.ProvisioningTarget
import kotlin.math.min

data class ModelLoadProgressSnapshot(
  val currentTarget: ProvisioningTarget,
  val currentPhase: ProvisioningPhase,
  val detail: String,
  val downloadedBytes: Long,
  val totalBytes: Long,
  val progressFraction: Float?,
)

class ModelLoadProgressTracker(
  totalBytesByTarget: Map<ProvisioningTarget, Long> = emptyMap(),
) {

  private val knownTotalBytesByTarget = totalBytesByTarget.toMutableMap()
  private val downloadedBytesByTarget = mutableMapOf<ProvisioningTarget, Long>()

  fun update(progress: ProvisioningProgress): ModelLoadProgressSnapshot {
    if (progress.bytesTotal > 0L) {
      knownTotalBytesByTarget[progress.target] = progress.bytesTotal
    }
    val knownTotal = knownTotalBytesByTarget[progress.target] ?: progress.bytesTotal
    val nextDownloaded =
      when {
        progress.phase == ProvisioningPhase.READY && knownTotal > 0L -> knownTotal
        progress.bytesDownloaded > 0L && knownTotal > 0L -> min(progress.bytesDownloaded, knownTotal)
        progress.bytesDownloaded > 0L -> progress.bytesDownloaded
        else -> downloadedBytesByTarget[progress.target] ?: 0L
      }
    downloadedBytesByTarget[progress.target] = nextDownloaded

    val totalBytes = knownTotalBytesByTarget.values.sum()
    val downloadedBytes =
      knownTotalBytesByTarget.entries.sumOf { (target, targetTotal) ->
        min(downloadedBytesByTarget[target] ?: 0L, targetTotal)
      }

    return ModelLoadProgressSnapshot(
      currentTarget = progress.target,
      currentPhase = progress.phase,
      detail = progress.detail,
      downloadedBytes = downloadedBytes,
      totalBytes = totalBytes,
      progressFraction =
        if (totalBytes > 0L) {
          downloadedBytes.toFloat() / totalBytes.toFloat()
        } else {
          null
        },
    )
  }
}
