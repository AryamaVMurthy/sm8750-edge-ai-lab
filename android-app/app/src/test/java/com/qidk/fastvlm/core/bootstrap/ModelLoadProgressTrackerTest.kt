package com.qidk.fastvlm.core.bootstrap

import com.google.common.truth.Truth.assertThat
import com.qidk.fastvlm.core.model.ProvisioningPhase
import com.qidk.fastvlm.core.model.ProvisioningProgress
import com.qidk.fastvlm.core.model.ProvisioningTarget
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

@RunWith(JUnit4::class)
class ModelLoadProgressTrackerTest {

  private val tracker =
    ModelLoadProgressTracker(
      totalBytesByTarget =
        mapOf(
          ProvisioningTarget.FASTVLM to 1_000L,
          ProvisioningTarget.WHISPER to 100L,
        ),
    )

  @Test
  fun aggregatesBytesAcrossBothDownloads() {
    val snapshot =
      tracker.update(
        ProvisioningProgress(
          target = ProvisioningTarget.FASTVLM,
          phase = ProvisioningPhase.DOWNLOADING,
          bytesDownloaded = 500L,
          bytesTotal = 1_000L,
          detail = "Downloading FastVLM",
        ),
      )

    assertThat(snapshot.downloadedBytes).isEqualTo(500L)
    assertThat(snapshot.totalBytes).isEqualTo(1_100L)
    assertThat(snapshot.progressFraction).isWithin(0.0001f).of(500f / 1_100f)
  }

  @Test
  fun countsCachedReadyModelAtFullSize() {
    tracker.update(
      ProvisioningProgress(
        target = ProvisioningTarget.FASTVLM,
        phase = ProvisioningPhase.READY,
        detail = "FastVLM ready",
      ),
    )

    val snapshot =
      tracker.update(
        ProvisioningProgress(
          target = ProvisioningTarget.WHISPER,
          phase = ProvisioningPhase.DOWNLOADING,
          bytesDownloaded = 25L,
          bytesTotal = 100L,
          detail = "Downloading Whisper",
        ),
      )

    assertThat(snapshot.downloadedBytes).isEqualTo(1_025L)
    assertThat(snapshot.totalBytes).isEqualTo(1_100L)
    assertThat(snapshot.progressFraction).isWithin(0.0001f).of(1_025f / 1_100f)
  }

  @Test
  fun keepsFullDownloadProgressDuringRuntimeInitialization() {
    tracker.update(
      ProvisioningProgress(
        target = ProvisioningTarget.FASTVLM,
        phase = ProvisioningPhase.READY,
        detail = "FastVLM ready",
      ),
    )
    tracker.update(
      ProvisioningProgress(
        target = ProvisioningTarget.WHISPER,
        phase = ProvisioningPhase.READY,
        detail = "Whisper ready",
      ),
    )

    val snapshot =
      tracker.update(
        ProvisioningProgress(
          target = ProvisioningTarget.WHISPER,
          phase = ProvisioningPhase.INITIALIZING_RUNTIME,
          detail = "Creating Whisper context",
        ),
      )

    assertThat(snapshot.downloadedBytes).isEqualTo(1_100L)
    assertThat(snapshot.totalBytes).isEqualTo(1_100L)
    assertThat(snapshot.progressFraction).isEqualTo(1f)
  }
}
