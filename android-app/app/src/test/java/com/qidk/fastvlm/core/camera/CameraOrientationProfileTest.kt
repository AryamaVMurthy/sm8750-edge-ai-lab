package com.qidk.fastvlm.core.camera

import com.google.common.truth.Truth.assertThat
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

@RunWith(JUnit4::class)
class CameraOrientationProfileTest {

  @Test
  fun defaultProfileDoesNotApplyExtraRotation() {
    assertThat(CameraOrientationProfile.Default.previewRotationDegrees).isEqualTo(0f)
    assertThat(CameraOrientationProfile.Default.preprocessRotationDegrees).isEqualTo(0)
  }
}
