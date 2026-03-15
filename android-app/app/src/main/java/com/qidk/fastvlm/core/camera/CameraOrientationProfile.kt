package com.qidk.fastvlm.core.camera

data class CameraOrientationProfile(
  val previewRotationDegrees: Float,
  val preprocessRotationDegrees: Int,
) {
  companion object {
    val Default = CameraOrientationProfile(previewRotationDegrees = 0f, preprocessRotationDegrees = 0)
  }
}
