package com.qidk.fastvlm.core.speech

enum class WhisperKitSttProfile(
  val model: String,
  val encoderBackend: Int,
  val decoderBackend: Int,
  val requiresQnn: Boolean,
) {
  CPU_OPENAI_TINY_EN(
    model = "whisperkit-litert/openai_whisper-tiny.en",
    encoderBackend = 1,
    decoderBackend = 1,
    requiresQnn = false,
  ),
  NPU_QUALCOMM_TINY_EN(
    model = "qualcomm/Whisper_Tiny_En",
    encoderBackend = 3,
    decoderBackend = 3,
    requiresQnn = true,
  ),
}
