package com.qidk.fastvlm.core.speech

import com.google.common.truth.Truth.assertThat
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

@RunWith(JUnit4::class)
class WhisperKitSttProfileTest {

  @Test
  fun cpuProfileIsPinnedToOpenAiTinyEnglishCpuOnly() {
    val profile = WhisperKitSttProfile.CPU_OPENAI_TINY_EN

    assertThat(profile.model).isEqualTo("whisperkit-litert/openai_whisper-tiny.en")
    assertThat(profile.encoderBackend).isEqualTo(1)
    assertThat(profile.decoderBackend).isEqualTo(1)
    assertThat(profile.requiresQnn).isFalse()
  }

  @Test
  fun npuProfileIsPinnedToQualcommTinyEnglishCpuAndNpu() {
    val profile = WhisperKitSttProfile.NPU_QUALCOMM_TINY_EN

    assertThat(profile.model).isEqualTo("qualcomm/Whisper_Tiny_En")
    assertThat(profile.encoderBackend).isEqualTo(3)
    assertThat(profile.decoderBackend).isEqualTo(3)
    assertThat(profile.requiresQnn).isTrue()
  }
}
