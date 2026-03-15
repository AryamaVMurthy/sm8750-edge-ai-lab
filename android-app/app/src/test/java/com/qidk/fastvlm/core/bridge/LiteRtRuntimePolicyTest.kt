package com.qidk.fastvlm.core.bridge

import com.google.common.truth.Truth.assertThat
import org.junit.Test

class LiteRtRuntimePolicyTest {

  @Test
  fun bundledRuntimeDisablesConversationVoicePrefillWhenTurnOptionsAreUnavailable() {
    val capabilities =
      LiteRtRuntimeCapabilities(
        supportsTurnOptions = false,
        supportsSafeConversationCancel = false,
      )

    assertThat(capabilities.supportsConversationVoicePrefill()).isFalse()
    assertThat(voicePrefillUnavailableReason(capabilities)).contains("disabled")
  }

  @Test
  fun voicePrefillIsEnabledOnlyWhenTurnOptionsAndSafeCancelAreAvailable() {
    val capabilities =
      LiteRtRuntimeCapabilities(
        supportsTurnOptions = true,
        supportsSafeConversationCancel = true,
      )

    assertThat(capabilities.supportsConversationVoicePrefill()).isTrue()
    assertThat(voicePrefillUnavailableReason(capabilities)).isNull()
  }
}
