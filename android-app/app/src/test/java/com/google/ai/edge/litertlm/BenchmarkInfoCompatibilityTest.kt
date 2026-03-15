package com.google.ai.edge.litertlm

import com.google.common.truth.Truth.assertThat
import org.junit.Test

class BenchmarkInfoCompatibilityTest {

  @Test
  fun bundledRuntimeConstructor_defaultsMarkDurationsJson() {
    val info =
      BenchmarkInfo(
        1.25,
        2.5,
        32,
        48,
        128.0,
        96.0,
      )

    assertThat(info.initTimeInSecond).isEqualTo(1.25)
    assertThat(info.timeToFirstTokenInSecond).isEqualTo(2.5)
    assertThat(info.lastPrefillTokenCount).isEqualTo(32)
    assertThat(info.lastDecodeTokenCount).isEqualTo(48)
    assertThat(info.lastPrefillTokensPerSecond).isEqualTo(128.0)
    assertThat(info.lastDecodeTokensPerSecond).isEqualTo(96.0)
    assertThat(info.markDurationsJson).isEqualTo("{}")
  }
}
