package com.qidk.fastvlm.core.bridge

import com.google.common.truth.Truth.assertThat
import com.qidk.fastvlm.core.model.BackendTarget
import org.junit.Test

class RequestRuntimePolicyTest {

  @Test
  fun requestTimeoutMsFor_cpuAllowsLongerOnDeviceDecodeWindow() {
    assertThat(requestTimeoutMsFor(BackendTarget.CPU)).isEqualTo(60_000L)
  }

  @Test
  fun requestTimeoutMsFor_npuKeepsShorterInteractiveBudget() {
    assertThat(requestTimeoutMsFor(BackendTarget.NPU)).isEqualTo(20_000L)
  }
}
