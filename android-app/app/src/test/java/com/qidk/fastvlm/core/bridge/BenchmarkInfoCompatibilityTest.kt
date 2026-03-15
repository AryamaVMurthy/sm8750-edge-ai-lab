package com.qidk.fastvlm.core.bridge

import com.google.ai.edge.litertlm.BenchmarkInfo
import com.google.common.truth.Truth.assertThat
import org.junit.Test

class BenchmarkInfoCompatibilityTest {

  @Test
  fun benchmarkInfo_exposesLegacyAndExtendedJvmConstructors() {
    val constructorArities =
      BenchmarkInfo::class.java.declaredConstructors
        .filter { !it.isSynthetic }
        .map { it.parameterCount }

    assertThat(constructorArities).contains(6)
    assertThat(constructorArities).contains(7)
  }
}
