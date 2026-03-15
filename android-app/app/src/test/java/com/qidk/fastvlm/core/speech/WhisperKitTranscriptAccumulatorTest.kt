package com.qidk.fastvlm.core.speech

import com.google.common.truth.Truth.assertThat
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

@RunWith(JUnit4::class)
class WhisperKitTranscriptAccumulatorTest {

  @Test
  fun ignoresStatusEvents() {
    val accumulator = WhisperKitTranscriptAccumulator()

    accumulator.onEvent(
      what = 0,
      resultText = "WhisperKit models loaded successfully",
      segmentTexts = emptyList(),
    )
    accumulator.onEvent(
      what = 0,
      resultText = "WhisperKit initialized successfully",
      segmentTexts = emptyList(),
    )

    assertThat(accumulator.normalizedTranscript()).isEmpty()
  }

  @Test
  fun prefersSegmentTextForTranscriptEvents() {
    val accumulator = WhisperKitTranscriptAccumulator()

    accumulator.onEvent(
      what = 1,
      resultText = "<|startoftranscript|><|0.00|> And so my fella<|2.00|><|endoftext|>",
      segmentTexts = listOf(" And so my fella"),
    )

    assertThat(accumulator.normalizedTranscript()).isEqualTo("And so my fella")
  }

  @Test
  fun deduplicatesRepeatedTranscriptChunks() {
    val accumulator = WhisperKitTranscriptAccumulator()

    accumulator.onEvent(
      what = 1,
      resultText = "And so my fella",
      segmentTexts = emptyList(),
    )
    accumulator.onEvent(
      what = 1,
      resultText = "And so my fella",
      segmentTexts = emptyList(),
    )

    assertThat(accumulator.normalizedTranscript()).isEqualTo("And so my fella")
  }
}
