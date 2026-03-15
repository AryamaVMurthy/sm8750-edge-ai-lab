package com.qidk.fastvlm.core.bridge

import com.google.common.truth.Truth.assertThat
import org.junit.Test

class StreamDeltaAssemblerTest {

  @Test
  fun chunkMode_streamAppendsWithoutCorruption() {
    val chunks = listOf("This ", "is ", "a ", "valid ", "response.")
    val assembled = assemble(chunks)

    assertThat(assembled).isEqualTo("This is a valid response.")
  }

  @Test
  fun cumulativeMode_emitsOnlyNewSuffix() {
    val chunks = listOf("H", "He", "Hel", "Hell", "Hello")
    val assembled = assemble(chunks)

    assertThat(assembled).isEqualTo("Hello")
  }

  @Test
  fun mixedMode_handlesChunkAndSnapshotTogether() {
    val chunks = listOf("The ", "answer ", "The answer ", "is ", "The answer is ", "clear.")
    val assembled = assemble(chunks)

    assertThat(assembled).isEqualTo("The answer is clear.")
  }

  @Test
  fun snapshotMode_stripsConversationControlTokens() {
    val chunks =
      listOf(
        "<start_of_turn>user\nDescribe the scene.<end_of_turn>\n<start_of_turn>model\n",
        "<start_of_turn>user\nDescribe the scene.<end_of_turn>\n<start_of_turn>model\nThe image",
        "<start_of_turn>user\nDescribe the scene.<end_of_turn>\n<start_of_turn>model\nThe image shows a desk.",
      )

    val assembled = assemble(chunks)

    assertThat(assembled).isEqualTo("The image shows a desk.")
  }

  @Test
  fun chunkMode_dropsResidualSpecialTokensInsideAnswer() {
    val chunks =
      listOf(
        "The image ",
        "<image_soft_token>",
        "shows ",
        "<end_of_turn>",
        "a desk.",
      )

    val assembled = assemble(chunks)

    assertThat(assembled).isEqualTo("The image shows a desk.")
  }

  @Test
  fun chunkMode_keepsAnswerTextBeforeTrailingControlTurn() {
    val chunks =
      listOf(
        "The image shows a desk.",
        "<end_of_turn>\n<start_of_turn>user\n",
      )

    val assembled = assemble(chunks)

    assertThat(assembled).isEqualTo("The image shows a desk.")
  }

  @Test
  fun snapshotMode_holdsPartialControlTokensUntilAssistantTextArrives() {
    val chunks =
      listOf(
        "<",
        "<start",
        "<start_of",
        "<start_of_turn>",
        "<start_of_turn>model",
        "<start_of_turn>model\n",
        "<start_of_turn>model\nHello",
        "<start_of_turn>model\nHello world!<end_of_turn>",
      )

    val assembled = assemble(chunks)

    assertThat(assembled).isEqualTo("Hello world!")
  }

  @Test
  fun chunkMode_hidesFragmentedTurnMarkersObservedOnDevice() {
    val chunks =
      listOf(
        "<",
        "start",
        "_of",
        "_turn",
        ">",
        "user",
        "\n",
        "<",
        "start",
        "_of",
        "_turn",
        ">",
        "model",
        "\n",
        "The image shows a desk.",
        "<",
        "end",
        "_of",
        "_turn",
        ">",
      )

    val assembled = assemble(chunks)

    assertThat(assembled).isEqualTo("The image shows a desk.")
  }

  private fun assemble(chunks: List<String>): String {
    var raw = ""
    val out = StringBuilder()
    for (chunk in chunks) {
      raw = mergeStreamingRawChunk(raw, chunk)
      val delta = computeStreamingDeltaFromChunk(out.toString(), sanitizeStreamingMessageText(raw))
      if (delta.isNotEmpty()) {
        out.append(delta)
      }
    }
    return out.toString()
  }
}
