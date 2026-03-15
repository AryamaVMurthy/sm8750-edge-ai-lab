package com.qidk.fastvlm.speech

import android.content.Context
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.google.common.truth.Truth.assertThat
import com.qidk.fastvlm.core.speech.WhisperKitSttEngine
import com.qidk.fastvlm.core.speech.WhisperKitSttProfile
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlinx.coroutines.runBlocking
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class WhisperKitSttInstrumentedTest {
  companion object {
    private const val TAG = "WhisperKitSttTest"
    private const val CLIP_SAMPLE_COUNT = 24_000
    private const val MAX_INIT_MS = 180_000L
    private const val MAX_TRANSCRIBE_MS = 60_000L
  }

  @Test
  fun transcribesShortWavClipOnCpu() = runBlocking {
    val context = InstrumentationRegistry.getInstrumentation().targetContext
    val pcmBytes = loadShortPcm16Clip()
    val engine = WhisperKitSttEngine(context, WhisperKitSttProfile.CPU_OPENAI_TINY_EN)

    val result = engine.transcribePcm16Mono16k(pcmBytes)

    Log.i(
      TAG,
      "backend=${result.profile.name} transcript='${result.transcript.take(120)}' load_ms=${result.loadModelMs} init_ms=${result.initMs} transcribe_ms=${result.transcribeMs}",
    )

    assertThat(result.profile).isEqualTo(WhisperKitSttProfile.CPU_OPENAI_TINY_EN)
    assertThat(result.loadModelMs).isAtMost(MAX_INIT_MS)
    assertThat(result.transcribeMs).isAtMost(MAX_TRANSCRIBE_MS)
    assertThat(result.transcript.trim()).isNotEmpty()
    assertThat(result.transcript).doesNotContain("WhisperKit models loaded successfully")
    assertThat(result.transcript).doesNotContain("WhisperKit initialized successfully")
  }

  @Test
  fun transcribesShortWavClipOnNpu() = runBlocking {
    val context = InstrumentationRegistry.getInstrumentation().targetContext
    val pcmBytes = loadShortPcm16Clip()
    val engine = WhisperKitSttEngine(context, WhisperKitSttProfile.NPU_QUALCOMM_TINY_EN)

    val result = engine.transcribePcm16Mono16k(pcmBytes)

    Log.i(
      TAG,
      "backend=${result.profile.name} transcript='${result.transcript.take(120)}' load_ms=${result.loadModelMs} init_ms=${result.initMs} transcribe_ms=${result.transcribeMs}",
    )

    assertThat(result.profile).isEqualTo(WhisperKitSttProfile.NPU_QUALCOMM_TINY_EN)
    assertThat(result.loadModelMs).isAtMost(MAX_INIT_MS)
    assertThat(result.transcribeMs).isAtMost(MAX_TRANSCRIBE_MS)
    assertThat(result.transcript.trim()).isNotEmpty()
    assertThat(result.transcript).doesNotContain("WhisperKit models loaded successfully")
    assertThat(result.transcript).doesNotContain("WhisperKit initialized successfully")
  }

  private fun loadShortPcm16Clip(): ByteArray {
    val wavFile = resolveWavFixture()
    val pcm = readWavPcm16Mono16k(wavFile)
    return if (pcm.size <= CLIP_SAMPLE_COUNT * 2) pcm else pcm.copyOf(CLIP_SAMPLE_COUNT * 2)
  }

  private fun resolveWavFixture(): File {
    val candidates =
      listOf(
        File("/data/local/tmp/vlm_phase1/stt_sample.wav"),
        File("/sdcard/Download/stt_sample.wav"),
      )
    return candidates.firstOrNull { it.exists() }
      ?: error(
        "Missing wav fixture. Remediation: adb push a 16kHz mono PCM wav to /data/local/tmp/vlm_phase1/stt_sample.wav",
      )
  }

  private fun readWavPcm16Mono16k(file: File): ByteArray {
    val bytes = file.readBytes()
    require(bytes.size >= 44) { "Invalid wav: header too short (${bytes.size} bytes)" }
    require(String(bytes, 0, 4) == "RIFF") { "Invalid wav: missing RIFF header" }
    require(String(bytes, 8, 4) == "WAVE") { "Invalid wav: missing WAVE header" }

    var offset = 12
    var dataOffset = -1
    var dataSize = -1
    var numChannels = -1
    var sampleRate = -1
    var bitsPerSample = -1

    while (offset + 8 <= bytes.size) {
      val id = String(bytes, offset, 4)
      val size = ByteBuffer.wrap(bytes, offset + 4, 4).order(ByteOrder.LITTLE_ENDIAN).int
      val payloadOffset = offset + 8
      if (id == "fmt " && size >= 16 && payloadOffset + size <= bytes.size) {
        val fmt = ByteBuffer.wrap(bytes, payloadOffset, size).order(ByteOrder.LITTLE_ENDIAN)
        val audioFormat = fmt.short.toInt() and 0xFFFF
        numChannels = fmt.short.toInt() and 0xFFFF
        sampleRate = fmt.int
        fmt.int
        fmt.short
        bitsPerSample = fmt.short.toInt() and 0xFFFF
        require(audioFormat == 1) { "Unsupported wav format=$audioFormat; require PCM(1)" }
      } else if (id == "data" && payloadOffset + size <= bytes.size) {
        dataOffset = payloadOffset
        dataSize = size
        break
      }
      offset = payloadOffset + size + (size and 1)
    }

    require(dataOffset >= 0 && dataSize > 0) { "Invalid wav: data chunk not found" }
    require(numChannels == 1) { "Unsupported channel count=$numChannels; require mono" }
    require(sampleRate == 16_000) { "Unsupported sample_rate=$sampleRate; require 16000Hz" }
    require(bitsPerSample == 16) { "Unsupported bit depth=$bitsPerSample; require 16-bit PCM" }
    return bytes.copyOfRange(dataOffset, dataOffset + dataSize)
  }
}
