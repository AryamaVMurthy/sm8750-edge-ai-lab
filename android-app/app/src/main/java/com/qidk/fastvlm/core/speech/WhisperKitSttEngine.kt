package com.qidk.fastvlm.core.speech

import android.content.Context
import android.util.Log
import com.argmaxinc.whisperkit.ExperimentalWhisperKit
import com.argmaxinc.whisperkit.WhisperKit
import com.argmaxinc.whisperkit.TranscriptionResult
import com.argmaxinc.whisperkit.huggingface.HuggingFaceApi
import com.argmaxinc.whisperkit.network.ArgmaxModel
import com.argmaxinc.whisperkit.network.ArgmaxModelDownloader
import java.io.File
import java.nio.channels.UnresolvedAddressException
import kotlin.system.measureTimeMillis
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.flowOf

private const val WHISPERKIT_CHUNK_BYTES = 3_200
private const val WHISPERKIT_MIN_FRAME_BYTES = 960_000
private const val WHISPERKIT_EXTERNAL_SEED_ROOT = "/data/local/tmp/vlm_phase1/whisperkit_models"
private const val WHISPERKIT_TRANSCRIPT_EVENT = 1
private val WHISPERKIT_REQUIRED_FILES =
  listOf(
    "config.json",
    "tokenizer.json",
    "AudioEncoder.tflite",
    "TextDecoder.tflite",
    "MelSpectrogram.tflite",
  )

data class WhisperKitSttResult(
  val profile: WhisperKitSttProfile,
  val transcript: String,
  val loadModelMs: Long,
  val initMs: Long,
  val transcribeMs: Long,
  val totalMs: Long,
)

@OptIn(ExperimentalWhisperKit::class)
class WhisperKitSttEngine(
  context: Context,
  private val profile: WhisperKitSttProfile,
) {
  companion object {
    private const val TAG = "WhisperKitSttEngine"
  }

  private val appContext = context.applicationContext

  suspend fun transcribePcm16Mono16k(pcm16Bytes: ByteArray): WhisperKitSttResult {
    require(pcm16Bytes.isNotEmpty()) {
      "PCM input is empty. Remediation: provide 16kHz mono PCM16 audio before transcription."
    }
    require(pcm16Bytes.size % 2 == 0) {
      "PCM input length ${pcm16Bytes.size} is not aligned to 16-bit samples. Remediation: provide PCM16 audio."
    }
    requireNativePrerequisites()
    stageSeedBundleIfPresent()

    val transcriptCollector = WhisperKitTranscriptAccumulator()
    val whisperKit =
      createOfflineWhisperKit { what, result ->
        Log.i(TAG, "callback backend=${profile.name} what=$what text='${result.text.take(120)}'")
        transcriptCollector.onEvent(
          what = what,
          resultText = result.text,
          segmentTexts = result.segments.map { it.text },
        )
      }

    var initialized = false
    var closed = false
    val totalStartedAt = System.currentTimeMillis()
    try {
      val loadModelMs = measureTimeMillis {
        whisperKit.loadModel().collect()
      }
      val initMs = measureTimeMillis {
        whisperKit.init(
          frequency = 16_000,
          channels = 1,
          duration = 0,
        )
      }
      initialized = true
      val transcribeMs = measureTimeMillis {
        streamPcmIntoWhisperKit(whisperKit, pcm16Bytes)
        whisperKit.deinitialize()
        closed = true
      }

      val transcript = transcriptCollector.normalizedTranscript()
      check(transcript.isNotEmpty()) {
        "WhisperKit completed with an empty transcript for backend ${profile.name}. Remediation: inspect model download, delegate logs, and audio fixture content."
      }
      return WhisperKitSttResult(
        profile = profile,
        transcript = transcript,
        loadModelMs = loadModelMs,
        initMs = initMs,
        transcribeMs = transcribeMs,
        totalMs = System.currentTimeMillis() - totalStartedAt,
      )
    } catch (t: Throwable) {
      val message =
        if (t is UnresolvedAddressException) {
          "WhisperKit could not resolve the model host for backend ${profile.name}. Remediation: preseed ${modelName()} under $WHISPERKIT_EXTERNAL_SEED_ROOT or restore device DNS/network."
        } else {
          "WhisperKit transcription failed for backend ${profile.name}: ${t.message}. Remediation: verify model provisioning, delegate libraries, and audio validity."
        }
      throw IllegalStateException(
        message,
        t,
      )
    } finally {
      if (initialized && !closed) {
        runCatching { whisperKit.deinitialize() }
      }
    }
  }

  private fun requireNativePrerequisites() {
    val nativeDir = File(appContext.applicationInfo.nativeLibraryDir)
    val required = mutableListOf("libwhisperkit_jni.so", "libtensorflowlite.so")
    if (profile.requiresQnn) {
      required += "libQnnHtp.so"
      required += "libQnnSystem.so"
      required += "libQnnTFLiteDelegate.so"
    }
    val missing = required.filterNot { File(nativeDir, it).exists() }
    check(missing.isEmpty()) {
      "Missing WhisperKit native prerequisites for backend ${profile.name}: ${missing.joinToString()}. Remediation: package WhisperKit and Qualcomm QNN dependencies into the app and reinstall."
    }
  }

  private fun createOfflineWhisperKit(
    callback: WhisperKit.TextOutputCallback,
  ): WhisperKit {
    val implClass = Class.forName("com.argmaxinc.whisperkit.WhisperKitImpl")
    val constructor =
      implClass.declaredConstructors.firstOrNull { candidate ->
        val names = candidate.parameterTypes.map { it.name }
        names.size == 7 &&
          names[0] == "android.content.Context" &&
          names[1] == "java.lang.String" &&
          names[2] == "int" &&
          names[3] == "int" &&
          names[4] == "com.argmaxinc.whisperkit.WhisperKit\$TextOutputCallback" &&
          names[5] == "com.argmaxinc.whisperkit.network.ArgmaxModelDownloader" &&
          names[6] == "com.argmaxinc.whisperkit.util.MessageProcessor"
      }
        ?: error(
          "Unable to locate WhisperKitImpl constructor for offline initialization. Remediation: verify WhisperKit AAR compatibility.",
        )
    constructor.isAccessible = true
    val messageProcessor =
      Class.forName("com.argmaxinc.whisperkit.util.SegmentTextOnlyMessageProcessor")
        .getDeclaredConstructor()
        .apply { isAccessible = true }
        .newInstance()
    return constructor.newInstance(
      appContext,
      profile.model,
      profile.encoderBackend,
      profile.decoderBackend,
      callback,
      SeedOnlyArgmaxModelDownloader(profile),
      messageProcessor,
    ) as WhisperKit
  }

  private fun stageSeedBundleIfPresent() {
    val modelDir = File(appContext.filesDir, "argmaxinc/models/${modelName()}")
    if (hasCompleteBundle(modelDir)) {
      Log.i(TAG, "seed bundle already present for backend=${profile.name} path=${modelDir.absolutePath}")
      return
    }

    val externalSeedDir = File(WHISPERKIT_EXTERNAL_SEED_ROOT, modelName())
    if (!externalSeedDir.exists()) {
      Log.i(TAG, "no external seed bundle for backend=${profile.name} path=${externalSeedDir.absolutePath}")
      return
    }

    val missingSeedFiles = WHISPERKIT_REQUIRED_FILES.filterNot { File(externalSeedDir, it).exists() }
    check(missingSeedFiles.isEmpty()) {
      "External WhisperKit seed bundle for backend ${profile.name} is incomplete at '${externalSeedDir.absolutePath}'. Missing: ${missingSeedFiles.joinToString()}. Remediation: push a complete model bundle before running the test."
    }

    check(modelDir.mkdirs() || modelDir.exists()) {
      "Failed to create WhisperKit model directory '${modelDir.absolutePath}'. Remediation: free app storage and retry."
    }
    WHISPERKIT_REQUIRED_FILES.forEach { fileName ->
      File(externalSeedDir, fileName).inputStream().use { input ->
        File(modelDir, fileName).outputStream().use { output ->
          input.copyTo(output)
        }
      }
    }
    check(hasCompleteBundle(modelDir)) {
      "Failed to stage WhisperKit seed bundle into '${modelDir.absolutePath}'. Remediation: verify app storage and retry."
    }
    Log.i(
      TAG,
      "staged external seed bundle for backend=${profile.name} source=${externalSeedDir.absolutePath} dest=${modelDir.absolutePath}",
    )
  }

  private fun hasCompleteBundle(dir: File): Boolean {
    return dir.exists() && WHISPERKIT_REQUIRED_FILES.all { File(dir, it).exists() }
  }

  private fun modelName(): String = profile.model.substringAfterLast('/')

  private fun streamPcmIntoWhisperKit(
    whisperKit: WhisperKit,
    pcm16Bytes: ByteArray,
  ) {
    var totalBytesSent = 0
    var offset = 0
    while (offset < pcm16Bytes.size) {
      val end = minOf(offset + WHISPERKIT_CHUNK_BYTES, pcm16Bytes.size)
      val slice = pcm16Bytes.copyOfRange(offset, end)
      whisperKit.transcribe(slice)
      totalBytesSent += slice.size
      offset = end
    }

    val remainder = totalBytesSent % WHISPERKIT_MIN_FRAME_BYTES
    if (remainder != 0) {
      val pad = ByteArray(WHISPERKIT_MIN_FRAME_BYTES - remainder)
      whisperKit.transcribe(pad)
    }
  }

  private class SeedOnlyArgmaxModelDownloader(
    private val profile: WhisperKitSttProfile,
  ) : ArgmaxModelDownloader {
    override fun download(
      model: ArgmaxModel,
      variant: String,
      root: File,
    ) = flowOf(validate(root))

    private fun validate(root: File): HuggingFaceApi.Progress {
      val missing = WHISPERKIT_REQUIRED_FILES.filterNot { File(root, it).exists() }
      check(missing.isEmpty()) {
        "Offline WhisperKit bundle missing for backend ${profile.name} at '${root.absolutePath}'. Missing: ${missing.joinToString()}. Remediation: preseed the model bundle before transcription."
      }
      return HuggingFaceApi.Progress(1.0f)
    }
  }
}

internal class WhisperKitTranscriptAccumulator {
  private val chunks = mutableListOf<String>()
  private var lastChunk = ""

  fun onEvent(
    what: Int,
    resultText: String,
    segmentTexts: List<String>,
  ) {
    if (what != WHISPERKIT_TRANSCRIPT_EVENT) {
      return
    }
    val chunk = buildChunk(resultText, segmentTexts)
    if (chunk.isEmpty() || chunk == lastChunk) {
      return
    }
    chunks += chunk
    lastChunk = chunk
  }

  fun normalizedTranscript(): String {
    return chunks.joinToString(" ").replace(Regex("\\s+"), " ").trim()
  }

  private fun buildChunk(
    resultText: String,
    segmentTexts: List<String>,
  ): String {
    val fromSegments = segmentTexts.joinToString("").trim()
    if (fromSegments.isNotEmpty()) {
      return fromSegments
    }
    return resultText.trim()
  }
}
