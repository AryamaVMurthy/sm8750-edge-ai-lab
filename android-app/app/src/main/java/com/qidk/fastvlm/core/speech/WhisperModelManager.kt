package com.qidk.fastvlm.core.speech

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest
import com.qidk.fastvlm.core.model.ProvisioningPhase
import com.qidk.fastvlm.core.model.ProvisioningProgress
import com.qidk.fastvlm.core.model.ProvisioningTarget
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request

private const val PROGRESS_EMIT_STEP_BYTES = 1L * 1024L * 1024L

class WhisperProvisionException(message: String) : IllegalStateException(message)

data class WhisperModelActivationResult(
  val modelPath: String,
)

class WhisperModelManager(
  private val context: Context,
  private val client: OkHttpClient,
) {

  private val modelRootDir: File by lazy { File(context.filesDir, "speech_models") }

  suspend fun ensureModelReady(
    config: WhisperModelConfig,
    onProgress: (ProvisioningProgress) -> Unit = {},
  ): WhisperModelActivationResult = withContext(Dispatchers.IO) {
    onProgress(
      ProvisioningProgress(
        target = ProvisioningTarget.WHISPER,
        phase = ProvisioningPhase.CHECKING_CACHE,
        bytesTotal = config.size_bytes,
        detail = "Checking Whisper model cache",
      ),
    )
    val versionDir = File(modelRootDir, config.hf_revision)
    if (!versionDir.exists() && !versionDir.mkdirs()) {
      throw WhisperProvisionException(
        "Failed to create whisper model cache directory '${versionDir.absolutePath}'. Remediation: free app storage and retry.",
      )
    }

    val artifactFile = File(versionDir, config.artifact)
    if (artifactFile.exists()) {
      val checksum = sha256(artifactFile)
      if (!checksum.equals(config.sha256, ignoreCase = true)) {
        throw WhisperProvisionException(
          "Checksum mismatch for existing Whisper artifact '${artifactFile.absolutePath}'. expected='${config.sha256}', actual='${checksum}'. Remediation: delete corrupted file and retry.",
        )
      }
      onProgress(
        ProvisioningProgress(
          target = ProvisioningTarget.WHISPER,
          phase = ProvisioningPhase.READY,
          bytesDownloaded = config.size_bytes,
          bytesTotal = config.size_bytes,
          detail = "Whisper model ready",
        ),
      )
      return@withContext WhisperModelActivationResult(modelPath = artifactFile.absolutePath)
    }

    downloadAndVerify(config, artifactFile, onProgress)
    WhisperModelActivationResult(modelPath = artifactFile.absolutePath)
  }

  private fun downloadAndVerify(
    config: WhisperModelConfig,
    destination: File,
    onProgress: (ProvisioningProgress) -> Unit,
  ) {
    val tempFile = File(destination.parentFile, "${destination.name}.download")
    if (tempFile.exists() && !tempFile.delete()) {
      throw WhisperProvisionException(
        "Failed to delete stale Whisper temp file '${tempFile.absolutePath}'. Remediation: clear app storage and retry.",
      )
    }

    val request = Request.Builder().url(config.download_url).get().build()
    try {
      onProgress(
        ProvisioningProgress(
          target = ProvisioningTarget.WHISPER,
          phase = ProvisioningPhase.DOWNLOADING,
          bytesTotal = config.size_bytes,
          detail = "Downloading Whisper model",
        ),
      )
      client.newCall(request).execute().use { response ->
        if (!response.isSuccessful) {
          throw WhisperProvisionException(
            "Whisper model download failed with HTTP ${response.code}. URL='${config.download_url}'. Remediation: verify network access and URL revision pin.",
          )
        }

        val body = response.body
          ?: throw WhisperProvisionException(
            "Whisper model download returned empty body. Remediation: retry and verify model availability.",
          )

        val digest = MessageDigest.getInstance("SHA-256")
        var written = 0L
        var lastEmittedBytes = 0L
        FileOutputStream(tempFile).use { output ->
          body.byteStream().use { input ->
            val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
            while (true) {
              val read = input.read(buffer)
              if (read == -1) break
              output.write(buffer, 0, read)
              digest.update(buffer, 0, read)
              written += read
              if (written == config.size_bytes || written - lastEmittedBytes >= PROGRESS_EMIT_STEP_BYTES) {
                onProgress(
                  ProvisioningProgress(
                    target = ProvisioningTarget.WHISPER,
                    phase = ProvisioningPhase.DOWNLOADING,
                    bytesDownloaded = written,
                    bytesTotal = config.size_bytes,
                    detail = "Downloading Whisper model",
                  ),
                )
                lastEmittedBytes = written
              }
            }
          }
        }

        if (written != config.size_bytes) {
          if (tempFile.exists()) {
            tempFile.delete()
          }
          throw WhisperProvisionException(
            "Whisper downloaded size mismatch. expected=${config.size_bytes}, actual=${written}. Remediation: retry on stable network; verify pinned artifact revision.",
          )
        }

        val actualChecksum = digest.digest().joinToString("") { "%02x".format(it) }
        if (!actualChecksum.equals(config.sha256, ignoreCase = true)) {
          if (tempFile.exists()) {
            tempFile.delete()
          }
          throw WhisperProvisionException(
            "Whisper downloaded checksum mismatch. expected='${config.sha256}', actual='${actualChecksum}'. Remediation: verify pinned revision and checksum in config.",
          )
        }
        onProgress(
          ProvisioningProgress(
            target = ProvisioningTarget.WHISPER,
            phase = ProvisioningPhase.VERIFYING,
            bytesDownloaded = written,
            bytesTotal = config.size_bytes,
            detail = "Verifying Whisper model",
          ),
        )
      }
    } catch (e: IOException) {
      if (tempFile.exists()) {
        tempFile.delete()
      }
      throw WhisperProvisionException(
        "Whisper model download failed due to network I/O error: ${e.message}. Remediation: confirm device internet connectivity and retry.",
      )
    }

    if (destination.exists() && !destination.delete()) {
      throw WhisperProvisionException(
        "Failed to replace existing Whisper destination '${destination.absolutePath}'. Remediation: clear app storage and retry.",
      )
    }

    if (!tempFile.renameTo(destination)) {
      throw WhisperProvisionException(
        "Failed to move downloaded Whisper model into place at '${destination.absolutePath}'. Remediation: ensure free disk and retry.",
      )
    }
    onProgress(
      ProvisioningProgress(
        target = ProvisioningTarget.WHISPER,
        phase = ProvisioningPhase.READY,
        bytesDownloaded = config.size_bytes,
        bytesTotal = config.size_bytes,
        detail = "Whisper model ready",
      ),
    )
  }

  private fun sha256(file: File): String {
    val digest = MessageDigest.getInstance("SHA-256")
    file.inputStream().use { input ->
      val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
      while (true) {
        val read = input.read(buffer)
        if (read == -1) break
        digest.update(buffer, 0, read)
      }
    }
    return digest.digest().joinToString("") { "%02x".format(it) }
  }
}
