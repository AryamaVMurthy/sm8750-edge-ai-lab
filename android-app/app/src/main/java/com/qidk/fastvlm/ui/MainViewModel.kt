package com.qidk.fastvlm.ui

import android.app.Application
import android.Manifest
import android.util.Log
import androidx.camera.view.PreviewView
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.viewModelScope
import com.qidk.fastvlm.core.bootstrap.ModelLoadProgressSnapshot
import com.qidk.fastvlm.core.bootstrap.ModelLoadProgressTracker
import com.qidk.fastvlm.core.bridge.currentLiteRtRuntimeCapabilities
import com.qidk.fastvlm.core.bridge.voicePrefillUnavailableReason
import com.qidk.fastvlm.core.config.JsonCodec
import com.qidk.fastvlm.core.model.ProvisioningPhase
import com.qidk.fastvlm.core.model.ProvisioningProgress
import com.qidk.fastvlm.core.model.ProvisioningTarget
import com.qidk.fastvlm.core.model.TransitionTimings
import com.qidk.fastvlm.core.model.VqaEvent
import com.qidk.fastvlm.core.model.VqaEventType
import com.qidk.fastvlm.core.orchestrator.VqaOrchestrator
import com.qidk.fastvlm.core.orchestrator.VoicePrefillHandle
import com.qidk.fastvlm.core.speech.AndroidTtsSpeaker
import com.qidk.fastvlm.core.speech.PcmVoiceRecorder
import com.qidk.fastvlm.core.speech.StreamingTtsCoordinator
import com.qidk.fastvlm.core.speech.WhisperSttEngine
import java.io.File
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.absoluteValue
import kotlin.math.max
import kotlin.math.sqrt
import kotlinx.coroutines.Job
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout

class MainViewModel(application: Application) : AndroidViewModel(application) {
  companion object {
    private const val TAG = "MainViewModel"
    private const val STT_CHUNK_MS = 300
    private const val STT_SAMPLE_RATE_HZ = 16_000
    private const val STT_INTERIM_TRANSCRIPT_INTERVAL_MS = 500L
    private const val STT_INTERIM_WINDOW_MS = 1_400L
    private const val STT_CHUNK_CHANNEL_CAPACITY = 96
    private const val STT_COLLECTOR_JOIN_TIMEOUT_MS = 15_000L
    private const val STT_MAX_TRANSCRIPTION_LATENCY_MS = 10_000L
    private const val STT_FINAL_TRIM_THRESHOLD_RATIO = 0.06f
    private const val STT_FINAL_TRIM_ABS_MIN = 0.0015f
    private const val STT_FINAL_TRIM_ABS_MAX = 0.0060f
    private const val STT_FINAL_TRIM_MIN_KEEP_RATIO = 0.55f
    private const val STT_MIN_SPEECH_PEAK = 0.030f
    private const val STT_MIN_SPEECH_RMS = 0.0080f
    private const val STT_MIN_SPEECH_MS = 120L
    private const val STT_MIN_SPEECH_PCT = 0.008f
    private const val STT_MIN_SPEECH_FALLBACK_MS = 220L
    private const val VOICE_PREFILL_JOIN_TIMEOUT_MS = 2_500L
  }

  private val appContext = application.applicationContext
  private val orchestrator = VqaOrchestrator(appContext)
  private val whisperSttEngine = WhisperSttEngine(appContext)
  private val voiceRecorder = PcmVoiceRecorder()
  private val ttsSpeaker = AndroidTtsSpeaker(appContext)
  private val json = JsonCodec.instance
  private val liteRtRuntimeCapabilities = currentLiteRtRuntimeCapabilities()
  private val voiceCapturePressCoordinator = VoiceCapturePressCoordinator()

  private val _uiState = MutableStateFlow(AppUiState())
  val uiState: StateFlow<AppUiState> = _uiState.asStateFlow()

  private inline fun updateUiState(update: (AppUiState) -> AppUiState) {
    _uiState.update(update)
  }

  private fun hasActiveRequest(): Boolean {
    return RequestInteractionGuard.hasActiveRequest(
      uiState = _uiState.value,
      requestStartMs = requestStartMs,
      nativeActiveRequestId = activeRequestId,
    )
  }

  private fun runningRequestIdOrNull(): Long? {
    return when {
      activeRequestId > 0L -> activeRequestId
      _uiState.value.activeRequestId != null -> _uiState.value.activeRequestId
      else -> null
    }
  }

  private fun cancelActiveVoicePrefill(reason: String) {
    val sessionId = activeVoicePrefillSessionId
    runCatching { activeVoicePrefillJob?.cancel() }
    runCatching { orchestrator.cancelVoicePrefill(sessionId) }
      .onFailure { t ->
        Log.w(
          TAG,
          "cancelActiveVoicePrefill failed reason=$reason session_id=${sessionId ?: "none"} message=${t.message}",
          t,
        )
      }
    activeVoicePrefillJob = null
    activeVoicePrefillSessionId = null
    activeVoicePrefillHandle = null
    activeVoicePrefillFailure = null
  }

  private fun launchVoicePrefill(voiceSessionId: Long) {
    voicePrefillUnavailableReason(liteRtRuntimeCapabilities)?.let { reason ->
      activeVoicePrefillJob = null
      activeVoicePrefillSessionId = null
      activeVoicePrefillHandle = null
      activeVoicePrefillFailure = reason
      Log.w(TAG, "voicePrefill disabled session_id=voice_prefill_$voiceSessionId reason=$reason")
      return
    }
    val sessionId = "voice_prefill_$voiceSessionId"
    activeVoicePrefillSessionId = sessionId
    activeVoicePrefillJob =
      viewModelScope.launch(Dispatchers.IO) {
        runCatching {
          orchestrator.beginVoicePrefill(sessionId)
        }.onSuccess { handle ->
          if (activeVoicePrefillSessionId != sessionId) {
            Log.i(
              TAG,
              "voicePrefill stale result discarded session_id=$sessionId",
            )
            runCatching { orchestrator.cancelVoicePrefill(handle.voiceSessionId) }
            return@onSuccess
          }
          activeVoicePrefillHandle = handle
          activeVoicePrefillFailure = null
          Log.i(
            TAG,
            "voicePrefill ready session_id=$sessionId duration_ms=${handle.prefillDoneMs - handle.prefillStartedMs}",
          )
        }.onFailure { t ->
          if (activeVoicePrefillSessionId != sessionId) {
            return@onFailure
          }
          activeVoicePrefillHandle = null
          activeVoicePrefillFailure =
            "Voice prefill failed; continuing without latency overlap. Cause: ${t.message}"
          Log.w(TAG, "voicePrefill failed session_id=$sessionId message=${t.message}", t)
        }
      }
  }

  private suspend fun consumeReadyVoicePrefill(): Pair<VoicePrefillHandle?, String?> {
    val prefillJob = activeVoicePrefillJob
    if (
      prefillJob != null &&
        activeVoicePrefillHandle == null &&
        activeVoicePrefillFailure == null &&
        activeVoicePrefillSessionId != null
    ) {
      val joined =
        runCatching {
          withTimeout(VOICE_PREFILL_JOIN_TIMEOUT_MS) {
            prefillJob.join()
          }
          true
        }.getOrElse { t ->
          Log.w(TAG, "voicePrefill join exceeded cap", t)
          false
        }
      if (!joined) {
        val staleSessionId = activeVoicePrefillSessionId
        runCatching { prefillJob.cancel() }
        runCatching { orchestrator.cancelVoicePrefill(staleSessionId) }
        activeVoicePrefillHandle = null
        activeVoicePrefillFailure =
          "Voice prefill exceeded ${VOICE_PREFILL_JOIN_TIMEOUT_MS}ms overlap cap; continuing without latency overlap."
        Log.w(
          TAG,
          "voicePrefill timeout session_id=${staleSessionId ?: "none"} cap_ms=$VOICE_PREFILL_JOIN_TIMEOUT_MS",
        )
      }
    }

    val handle = activeVoicePrefillHandle
    val failure = activeVoicePrefillFailure
    activeVoicePrefillJob = null
    activeVoicePrefillSessionId = null
    activeVoicePrefillHandle = null
    activeVoicePrefillFailure = null
    return handle to failure
  }

  private data class VoiceCaptureTelemetry(
    val startedAtMs: Long = 0L,
    val sampleCount: Long = 0L,
    val speechSampleCount: Long = 0L,
    val speechRmsSum: Float = 0f,
    val speechChunkCount: Long = 0L,
    val maxAbsAmplitude: Float = 0f,
    val interimTranscript: String = "",
    val firstChunkMs: Long = -1L,
  )

  private val sttTelemetryLock = Any()
  private var sttTelemetry: VoiceCaptureTelemetry = VoiceCaptureTelemetry()
  private var voiceChunkChannel: Channel<FloatArray>? = null
  private var voiceChunkCollectorJob: Job? = null
  private var activeVoicePrefillJob: Job? = null
  private val voiceSessionCounter = AtomicLong(0L)
  @Volatile private var activeVoiceSessionId: Long = 0L

  private var initialized = false
  @Volatile private var isStoppingVoiceCapture = false
  @Volatile private var stopVoiceFlowInProgress = false
  @Volatile private var autoSpeakOnDone = false
  @Volatile private var sttFinalDoneMs = 0L
  @Volatile private var ttsFirstChunkQueuedMs = 0L
  @Volatile private var ttsAudioStartMs = 0L
  @Volatile private var requestStartMs = 0L
  @Volatile private var vlmFirstTokenMs = 0L
  @Volatile private var vlmFirstTokenAbsoluteMs = 0L
  @Volatile private var activeRequestId = -1L
  @Volatile private var ttsTimingRequestId = -1L
  @Volatile private var activeVoicePrefillSessionId: String? = null
  @Volatile private var activeVoicePrefillHandle: VoicePrefillHandle? = null
  @Volatile private var activeVoicePrefillFailure: String? = null
  private val streamingTtsCoordinator by lazy {
    StreamingTtsCoordinator(
      ttsSpeaker = ttsSpeaker,
      scope = viewModelScope,
      onFirstChunkQueued = { queuedAtMs -> handleTtsFirstChunkQueued(queuedAtMs) },
      onFirstAudioStart = { startedAtMs -> handleTtsAudioStart(startedAtMs) },
      onSpeechActive = {
        updateUiState { state ->
          state.copy(
            isSpeaking = true,
            speechStatus = "speaking_live",
            transitionState = "speaking_live",
          )
        }
      },
      onSpeechIdle = {
        updateUiState { state ->
          state.copy(
            isSpeaking = false,
            speechStatus = "ready",
            transitionState = if (state.isRunning) "answering_stream" else "idle",
          )
        }
      },
    )
  }

  private fun withTelemetry(update: VoiceCaptureTelemetry.() -> VoiceCaptureTelemetry) {
    synchronized(sttTelemetryLock) {
      sttTelemetry = sttTelemetry.update()
    }
  }

  private fun currentTelemetry(): VoiceCaptureTelemetry {
    synchronized(sttTelemetryLock) {
      return sttTelemetry
    }
  }

  private fun handleTtsFirstChunkQueued(queuedAtMs: Long) {
    if (ttsFirstChunkQueuedMs > 0L) {
      return
    }
    ttsFirstChunkQueuedMs = queuedAtMs
    val requestId = if (activeRequestId > 0L) activeRequestId else ttsTimingRequestId
    if (requestId > 0L && !_uiState.value.isRunning) {
      updateTransitionTimingsForRequest(requestId) { existing ->
        existing.copy(
          tts_first_chunk_queued_ms = queuedAtMs,
        )
      }
    }
  }

  private fun handleTtsAudioStart(startedAtMs: Long) {
    if (ttsAudioStartMs > 0L) {
      return
    }
    ttsAudioStartMs = startedAtMs
    val firstAudioLatencyMs =
      if (vlmFirstTokenAbsoluteMs > 0L && startedAtMs >= vlmFirstTokenAbsoluteMs) {
        (startedAtMs - vlmFirstTokenAbsoluteMs).coerceAtLeast(0L)
      } else {
        null
      }
    updateUiState {
      it.copy(
        firstAudioLatencyMs = firstAudioLatencyMs,
        transitionState = "speaking_live",
        isSpeaking = true,
        speechStatus = "speaking_live",
      )
    }
    val requestId = if (activeRequestId > 0L) activeRequestId else ttsTimingRequestId
    if (requestId > 0L && !_uiState.value.isRunning) {
      updateTransitionTimingsForRequest(requestId) { existing ->
        existing.copy(
          tts_audio_start_ms = startedAtMs,
        )
      }
    }
  }

  private fun updateTransitionTimingsForRequest(
    requestId: Long,
    update: (TransitionTimings) -> TransitionTimings,
  ) {
    viewModelScope.launch(Dispatchers.IO) {
      runCatching {
        orchestrator.updateRequestTransitionTimings(requestId) { existing ->
          mergeDerivedTransitionTimings(update(existing))
        }
      }.onSuccess { updatedMetrics ->
        updateUiState { state ->
          state.copy(
            metricsJson = json.encodeToString(com.qidk.fastvlm.core.model.VqaMetrics.serializer(), updatedMetrics),
            hiddenPrepareMs = computeHiddenPrepareMs(updatedMetrics.transition_timings),
          )
        }
      }.onFailure { t ->
        Log.w(TAG, "Failed to update transition timings request_id=$requestId: ${t.message}")
      }
    }
  }

  private fun mergeDerivedTransitionTimings(existing: TransitionTimings): TransitionTimings {
    val firstDeltaToAudioMs =
      if (
        existing.first_delta_emitted_ms != null &&
          existing.tts_audio_start_ms != null &&
          existing.tts_audio_start_ms >= existing.first_delta_emitted_ms
      ) {
        existing.tts_audio_start_ms - existing.first_delta_emitted_ms
      } else {
        null
      }
    return existing.copy(first_delta_to_first_tts_audio_ms = firstDeltaToAudioMs)
  }

  private fun computeHiddenPrepareMs(transitionTimings: TransitionTimings?): Long? {
    if (transitionTimings == null) {
      return null
    }
    transitionTimings.native_prefill_wait_ms?.let { prefillWaitMs ->
      return prefillWaitMs
    }
    val components =
      listOf(
        transitionTimings.native_message_parse_ms,
        transitionTimings.native_render_prompt_ms,
        transitionTimings.native_to_input_data_ms,
        transitionTimings.native_preprocess_contents_ms,
        transitionTimings.native_vision_encode_ms,
      ).filterNotNull()
    if (components.isEmpty()) {
      return null
    }
    return components.sum()
  }

  private fun applyModelLoadSnapshot(snapshot: ModelLoadProgressSnapshot) {
    _uiState.value =
      _uiState.value.copy(
        modelLoadStatus = snapshot.detail,
        modelLoadProgress = snapshot.progressFraction,
        modelLoadDownloadedBytes = snapshot.downloadedBytes,
        modelLoadTotalBytes = snapshot.totalBytes,
      )
  }

  private fun emitProvisioningProgress(
    tracker: ModelLoadProgressTracker,
    progress: ProvisioningProgress,
  ) {
    applyModelLoadSnapshot(tracker.update(progress))
  }

  private fun emitProvisioningPhase(
    tracker: ModelLoadProgressTracker,
    target: ProvisioningTarget,
    phase: ProvisioningPhase,
    detail: String,
  ) {
    emitProvisioningProgress(
      tracker,
      ProvisioningProgress(
        target = target,
        phase = phase,
        detail = detail,
      ),
    )
  }

  fun initializeIfNeeded() {
    if (initialized) return
    initialized = true
    val hasMicFeature =
      appContext.packageManager.hasSystemFeature(android.content.pm.PackageManager.FEATURE_MICROPHONE)
    if (!hasMicFeature) {
      _uiState.value =
        _uiState.value.copy(
          isInitializing = false,
          modelsReady = false,
          speechReady = false,
          speechStatus = "mic_feature_missing",
          modelLoadStatus = "Model load unavailable",
          errorMessage =
            "Microphone hardware missing. Remediation: install on a device with microphone support.",
        )
      return
    }
    Log.i(TAG, "initializeIfNeeded: microphone_feature=$hasMicFeature")
    _uiState.value =
      _uiState.value.copy(
        isInitializing = false,
        initResult = null,
        modelsReady = false,
        speechReady = false,
        speechStatus = "not_loaded",
        backendStatus = "not_loaded",
        modelLoadStatus = "Load models to start",
        modelLoadProgress = null,
        modelLoadDownloadedBytes = 0L,
        modelLoadTotalBytes = 0L,
        errorMessage = null,
      )
  }

  fun loadModels() {
    if (_uiState.value.isInitializing || _uiState.value.modelsReady) {
      return
    }
    if (!initialized) {
      initializeIfNeeded()
    }
    if (_uiState.value.speechStatus == "mic_feature_missing") {
      return
    }

    val progressTracker = ModelLoadProgressTracker()
    _uiState.value =
      _uiState.value.copy(
        isInitializing = true,
        initResult = null,
        modelsReady = false,
        speechReady = false,
        speechStatus = "loading_models",
        backendStatus = "loading_models",
        modelLoadStatus = "Preparing model bootstrap",
        modelLoadProgress = null,
        modelLoadDownloadedBytes = 0L,
        modelLoadTotalBytes = 0L,
        errorMessage = null,
      )

    viewModelScope.launch {
      Log.i(TAG, "loadModels: start")
      val progressListener: (ProvisioningProgress) -> Unit = { progress ->
        emitProvisioningProgress(progressTracker, progress)
      }
      val result = orchestrator.initialize(progressListener)
      if (!result.ok) {
        _uiState.value =
          _uiState.value.copy(
            isInitializing = false,
            initResult = result,
            modelsReady = false,
            backendStatus = "init_failed",
            errorMessage = result.message,
            speechReady = false,
            speechStatus = "init_failed",
            modelLoadStatus = "Load failed",
          )
        return@launch
      }

      runCatching {
        val sttConfig = ensureSpeechRuntimeConfigFile().absolutePath
        val sttModelPath = whisperSttEngine.ensureInitialized(sttConfig, progressListener)
        emitProvisioningPhase(
          progressTracker,
          target = ProvisioningTarget.WHISPER,
          phase = ProvisioningPhase.WARMING_UP,
          detail = "Warming up Whisper speech model",
        )
        val warmupMs = whisperSttEngine.warmup()
        emitProvisioningPhase(
          progressTracker,
          target = ProvisioningTarget.WHISPER,
          phase = ProvisioningPhase.INITIALIZING_RUNTIME,
          detail = "Starting Android text-to-speech",
        )
        ttsSpeaker.ensureInitialized()
        Triple(sttConfig, sttModelPath, warmupMs)
      }.onSuccess { (_, modelPath, warmupMs) ->
        val completedBytes =
          max(_uiState.value.modelLoadDownloadedBytes, _uiState.value.modelLoadTotalBytes)
        _uiState.value =
          _uiState.value.copy(
            isInitializing = false,
            initResult = result,
            modelsReady = true,
            backendStatus = "requested=CPU actual=${result.preferred_backend ?: "unknown"}",
            errorMessage = null,
            speechReady = true,
            speechStatus = "ready model=${File(modelPath).name} warmup_ms=$warmupMs",
            modelLoadStatus = "Models ready",
            modelLoadProgress = 1f,
            modelLoadDownloadedBytes = completedBytes,
            modelLoadTotalBytes = max(_uiState.value.modelLoadTotalBytes, completedBytes),
          )
      }.onFailure { t ->
        Log.e(TAG, "Speech initialization failed", t)
        _uiState.value =
          _uiState.value.copy(
            isInitializing = false,
            initResult = result,
            modelsReady = false,
            backendStatus = "requested=CPU actual=${result.preferred_backend ?: "unknown"}",
            speechReady = false,
            speechStatus = "failed",
            modelLoadStatus = "Load failed",
            errorMessage = t.message ?: "Speech initialization failed",
          )
      }
    }
  }

  fun bindCamera(lifecycleOwner: LifecycleOwner, previewView: PreviewView) {
    orchestrator.bindCamera(lifecycleOwner, previewView) { ready, reason ->
      if (ready) {
        viewModelScope.launch(Dispatchers.IO) {
          runCatching { orchestrator.primePreviewFrameCache() }
            .onFailure { t ->
              Log.w(TAG, "primePreviewFrameCache failed: ${t.message}")
            }
        }
      }
      updateUiState {
        it.copy(
          cameraReady = ready,
          errorMessage = if (ready) null else reason,
        )
      }
    }
  }

  fun onQuestionChanged(question: String) {
    updateUiState { it.copy(question = question) }
  }

  fun ask() {
    startRequest(_uiState.value.question.trim(), shouldAutoSpeak = false, sttDoneTimestampMs = 0L)
  }

  fun startVoiceRecording() {
    streamingTtsCoordinator.abortStreaming()
    val state = _uiState.value
    val requestInFlight = hasActiveRequest()
    Log.i(
      TAG,
      "startVoiceRecording requested: isRecording=${state.isRecordingVoice}, isRunning=${state.isRunning}, isInitializing=${state.isInitializing}, speechReady=${state.speechReady}, requestInFlight=$requestInFlight, uiActiveRequestId=${state.activeRequestId}, nativeActiveRequestId=$activeRequestId, requestStartMs=$requestStartMs",
    )
    if (state.isRecordingVoice || state.isInitializing || state.isTranscribingVoice) {
      Log.w(
        TAG,
        "startVoiceRecording ignored due state guard: isRecording=${state.isRecordingVoice}, isInitializing=${state.isInitializing}, isTranscribing=${state.isTranscribingVoice}",
      )
      return
    }
    if (requestInFlight) {
      val runningRequestId = runningRequestIdOrNull()
      Log.w(
        TAG,
        "startVoiceRecording blocked: request still active requestId=${runningRequestId ?: -1L}",
      )
      updateUiState { current ->
        current.copy(
          errorMessage =
            "A request is still running. Remediation: wait for the current answer to finish before starting a new voice capture.",
          speechStatus = if (current.isSpeaking) current.speechStatus else "request_in_flight",
        )
      }
      return
    }
    if (!state.speechReady) {
      Log.w(TAG, "startVoiceRecording ignored: speech runtime not ready")
      updateUiState {
        it.copy(
          errorMessage =
            "Speech runtime is not ready. Remediation: tap Load Models, wait for provisioning to finish, and retry.",
        )
      }
      return
    }
    val hasMicPermission =
      appContext.checkSelfPermission(Manifest.permission.RECORD_AUDIO) ==
        android.content.pm.PackageManager.PERMISSION_GRANTED
    if (!hasMicPermission) {
      Log.w(TAG, "startVoiceRecording aborted: RECORD_AUDIO permission not granted")
      updateUiState {
        it.copy(
          errorMessage = "Microphone permission not granted. Remediation: grant RECORD_AUDIO permission.",
          speechStatus = "permission_denied",
        )
      }
      return
    }
    voiceCapturePressCoordinator.onStartRequested()

    viewModelScope.launch(Dispatchers.IO) {
      cancelActiveVoicePrefill(reason = "start_voice_recording_reset")

      val voiceSessionId = voiceSessionCounter.incrementAndGet()
      activeVoiceSessionId = voiceSessionId
      val chunkChannel = Channel<FloatArray>(capacity = STT_CHUNK_CHANNEL_CAPACITY)
      voiceChunkChannel = chunkChannel
      isStoppingVoiceCapture = false
      withTelemetry {
        copy(
          startedAtMs = System.currentTimeMillis(),
          sampleCount = 0L,
          speechSampleCount = 0L,
          speechRmsSum = 0f,
          speechChunkCount = 0L,
          maxAbsAmplitude = 0f,
          interimTranscript = "",
          firstChunkMs = -1L,
        )
      }

      val collectorJob =
        launch {
          val interimWindowSampleLimit =
            ((STT_SAMPLE_RATE_HZ.toLong() * STT_INTERIM_WINDOW_MS) / 1000L).toInt().coerceAtLeast(1)
          var lastInterimTranscriptFlushMs = 0L
          var interimWindowSamples = FloatArray(0)
          var interimTranscript = ""
          var speechChunkCountSeen = 0
          val collectorStartedAt = System.currentTimeMillis()
          for (firstChunk in chunkChannel) {
            if (voiceSessionId != activeVoiceSessionId) {
              Log.i(
                TAG,
                "Realtime STT collector stale session ignored collector=$voiceSessionId active=$activeVoiceSessionId",
              )
              break
            }
            var pendingChunk: FloatArray? = firstChunk
            var lastChunkPeak = 0f
            var lastChunkRms = 0f
            while (pendingChunk != null) {
              val chunk = pendingChunk
              val chunkPeak = chunkPeakAmplitude(chunk)
              val chunkRms = chunkRmsAmplitude(chunk)
              lastChunkPeak = chunkPeak
              lastChunkRms = chunkRms
              val isSpeechChunk = chunkPeak >= STT_MIN_SPEECH_PEAK && chunkRms >= STT_MIN_SPEECH_RMS
              if (isSpeechChunk) {
                speechChunkCountSeen += 1
              }
              withTelemetry {
                copy(
                  sampleCount = sampleCount + chunk.size.toLong(),
                  speechSampleCount = speechSampleCount + if (isSpeechChunk) chunk.size.toLong() else 0L,
                  speechRmsSum = speechRmsSum + if (isSpeechChunk) chunkRms else 0f,
                  speechChunkCount = speechChunkCount + if (isSpeechChunk) 1L else 0L,
                  maxAbsAmplitude = max(maxAbsAmplitude, chunkPeak),
                )
              }
              if (isSpeechChunk || interimTranscript.isNotBlank()) {
                interimWindowSamples =
                  appendInterimWindow(interimWindowSamples, chunk, interimWindowSampleLimit)
              }
              pendingChunk = chunkChannel.tryReceive().getOrNull()
            }
            val nowMs = System.currentTimeMillis()
            if (interimWindowSamples.isEmpty()) {
              continue
            }
            if (nowMs - lastInterimTranscriptFlushMs < STT_INTERIM_TRANSCRIPT_INTERVAL_MS) {
              continue
            }
            if (speechChunkCountSeen < 2) {
              continue
            }
            lastInterimTranscriptFlushMs = nowMs

            val transcript: String? =
              runCatching {
                Log.i(
                  TAG,
                  "Realtime STT transcribe start samples=${interimWindowSamples.size} peak=$lastChunkPeak rms=$lastChunkRms",
                )
                whisperSttEngine.transcribe(interimWindowSamples)
              }.getOrElse { t ->
                if (t is CancellationException) {
                  Log.w(TAG, "Realtime STT chunk processing cancelled")
                } else {
                  Log.w(TAG, "Realtime STT chunk failed: ${t.message}")
                }
                null
              }
            if (transcript.isNullOrBlank()) {
              continue
            }
            val hadFirstChunk = currentTelemetry().firstChunkMs >= 0L
            interimTranscript = mergeTranscripts(interimTranscript, transcript)
            val currentMs = System.currentTimeMillis() - collectorStartedAt
            withTelemetry {
              copy(
                interimTranscript = interimTranscript,
                firstChunkMs = if (firstChunkMs < 0) currentMs else firstChunkMs,
              )
            }
            if (!hadFirstChunk) {
              Log.i(
                TAG,
                "Realtime STT first chunk transcript latency_ms=$currentMs",
              )
            }
            Log.i(
              TAG,
              "Realtime STT updated in $currentMs ms: '${transcript.take(80)}'",
            )
            if (voiceSessionId == activeVoiceSessionId) {
              updateUiState { state -> state.copy(question = interimTranscript) }
            }
          }
          Log.i(
            TAG,
            "Realtime STT collector completed in ${System.currentTimeMillis() - collectorStartedAt} ms session=$voiceSessionId",
          )
        }
      voiceChunkCollectorJob = collectorJob

      runCatching {
        updateUiState {
          it.copy(
            isRecordingVoice = true,
            question = "",
            errorMessage = null,
            speechStatus = "recording",
            transitionState = "idle",
            firstTokenLatencyMs = null,
            firstAudioLatencyMs = null,
            hiddenPrepareMs = null,
          )
        }
        stopVoiceFlowInProgress = false
        val startMs = System.currentTimeMillis()
        voiceRecorder.startRecording(
          chunkDurationMs = STT_CHUNK_MS,
          onChunk = { chunk ->
            if (!isStoppingVoiceCapture) {
              val sendResult = chunkChannel.trySend(chunk)
              if (!sendResult.isSuccess) {
                Log.w(
                  TAG,
                  "Realtime chunk queue send failed: isClosed=${sendResult.isClosed}, cause=${sendResult.exceptionOrNull()?.message}",
                )
              }
            }
          },
        )
        val deferredReleaseQueued = voiceCapturePressCoordinator.onRecorderStarted()
        Log.i(TAG, "startVoiceRecording: recorder_started_ms=${System.currentTimeMillis() - startMs}")
        if (deferredReleaseQueued) {
          Log.i(TAG, "startVoiceRecording: draining deferred release after recorder start")
          stopVoiceRecordingAndAsk()
          return@runCatching
        }
        launchVoicePrefill(voiceSessionId)
      }.onFailure { t ->
        Log.w(TAG, "startVoiceRecording failed, resetting recording state", t)
        Log.e(TAG, "startVoiceRecording failed: ${t.message}", t)
        voiceCapturePressCoordinator.onStartFailed()
        cancelActiveVoicePrefill(reason = "start_voice_recording_failed")
        collectorJob.cancel()
        runCatching { chunkChannel.close() }
        voiceChunkChannel = null
        voiceChunkCollectorJob = null
        updateUiState {
          it.copy(
            isRecordingVoice = false,
            speechStatus = "record_failed",
            errorMessage = t.message ?: "Failed to start voice recording",
          )
        }
      }
    }
  }

  fun stopVoiceRecordingAndAsk() {
    Log.i(
      TAG,
      "stopVoiceRecordingAndAsk requested: isRecording=${_uiState.value.isRecordingVoice}, isTranscribing=${_uiState.value.isTranscribingVoice}, hasActiveRecorder=${voiceRecorder.hasActiveRecording()}",
    )
    if (!_uiState.value.isRecordingVoice) {
      val deferred =
        voiceCapturePressCoordinator.onReleaseRequestedWhileRecorderInactive()
      if (deferred) {
        Log.i(TAG, "stopVoiceRecordingAndAsk deferred until recorder start completes")
      }
      return
    }
    if (stopVoiceFlowInProgress) {
      Log.w(TAG, "stopVoiceRecordingAndAsk ignored: stop flow already in progress")
      return
    }
    stopVoiceFlowInProgress = true
    voiceCapturePressCoordinator.reset()

    viewModelScope.launch(Dispatchers.IO) {
      val stopSessionId = activeVoiceSessionId
      updateUiState {
        it.copy(
          isRecordingVoice = false,
          isTranscribingVoice = true,
          speechStatus = "transcribing",
          errorMessage = null,
        )
      }

      val transcriptResult = runCatching {
        val chunkCollector = voiceChunkCollectorJob
        val chunkChannel = voiceChunkChannel
        voiceChunkCollectorJob = null
        voiceChunkChannel = null
        val stopStartMs = System.currentTimeMillis()
        isStoppingVoiceCapture = true
        val hadActiveRecorder = voiceRecorder.hasActiveRecording()
        val telemetryAtStop = currentTelemetry()
        Log.i(TAG, "stopVoiceRecordingAndAsk: stop flow start hasActiveRecorder=$hadActiveRecorder")
        Log.i(
          TAG,
          "stopVoiceRecordingAndAsk: speech telemetry samples=${telemetryAtStop.sampleCount} speech_samples=${telemetryAtStop.speechSampleCount} peak=${telemetryAtStop.maxAbsAmplitude} first_chunk_ms=${telemetryAtStop.firstChunkMs}",
        )

        runCatching { chunkChannel?.close() }
          .onFailure { t ->
            Log.w(TAG, "stopVoiceRecordingAndAsk: failed to close chunk channel", t)
          }
        val samples =
          if (hadActiveRecorder) {
            runCatching { voiceRecorder.stopRecording() }.getOrElse { throw it }
          } else {
            FloatArray(0)
          }
        isStoppingVoiceCapture = false
        Log.i(
          TAG,
          "stopVoiceRecordingAndAsk: recorder stop elapsed_ms=${System.currentTimeMillis() - stopStartMs}",
        )
        val collectorJoined =
          runCatching {
            Log.i(
              TAG,
              "stopVoiceRecordingAndAsk: awaiting collector completion with timeoutMs=$STT_COLLECTOR_JOIN_TIMEOUT_MS",
            )
            withTimeout(STT_COLLECTOR_JOIN_TIMEOUT_MS) {
              chunkCollector?.join()
            }
            true
          }.getOrElse { t ->
            Log.w(
              TAG,
              "stopVoiceRecordingAndAsk: chunk collector exceeded cap",
              t,
            )
            false
          }
        if (!collectorJoined) {
          if (activeVoiceSessionId == stopSessionId) {
            activeVoiceSessionId = voiceSessionCounter.incrementAndGet()
          }
          throw IllegalStateException(
            "Realtime transcription exceeded ${STT_COLLECTOR_JOIN_TIMEOUT_MS}ms cap. Remediation: retry with shorter utterance and verify device CPU headroom.",
          )
        }
        val telemetryAfterCollector = currentTelemetry()

        val minSpeechSamples =
          STT_SAMPLE_RATE_HZ.toLong() * STT_MIN_SPEECH_MS / 1000L
        val fallbackMinSpeechSamples =
          STT_SAMPLE_RATE_HZ.toLong() * STT_MIN_SPEECH_FALLBACK_MS / 1000L
        val avgSpeechRms =
          if (telemetryAfterCollector.speechChunkCount > 0L) {
            telemetryAfterCollector.speechRmsSum / telemetryAfterCollector.speechChunkCount
          } else {
            0f
          }
        val speechRatio =
          if (telemetryAfterCollector.sampleCount > 0L) {
            telemetryAfterCollector.speechSampleCount.toFloat() / telemetryAfterCollector.sampleCount.toFloat()
          } else {
            0f
          }
        val hasLikelySpeech =
          telemetryAfterCollector.maxAbsAmplitude >= STT_MIN_SPEECH_PEAK * 0.85f &&
            telemetryAfterCollector.sampleCount >= minSpeechSamples &&
            (telemetryAfterCollector.speechSampleCount >= maxOf(1L, fallbackMinSpeechSamples / 8) ||
              avgSpeechRms >= STT_MIN_SPEECH_RMS * 1.25f) &&
            speechRatio >= STT_MIN_SPEECH_PCT

        val interimTranscript = telemetryAfterCollector.interimTranscript.trim()
        if (!hadActiveRecorder) {
          throw IllegalStateException(
            "No active recorder. Remediation: restart voice capture flow.",
          )
        }
        if (!hasLikelySpeech) {
          throw IllegalStateException(
            "No clear speech detected. Remediation: hold and speak clearly for at least ${STT_MIN_SPEECH_MS}ms.",
          )
        }
        val trimmedSamples = trimSilenceForFinalTranscription(samples)
        if (trimmedSamples.isEmpty()) {
          throw IllegalStateException(
            "Final audio segment is empty after silence trim. Remediation: hold and speak clearly, then retry.",
          )
        }
        val minSamplesToKeep =
          (samples.size.toFloat() * STT_FINAL_TRIM_MIN_KEEP_RATIO).toInt().coerceAtLeast(1)
        val finalSamples =
          if (trimmedSamples.size < minSamplesToKeep) {
            Log.w(
              TAG,
              "Final trim too aggressive: full_samples=${samples.size} trimmed_samples=${trimmedSamples.size} min_keep=$minSamplesToKeep; using full capture for decode",
            )
            samples
          } else {
            trimmedSamples
          }
        val transcript =
          runCatching {
            val finalStartMs = System.currentTimeMillis()
            whisperSttEngine.transcribe(finalSamples).also {
              val elapsed = System.currentTimeMillis() - finalStartMs
              Log.i(TAG, "Final Whisper transcription in ${elapsed}ms samples=${finalSamples.size}")
              if (elapsed > STT_MAX_TRANSCRIPTION_LATENCY_MS) {
                throw IllegalStateException(
                  "Final Whisper transcription exceeded ${STT_MAX_TRANSCRIPTION_LATENCY_MS}ms cap (elapsed=${elapsed}ms). Remediation: reduce utterance length or use faster model quantization.",
                )
              }
              if (it.isBlank()) {
                throw IllegalStateException(
                  "Final Whisper transcription returned an empty transcript. Remediation: retry with clearer speech.",
                )
              }
            }
          }.getOrElse {
            throw IllegalStateException(
              "Final Whisper transcription failed: ${it.message}",
              it,
            )
          }
        Log.i(
          TAG,
          "stopVoiceRecordingAndAsk: selected transcript source=final full_samples=${samples.size} trimmed_samples=${trimmedSamples.size} decode_samples=${finalSamples.size} interim_chars=${interimTranscript.length} recorder/collector cleanup elapsed_ms=${System.currentTimeMillis() - stopStartMs}",
        )
        if (activeVoiceSessionId == stopSessionId) {
          activeVoiceSessionId = voiceSessionCounter.incrementAndGet()
        }

        transcript
      }.onSuccess { transcript ->
        isStoppingVoiceCapture = false
        if (transcript.trim().isEmpty()) {
          Log.w(TAG, "stopVoiceRecordingAndAsk: transcript is empty; not starting VLM request")
          cancelActiveVoicePrefill(reason = "empty_transcript")
          updateUiState {
            it.copy(
              isTranscribingVoice = false,
              speechStatus = "ready",
              isRecordingVoice = false,
            )
          }
          return@onSuccess
        }

        val transcriptPreview =
          if (transcript.length <= 120) {
            transcript
          } else {
            transcript.substring(0, 120)
        }
        Log.i(TAG, "Voice transcription success: '${transcriptPreview}'")
        updateUiState {
          it.copy(
            isTranscribingVoice = false,
            question = transcript,
            speechStatus = "transcribed",
          )
        }
        val (voicePrefillHandle, voicePrefillFailureReason) = consumeReadyVoicePrefill()
        val sttDoneAtMs = System.currentTimeMillis()
        startRequest(
          transcript,
          shouldAutoSpeak = true,
          sttDoneTimestampMs = sttDoneAtMs,
          voicePrefillHandle = voicePrefillHandle,
          voicePrefillFailureReason = voicePrefillFailureReason,
        )
      }.onFailure { t ->
        Log.e(TAG, "Voice transcription failed", t)
        isStoppingVoiceCapture = false
        if (activeVoiceSessionId == stopSessionId) {
          activeVoiceSessionId = voiceSessionCounter.incrementAndGet()
        }
        runCatching { voiceChunkCollectorJob?.cancel() }
        runCatching { voiceChunkChannel?.close() }
        cancelActiveVoicePrefill(reason = "voice_transcription_failed")
        updateUiState {
          it.copy(
            isTranscribingVoice = false,
            isRecordingVoice = false,
            speechStatus = "transcribe_failed",
            transitionState = "idle",
            errorMessage = t.message ?: "Voice transcription failed",
          )
        }
      }.also {
        stopVoiceFlowInProgress = false
      }
    }
  }

  private fun mergeTranscripts(previous: String, incoming: String): String {
    val normalized =
      incoming
        .replace("\n", " ")
        .replace(Regex("\\s+"), " ")
        .trim()
    if (normalized.isBlank()) {
      return previous
    }

    if (previous.isBlank()) {
      return normalized
    }

    val prevWords = previous.split(" ")
    val incomingWords = normalized.split(" ")
    val maxOverlap = max(1, minOf(4, prevWords.size, incomingWords.size))
    for (overlap in maxOverlap downTo 1) {
      val prevSuffix = prevWords.takeLast(overlap).joinToString(" ")
      val incomingPrefix = incomingWords.take(overlap).joinToString(" ")
      if (prevSuffix.equals(incomingPrefix, ignoreCase = true)) {
        val merged =
          (prevWords + incomingWords.subList(overlap, incomingWords.size)).joinToString(" ")
        return merged.ifEmpty { previous }
      }
    }
    return "${previous} ${normalized}"
  }

  fun cancel() {
    activeVoiceSessionId = voiceSessionCounter.incrementAndGet()
    voiceCapturePressCoordinator.reset()
    streamingTtsCoordinator.abortStreaming()
    val prefillSessionId = activeVoicePrefillSessionId
    runCatching { activeVoicePrefillJob?.cancel() }
    runCatching { orchestrator.cancelVoicePrefill(prefillSessionId) }
    activeVoicePrefillJob = null
    activeVoicePrefillSessionId = null
    activeVoicePrefillHandle = null
    activeVoicePrefillFailure = null
    val requestId = runningRequestIdOrNull()
    if (requestId != null) {
      val cancelled = orchestrator.cancel(requestId)
      updateUiState {
        it.copy(
          isRunning = false,
          activeRequestId = null,
          errorMessage = if (cancelled) "Request cancelled" else "No active request to cancel",
        )
      }
    }

    viewModelScope.launch(Dispatchers.IO) {
      runCatching { voiceChunkCollectorJob?.cancel() }
      runCatching { voiceChunkChannel?.close() }
      runCatching { voiceChunkCollectorJob = null }
      runCatching { voiceChunkChannel = null }
      runCatching { voiceRecorder.cancelRecording() }
      runCatching { ttsSpeaker.stop() }
    }

    updateUiState {
      it.copy(
        isRecordingVoice = false,
        isTranscribingVoice = false,
        isSpeaking = false,
        transitionState = "idle",
        firstTokenLatencyMs = null,
        firstAudioLatencyMs = null,
        hiddenPrepareMs = null,
      )
    }
    if (
      requestStartMs > 0L ||
        vlmFirstTokenMs > 0L ||
        vlmFirstTokenAbsoluteMs > 0L ||
        activeRequestId > 0L ||
        sttFinalDoneMs > 0L
    ) {
      requestStartMs = 0L
      vlmFirstTokenMs = 0L
      vlmFirstTokenAbsoluteMs = 0L
      activeRequestId = -1L
      ttsTimingRequestId = -1L
      sttFinalDoneMs = 0L
      ttsFirstChunkQueuedMs = 0L
      ttsAudioStartMs = 0L
    }
    autoSpeakOnDone = false
  }

  fun runBenchmark() {
    val question = _uiState.value.question.trim().ifEmpty { "Describe what you see." }
    if (_uiState.value.benchmarkRunning) return
    if (_uiState.value.initResult?.ok != true) {
      _uiState.value =
        _uiState.value.copy(
          errorMessage =
            _uiState.value.initResult?.message
              ?: "Runtime is not initialized. Remediation: restart app and complete initialization.",
        )
      return
    }
    if (!_uiState.value.cameraReady || !orchestrator.isCameraReady()) {
      _uiState.value =
        _uiState.value.copy(
          errorMessage =
            orchestrator.cameraNotReadyReason()
              ?: "Camera is not ready. Remediation: wait for preview initialization before running benchmark.",
        )
      return
    }

    _uiState.value =
      _uiState.value.copy(
        benchmarkRunning = true,
        benchmarkProgress = "Starting benchmark...",
        benchmarkSummary = "",
        benchmarkExportStatus = "",
        errorMessage = null,
      )

    viewModelScope.launch(Dispatchers.IO) {
      runCatching {
        Log.i(TAG, "benchmark: start question='${question.take(80)}'")
        orchestrator.runTenRunBenchmark(
          question = question,
          onProgress = { index, total ->
            _uiState.value = _uiState.value.copy(benchmarkProgress = "Run $index/$total")
          },
          onEvent = { event ->
            if (event.type == VqaEventType.ERROR) {
              _uiState.value = _uiState.value.copy(errorMessage = event.error?.message)
            }
          },
        )
      }.onSuccess { summary ->
        Log.i(TAG, "benchmark: done benchmark_id=${summary.benchmark_id}")
        _uiState.value =
          _uiState.value.copy(
            benchmarkRunning = false,
            benchmarkProgress = "",
            benchmarkSummary =
              "runs=${summary.run_count}, avg_ttft_ms=${"%.2f".format(summary.avg_ttft_ms)}, avg_decode_tps=${"%.2f".format(summary.avg_decode_toks_per_sec)}, avg_total_ms=${"%.2f".format(summary.avg_total_ms)}",
          )
      }.onFailure { t ->
        Log.e(TAG, "benchmark failed: ${t.message}", t)
        _uiState.value =
          _uiState.value.copy(
            benchmarkRunning = false,
            benchmarkProgress = "",
            errorMessage = t.message ?: "Benchmark failed",
          )
      }
    }
  }

  fun exportLatestBenchmark() {
    if (_uiState.value.benchmarkRunning || _uiState.value.isRunning) {
      _uiState.value =
        _uiState.value.copy(
          errorMessage = "Cannot export while a request is running. Remediation: wait for current run to finish.",
        )
      return
    }
    viewModelScope.launch(Dispatchers.IO) {
      runCatching { orchestrator.exportLatestBenchmarkReport() }
        .onSuccess { (jsonFile, textFile) ->
          _uiState.value =
            _uiState.value.copy(
              benchmarkExportStatus =
                "Exported benchmark reports:\n${jsonFile.absolutePath}\n${textFile.absolutePath}",
              errorMessage = null,
            )
        }
        .onFailure { t ->
          _uiState.value =
            _uiState.value.copy(
              benchmarkExportStatus = "",
              errorMessage = t.message ?: "Benchmark export failed",
            )
        }
    }
  }

  override fun onCleared() {
    super.onCleared()
    voiceCapturePressCoordinator.reset()
    runCatching { streamingTtsCoordinator.abortStreaming() }
    runCatching { activeVoicePrefillJob?.cancel() }
    runCatching { orchestrator.cancelVoicePrefill(activeVoicePrefillSessionId) }
    activeVoicePrefillJob = null
    activeVoicePrefillSessionId = null
    activeVoicePrefillHandle = null
    activeVoicePrefillFailure = null
    runBlocking {
      runCatching { voiceChunkCollectorJob?.cancel() }
      runCatching { voiceChunkChannel?.close() }
      runCatching { voiceRecorder.cancelRecording() }
      runCatching { whisperSttEngine.release() }
      runCatching { ttsSpeaker.release() }
      voiceChunkCollectorJob = null
      voiceChunkChannel = null
    }
    orchestrator.shutdown()
  }

  private fun startRequest(
    question: String,
    shouldAutoSpeak: Boolean,
    sttDoneTimestampMs: Long,
    voicePrefillHandle: VoicePrefillHandle? = null,
    voicePrefillFailureReason: String? = null,
  ) {
    if (question.isEmpty()) {
      updateUiState { it.copy(errorMessage = "Question cannot be empty") }
      return
    }
    if (hasActiveRequest()) {
      updateUiState {
        it.copy(
          errorMessage =
            "A request is already running. Remediation: wait for the current answer to finish before starting another request.",
        )
      }
      return
    }
    if (_uiState.value.initResult?.ok != true) {
      updateUiState {
        it.copy(
          errorMessage =
            _uiState.value.initResult?.message
              ?: "Runtime is not initialized. Remediation: restart app and complete initialization.",
        )
      }
      return
    }
    if (!_uiState.value.cameraReady || !orchestrator.isCameraReady()) {
      updateUiState {
        it.copy(
          errorMessage =
            orchestrator.cameraNotReadyReason()
              ?: "Camera is not ready. Remediation: wait for preview initialization before requesting VQA.",
        )
      }
      return
    }

    streamingTtsCoordinator.abortStreaming()
    if (shouldAutoSpeak) {
      streamingTtsCoordinator.startSession()
    }
    autoSpeakOnDone = shouldAutoSpeak
    sttFinalDoneMs = sttDoneTimestampMs
    ttsFirstChunkQueuedMs = 0L
    ttsAudioStartMs = 0L
    requestStartMs = System.currentTimeMillis()
    vlmFirstTokenMs = 0L
    vlmFirstTokenAbsoluteMs = 0L
    activeRequestId = -1L
    ttsTimingRequestId = -1L

    updateUiState {
      it.copy(
        answer = "",
        fallbackReason = voicePrefillFailureReason,
        metricsJson = "",
        errorMessage = null,
        isRunning = true,
        isSpeaking = false,
        speechStatus = "thinking",
        transitionState = "thinking",
        firstTokenLatencyMs = null,
        firstAudioLatencyMs = null,
        hiddenPrepareMs = null,
      )
    }

    viewModelScope.launch(Dispatchers.IO) {
      try {
        Log.i(
          TAG,
          "request_start_ms=$requestStartMs question='${question.take(80)}' autoSpeak=$shouldAutoSpeak stt_final_done_ms=$sttDoneTimestampMs prefill_session=${voicePrefillHandle?.voiceSessionId ?: "none"}",
        )
        val requestId =
          orchestrator.runSingleQuestion(
            question = question,
            sttFinalDoneMs = sttFinalDoneMs,
            voicePrefillSessionId = voicePrefillHandle?.voiceSessionId,
          ) { event ->
            handleEvent(event)
          }
        activeRequestId = requestId
        ttsTimingRequestId = requestId
        Log.i(TAG, "ask: started requestId=$requestId")
        updateUiState { state -> state.copy(isRunning = true, activeRequestId = requestId) }
      } catch (t: Throwable) {
        Log.e(TAG, "ask failed: ${t.message}", t)
        updateUiState {
          it.copy(
            isRunning = false,
            activeRequestId = null,
            errorMessage = t.message ?: "Request failed",
          )
        }
        runCatching { orchestrator.cancelVoicePrefill(voicePrefillHandle?.voiceSessionId) }
        autoSpeakOnDone = false
        requestStartMs = 0L
        vlmFirstTokenMs = 0L
        vlmFirstTokenAbsoluteMs = 0L
        activeRequestId = -1L
        ttsTimingRequestId = -1L
        sttFinalDoneMs = 0L
        ttsFirstChunkQueuedMs = 0L
        ttsAudioStartMs = 0L
      }
    }
  }

  private fun handleEvent(event: VqaEvent) {
    if (activeRequestId > 0L && event.request_id != activeRequestId) {
      Log.w(
        TAG,
        "handleEvent: ignoring stale event request_id=${event.request_id} activeRequestId=$activeRequestId",
      )
      return
    }
    when (event.type) {
      VqaEventType.START -> {
        Log.i(
          TAG,
          "VQA START request_id=${event.request_id} backend_requested=${event.backend_status?.backend_config_requested} backend_actual=${event.backend_status?.backend_config_actual}",
        )
        updateUiState { state ->
          state.copy(
            backendStatus =
              "requested=${event.backend_status?.backend_config_requested} actual=${event.backend_status?.backend_config_actual}",
            transitionState = "thinking",
            speechStatus = if (autoSpeakOnDone) "thinking" else state.speechStatus,
          )
        }
      }

      VqaEventType.TOKEN -> {
        val token = event.token.orEmpty()
        if (vlmFirstTokenMs <= 0L && requestStartMs > 0L) {
          val nowMs = System.currentTimeMillis()
          vlmFirstTokenMs = nowMs - requestStartMs
          vlmFirstTokenAbsoluteMs = nowMs
          Log.i(TAG, "VQA first token latency_ms=$vlmFirstTokenMs request_id=${event.request_id}")
        }
        updateUiState { state ->
          state.copy(
            answer = state.answer + token,
            firstTokenLatencyMs = if (vlmFirstTokenMs > 0L) vlmFirstTokenMs else null,
            transitionState = "answering_stream",
            speechStatus = if (autoSpeakOnDone) "answering_stream" else state.speechStatus,
          )
        }
        if (autoSpeakOnDone) {
          streamingTtsCoordinator.appendDelta(token)
        }
      }

      VqaEventType.FALLBACK -> {
        updateUiState { state ->
          state.copy(
            fallbackReason = event.fallback?.fallback_reason,
            backendStatus =
              "requested=${event.backend_status?.backend_config_requested} actual=${event.backend_status?.backend_config_actual}",
          )
        }
      }

      VqaEventType.METRICS -> {
        val metricsJson =
          event.metrics?.let { json.encodeToString(com.qidk.fastvlm.core.model.VqaMetrics.serializer(), it) }
            ?: ""
        updateUiState { state ->
          state.copy(
            metricsJson = metricsJson,
            hiddenPrepareMs = computeHiddenPrepareMs(event.metrics?.transition_timings),
          )
        }
        if (event.metrics != null && (ttsFirstChunkQueuedMs > 0L || ttsAudioStartMs > 0L)) {
          updateTransitionTimingsForRequest(event.request_id) { existing ->
            existing.copy(
              tts_first_chunk_queued_ms =
                if (ttsFirstChunkQueuedMs > 0L) {
                  ttsFirstChunkQueuedMs
                } else {
                  existing.tts_first_chunk_queued_ms
                },
              tts_audio_start_ms =
                if (ttsAudioStartMs > 0L) {
                  ttsAudioStartMs
                } else {
                  existing.tts_audio_start_ms
                },
            )
          }
        }
      }

      VqaEventType.DONE -> {
        val doneMs = if (requestStartMs > 0L) System.currentTimeMillis() - requestStartMs else 0L
        Log.i(
          TAG,
          "VQA DONE request_id=${event.request_id} latency_ms=$doneMs first_token_ms=$vlmFirstTokenMs answer_chars=${_uiState.value.answer.length} answer_preview='${_uiState.value.answer.take(200)}'",
        )
        updateUiState { state ->
          state.copy(
            isRunning = false,
            activeRequestId = null,
            transitionState =
              if (state.isSpeaking) {
                "speaking_live"
              } else {
                "idle"
              },
          )
        }
        if (ttsFirstChunkQueuedMs > 0L || ttsAudioStartMs > 0L) {
          updateTransitionTimingsForRequest(event.request_id) { existing ->
            existing.copy(
              tts_first_chunk_queued_ms =
                if (ttsFirstChunkQueuedMs > 0L) {
                  ttsFirstChunkQueuedMs
                } else {
                  existing.tts_first_chunk_queued_ms
                },
              tts_audio_start_ms =
                if (ttsAudioStartMs > 0L) {
                  ttsAudioStartMs
                } else {
                  existing.tts_audio_start_ms
                },
            )
          }
        }
        requestStartMs = 0L
        vlmFirstTokenMs = 0L
        vlmFirstTokenAbsoluteMs = 0L
        activeRequestId = -1L
        ttsTimingRequestId = event.request_id
        sttFinalDoneMs = 0L
        val shouldSpeak = autoSpeakOnDone
        autoSpeakOnDone = false
        if (shouldSpeak) {
          streamingTtsCoordinator.finishStreaming()
        }
      }

      VqaEventType.ERROR -> {
        Log.e(TAG, "VQA ERROR request_id=${event.request_id} message=${event.error?.message}")
        val shouldSpeakPartial = autoSpeakOnDone && _uiState.value.answer.isNotBlank()
        autoSpeakOnDone = false
        updateUiState { state ->
          state.copy(
            isRunning = false,
            activeRequestId = null,
            errorMessage = event.error?.message ?: "Inference failed",
            transitionState =
              if (state.isSpeaking) {
                "speaking_live"
              } else {
                "idle"
              },
          )
        }
        requestStartMs = 0L
        vlmFirstTokenMs = 0L
        vlmFirstTokenAbsoluteMs = 0L
        activeRequestId = -1L
        ttsTimingRequestId = event.request_id
        sttFinalDoneMs = 0L
        if (shouldSpeakPartial) {
          Log.i(
            TAG,
            "VQA ERROR request_id=${event.request_id}: finishing partial TTS answer_chars=${_uiState.value.answer.length}",
          )
          streamingTtsCoordinator.finishStreaming()
        } else {
          streamingTtsCoordinator.abortStreaming()
        }
      }
    }
  }

  private fun chunkPeakAmplitude(chunk: FloatArray): Float {
    var peak = 0f
    for (sample in chunk) {
      val abs = sample.absoluteValue
      if (abs > peak) {
        peak = abs
      }
    }
    return peak
  }

  private fun chunkRmsAmplitude(chunk: FloatArray): Float {
    if (chunk.isEmpty()) {
      return 0f
    }
    var sumSquares = 0.0
    for (sample in chunk) {
      val abs = sample.absoluteValue.toDouble()
      sumSquares += abs * abs
    }
    return sqrt(sumSquares / chunk.size.toDouble()).toFloat()
  }

  private fun appendInterimWindow(
    existing: FloatArray,
    incoming: FloatArray,
    maxSamples: Int,
  ): FloatArray {
    if (incoming.isEmpty()) {
      return existing
    }
    val merged = FloatArray(existing.size + incoming.size)
    System.arraycopy(existing, 0, merged, 0, existing.size)
    System.arraycopy(incoming, 0, merged, existing.size, incoming.size)
    return if (merged.size <= maxSamples) {
      merged
    } else {
      merged.copyOfRange(merged.size - maxSamples, merged.size)
    }
  }

  private fun trimSilenceForFinalTranscription(samples: FloatArray): FloatArray {
    if (samples.isEmpty()) {
      return samples
    }
    var peak = 0f
    for (sample in samples) {
      val abs = sample.absoluteValue
      if (abs > peak) {
        peak = abs
      }
    }
    if (peak <= 0f) {
      return FloatArray(0)
    }
    val threshold =
      (peak * STT_FINAL_TRIM_THRESHOLD_RATIO).coerceIn(STT_FINAL_TRIM_ABS_MIN, STT_FINAL_TRIM_ABS_MAX)
    var start = 0
    while (start < samples.size && samples[start].absoluteValue < threshold) {
      start += 1
    }
    var end = samples.size - 1
    while (end >= start && samples[end].absoluteValue < threshold) {
      end -= 1
    }
    if (start > end) {
      return FloatArray(0)
    }
    return samples.copyOfRange(start, end + 1)
  }

  private fun ensureSpeechRuntimeConfigFile(): File {
    val configDir = File(appContext.filesDir, "configs")
    if (!configDir.exists() && !configDir.mkdirs()) {
      throw IllegalStateException(
        "Failed to create speech config dir '${configDir.absolutePath}'. Remediation: free app storage and retry.",
      )
    }

    val configFile = File(configDir, "whisper_stt.json")
    appContext.assets.open("whisper_stt.json").use { input ->
      configFile.outputStream().use { output ->
        input.copyTo(output)
      }
    }
    return configFile
  }
  
}
