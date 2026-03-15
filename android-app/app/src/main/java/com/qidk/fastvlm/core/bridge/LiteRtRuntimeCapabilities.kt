package com.qidk.fastvlm.core.bridge

import com.qidk.fastvlm.BuildConfig

internal data class LiteRtRuntimeCapabilities(
  val supportsTurnOptions: Boolean,
  val supportsSafeConversationCancel: Boolean,
) {
  fun supportsConversationVoicePrefill(): Boolean {
    return supportsTurnOptions && supportsSafeConversationCancel
  }
}

internal fun currentLiteRtRuntimeCapabilities(): LiteRtRuntimeCapabilities {
  return LiteRtRuntimeCapabilities(
    supportsTurnOptions = BuildConfig.LITERT_RUNTIME_SUPPORTS_TURN_OPTIONS,
    supportsSafeConversationCancel = BuildConfig.LITERT_RUNTIME_SUPPORTS_SAFE_CONVERSATION_CANCEL,
  )
}

internal fun voicePrefillUnavailableReason(
  capabilities: LiteRtRuntimeCapabilities,
): String? {
  if (capabilities.supportsConversationVoicePrefill()) {
    return null
  }
  val missingRequirements = buildList {
    if (!capabilities.supportsTurnOptions) {
      add("turn-level message options")
    }
    if (!capabilities.supportsSafeConversationCancel) {
      add("safe async conversation cancellation")
    }
  }.joinToString(separator = " + ")
  return "Voice prefill disabled for this build: packaged LiteRT runtime lacks $missingRequirements. Remediation: rebuild liblitertlm_jni.so with matching turn-options and safe-cancel support."
}
