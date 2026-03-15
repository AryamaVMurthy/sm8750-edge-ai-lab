// Copyright 2025 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "runtime/core/session_factory.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "runtime/components/embedding_lookup/embedding_lookup_manager.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/tokenizer.h"
#include "runtime/core/session_basic.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/audio_executor.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/vision_executor.h"
#include "runtime/framework/threadpool.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/status_macros.h"  // IWYU pragma: keep

namespace litert::lm {

namespace {

constexpr char kDisablePromptEmbeddingLookupManagerEnv[] =
    "LITERT_LM_DISABLE_PROMPT_EMBEDDING_LOOKUP_MANAGER";

bool DisablePromptEmbeddingLookupManager() {
  const char* value = std::getenv(kDisablePromptEmbeddingLookupManagerEnv);
  return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
}

}  // namespace

absl::StatusOr<std::unique_ptr<Engine::Session>> InitializeSessionBasic(
    LlmExecutor* executor, Tokenizer* tokenizer,
    VisionExecutor* vision_executor, AudioExecutor* audio_executor,
    ModelResources* model_resources,
    const SessionConfig& session_config,
    std::optional<BenchmarkInfo> benchmark_info,
    ThreadPool* absl_nonnull worker_thread_pool) {
  std::unique_ptr<EmbeddingLookupManager> prompt_embedding_lookup_manager =
      nullptr;
  if (model_resources != nullptr) {
    auto text_embedder_model =
        model_resources->GetTFLiteModel(ModelType::kTfLiteEmbedder);
    if (text_embedder_model.ok() && !DisablePromptEmbeddingLookupManager()) {
      ASSIGN_OR_RETURN(prompt_embedding_lookup_manager,
                       EmbeddingLookupManager::Create(
                           *text_embedder_model,
                           /*fully_supports_multi_modal=*/false));
    } else if (text_embedder_model.ok()) {
      ABSL_LOG(WARNING) << kDisablePromptEmbeddingLookupManagerEnv
                        << " is set: skipping prompt embedding lookup manager "
                           "creation in SessionFactory.";
    }
  }
  auto session =
      SessionBasic::Create(executor, tokenizer, vision_executor, audio_executor,
                           std::move(prompt_embedding_lookup_manager),
                           session_config, benchmark_info, worker_thread_pool);
  return session;
}

}  // namespace litert::lm
