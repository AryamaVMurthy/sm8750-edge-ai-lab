// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/vendors/qualcomm/core/backends/gpu_backend.h"

#include <optional>
#include <utility>
#include <vector>

#include "absl/types/span.h"  // from @com_google_absl
#include "litert/vendors/qualcomm/core/backends/qnn_backend.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/core/schema/soc_table.h"
#include "litert/vendors/qualcomm/core/utils/log.h"
#include "QnnBackend.h"  // from @qairt
#include "QnnInterface.h"  // from @qairt

namespace qnn {

GpuBackend::GpuBackend(const QNN_INTERFACE_VER_TYPE* qnn_api)
    : QnnBackend(qnn_api) {}

GpuBackend::~GpuBackend() = default;

bool GpuBackend::Init(const Options& options,
                      std::optional<::qnn::SocInfo> soc_info) {
  auto local_log_handle = CreateLogHandle(options.GetLogLevel());
  if (!local_log_handle && options.GetLogLevel() != ::qnn::LogLevel::kOff) {
    QNN_LOG_ERROR("Failed to create GPU log handle!");
    return false;
  }

  std::vector<const QnnBackend_Config_t*> backend_configs;
  backend_configs.emplace_back(nullptr);

  auto local_backend_handle = CreateBackendHandle(
      local_log_handle.get(), absl::MakeSpan(backend_configs));
  if (!local_backend_handle) {
    QNN_LOG_ERROR("Failed to create GPU backend handle!");
    return false;
  }

  log_handle_ = std::move(local_log_handle);
  backend_handle_ = std::move(local_backend_handle);
  return true;
}

}  // namespace qnn
