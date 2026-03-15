#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_QUALCOMM_NPU_OPTIONS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_QUALCOMM_NPU_OPTIONS_H_

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_qualcomm_options.h"

namespace litert::lm {

constexpr absl::string_view kQualcommGpuBackendName = "qnn";

::litert::Expected<void> ConfigureDefaultQualcommNpuLiteRtOptions(
    ::litert::Options& options);

::litert::Expected<::litert::Options> CreateDefaultQualcommNpuLiteRtOptions();

::litert::Expected<::litert::qualcomm::QualcommOptions>
CreateDefaultQualcommNpuOptions();

::litert::Expected<void> ConfigureDefaultQualcommGpuLiteRtOptions(
    ::litert::Options& options);

::litert::Expected<::litert::Options> CreateDefaultQualcommGpuLiteRtOptions();

::litert::Expected<::litert::qualcomm::QualcommOptions>
CreateDefaultQualcommGpuOptions();

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_EXECUTOR_QUALCOMM_NPU_OPTIONS_H_
