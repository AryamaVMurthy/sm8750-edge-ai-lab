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

#include "runtime/executor/llm_litert_compiled_model_cache_utils.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::testing::litert::IsError;
using ::testing::litert::IsOkAndHolds;
using ::testing::status::StatusIs;

TEST(LlmLiteRtCompiledModelCacheUtilsTest,
     TriggerTokenDeletionFromKvcacheTest_Success) {
  EXPECT_THAT(ShouldDeleteKVCacheTokens(/*current_step=*/10,
                                        /*start_position=*/1,
                                        /*context_size=*/10),
              IsOkAndHolds(true));
  EXPECT_THAT(ShouldDeleteKVCacheTokens(/*current_step=*/10,
                                        /*start_position=*/5,
                                        /*context_size=*/10),
              IsOkAndHolds(false));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest,
     DeleteTokensFromKvcacheTest_Failure) {
  std::vector<float> data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  LITERT_ASSERT_OK_AND_ASSIGN(auto tensor_buffer1,
                              CopyToTensorBuffer<float>(data, {1, 1, 2, 5}));
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      input_kv_cache_buffers;
  input_kv_cache_buffers.try_emplace("cache_", std::move(tensor_buffer1));
  EXPECT_THAT(
      DeleteTokensFromKvCache(&input_kv_cache_buffers,
                              /*num_tokens_to_drop=*/1,
                              /*init_tokens_to_retain=*/1),
      IsError(kLiteRtStatusErrorInvalidArgument, "Unsupported input name."));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest,
     DeleteTokensFromKvcacheTest_Success) {
  std::vector<float> data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  LITERT_ASSERT_OK_AND_ASSIGN(auto tensor_buffer,
                              CopyToTensorBuffer<float>(data, {1, 1, 5, 2}));

  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      input_kv_cache_buffers;
  input_kv_cache_buffers.try_emplace("cache_k_", std::move(tensor_buffer));

  LITERT_ASSERT_OK(DeleteTokensFromKvCache(&input_kv_cache_buffers,
                                           /*num_tokens_to_drop=*/2,
                                           /*init_tokens_to_retain=*/1));

  // After dropping 2 tokens after the first one, we expect data from tokens 3
  // and 4 to be moved to the positions of tokens 1 and 2. The rest of the
  // buffer is zeroed out.
  const ::litert::TensorBuffer& result_tensor =
      input_kv_cache_buffers.at("cache_k_");
  LITERT_ASSERT_OK_AND_ASSIGN(auto tensor_type, result_tensor.TensorType());
  EXPECT_THAT(tensor_type.Layout().Dimensions(),
              testing::ElementsAre(1, 1, 5, 2));

  LITERT_ASSERT_OK_AND_ASSIGN(auto result_data,
                              CopyFromTensorBuffer<float>(result_tensor));
  EXPECT_THAT(result_data,
              testing::ElementsAreArray({1.0f, 2.0f, 7.0f, 8.0f, 9.0f, 10.0f,
                                         0.0f, 0.0f, 0.0f, 0.0f}));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest, DeleteTokensIfNeededTest_Success) {
  std::vector<float> data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  LITERT_ASSERT_OK_AND_ASSIGN(auto tensor_buffer,
                              CopyToTensorBuffer<float>(data, {1, 1, 5, 2}));
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer>
      input_kv_cache_buffers;
  input_kv_cache_buffers.try_emplace("cache_k_", std::move(tensor_buffer));
  int start_position = 0;
  EXPECT_THAT(DeleteTokensIfNeeded(&input_kv_cache_buffers,
                                   /*num_tokens_to_drop=*/2,
                                   /*init_tokens_to_retain=*/1,
                                   /*current_step=*/4, start_position,
                                   /*context_size=*/5),
              IsOkAndHolds(true));
  EXPECT_EQ(start_position, 2);
  const ::litert::TensorBuffer& result_tensor =
      input_kv_cache_buffers.at("cache_k_");
  LITERT_ASSERT_OK_AND_ASSIGN(auto result_data,
                              CopyFromTensorBuffer<float>(result_tensor));
  // After dropping 2 tokens (4 elements) and retaining the first token,
  // the data should be:
  // Token 0: {1, 2} (Retained)
  // Token 1: {7, 8} (Original Token 3)
  // Token 2: {9, 10} (Original Token 4)
  // Tokens 3 & 4: {0, 0} (Zeroed out)
  EXPECT_THAT(result_data,
              testing::ElementsAreArray({1.0f, 2.0f, 7.0f, 8.0f, 9.0f, 10.0f,
                                         0.0f, 0.0f, 0.0f, 0.0f}));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest, ExpandBufferMiddleDim) {
  std::vector<float> src_data = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int> src_shape = {2, 2, 2};
  std::vector<int> dst_shape = {2, 4, 2};
  std::vector<float> dst_data(16);
  ASSERT_OK(ExpandBuffer(reinterpret_cast<const uint8_t*>(src_data.data()),
                         src_shape, reinterpret_cast<uint8_t*>(dst_data.data()),
                         dst_shape, sizeof(float)));
  EXPECT_THAT(dst_data, testing::ElementsAreArray(
                            {1.0f, 2.0f, 3.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                             5.0f, 6.0f, 7.0f, 8.0f, 0.0f, 0.0f, 0.0f, 0.0f}));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest, ExpandBufferLastDim) {
  std::vector<int> src_data = {1, 2, 3, 4};
  std::vector<int> src_shape = {2, 2};
  std::vector<int> dst_shape = {2, 4};
  std::vector<int> dst_data(8);
  ASSERT_OK(ExpandBuffer(reinterpret_cast<const uint8_t*>(src_data.data()),
                         src_shape, reinterpret_cast<uint8_t*>(dst_data.data()),
                         dst_shape, sizeof(int)));
  EXPECT_THAT(dst_data, testing::ElementsAreArray({1, 2, 0, 0, 3, 4, 0, 0}));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest, ExpandBufferFirstDim) {
  std::vector<int> src_data = {1, 2, 3, 4};
  std::vector<int> src_shape = {2, 2};
  std::vector<int> dst_shape = {4, 2};
  std::vector<int> dst_data(8);
  ASSERT_OK(ExpandBuffer(reinterpret_cast<const uint8_t*>(src_data.data()),
                         src_shape, reinterpret_cast<uint8_t*>(dst_data.data()),
                         dst_shape, sizeof(int)));
  EXPECT_THAT(dst_data, testing::ElementsAreArray({1, 2, 3, 4, 0, 0, 0, 0}));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest, ExpandBufferDifferentRank) {
  std::vector<int> src_data = {1, 2};
  std::vector<int> src_shape = {2};
  std::vector<int> dst_shape = {2, 1};
  std::vector<int> dst_data(2);
  EXPECT_THAT(
      ExpandBuffer(reinterpret_cast<const uint8_t*>(src_data.data()), src_shape,
                   reinterpret_cast<uint8_t*>(dst_data.data()), dst_shape,
                   sizeof(int)),
      StatusIs(absl::StatusCode::kInternal));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest, ExpandBufferMultipleDifferentDims) {
  std::vector<int> src_data = {1, 2};
  std::vector<int> src_shape = {1, 2};
  std::vector<int> dst_shape = {2, 3};
  std::vector<int> dst_data(6);
  EXPECT_THAT(
      ExpandBuffer(reinterpret_cast<const uint8_t*>(src_data.data()), src_shape,
                   reinterpret_cast<uint8_t*>(dst_data.data()), dst_shape,
                   sizeof(int)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "Tensors differ in more than one dimension."));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest, ExpandBufferSmallerDestDim) {
  std::vector<int> src_data = {1, 2, 3, 4};
  std::vector<int> src_shape = {2, 2};
  std::vector<int> dst_shape = {1, 2};
  std::vector<int> dst_data(2);
  EXPECT_THAT(
      ExpandBuffer(reinterpret_cast<const uint8_t*>(src_data.data()), src_shape,
                   reinterpret_cast<uint8_t*>(dst_data.data()), dst_shape,
                   sizeof(int)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "Destination tensor dimension is smaller than source "
               "along an axis."));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest, ExpandBufferNoExpansionAxis) {
  std::vector<int> src_data = {1, 2, 3, 4};
  std::vector<int> src_shape = {2, 2};
  std::vector<int> dst_shape = {2, 2};
  std::vector<int> dst_data(4);
  EXPECT_THAT(
      ExpandBuffer(reinterpret_cast<const uint8_t*>(src_data.data()), src_shape,
                   reinterpret_cast<uint8_t*>(dst_data.data()), dst_shape,
                   sizeof(int)),
      StatusIs(absl::StatusCode::kInvalidArgument, "No expansion axis found."));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest, ClearTensorBufferTest) {
  std::vector<float> data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  LITERT_ASSERT_OK_AND_ASSIGN(auto tensor_buffer,
                              CopyToTensorBuffer<float>(data, {1, 1, 5, 2}));
  LITERT_ASSERT_OK(tensor_buffer.Clear());
  LITERT_ASSERT_OK_AND_ASSIGN(auto result_data,
                              CopyFromTensorBuffer<float>(tensor_buffer));
  EXPECT_THAT(result_data,
              testing::ElementsAreArray({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                         0.0f, 0.0f, 0.0f, 0.0f}));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest, UpdateKvCacheFromSlicesDecode) {
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> kv_cache;
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_cache["kv_cache_k_0"],
      CopyToTensorBuffer<int16_t>(std::vector<int16_t>(10, 0), {1, 1, 5, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_cache["kv_cache_v_0"],
      CopyToTensorBuffer<int16_t>(std::vector<int16_t>(10, 0), {1, 1, 2, 5}));

  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> kv_slices;
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_slices["kv_slice_k_0"],
      CopyToTensorBuffer<int16_t>({11, 12}, {1, 1, 1, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_slices["kv_slice_v_0"],
      CopyToTensorBuffer<int16_t>({21, 22}, {1, 1, 2, 1}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto input_pos,
                              CopyToTensorBuffer<int32_t>({3}, {1}));

  LITERT_ASSERT_OK(UpdateKvCacheFromSlices(&kv_cache, kv_slices, input_pos));

  LITERT_ASSERT_OK_AND_ASSIGN(auto k_data,
                              CopyFromTensorBuffer<int16_t>(
                                  kv_cache.at("kv_cache_k_0")));
  EXPECT_THAT(k_data,
              testing::ElementsAreArray({0, 0, 0, 0, 0, 0, 11, 12, 0, 0}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto v_data,
                              CopyFromTensorBuffer<int16_t>(
                                  kv_cache.at("kv_cache_v_0")));
  EXPECT_THAT(v_data,
              testing::ElementsAreArray({0, 0, 0, 21, 0, 0, 0, 0, 22, 0}));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest, UpdateKvCacheFromSlicesPrefill) {
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> kv_cache;
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_cache["kv_cache_k_0"],
      CopyToTensorBuffer<int16_t>(std::vector<int16_t>(10, 0), {1, 1, 5, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_cache["kv_cache_v_0"],
      CopyToTensorBuffer<int16_t>(std::vector<int16_t>(10, 0), {1, 1, 2, 5}));

  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> kv_slices;
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_slices["kv_slice_k_0"],
      CopyToTensorBuffer<int16_t>({1, 2, 3, 4}, {1, 1, 2, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_slices["kv_slice_v_0"],
      CopyToTensorBuffer<int16_t>({5, 6, 7, 8}, {1, 1, 2, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto input_pos,
                              CopyToTensorBuffer<int32_t>({1, 2}, {2}));

  LITERT_ASSERT_OK(UpdateKvCacheFromSlices(&kv_cache, kv_slices, input_pos));

  LITERT_ASSERT_OK_AND_ASSIGN(auto k_data,
                              CopyFromTensorBuffer<int16_t>(
                                  kv_cache.at("kv_cache_k_0")));
  EXPECT_THAT(k_data,
              testing::ElementsAreArray({0, 0, 1, 2, 3, 4, 0, 0, 0, 0}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto v_data,
                              CopyFromTensorBuffer<int16_t>(
                                  kv_cache.at("kv_cache_v_0")));
  EXPECT_THAT(v_data,
              testing::ElementsAreArray({0, 5, 6, 0, 0, 0, 7, 8, 0, 0}));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest,
     UpdateKvCacheFromSlicesSupportsVCacheUpdatesAlongAxis2) {
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> kv_cache;
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_cache["kv_cache_v_0"],
      CopyToTensorBuffer<int16_t>(std::vector<int16_t>(10, 0), {1, 1, 5, 2}));

  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> kv_slices;
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_slices["kv_slice_v_0"],
      CopyToTensorBuffer<int16_t>({5, 6, 7, 8}, {1, 1, 2, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto input_pos,
                              CopyToTensorBuffer<int32_t>({1}, {1}));

  LITERT_ASSERT_OK(UpdateKvCacheFromSlices(&kv_cache, kv_slices, input_pos));

  LITERT_ASSERT_OK_AND_ASSIGN(auto v_data,
                              CopyFromTensorBuffer<int16_t>(
                                  kv_cache.at("kv_cache_v_0")));
  EXPECT_THAT(v_data,
              testing::ElementsAreArray({0, 0, 5, 6, 7, 8, 0, 0, 0, 0}));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest,
     UpdateKvCacheFromSlicesRejectsOverflow) {
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> kv_cache;
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_cache["kv_cache_k_0"],
      CopyToTensorBuffer<int16_t>(std::vector<int16_t>(10, 0), {1, 1, 5, 2}));

  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> kv_slices;
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_slices["kv_slice_k_0"],
      CopyToTensorBuffer<int16_t>({1, 2, 3, 4}, {1, 1, 2, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto input_pos,
                              CopyToTensorBuffer<int32_t>({4}, {1}));

  auto result = UpdateKvCacheFromSlices(&kv_cache, kv_slices, input_pos);
  EXPECT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument));
  ASSERT_FALSE(result.HasValue());
  EXPECT_THAT(std::string(result.Error().Message()),
              testing::HasSubstr("out of range"));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest,
     UpdateKvCacheFromSlicesRejectsUnexpectedTypeMismatch) {
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> kv_cache;
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_cache["kv_cache_k_0"],
      CopyToTensorBuffer<float>(std::vector<float>(10, 0.0f), {1, 1, 5, 2}));

  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> kv_slices;
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_slices["kv_slice_k_0"],
      CopyToTensorBuffer<int16_t>({1, 2, 3, 4}, {1, 1, 2, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto input_pos,
                              CopyToTensorBuffer<int32_t>({1}, {1}));

  auto result = UpdateKvCacheFromSlices(&kv_cache, kv_slices, input_pos);
  EXPECT_THAT(result, IsError(kLiteRtStatusErrorInvalidArgument));
  ASSERT_FALSE(result.HasValue());
  EXPECT_THAT(std::string(result.Error().Message()),
              testing::HasSubstr("element type mismatch"));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest,
     UpdateKvCacheFromSlicesSkipsKnownUnusedTypeMismatches) {
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> kv_cache;
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_cache["kv_cache_k_23"],
      CopyToTensorBuffer<float>(std::vector<float>(10, 0.0f), {1, 1, 5, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_cache["kv_cache_v_23"],
      CopyToTensorBuffer<float>(std::vector<float>(10, 0.0f), {1, 1, 2, 5}));

  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> kv_slices;
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_slices["kv_slice_k_23"],
      CopyToTensorBuffer<int16_t>({1, 2, 3, 4}, {1, 1, 2, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_slices["kv_slice_v_23"],
      CopyToTensorBuffer<int16_t>({5, 6, 7, 8}, {1, 1, 2, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto input_pos,
                              CopyToTensorBuffer<int32_t>({1}, {1}));

  LITERT_ASSERT_OK(UpdateKvCacheFromSlices(&kv_cache, kv_slices, input_pos));

  LITERT_ASSERT_OK_AND_ASSIGN(auto k_data,
                              CopyFromTensorBuffer<float>(
                                  kv_cache.at("kv_cache_k_23")));
  EXPECT_THAT(k_data, testing::Each(0.0f));
  LITERT_ASSERT_OK_AND_ASSIGN(auto v_data,
                              CopyFromTensorBuffer<float>(
                                  kv_cache.at("kv_cache_v_23")));
  EXPECT_THAT(v_data, testing::Each(0.0f));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest,
     UpdateKvCacheFromSlicesSkipsTinyGemma270KnownTypeMismatches) {
  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> kv_cache;
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_cache["kv_cache_k_17"],
      CopyToTensorBuffer<float>(std::vector<float>(10, 0.0f), {1, 1, 5, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_cache["kv_cache_v_17"],
      CopyToTensorBuffer<float>(std::vector<float>(10, 0.0f), {1, 1, 2, 5}));

  absl::flat_hash_map<absl::string_view, ::litert::TensorBuffer> kv_slices;
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_slices["kv_slice_k_17"],
      CopyToTensorBuffer<int16_t>({1, 2, 3, 4}, {1, 1, 2, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      kv_slices["kv_slice_v_17"],
      CopyToTensorBuffer<int16_t>({5, 6, 7, 8}, {1, 1, 2, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto input_pos,
                              CopyToTensorBuffer<int32_t>({1}, {1}));

  LITERT_ASSERT_OK(UpdateKvCacheFromSlices(&kv_cache, kv_slices, input_pos));

  LITERT_ASSERT_OK_AND_ASSIGN(auto k_data,
                              CopyFromTensorBuffer<float>(
                                  kv_cache.at("kv_cache_k_17")));
  EXPECT_THAT(k_data, testing::Each(0.0f));
  LITERT_ASSERT_OK_AND_ASSIGN(auto v_data,
                              CopyFromTensorBuffer<float>(
                                  kv_cache.at("kv_cache_v_17")));
  EXPECT_THAT(v_data, testing::Each(0.0f));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest,
     CopyHandoffKvCacheBufferDequantizesInt16ToFloat32) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto source_buffer,
      CopyToTensorBuffer<int16_t>({2, 6, 10, 14}, {2, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto destination_buffer,
      CopyToTensorBuffer<float>(std::vector<float>(4, 0.0f), {2, 2}));

  ASSERT_OK(CopyHandoffKvCacheBuffer(
      source_buffer,
      KvCacheQuantizationParams{
          .source_element_type = ElementType::Int16,
          .scale = 0.25f,
          .zero_point = 2,
      },
      destination_buffer, "kv_cache_k_7"));

  LITERT_ASSERT_OK_AND_ASSIGN(auto result,
                              CopyFromTensorBuffer<float>(destination_buffer));
  EXPECT_THAT(result,
              testing::ElementsAre(0.0f, 1.0f, 2.0f, 3.0f));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest,
     CopyHandoffKvCacheBufferRejectsTypeMismatchWithoutQuantizationMetadata) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto source_buffer,
      CopyToTensorBuffer<int16_t>({2, 6, 10, 14}, {2, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto destination_buffer,
      CopyToTensorBuffer<float>(std::vector<float>(4, 0.0f), {2, 2}));

  auto status = CopyHandoffKvCacheBuffer(
      source_buffer, std::nullopt, destination_buffer, "kv_cache_k_7");
  EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
  EXPECT_THAT(std::string(status.message()),
              testing::HasSubstr("quantization metadata"));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest,
     CopyHandoffKvCacheBufferAllowsAliasedSingleBufferMirror) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto source_buffer,
      CopyToTensorBuffer<float>({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto aliased_destination,
                              source_buffer.Duplicate());

  ASSERT_OK(CopyHandoffKvCacheBuffer(source_buffer, std::nullopt,
                                     aliased_destination, "kv_cache_k_7"));

  LITERT_ASSERT_OK_AND_ASSIGN(auto result,
                              CopyFromTensorBuffer<float>(source_buffer));
  EXPECT_THAT(result, testing::ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
}

TEST(LlmLiteRtCompiledModelCacheUtilsTest, IsKVCacheTensorTest) {
  EXPECT_TRUE(IsKVCacheTensor("kv_cache_0"));
  EXPECT_TRUE(IsKVCacheTensor("k_cache_0"));
  EXPECT_TRUE(IsKVCacheTensor("v_cache_0"));
  EXPECT_FALSE(IsKVCacheTensor("kv_cache"));
  EXPECT_FALSE(IsKVCacheTensor("k_cache"));
  EXPECT_FALSE(IsKVCacheTensor("v_cache"));
  EXPECT_FALSE(IsKVCacheTensor("other"));
}

}  // namespace
}  // namespace litert::lm
