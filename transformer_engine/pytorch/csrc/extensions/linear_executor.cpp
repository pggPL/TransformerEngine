/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <optional>
#include <vector>

#include "../common.h"
#include "common/util/cuda_runtime.h"
#include "common/util/system.h"

namespace transformer_engine::pytorch {
namespace {

using at::Tensor;
using OptionalTensor = std::optional<Tensor>;

void check_matrix(const Tensor &x, const Tensor &ref) {
  TORCH_CHECK(x.is_cuda() && x.device() == ref.device() && x.dim() == 2 && x.numel() > 0 &&
                  x.is_contiguous() && x.scalar_type() == ref.scalar_type(),
              "Expected nonempty contiguous CUDA matrices on the same device with matching types");
}

void check_dtype(const Tensor &x, bool fp8) {
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf ||
                  (!fp8 && x.scalar_type() == at::kFloat),
              "Unsupported linear executor dtype");
}

struct Operand {
  Tensor data;
  Tensor transpose;
  Tensor scale_inv;

  TensorWrapper view() const {
    auto t = makeTransformerEngineTensor(data);
    if (scale_inv.defined()) {
      t.set_rowwise_scale_inv(scale_inv.data_ptr(), DType::kFloat32, TensorWrapper::defaultShape);
    }
    return t;
  }
};

Operand quantize(const Tensor &input, at::ScalarType dtype, bool transpose) {
  Operand result{at::empty_like(input, input.options().dtype(dtype)),
                 {},
                 at::empty({1}, input.options().dtype(at::kFloat))};
  auto src = makeTransformerEngineTensor(input);
  auto dst = result.view();
  if (transpose) {
    result.transpose = at::empty({input.size(1), input.size(0)}, result.data.options());
    dst.set_columnwise_data(result.transpose.data_ptr(), GetTransformerEngineDType(dtype),
                            getTensorShape(result.transpose));
    dst.set_columnwise_scale_inv(result.scale_inv.data_ptr(), DType::kFloat32,
                                 TensorWrapper::defaultShape);
  }

  auto scratch = at::empty({2}, result.scale_inv.options());
  dst.set_amax(scratch.data_ptr<float>(), DType::kFloat32, TensorWrapper::defaultShape);
  dst.set_scale(scratch.data_ptr<float>() + 1, DType::kFloat32, TensorWrapper::defaultShape);
  QuantizationConfigWrapper config;
  auto stream = at::cuda::getCurrentCUDAStream();
  nvte_compute_amax_with_config(src.data(), dst.data(), config, stream);
  nvte_compute_scale_from_amax(dst.data(), config, stream);
  dst.set_amax(nullptr, DType::kFloat32, TensorWrapper::defaultShape);
  nvte_quantize(src.data(), dst.data(), config, stream);
  return result;
}

Tensor workspace(const Tensor &ref) {
  auto bytes = at::cuda::getCurrentDeviceProperties()->major >= 9 ? 32 * 1024 * 1024 + 1024
                                                                  : 4 * 1024 * 1024;
  return at::empty({bytes}, ref.options().dtype(at::kByte));
}

Tensor gemm(const Operand &a, bool transa, const Operand &b, bool transb, const Tensor &scratch,
            const at::TensorOptions &options, const OptionalTensor &bias = std::nullopt,
            bool dbias = false) {
  const auto m = b.data.size(transb ? 1 : 0);
  const auto n = a.data.size(transa ? 0 : 1);
  TORCH_CHECK(a.data.size(transa ? 1 : 0) == b.data.size(transb ? 0 : 1),
              "Incorrect contracting dimension");
  auto output = at::empty({m, n}, options);
  auto lhs = a.view();
  auto rhs = b.view();
  auto dst = makeTransformerEngineTensor(output);
  auto ws = makeTransformerEngineTensor(scratch);
  MatmulConfigWrapper config;
  TensorWrapper bias_view;
  if (bias) {
    bias_view = makeTransformerEngineTensor(*bias);
    if (dbias) {
      config.set_dbias_tensor(bias_view.data());
    } else {
      config.set_bias_tensor(bias_view.data());
    }
  }
  const int sms = transformer_engine::cuda::sm_count(at::cuda::current_device());
  config.set_sm_count(sms - transformer_engine::getenv<int>("NVTE_EXT_MARGIN_SM", sms));
  const float alpha = 1.f, beta = 0.f;
  nvte_cublas_gemm(transa, transb, &alpha, lhs.data(), rhs.data(), &beta, nullptr, dst.data(),
                   ws.data(), config, at::cuda::getCurrentCUDAStream());
  return output;
}

std::vector<Tensor> linear_forward(const Tensor &x, const Tensor &weight,
                                   const OptionalTensor &bias, bool fp8, bool save) {
  check_matrix(x, weight);
  check_matrix(weight, x);
  check_dtype(x, fp8);
  TORCH_CHECK(x.size(1) == weight.size(1), "Incorrect input size");
  if (bias) {
    TORCH_CHECK(bias->device() == x.device() && bias->scalar_type() == x.scalar_type() &&
                    bias->is_contiguous() && bias->dim() == 1 && bias->size(0) == weight.size(0),
                "Incorrect bias");
  }
  const c10::cuda::CUDAGuard guard(x.device());
  auto a = fp8 ? quantize(x, at::kFloat8_e4m3fn, save) : Operand{x, {}, {}};
  auto w = fp8 ? quantize(weight, at::kFloat8_e4m3fn, save) : Operand{weight, {}, {}};
  auto y = gemm(w, true, a, false, workspace(x), x.options(), bias);
  if (fp8 && save) {
    return {y, a.transpose, w.transpose, a.scale_inv, w.scale_inv};
  }
  return {y};
}

std::vector<Tensor> linear_backward(const Tensor &grad, const Tensor &x, const Tensor &weight,
                                    const OptionalTensor &xs, const OptionalTensor &ws, bool hybrid,
                                    bool bias) {
  const bool fp8 = xs.has_value();
  check_matrix(x, weight);
  check_matrix(weight, x);
  TORCH_CHECK(grad.device() == x.device() && grad.dim() == 2 &&
                  grad.size(0) == x.size(fp8 ? 1 : 0) && grad.size(1) == weight.size(fp8 ? 1 : 0) &&
                  x.size(fp8 ? 0 : 1) == weight.size(fp8 ? 0 : 1) && fp8 == ws.has_value(),
              "Incorrect gradient or saved operands");
  check_dtype(grad, fp8);
  if (fp8) {
    TORCH_CHECK(x.scalar_type() == at::kFloat8_e4m3fn && xs->numel() == 1 && ws->numel() == 1 &&
                    xs->device() == x.device() && ws->device() == x.device() &&
                    xs->scalar_type() == at::kFloat && ws->scalar_type() == at::kFloat,
                "Invalid FP8 operands");
  } else {
    TORCH_CHECK(x.scalar_type() == grad.scalar_type(), "Incorrect gradient dtype");
  }

  const c10::cuda::CUDAGuard guard(x.device());
  auto dy = grad.contiguous();
  auto scratch = workspace(grad);
  auto g = fp8 ? quantize(dy, hybrid ? at::kFloat8_e5m2 : at::kFloat8_e4m3fn, true)
               : Operand{dy, {}, {}};
  Operand a{x, {}, xs.value_or(Tensor())};
  Operand w{weight, {}, ws.value_or(Tensor())};
  OptionalTensor db;
  if (bias && !fp8) db = at::empty({dy.size(1)}, dy.options());
  // FP8 saved operands are physically transposed, so both backward GEMMs are TN.
  auto dx = gemm(w, fp8, g, false, scratch, dy.options());
  if (fp8) g.data = g.transpose;
  auto dw = gemm(a, fp8, g, !fp8, scratch, dy.options(), db, true);
  if (bias) {
    if (fp8) db = dy.sum(0);
    return {dx, dw, *db};
  }
  return {dx, dw};
}

TORCH_LIBRARY_FRAGMENT(transformer_engine_compile, m) {
  m.def("planned_linear(Tensor x, Tensor weight, Tensor? bias, bool fp8, bool save) -> Tensor[]");
  m.def(
      "planned_linear_backward(Tensor grad, Tensor x, Tensor weight, Tensor? xs, Tensor? ws, "
      "bool hybrid, bool bias) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(transformer_engine_compile, CUDA, m) {
  m.impl("planned_linear", TORCH_FN(linear_forward));
  m.impl("planned_linear_backward", TORCH_FN(linear_backward));
}

}  // namespace
}  // namespace transformer_engine::pytorch
