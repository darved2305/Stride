#include "stride/cpu.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#ifdef STRIDE_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

namespace stride::cpu {

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

void project_scalar(ConstMatrix x, ConstMatrix weight, Matrix y) {
    for (std::size_t row = 0; row < x.extent(0); ++row) {
        for (std::size_t output = 0; output < weight.extent(0); ++output) {
            const float* input_values = x.row(row);
            const float* weight_values = weight.row(output);
            double total = 0;
            for (std::size_t input = 0; input < weight.extent(1); ++input) {
                total += static_cast<double>(input_values[input]) * weight_values[input];
            }
            y.row(row)[output] = static_cast<float>(total);
        }
    }
}

#ifdef STRIDE_USE_ACCELERATE
void project_accelerate(ConstMatrix x, ConstMatrix weight, Matrix y) {
    const auto rows = static_cast<__LAPACK_int>(x.extent(0));
    const auto inputs = static_cast<__LAPACK_int>(weight.extent(1));
    const auto outputs = static_cast<__LAPACK_int>(weight.extent(0));
    const auto weight_stride = static_cast<__LAPACK_int>(weight.stride(0));
    if (rows == 1) {
        cblas_sgemv(CblasRowMajor, CblasNoTrans, outputs, inputs, 1.0F, weight.data(),
                    weight_stride, x.data(), 1, 0.0F, y.data(), 1);
        return;
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, outputs, inputs, 1.0F, x.data(),
                static_cast<__LAPACK_int>(x.stride(0)), weight.data(), weight_stride, 0.0F,
                y.data(), static_cast<__LAPACK_int>(y.stride(0)));
}
#endif

}

bool accelerate_available() {
#ifdef STRIDE_USE_ACCELERATE
    return true;
#else
    return false;
#endif
}

void project(Kernels kernels, ConstMatrix x, ConstMatrix weight, std::span<const float> bias,
             Matrix y) {
    require(x.extent(1) == weight.extent(1) && y.extent(0) == x.extent(0) &&
                y.extent(1) == weight.extent(0) && x.extent(0) > 0,
            "projection shapes do not match");
    require(x.stride(1) == 1 && weight.stride(1) == 1 && y.stride(1) == 1,
            "projection channels must be contiguous");
    require(bias.empty() || bias.size() == y.extent(1), "projection bias has the wrong length");
#ifdef STRIDE_USE_ACCELERATE
    if (kernels == Kernels::accelerate) {
        project_accelerate(x, weight, y);
    } else {
        project_scalar(x, weight, y);
    }
#else
    require(kernels == Kernels::scalar, "this build does not include Accelerate");
    project_scalar(x, weight, y);
#endif
    if (bias.empty()) {
        return;
    }
    for (std::size_t row = 0; row < y.extent(0); ++row) {
        float* values = y.row(row);
        for (std::size_t output = 0; output < bias.size(); ++output) {
            values[output] += bias[output];
        }
    }
}

void rms_norm(ConstMatrix x, std::span<const float> gain, double epsilon, Matrix y) {
    require(x.extent(1) == gain.size() && y.extent(0) == x.extent(0) &&
                y.extent(1) == x.extent(1) && x.extent(1) > 0,
            "normalization shapes do not match");
    for (std::size_t row = 0; row < x.extent(0); ++row) {
        const float* input = x.row(row);
        float* output = y.row(row);
        double square_sum = 0;
        for (std::size_t channel = 0; channel < gain.size(); ++channel) {
            square_sum += static_cast<double>(input[channel]) * input[channel];
        }
        const auto scale = static_cast<float>(
            1.0 / std::sqrt(square_sum / static_cast<double>(gain.size()) + epsilon));
        for (std::size_t channel = 0; channel < gain.size(); ++channel) {
            output[channel] = input[channel] * scale * gain[channel];
        }
    }
}

void rotary_phases(std::size_t first_position, double base, Matrix cosines, Matrix sines) {
    require(cosines.extent(0) == sines.extent(0) && cosines.extent(1) == sines.extent(1),
            "rotary phase shapes do not match");
    const std::size_t half_width = cosines.extent(1);
    for (std::size_t pair = 0; pair < half_width; ++pair) {
        const double frequency =
            std::pow(base, -static_cast<double>(pair) / static_cast<double>(half_width));
        for (std::size_t row = 0; row < cosines.extent(0); ++row) {
            const double angle = static_cast<double>(first_position + row) * frequency;
            cosines.row(row)[pair] = static_cast<float>(std::cos(angle));
            sines.row(row)[pair] = static_cast<float>(std::sin(angle));
        }
    }
}

void rotate(Matrix heads, std::size_t head_width, ConstMatrix cosines, ConstMatrix sines) {
    const std::size_t half_width = cosines.extent(1);
    require(head_width == 2 * half_width && heads.extent(1) % head_width == 0 &&
                heads.extent(0) == cosines.extent(0) && sines.extent(0) == cosines.extent(0) &&
                sines.extent(1) == half_width,
            "rotation shapes do not match");
    for (std::size_t row = 0; row < heads.extent(0); ++row) {
        const float* cosine = cosines.row(row);
        const float* sine = sines.row(row);
        for (std::size_t start = 0; start < heads.extent(1); start += head_width) {
            float* first = heads.row(row) + start;
            float* second = first + half_width;
            for (std::size_t pair = 0; pair < half_width; ++pair) {
                const float a = first[pair];
                const float b = second[pair];
                first[pair] = a * cosine[pair] - b * sine[pair];
                second[pair] = a * sine[pair] + b * cosine[pair];
            }
        }
    }
}

void silu_product([[maybe_unused]] Kernels kernels, Matrix gate, ConstMatrix up) {
    require(gate.extent(0) == up.extent(0) && gate.extent(1) == up.extent(1),
            "gate and up shapes do not match");
#ifdef STRIDE_USE_ACCELERATE
    if (kernels == Kernels::accelerate) {
        constexpr std::size_t kTile = 256;
        float decay[kTile];
        for (std::size_t row = 0; row < gate.extent(0); ++row) {
            for (std::size_t start = 0; start < gate.extent(1); start += kTile) {
                const std::size_t length = std::min(kTile, gate.extent(1) - start);
                float* gate_values = gate.row(row) + start;
                const float* up_values = up.row(row) + start;
                for (std::size_t i = 0; i < length; ++i) {
                    decay[i] = -std::fabs(gate_values[i]);
                }
                const int count = static_cast<int>(length);
                vvexpf(decay, decay, &count);
                for (std::size_t i = 0; i < length; ++i) {
                    const float x = gate_values[i];
                    const float numerator = x >= 0 ? x : x * decay[i];
                    gate_values[i] = numerator / (1.0F + decay[i]) * up_values[i];
                }
            }
        }
        return;
    }
#endif
    for (std::size_t row = 0; row < gate.extent(0); ++row) {
        for (std::size_t channel = 0; channel < gate.extent(1); ++channel) {
            const float x = gate.row(row)[channel];
            const float decay = std::exp(-std::fabs(x));
            const float numerator = x >= 0 ? x : x * decay;
            gate.row(row)[channel] = numerator / (1.0F + decay) * up.row(row)[channel];
        }
    }
}

void add(Matrix residual, ConstMatrix delta) {
    require(residual.extent(0) == delta.extent(0) && residual.extent(1) == delta.extent(1),
            "residual shapes do not match");
    for (std::size_t row = 0; row < residual.extent(0); ++row) {
        float* values = residual.row(row);
        const float* added = delta.row(row);
        for (std::size_t channel = 0; channel < residual.extent(1); ++channel) {
            values[channel] += added[channel];
        }
    }
}

bool all_finite(ConstMatrix x) {
    for (std::size_t row = 0; row < x.extent(0); ++row) {
        const float* values = x.row(row);
        if (!std::all_of(values, values + x.extent(1),
                         [](float value) { return std::isfinite(value); })) {
            return false;
        }
    }
    return true;
}

}
