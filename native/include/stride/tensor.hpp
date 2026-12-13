#pragma once

#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>

namespace stride {

inline constexpr std::size_t kBufferAlignment = 64;

inline std::size_t checked_product(std::size_t a, std::size_t b) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::length_error("tensor size overflows");
    }
    return a * b;
}

inline std::size_t checked_sum(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::length_error("tensor extent overflows");
    }
    return a + b;
}

template <typename T, std::size_t Rank>
class TensorView {
public:
    using Extents = std::array<std::size_t, Rank>;

    TensorView(std::span<T> storage, std::size_t offset, Extents shape, Extents strides)
        : shape_(shape), strides_(strides) {
        std::size_t last = offset;
        bool empty = false;
        for (std::size_t axis = 0; axis < Rank; ++axis) {
            if (shape[axis] == 0) {
                empty = true;
                continue;
            }
            last = checked_sum(last, checked_product(shape[axis] - 1, strides[axis]));
        }
        if (empty ? offset > storage.size() : last >= storage.size()) {
            throw std::out_of_range("tensor view exceeds its storage");
        }
        data_ = storage.data() + offset;
    }

    TensorView(std::span<T> storage, Extents shape)
        : TensorView(storage, 0, shape, contiguous_strides(shape)) {}

    operator TensorView<const T, Rank>() const
        requires(!std::is_const_v<T>)
    {
        return {data_, shape_, strides_};
    }

    static Extents contiguous_strides(const Extents& shape) {
        Extents strides{};
        std::size_t stride = 1;
        for (std::size_t axis = Rank; axis-- > 0;) {
            strides[axis] = stride;
            stride = checked_product(stride, shape[axis]);
        }
        return strides;
    }

    T* data() const { return data_; }
    std::size_t extent(std::size_t axis) const { return shape_[axis]; }
    std::size_t stride(std::size_t axis) const { return strides_[axis]; }

    T* row(std::size_t index) const
        requires(Rank == 2)
    {
        return data_ + index * strides_[0];
    }

    TensorView slice(std::size_t axis, std::size_t start, std::size_t length) const {
        if (axis >= Rank || start > shape_[axis] || length > shape_[axis] - start) {
            throw std::out_of_range("tensor slice exceeds its view");
        }
        Extents shape = shape_;
        shape[axis] = length;
        return {data_ + start * strides_[axis], shape, strides_};
    }

private:
    template <typename, std::size_t>
    friend class TensorView;

    TensorView(T* data, Extents shape, Extents strides)
        : data_(data), shape_(shape), strides_(strides) {}

    T* data_;
    Extents shape_;
    Extents strides_;
};

using Matrix = TensorView<float, 2>;
using ConstMatrix = TensorView<const float, 2>;

class Buffer {
public:
    Buffer() = default;
    explicit Buffer(std::size_t elements);

    std::span<float> span() { return {data_.get(), elements_}; }
    std::span<const float> span() const { return {data_.get(), elements_}; }
    std::size_t bytes() const { return elements_ * sizeof(float); }

private:
    struct Release {
        void operator()(float* data) const;
    };

    std::unique_ptr<float[], Release> data_;
    std::size_t elements_ = 0;
};

}
