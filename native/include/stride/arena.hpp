#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "stride/tensor.hpp"

namespace stride {

struct Lifetime {
    std::size_t elements;
    std::size_t first_step;
    std::size_t last_step;
};

struct ArenaPlan {
    std::vector<Lifetime> lifetimes;
    std::vector<std::size_t> offsets;
    std::size_t capacity_elements = 0;
    std::size_t peak_live_elements = 0;
};

ArenaPlan plan_arena(std::span<const Lifetime> lifetimes);

class Arena {
public:
    void prepare(ArenaPlan plan);
    std::span<float> slot(std::size_t index);
    void finish_step(std::size_t step);

    std::size_t capacity_bytes() const { return storage_.bytes(); }
    std::size_t planned_bytes() const { return plan_.capacity_elements * sizeof(float); }
    std::size_t peak_live_bytes() const { return plan_.peak_live_elements * sizeof(float); }
    std::size_t allocations() const { return allocations_; }

private:
    Buffer storage_;
    ArenaPlan plan_;
    std::size_t allocations_ = 0;
};

}
