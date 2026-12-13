#include "stride/arena.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <new>
#include <numeric>
#include <utility>

namespace stride {

namespace {

constexpr std::size_t kAlignmentElements = kBufferAlignment / sizeof(float);

std::size_t align_up(std::size_t elements) {
    return checked_sum(elements, kAlignmentElements - 1) / kAlignmentElements * kAlignmentElements;
}

bool overlap_in_time(const Lifetime& a, const Lifetime& b) {
    return a.first_step <= b.last_step && b.first_step <= a.last_step;
}

}

Buffer::Buffer(std::size_t elements) : elements_(elements) {
    if (elements == 0) {
        return;
    }
    const std::size_t bytes =
        checked_sum(checked_product(elements, sizeof(float)), kBufferAlignment - 1) /
        kBufferAlignment * kBufferAlignment;
    data_.reset(static_cast<float*>(std::aligned_alloc(kBufferAlignment, bytes)));
    if (data_ == nullptr) {
        throw std::bad_alloc();
    }
}

void Buffer::Release::operator()(float* data) const {
    std::free(data);
}

ArenaPlan plan_arena(std::span<const Lifetime> lifetimes) {
    ArenaPlan plan;
    plan.lifetimes.assign(lifetimes.begin(), lifetimes.end());
    plan.offsets.resize(lifetimes.size());

    std::vector<std::size_t> largest_first(lifetimes.size());
    std::iota(largest_first.begin(), largest_first.end(), 0);
    std::stable_sort(largest_first.begin(), largest_first.end(), [&](std::size_t a, std::size_t b) {
        return lifetimes[a].elements > lifetimes[b].elements;
    });

    std::vector<std::size_t> placed;
    for (const std::size_t index : largest_first) {
        const Lifetime& lifetime = lifetimes[index];
        if (lifetime.last_step < lifetime.first_step) {
            throw std::invalid_argument("buffer lifetime ends before it starts");
        }
        std::size_t offset = 0;
        for (const std::size_t other : placed) {
            if (!overlap_in_time(lifetime, lifetimes[other])) {
                continue;
            }
            if (checked_sum(offset, lifetime.elements) <= plan.offsets[other]) {
                break;
            }
            offset = std::max(offset, align_up(plan.offsets[other] + lifetimes[other].elements));
        }
        plan.offsets[index] = offset;
        plan.capacity_elements =
            std::max(plan.capacity_elements, checked_sum(offset, lifetime.elements));
        placed.insert(std::upper_bound(placed.begin(), placed.end(), index,
                                       [&](std::size_t a, std::size_t b) {
                                           return plan.offsets[a] < plan.offsets[b];
                                       }),
                      index);
    }

    for (const Lifetime& at : lifetimes) {
        std::size_t live = 0;
        for (const Lifetime& lifetime : lifetimes) {
            if (lifetime.first_step <= at.first_step && at.first_step <= lifetime.last_step) {
                live += lifetime.elements;
            }
        }
        plan.peak_live_elements = std::max(plan.peak_live_elements, live);
    }
    return plan;
}

void Arena::prepare(ArenaPlan plan) {
    if (plan.capacity_elements > storage_.span().size()) {
        storage_ = Buffer();
        storage_ = Buffer(plan.capacity_elements);
        ++allocations_;
    }
    plan_ = std::move(plan);
}

std::span<float> Arena::slot(std::size_t index) {
    return storage_.span().subspan(plan_.offsets.at(index), plan_.lifetimes.at(index).elements);
}

void Arena::finish_step([[maybe_unused]] std::size_t step) {
#ifdef STRIDE_POISON_RELEASED_MEMORY
    for (std::size_t index = 0; index < plan_.lifetimes.size(); ++index) {
        if (plan_.lifetimes[index].last_step == step) {
            std::ranges::fill(slot(index), std::numeric_limits<float>::quiet_NaN());
        }
    }
#endif
}

}
