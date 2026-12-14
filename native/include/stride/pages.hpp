#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace stride {

struct PageHandle {
    std::uint32_t id;
    std::uint64_t generation;

    bool operator==(const PageHandle&) const = default;
};

struct PageSlot {
    std::uint32_t page;
    std::uint32_t row;

    bool operator==(const PageSlot&) const = default;
};

enum class SequenceId : std::uint64_t {};
enum class StepId : std::uint64_t {};

struct PoolUsage {
    std::size_t capacity_pages;
    std::size_t free_pages;
    std::size_t promised_pages;
    std::size_t held_pages;
    std::size_t draining_pages;
    std::size_t unscrubbed_pages;
    std::size_t most_used_pages;

    bool operator==(const PoolUsage&) const = default;
};

class PagePool {
public:
    PagePool(std::size_t capacity_pages, std::size_t tokens_per_page);

    std::optional<SequenceId> open(std::size_t most_tokens);
    void close(SequenceId sequence);
    void truncate(SequenceId sequence, std::size_t tokens);

    StepId reserve(SequenceId sequence, std::size_t rows);
    void commit(StepId step);
    void abort(StepId step);

    std::span<const PageHandle> unscrubbed() const { return unscrubbed_; }
    void finish_scrub(PageHandle page);

    std::span<const PageHandle> step_pages(StepId step) const;
    std::span<const PageHandle> sequence_pages(SequenceId sequence) const;
    std::size_t committed_tokens(SequenceId sequence) const;
    PageSlot locate(SequenceId sequence, std::size_t position) const;
    bool is_current(PageHandle page) const;

    std::size_t tokens_per_page() const { return tokens_per_page_; }
    std::size_t pages_for(std::size_t tokens) const;
    PoolUsage usage() const;

private:
    enum class PageState : std::uint8_t { free, held, draining, unscrubbed };

    struct Page {
        std::uint64_t generation = 0;
        std::uint32_t step_pins = 0;
        PageState state = PageState::free;
    };

    struct Sequence {
        std::vector<PageHandle> pages;
        std::size_t most_tokens;
        std::size_t committed_tokens = 0;
        std::size_t promised_pages;
        std::optional<StepId> step;
    };

    struct Step {
        SequenceId sequence;
        std::size_t rows;
        std::vector<PageHandle> pages;
    };

    const Sequence& find(SequenceId sequence) const;
    Sequence& find(SequenceId sequence);
    const Step& find(StepId step) const;
    void retire(PageHandle page) noexcept;
    void finish(StepId step, bool succeeded);

    std::size_t tokens_per_page_;
    std::vector<Page> pages_;
    std::vector<std::uint32_t> free_;
    std::vector<PageHandle> unscrubbed_;
    std::unordered_map<SequenceId, Sequence> sequences_;
    std::unordered_map<StepId, Step> steps_;
    std::uint64_t next_sequence_ = 0;
    std::uint64_t next_step_ = 0;
    std::size_t promised_pages_ = 0;
    std::size_t draining_pages_ = 0;
    std::size_t most_used_pages_ = 0;
};

}
