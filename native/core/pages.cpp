#include "stride/pages.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace stride {

PagePool::PagePool(std::size_t capacity_pages, std::size_t tokens_per_page)
    : tokens_per_page_(tokens_per_page) {
    constexpr std::size_t most = std::numeric_limits<std::uint32_t>::max();
    if (capacity_pages == 0 || capacity_pages > most || tokens_per_page == 0 ||
        tokens_per_page > most) {
        throw std::invalid_argument("page pool dimensions are out of range");
    }
    pages_.resize(capacity_pages);
    unscrubbed_.reserve(capacity_pages);
    free_.reserve(capacity_pages);
    for (std::size_t id = capacity_pages; id-- > 0;) {
        free_.push_back(static_cast<std::uint32_t>(id));
    }
}

std::size_t PagePool::pages_for(std::size_t tokens) const {
    return tokens / tokens_per_page_ + (tokens % tokens_per_page_ != 0);
}

std::optional<SequenceId> PagePool::open(std::size_t most_tokens) {
    const std::size_t needed = pages_for(most_tokens);
    if (needed == 0 || needed > pages_.size()) {
        throw std::invalid_argument("a sequence of this length can never fit in the pool");
    }
    if (needed > free_.size() - promised_pages_) {
        return std::nullopt;
    }
    const SequenceId id{next_sequence_};
    Sequence sequence{
        .pages = {}, .most_tokens = most_tokens, .promised_pages = needed, .step = std::nullopt};
    sequence.pages.reserve(needed);
    sequences_.emplace(id, std::move(sequence));
    ++next_sequence_;
    promised_pages_ += needed;
    return id;
}

void PagePool::close(SequenceId id) {
    Sequence& sequence = find(id);
    promised_pages_ -= sequence.promised_pages;
    for (const PageHandle page : sequence.pages) {
        Page& entry = pages_[page.id];
        if (entry.step_pins == 0) {
            retire(page);
        } else {
            entry.state = PageState::draining;
            ++draining_pages_;
        }
    }
    sequences_.erase(id);
}

void PagePool::truncate(SequenceId id, std::size_t tokens) {
    Sequence& sequence = find(id);
    if (sequence.step) {
        throw std::logic_error("a sequence cannot be shortened during a step");
    }
    if (tokens > sequence.committed_tokens) {
        throw std::invalid_argument("a sequence cannot be shortened past its committed tokens");
    }
    sequence.committed_tokens = tokens;
}

StepId PagePool::reserve(SequenceId sequence_id, std::size_t rows) {
    Sequence& sequence = find(sequence_id);
    if (sequence.step) {
        throw std::logic_error("the sequence already has a step in progress");
    }
    if (rows == 0 || rows > sequence.most_tokens - sequence.committed_tokens) {
        throw std::invalid_argument("the step does not fit in the sequence");
    }
    const std::size_t total = pages_for(sequence.committed_tokens + rows);
    const std::size_t added = total - std::min(total, sequence.pages.size());

    Step step{.sequence = sequence_id, .rows = rows, .pages = {}};
    step.pages.reserve(total);
    step.pages.assign(sequence.pages.begin(),
                      sequence.pages.begin() +
                          static_cast<std::ptrdiff_t>(std::min(total, sequence.pages.size())));
    for (std::size_t index = 0; index < added; ++index) {
        const std::uint32_t id = free_[free_.size() - 1 - index];
        step.pages.push_back({id, pages_[id].generation});
    }
    const StepId step_id{next_step_};
    const Step& stored = steps_.emplace(step_id, std::move(step)).first->second;

    ++next_step_;
    sequence.step = step_id;
    sequence.promised_pages -= added;
    promised_pages_ -= added;
    free_.resize(free_.size() - added);
    for (std::size_t index = total - added; index < total; ++index) {
        sequence.pages.push_back(stored.pages[index]);
        pages_[stored.pages[index].id].state = PageState::held;
    }
    for (const PageHandle page : stored.pages) {
        ++pages_[page.id].step_pins;
    }
    most_used_pages_ = std::max(most_used_pages_, pages_.size() - free_.size());
    return step_id;
}

void PagePool::commit(StepId step) {
    finish(step, true);
}

void PagePool::abort(StepId step) {
    finish(step, false);
}

void PagePool::finish(StepId id, bool succeeded) {
    const Step& step = find(id);
    for (const PageHandle page : step.pages) {
        Page& entry = pages_[page.id];
        --entry.step_pins;
        if (entry.state == PageState::draining && entry.step_pins == 0) {
            --draining_pages_;
            retire(page);
        }
    }
    if (const auto found = sequences_.find(step.sequence); found != sequences_.end()) {
        found->second.step.reset();
        if (succeeded) {
            found->second.committed_tokens += step.rows;
        }
    }
    steps_.erase(id);
}

void PagePool::retire(PageHandle page) noexcept {
    Page& entry = pages_[page.id];
    ++entry.generation;
    entry.state = PageState::unscrubbed;
    unscrubbed_.push_back({page.id, entry.generation});
}

void PagePool::finish_scrub(PageHandle page) {
    const auto found = std::ranges::find(unscrubbed_, page);
    if (found == unscrubbed_.end()) {
        throw std::invalid_argument("the page is not waiting to be scrubbed");
    }
    *found = unscrubbed_.back();
    unscrubbed_.pop_back();
    pages_[page.id].state = PageState::free;
    free_.push_back(page.id);
}

std::span<const PageHandle> PagePool::step_pages(StepId step) const {
    return find(step).pages;
}

std::span<const PageHandle> PagePool::sequence_pages(SequenceId sequence) const {
    return find(sequence).pages;
}

std::size_t PagePool::committed_tokens(SequenceId sequence) const {
    return find(sequence).committed_tokens;
}

PageSlot PagePool::locate(SequenceId id, std::size_t position) const {
    const Sequence& sequence = find(id);
    const std::size_t writable =
        sequence.committed_tokens + (sequence.step ? find(*sequence.step).rows : 0);
    if (position >= writable) {
        throw std::out_of_range("the position has no reserved storage");
    }
    return {sequence.pages[position / tokens_per_page_].id,
            static_cast<std::uint32_t>(position % tokens_per_page_)};
}

bool PagePool::is_current(PageHandle page) const {
    return page.id < pages_.size() && pages_[page.id].generation == page.generation &&
           pages_[page.id].state == PageState::held;
}

PoolUsage PagePool::usage() const {
    return {.capacity_pages = pages_.size(),
            .free_pages = free_.size(),
            .promised_pages = promised_pages_,
            .held_pages =
                pages_.size() - free_.size() - draining_pages_ - unscrubbed_.size(),
            .draining_pages = draining_pages_,
            .unscrubbed_pages = unscrubbed_.size(),
            .most_used_pages = most_used_pages_};
}

const PagePool::Sequence& PagePool::find(SequenceId sequence) const {
    const auto found = sequences_.find(sequence);
    if (found == sequences_.end()) {
        throw std::invalid_argument("the sequence is not open");
    }
    return found->second;
}

PagePool::Sequence& PagePool::find(SequenceId sequence) {
    return const_cast<Sequence&>(std::as_const(*this).find(sequence));
}

const PagePool::Step& PagePool::find(StepId step) const {
    const auto found = steps_.find(step);
    if (found == steps_.end()) {
        throw std::invalid_argument("the step is not in progress");
    }
    return found->second;
}

std::shared_ptr<SharedPages> SharedPages::create(std::size_t capacity_pages,
                                                 std::size_t tokens_per_page, Scrub scrub) {
    return std::shared_ptr<SharedPages>(
        new SharedPages(capacity_pages, tokens_per_page, std::move(scrub)));
}

SharedPages::SharedPages(std::size_t capacity_pages, std::size_t tokens_per_page, Scrub scrub)
    : pool_(capacity_pages, tokens_per_page), scrub_(std::move(scrub)) {}

std::unique_ptr<PagedSequence> SharedPages::open(std::size_t most_tokens) {
    const std::scoped_lock lock(in_use_);
    const std::optional<SequenceId> id = pool_.open(most_tokens);
    if (!id) {
        return nullptr;
    }
    try {
        return std::unique_ptr<PagedSequence>(new PagedSequence(shared_from_this(), *id));
    } catch (...) {
        pool_.close(*id);
        throw;
    }
}

PoolUsage SharedPages::usage() const {
    const std::scoped_lock lock(in_use_);
    return pool_.usage();
}

void SharedPages::scrub_released() noexcept {
    while (!pool_.unscrubbed().empty()) {
        const PageHandle page = pool_.unscrubbed().back();
        scrub_(page.id);
        pool_.finish_scrub(page);
    }
}

PagedSequence::PagedSequence(std::shared_ptr<SharedPages> shared, SequenceId id)
    : shared_(std::move(shared)), id_(id) {}

PagedSequence::~PagedSequence() {
    const std::scoped_lock lock(shared_->in_use_);
    shared_->pool_.close(id_);
    shared_->scrub_released();
}

void PagedSequence::truncate(std::size_t tokens) {
    const std::scoped_lock lock(shared_->in_use_);
    shared_->pool_.truncate(id_, tokens);
    committed_tokens_ = tokens;
}

std::span<const PageHandle> PagedSequence::begin_step(std::size_t rows) {
    const std::scoped_lock lock(shared_->in_use_);
    step_ = shared_->pool_.reserve(id_, rows);
    step_rows_ = rows;
    return shared_->pool_.step_pages(step_);
}

void PagedSequence::finish_step(bool succeeded) noexcept {
    const std::scoped_lock lock(shared_->in_use_);
    if (succeeded) {
        shared_->pool_.commit(step_);
        committed_tokens_ += step_rows_;
    } else {
        shared_->pool_.abort(step_);
    }
}

}
