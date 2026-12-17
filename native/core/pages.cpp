#include "stride/pages.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <utility>

#include "stride/prefix.hpp"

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

std::optional<SequenceId> PagePool::open(std::size_t most_tokens,
                                         std::span<const PageHandle> shared) {
    const std::size_t needed = pages_for(most_tokens);
    if (needed == 0 || needed > pages_.size()) {
        throw std::invalid_argument("a sequence of this length can never fit in the pool");
    }
    if (shared.size() > most_tokens / tokens_per_page_ ||
        !std::ranges::all_of(shared, [&](PageHandle page) {
            return is_current(page) && pages_[page.id].shared;
        })) {
        throw std::invalid_argument("a sequence can only start from shared pages that fit in it");
    }
    const std::size_t added = needed - shared.size();
    if (added > free_.size() - promised_pages_) {
        return std::nullopt;
    }
    const SequenceId id{next_sequence_};
    Sequence sequence{.pages = {},
                      .most_tokens = most_tokens,
                      .committed_tokens = shared.size() * tokens_per_page_,
                      .promised_pages = added,
                      .shared_pages = shared.size(),
                      .step = std::nullopt};
    sequence.pages.reserve(needed);
    sequence.pages.assign(shared.begin(), shared.end());
    sequences_.emplace(id, std::move(sequence));
    ++next_sequence_;
    promised_pages_ += added;
    for (const PageHandle page : shared) {
        ++pages_[page.id].sequences;
    }
    return id;
}

void PagePool::close(SequenceId id) {
    Sequence& sequence = find(id);
    promised_pages_ -= sequence.promised_pages;
    for (const PageHandle page : sequence.pages) {
        --pages_[page.id].sequences;
        release_unowned(page);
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
    if (tokens < sequence.shared_pages * tokens_per_page_) {
        throw std::invalid_argument("a sequence cannot be shortened into shared pages");
    }
    sequence.committed_tokens = tokens;
}

PagePool::Sequence& PagePool::find_complete_page(SequenceId id, std::size_t index) {
    Sequence& sequence = find(id);
    if (sequence.step) {
        throw std::logic_error("pages cannot be shared during a step");
    }
    if (index != sequence.shared_pages ||
        index >= sequence.committed_tokens / tokens_per_page_) {
        throw std::invalid_argument("only the next complete page can be shared");
    }
    return sequence;
}

void PagePool::share(SequenceId id, std::size_t index) {
    Sequence& sequence = find_complete_page(id, index);
    pages_[sequence.pages[index].id].shared = true;
    ++sequence.shared_pages;
}

void PagePool::substitute(SequenceId id, std::size_t index, PageHandle shared) {
    Sequence& sequence = find_complete_page(id, index);
    if (!is_current(shared) || !pages_[shared.id].shared) {
        throw std::invalid_argument("the replacement is not a shared page");
    }
    const PageHandle replaced = std::exchange(sequence.pages[index], shared);
    ++pages_[shared.id].sequences;
    --pages_[replaced.id].sequences;
    release_unowned(replaced);
    ++sequence.shared_pages;
}

void PagePool::unshare(PageHandle page) {
    if (!is_current(page) || !pages_[page.id].shared) {
        throw std::invalid_argument("the page is not shared");
    }
    pages_[page.id].shared = false;
    release_unowned(page);
}

bool PagePool::is_idle(PageHandle page) const {
    const Page& entry = pages_[page.id];
    return is_current(page) && entry.shared && entry.sequences == 0 && entry.step_pins == 0;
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
        Page& entry = pages_[stored.pages[index].id];
        entry.state = PageState::held;
        entry.sequences = 1;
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

void PagePool::release_unowned(PageHandle page) noexcept {
    Page& entry = pages_[page.id];
    if (entry.sequences != 0 || entry.shared) {
        return;
    }
    if (entry.step_pins == 0) {
        retire(page);
    } else {
        entry.state = PageState::draining;
        ++draining_pages_;
    }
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
    const auto idle_pages = static_cast<std::size_t>(std::ranges::count_if(
        pages_, [](const Page& page) {
            return page.shared && page.sequences == 0 && page.step_pins == 0;
        }));
    return {.capacity_pages = pages_.size(),
            .free_pages = free_.size(),
            .promised_pages = promised_pages_,
            .held_pages =
                pages_.size() - free_.size() - draining_pages_ - unscrubbed_.size() - idle_pages,
            .draining_pages = draining_pages_,
            .unscrubbed_pages = unscrubbed_.size(),
            .most_used_pages = most_used_pages_,
            .idle_pages = idle_pages};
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
    : pool_(capacity_pages, tokens_per_page),
      prefixes_(std::make_unique<PrefixIndex>(pool_)),
      scrub_(std::move(scrub)) {}

SharedPages::~SharedPages() = default;

std::unique_ptr<PagedSequence> SharedPages::open(std::size_t most_tokens) {
    const std::scoped_lock lock(in_use_);
    return open_after(most_tokens, {}, {}, std::nullopt);
}

std::unique_ptr<PagedSequence> SharedPages::open_shared(std::size_t most_tokens,
                                                        std::span<const std::int64_t> prompt,
                                                        std::string_view scope) {
    if (prompt.empty() || prompt.size() > most_tokens) {
        throw std::invalid_argument("the prompt must fit in the sequence");
    }
    const std::scoped_lock lock(in_use_);
    const std::vector<const PrefixNode*> matched =
        prefixes_->match(scope, prompt.first(prompt.size() - 1));
    return open_after(most_tokens, matched,
                      prompt.first(matched.size() * pool_.tokens_per_page()),
                      std::string(scope));
}

std::unique_ptr<PagedSequence> SharedPages::open_after(
    std::size_t most_tokens, std::span<const PrefixNode* const> matched,
    std::span<const std::int64_t> tokens, std::optional<std::string> scope) {
    const std::size_t needed = pool_.pages_for(most_tokens);
    const PoolUsage now = pool_.usage();
    if (needed <= now.capacity_pages) {
        const std::size_t available = now.free_pages - now.promised_pages;
        const std::size_t added = needed - matched.size();
        if (added > available && !prefixes_->evict(added - available, matched)) {
            return nullptr;
        }
        scrub_released();
    }
    std::vector<PageHandle> pages;
    for (const PrefixNode* node : matched) {
        pages.push_back(node->page);
    }
    std::vector<std::int64_t> recorded;
    recorded.reserve(most_tokens);
    recorded.assign(tokens.begin(), tokens.end());
    const std::optional<SequenceId> id = pool_.open(most_tokens, pages);
    if (!id) {
        return nullptr;
    }
    const PrefixNode* last = matched.empty() ? nullptr : matched.back();
    try {
        std::unique_ptr<PagedSequence> sequence(new PagedSequence(
            shared_from_this(), *id, std::move(recorded), std::move(scope), last));
        prefixes_->touch(last, std::chrono::steady_clock::now());
        return sequence;
    } catch (...) {
        pool_.close(*id);
        throw;
    }
}

std::size_t SharedPages::drop_idle(double idle_seconds) {
    if (!(idle_seconds >= 0)) {
        throw std::invalid_argument("idle seconds must not be negative");
    }
    const std::scoped_lock lock(in_use_);
    const std::size_t dropped =
        prefixes_->drop_idle(std::chrono::steady_clock::now(), idle_seconds);
    scrub_released();
    return dropped;
}

std::map<std::string, std::size_t, std::less<>> SharedPages::idle_pages_by_scope() const {
    const std::scoped_lock lock(in_use_);
    return prefixes_->idle_pages_by_scope();
}

std::size_t SharedPages::trim_scope(std::string_view scope, std::size_t most_idle_pages) {
    const std::scoped_lock lock(in_use_);
    const std::size_t dropped = prefixes_->trim_scope(scope, most_idle_pages);
    scrub_released();
    return dropped;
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

PagedSequence::PagedSequence(std::shared_ptr<SharedPages> shared, SequenceId id,
                             std::vector<std::int64_t> tokens, std::optional<std::string> scope,
                             const PrefixNode* published)
    : shared_(std::move(shared)),
      id_(id),
      tokens_(std::move(tokens)),
      scope_(std::move(scope)),
      published_(published),
      committed_tokens_(tokens_.size()) {}

PagedSequence::~PagedSequence() {
    const std::scoped_lock lock(shared_->in_use_);
    shared_->pool_.close(id_);
    shared_->scrub_released();
}

void PagedSequence::truncate(std::size_t tokens) {
    const std::scoped_lock lock(shared_->in_use_);
    shared_->pool_.truncate(id_, tokens);
    tokens_.resize(tokens);
    committed_tokens_ = tokens;
}

std::span<const PageHandle> PagedSequence::begin_step(std::span<const std::int64_t> ids) {
    const std::scoped_lock lock(shared_->in_use_);
    step_ = shared_->pool_.reserve(id_, ids.size());
    tokens_.insert(tokens_.end(), ids.begin(), ids.end());
    return shared_->pool_.step_pages(step_);
}

void PagedSequence::finish_step(bool succeeded) noexcept {
    const std::scoped_lock lock(shared_->in_use_);
    if (succeeded) {
        shared_->pool_.commit(step_);
        committed_tokens_ = tokens_.size();
    } else {
        shared_->pool_.abort(step_);
        tokens_.resize(committed_tokens_);
    }
}

void PagedSequence::publish() {
    if (!scope_) {
        return;
    }
    const std::scoped_lock lock(shared_->in_use_);
    const std::size_t page_tokens = shared_->pool_.tokens_per_page();
    const std::span<const std::int64_t> committed =
        std::span(tokens_).first(committed_tokens_);
    const PrefixNode* const before = published_;
    for (std::size_t first = published_ == nullptr ? 0 : published_->depth * page_tokens;
         committed.size() - first >= page_tokens; first += page_tokens) {
        published_ = shared_->prefixes_->extend(*scope_, published_,
                                                committed.subspan(first, page_tokens), id_);
    }
    if (published_ != before) {
        shared_->prefixes_->touch(published_, std::chrono::steady_clock::now());
        shared_->scrub_released();
    }
}

}
