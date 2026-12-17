#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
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
    std::size_t idle_pages = 0;

    bool operator==(const PoolUsage&) const = default;
};

class PagePool {
public:
    PagePool(std::size_t capacity_pages, std::size_t tokens_per_page);

    std::optional<SequenceId> open(std::size_t most_tokens,
                                   std::span<const PageHandle> shared = {});
    void close(SequenceId sequence);
    void truncate(SequenceId sequence, std::size_t tokens);

    StepId reserve(SequenceId sequence, std::size_t rows);
    void commit(StepId step);
    void abort(StepId step);

    void share(SequenceId sequence, std::size_t index);
    void substitute(SequenceId sequence, std::size_t index, PageHandle shared);
    void unshare(PageHandle page);
    bool is_idle(PageHandle page) const;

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
        std::uint32_t sequences = 0;
        bool shared = false;
        PageState state = PageState::free;
    };

    struct Sequence {
        std::vector<PageHandle> pages;
        std::size_t most_tokens;
        std::size_t committed_tokens = 0;
        std::size_t promised_pages;
        std::size_t shared_pages = 0;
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
    Sequence& find_complete_page(SequenceId sequence, std::size_t index);
    void retire(PageHandle page) noexcept;
    void release_unowned(PageHandle page) noexcept;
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

class PagedSequence;
class PrefixIndex;
struct PrefixNode;

class SharedPages : public std::enable_shared_from_this<SharedPages> {
public:
    using Scrub = std::function<void(std::uint32_t page)>;

    static std::shared_ptr<SharedPages> create(std::size_t capacity_pages,
                                               std::size_t tokens_per_page, Scrub scrub);
    ~SharedPages();

    std::unique_ptr<PagedSequence> open(std::size_t most_tokens);
    std::unique_ptr<PagedSequence> open_shared(std::size_t most_tokens,
                                               std::span<const std::int64_t> prompt,
                                               std::string_view scope);
    std::size_t drop_idle(double idle_seconds);
    std::map<std::string, std::size_t, std::less<>> idle_pages_by_scope() const;
    std::size_t trim_scope(std::string_view scope, std::size_t most_idle_pages);
    PoolUsage usage() const;

private:
    friend class PagedSequence;

    SharedPages(std::size_t capacity_pages, std::size_t tokens_per_page, Scrub scrub);

    std::unique_ptr<PagedSequence> open_after(std::size_t most_tokens,
                                              std::span<const PrefixNode* const> matched,
                                              std::span<const std::int64_t> tokens,
                                              std::optional<std::string> scope);
    void scrub_released() noexcept;

    PagePool pool_;
    std::unique_ptr<PrefixIndex> prefixes_;
    Scrub scrub_;
    mutable std::mutex in_use_;
};

class PagedSequence {
public:
    ~PagedSequence();
    PagedSequence(const PagedSequence&) = delete;
    PagedSequence& operator=(const PagedSequence&) = delete;

    void truncate(std::size_t tokens);
    std::size_t committed_tokens() const { return committed_tokens_; }
    std::span<const PageHandle> begin_step(std::span<const std::int64_t> ids);
    void finish_step(bool succeeded) noexcept;
    void publish();

private:
    friend class SharedPages;

    PagedSequence(std::shared_ptr<SharedPages> shared, SequenceId id,
                  std::vector<std::int64_t> tokens, std::optional<std::string> scope,
                  const PrefixNode* published);

    std::shared_ptr<SharedPages> shared_;
    SequenceId id_;
    StepId step_{};
    std::vector<std::int64_t> tokens_;
    std::optional<std::string> scope_;
    const PrefixNode* published_;
    std::atomic<std::size_t> committed_tokens_ = 0;
};

}
