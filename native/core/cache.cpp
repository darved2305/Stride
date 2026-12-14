#include "stride/cache.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace stride {

namespace {

constexpr std::size_t kKeys = 0;
constexpr std::size_t kValues = 1;

void copy_rows(ConstMatrix source, Matrix destination) {
    for (std::size_t row = 0; row < source.extent(0); ++row) {
        std::copy_n(source.row(row), source.extent(1), destination.row(row));
    }
}

}

SequenceCache::SequenceCache(const ModelShape& shape, std::size_t capacity_tokens)
    : shape_(shape), capacity_tokens_(capacity_tokens) {
    shape.validate();
    if (capacity_tokens == 0 || capacity_tokens > shape.max_positions) {
        throw std::invalid_argument("cache capacity must be between 1 and " +
                                    std::to_string(shape.max_positions) + " tokens");
    }
}

KeyValueCache::KeyValueCache(const ModelShape& shape, std::size_t capacity_tokens)
    : SequenceCache(shape, capacity_tokens) {
    storage_ = Buffer(checked_product(checked_product(2 * shape.layers, shape.kv_channels()),
                                      capacity_tokens));
}

void KeyValueCache::truncate(std::size_t tokens) {
    const std::scoped_lock lock(in_use_);
    if (tokens > committed_tokens_) {
        throw std::invalid_argument("cannot keep more tokens than the cache holds");
    }
    committed_tokens_ = tokens;
}

Matrix KeyValueCache::head_storage(std::size_t layer, std::size_t kind, std::size_t head,
                                   std::size_t tokens) {
    const std::size_t head_elements = capacity_tokens_ * shape_.head_width();
    const std::size_t index = (2 * layer + kind) * shape_.kv_heads + head;
    return {storage_.span().subspan(index * head_elements, head_elements),
            {tokens, shape_.head_width()}};
}

void KeyValueCache::append(std::size_t layer, std::size_t head, ConstMatrix k, ConstMatrix v) {
    const std::size_t rows = k.extent(0);
    const std::size_t visible = committed_tokens_ + rows;
    copy_rows(k, head_storage(layer, kKeys, head, visible).slice(0, committed_tokens_, rows));
    copy_rows(v, head_storage(layer, kValues, head, visible).slice(0, committed_tokens_, rows));
}

ConstMatrix KeyValueCache::keys(std::size_t layer, std::size_t head, std::size_t tokens) {
    return head_storage(layer, kKeys, head, tokens);
}

ConstMatrix KeyValueCache::values(std::size_t layer, std::size_t head, std::size_t tokens) {
    return head_storage(layer, kValues, head, tokens);
}

void KeyValueCache::finish_step(bool succeeded) noexcept {
    if (succeeded) {
        committed_tokens_ += step_rows_;
    }
}

std::shared_ptr<PagedStorage> PagedStorage::create(const ModelShape& shape,
                                                   std::size_t capacity_pages,
                                                   std::size_t tokens_per_page) {
    return std::shared_ptr<PagedStorage>(
        new PagedStorage(shape, capacity_pages, tokens_per_page));
}

PagedStorage::PagedStorage(const ModelShape& shape, std::size_t capacity_pages,
                           std::size_t tokens_per_page)
    : shape_(shape),
      capacity_pages_(capacity_pages),
      tokens_per_page_(tokens_per_page),
      pool_(capacity_pages, tokens_per_page) {
    shape.validate();
    const std::size_t tokens = checked_product(capacity_pages, tokens_per_page);
    storage_ = Buffer(checked_product(checked_product(2 * shape.layers, shape.kv_channels()),
                                      tokens));
    gathered_ = Buffer(
        checked_product(2 * std::min(tokens, shape.max_positions), shape.head_width()));
    std::ranges::fill(storage_.span(), std::numeric_limits<float>::quiet_NaN());
}

std::unique_ptr<PagedCache> PagedStorage::open(std::size_t most_tokens) {
    const std::scoped_lock lock(pool_in_use_);
    const std::optional<SequenceId> sequence = pool_.open(most_tokens);
    if (!sequence) {
        return nullptr;
    }
    try {
        return std::unique_ptr<PagedCache>(
            new PagedCache(shared_from_this(), most_tokens, *sequence));
    } catch (...) {
        pool_.close(*sequence);
        throw;
    }
}

PoolUsage PagedStorage::usage() const {
    const std::scoped_lock lock(pool_in_use_);
    return pool_.usage();
}

Matrix PagedStorage::page_rows(std::size_t layer, std::size_t kind, std::size_t head,
                               std::uint32_t page) {
    const std::size_t elements = tokens_per_page_ * shape_.head_width();
    const std::size_t index = ((2 * layer + kind) * capacity_pages_ + page) * shape_.kv_heads + head;
    return {storage_.span().subspan(index * elements, elements), {tokens_per_page_, shape_.head_width()}};
}

void PagedStorage::scrub_released() noexcept {
    while (!pool_.unscrubbed().empty()) {
        const PageHandle page = pool_.unscrubbed().back();
        for (std::size_t layer = 0; layer < shape_.layers; ++layer) {
            for (const std::size_t kind : {kKeys, kValues}) {
                const Matrix first = page_rows(layer, kind, 0, page.id);
                std::fill_n(first.data(), tokens_per_page_ * shape_.kv_channels(),
                            std::numeric_limits<float>::quiet_NaN());
            }
        }
        pool_.finish_scrub(page);
    }
}

PagedCache::PagedCache(std::shared_ptr<PagedStorage> storage, std::size_t most_tokens,
                       SequenceId sequence)
    : SequenceCache(storage->shape_, most_tokens),
      storage_(std::move(storage)),
      sequence_(sequence) {}

PagedCache::~PagedCache() {
    const std::scoped_lock lock(storage_->pool_in_use_);
    storage_->pool_.close(sequence_);
    storage_->scrub_released();
}

void PagedCache::truncate(std::size_t tokens) {
    const std::scoped_lock lock(in_use_, storage_->pool_in_use_);
    storage_->pool_.truncate(sequence_, tokens);
    committed_tokens_ = tokens;
}

void PagedCache::begin_step(std::size_t rows) {
    std::unique_lock gathered(storage_->gathered_in_use_);
    const std::scoped_lock lock(storage_->pool_in_use_);
    step_ = storage_->pool_.reserve(sequence_, rows);
    step_pages_ = storage_->pool_.step_pages(step_);
    step_rows_ = rows;
    step_lock_ = std::move(gathered);
}

void PagedCache::finish_step(bool succeeded) noexcept {
    {
        const std::scoped_lock lock(storage_->pool_in_use_);
        if (succeeded) {
            storage_->pool_.commit(step_);
            committed_tokens_ += step_rows_;
        } else {
            storage_->pool_.abort(step_);
        }
    }
    step_pages_ = {};
    step_lock_.unlock();
}

void PagedCache::append(std::size_t layer, std::size_t head, ConstMatrix k, ConstMatrix v) {
    scatter(layer, kKeys, head, k);
    scatter(layer, kValues, head, v);
}

void PagedCache::scatter(std::size_t layer, std::size_t kind, std::size_t head,
                         ConstMatrix rows) {
    const std::size_t page_tokens = storage_->tokens_per_page_;
    for (std::size_t done = 0; done < rows.extent(0);) {
        const std::size_t position = committed_tokens_ + done;
        const std::size_t offset = position % page_tokens;
        const std::size_t count = std::min(page_tokens - offset, rows.extent(0) - done);
        const Matrix page =
            storage_->page_rows(layer, kind, head, step_pages_[position / page_tokens].id);
        copy_rows(rows.slice(0, done, count), page.slice(0, offset, count));
        done += count;
    }
}

ConstMatrix PagedCache::gather(std::size_t layer, std::size_t kind, std::size_t head,
                               std::size_t tokens) {
    const std::size_t page_tokens = storage_->tokens_per_page_;
    const std::span<float> gathered = storage_->gathered_.span();
    const std::size_t half = gathered.size() / 2;
    const Matrix rows(gathered.subspan(kind * half, half), {tokens, shape_.head_width()});
    for (std::size_t first = 0; first < tokens; first += page_tokens) {
        const std::size_t count = std::min(page_tokens, tokens - first);
        const Matrix page =
            storage_->page_rows(layer, kind, head, step_pages_[first / page_tokens].id);
        copy_rows(page.slice(0, 0, count), rows.slice(0, first, count));
    }
    return rows;
}

ConstMatrix PagedCache::keys(std::size_t layer, std::size_t head, std::size_t tokens) {
    return gather(layer, kKeys, head, tokens);
}

ConstMatrix PagedCache::values(std::size_t layer, std::size_t head, std::size_t tokens) {
    return gather(layer, kValues, head, tokens);
}

}
