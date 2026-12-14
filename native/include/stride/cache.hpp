#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <span>

#include "stride/pages.hpp"
#include "stride/tensor.hpp"
#include "stride/weights.hpp"

namespace stride {

class SequenceCache {
public:
    virtual ~SequenceCache() = default;
    SequenceCache(const SequenceCache&) = delete;
    SequenceCache& operator=(const SequenceCache&) = delete;

    virtual void truncate(std::size_t tokens) = 0;
    virtual std::size_t committed_tokens() const = 0;
    std::size_t capacity_tokens() const { return capacity_tokens_; }

protected:
    friend class Model;

    SequenceCache(const ModelShape& shape, std::size_t capacity_tokens);

    virtual void begin_step(std::size_t rows) = 0;
    virtual void append(std::size_t layer, std::size_t head, ConstMatrix k, ConstMatrix v) = 0;
    virtual ConstMatrix keys(std::size_t layer, std::size_t head, std::size_t tokens) = 0;
    virtual ConstMatrix values(std::size_t layer, std::size_t head, std::size_t tokens) = 0;
    virtual void finish_step(bool succeeded) noexcept = 0;

    ModelShape shape_;
    std::size_t capacity_tokens_;
    std::mutex in_use_;
};

class KeyValueCache final : public SequenceCache {
public:
    KeyValueCache(const ModelShape& shape, std::size_t capacity_tokens);

    void truncate(std::size_t tokens) override;
    std::size_t committed_tokens() const override { return committed_tokens_; }
    std::size_t storage_bytes() const { return storage_.bytes(); }

private:
    void begin_step(std::size_t rows) override { step_rows_ = rows; }
    void append(std::size_t layer, std::size_t head, ConstMatrix k, ConstMatrix v) override;
    ConstMatrix keys(std::size_t layer, std::size_t head, std::size_t tokens) override;
    ConstMatrix values(std::size_t layer, std::size_t head, std::size_t tokens) override;
    void finish_step(bool succeeded) noexcept override;

    Matrix head_storage(std::size_t layer, std::size_t kind, std::size_t head,
                        std::size_t tokens);

    std::size_t committed_tokens_ = 0;
    std::size_t step_rows_ = 0;
    Buffer storage_;
};

class PagedCache;

class PagedStorage : public std::enable_shared_from_this<PagedStorage> {
public:
    static std::shared_ptr<PagedStorage> create(const ModelShape& shape,
                                                std::size_t capacity_pages,
                                                std::size_t tokens_per_page);

    std::unique_ptr<PagedCache> open(std::size_t most_tokens);
    PoolUsage usage() const;
    std::size_t storage_bytes() const { return storage_.bytes(); }

private:
    friend class PagedCache;

    PagedStorage(const ModelShape& shape, std::size_t capacity_pages,
                 std::size_t tokens_per_page);

    Matrix page_rows(std::size_t layer, std::size_t kind, std::size_t head, std::uint32_t page);
    void scrub_released() noexcept;

    ModelShape shape_;
    std::size_t capacity_pages_;
    std::size_t tokens_per_page_;
    PagePool pool_;
    mutable std::mutex pool_in_use_;
    Buffer storage_;
    Buffer gathered_;
    std::mutex gathered_in_use_;
};

class PagedCache final : public SequenceCache {
public:
    ~PagedCache() override;

    void truncate(std::size_t tokens) override;
    std::size_t committed_tokens() const override { return committed_tokens_; }

private:
    friend class PagedStorage;

    PagedCache(std::shared_ptr<PagedStorage> storage, std::size_t most_tokens,
               SequenceId sequence);

    void begin_step(std::size_t rows) override;
    void append(std::size_t layer, std::size_t head, ConstMatrix k, ConstMatrix v) override;
    ConstMatrix keys(std::size_t layer, std::size_t head, std::size_t tokens) override;
    ConstMatrix values(std::size_t layer, std::size_t head, std::size_t tokens) override;
    void finish_step(bool succeeded) noexcept override;

    void scatter(std::size_t layer, std::size_t kind, std::size_t head, ConstMatrix rows);
    ConstMatrix gather(std::size_t layer, std::size_t kind, std::size_t head,
                       std::size_t tokens);

    std::shared_ptr<PagedStorage> storage_;
    SequenceId sequence_;
    StepId step_{};
    std::size_t step_rows_ = 0;
    std::atomic<std::size_t> committed_tokens_ = 0;
    std::span<const PageHandle> step_pages_;
    std::unique_lock<std::mutex> step_lock_;
};

}
