#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "stride/pages.hpp"

namespace stride {

struct PrefixNode {
    std::uint64_t id;
    const PrefixNode* parent;
    std::size_t depth;
    PageHandle page;
    std::string scope;
    mutable std::chrono::steady_clock::time_point last_used{};
};

class PrefixIndex {
public:
    using Time = std::chrono::steady_clock::time_point;

    explicit PrefixIndex(PagePool& pool) : pool_(pool) {}

    std::vector<const PrefixNode*> match(std::string_view scope,
                                         std::span<const std::int64_t> tokens) const;
    const PrefixNode* extend(std::string_view scope, const PrefixNode* parent,
                             std::span<const std::int64_t> page_tokens, SequenceId sequence);
    void touch(const PrefixNode* last, Time now) const noexcept;
    bool evict(std::size_t pages, std::span<const PrefixNode* const> keep);
    std::size_t drop_idle(Time now, double idle_seconds);
    std::map<std::string, std::size_t, std::less<>> idle_pages_by_scope() const;
    std::size_t trim_scope(std::string_view scope, std::size_t most_idle_pages);
    std::size_t size() const { return nodes_.size(); }

private:
    struct KeyView {
        std::uint64_t parent;
        std::string_view scope;
        std::span<const std::int64_t> tokens;
    };

    struct Key {
        std::uint64_t parent;
        std::string scope;
        std::vector<std::int64_t> tokens;

        operator KeyView() const { return {parent, scope, tokens}; }
    };

    struct Order {
        using is_transparent = void;
        bool operator()(const KeyView& left, const KeyView& right) const;
    };

    using Nodes = std::map<Key, PrefixNode, Order>;

    static KeyView key(std::string_view scope, const PrefixNode* parent,
                       std::span<const std::int64_t> page_tokens);
    void erase(Nodes::iterator node);
    void erase_oldest(std::vector<Nodes::iterator> idle, std::size_t pages);

    PagePool& pool_;
    Nodes nodes_;
    std::uint64_t next_id_ = 1;
};

}
