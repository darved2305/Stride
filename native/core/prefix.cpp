#include "stride/prefix.hpp"

#include <algorithm>
#include <stdexcept>
#include <tuple>

namespace stride {

bool PrefixIndex::Order::operator()(const KeyView& left, const KeyView& right) const {
    if (left.parent != right.parent) {
        return left.parent < right.parent;
    }
    if (left.scope != right.scope) {
        return left.scope < right.scope;
    }
    return std::ranges::lexicographical_compare(left.tokens, right.tokens);
}

PrefixIndex::KeyView PrefixIndex::key(std::string_view scope, const PrefixNode* parent,
                                      std::span<const std::int64_t> page_tokens) {
    if (parent == nullptr) {
        return {0, scope, page_tokens};
    }
    return {parent->id, {}, page_tokens};
}

std::vector<const PrefixNode*> PrefixIndex::match(std::string_view scope,
                                                  std::span<const std::int64_t> tokens) const {
    const std::size_t page_tokens = pool_.tokens_per_page();
    std::vector<const PrefixNode*> matched;
    const PrefixNode* last = nullptr;
    for (; tokens.size() >= page_tokens; tokens = tokens.subspan(page_tokens)) {
        const auto found = nodes_.find(key(scope, last, tokens.first(page_tokens)));
        if (found == nodes_.end()) {
            break;
        }
        last = &found->second;
        matched.push_back(last);
    }
    return matched;
}

const PrefixNode* PrefixIndex::extend(std::string_view scope, const PrefixNode* parent,
                                      std::span<const std::int64_t> page_tokens,
                                      SequenceId sequence) {
    if (page_tokens.size() != pool_.tokens_per_page()) {
        throw std::invalid_argument("only complete pages can be shared");
    }
    const std::size_t index = parent == nullptr ? 0 : parent->depth;
    const KeyView wanted = key(scope, parent, page_tokens);
    if (const auto found = nodes_.find(wanted); found != nodes_.end()) {
        pool_.substitute(sequence, index, found->second.page);
        return &found->second;
    }
    const auto added =
        nodes_
            .emplace(Key{wanted.parent, std::string(wanted.scope),
                         {page_tokens.begin(), page_tokens.end()}},
                     PrefixNode{next_id_, parent, index + 1, {},
                                std::string(parent == nullptr ? scope : parent->scope)})
            .first;
    try {
        pool_.share(sequence, index);
    } catch (...) {
        nodes_.erase(added);
        throw;
    }
    ++next_id_;
    added->second.page = pool_.sequence_pages(sequence)[index];
    return &added->second;
}

void PrefixIndex::touch(const PrefixNode* last, Time now) const noexcept {
    for (; last != nullptr; last = last->parent) {
        last->last_used = now;
    }
}

void PrefixIndex::erase(Nodes::iterator node) {
    pool_.unshare(node->second.page);
    nodes_.erase(node);
}

bool PrefixIndex::evict(std::size_t pages, std::span<const PrefixNode* const> keep) {
    std::vector<Nodes::iterator> idle;
    for (auto node = nodes_.begin(); node != nodes_.end(); ++node) {
        const PrefixNode& entry = node->second;
        const bool kept = entry.depth <= keep.size() && keep[entry.depth - 1] == &entry;
        if (!kept && pool_.is_idle(entry.page)) {
            idle.push_back(node);
        }
    }
    if (idle.size() < pages) {
        return false;
    }
    erase_oldest(std::move(idle), pages);
    return true;
}

void PrefixIndex::erase_oldest(std::vector<Nodes::iterator> idle, std::size_t pages) {
    std::ranges::sort(idle, [](Nodes::iterator left, Nodes::iterator right) {
        const PrefixNode& a = left->second;
        const PrefixNode& b = right->second;
        return std::tuple(a.last_used, b.depth, a.id) < std::tuple(b.last_used, a.depth, b.id);
    });
    for (std::size_t index = 0; index < pages; ++index) {
        erase(idle[index]);
    }
}

std::map<std::string, std::size_t, std::less<>> PrefixIndex::idle_pages_by_scope() const {
    std::map<std::string, std::size_t, std::less<>> counts;
    for (const auto& [key, entry] : nodes_) {
        if (pool_.is_idle(entry.page)) {
            ++counts[entry.scope];
        }
    }
    return counts;
}

std::size_t PrefixIndex::trim_scope(std::string_view scope, std::size_t most_idle_pages) {
    std::vector<Nodes::iterator> idle;
    for (auto node = nodes_.begin(); node != nodes_.end(); ++node) {
        if (node->second.scope == scope && pool_.is_idle(node->second.page)) {
            idle.push_back(node);
        }
    }
    if (idle.size() <= most_idle_pages) {
        return 0;
    }
    const std::size_t pages = idle.size() - most_idle_pages;
    erase_oldest(std::move(idle), pages);
    return pages;
}

std::size_t PrefixIndex::drop_idle(Time now, double idle_seconds) {
    std::size_t dropped = 0;
    for (auto node = nodes_.begin(); node != nodes_.end();) {
        const auto current = node++;
        const PrefixNode& entry = current->second;
        const double idle = std::chrono::duration<double>(now - entry.last_used).count();
        if (idle >= idle_seconds && pool_.is_idle(entry.page)) {
            erase(current);
            ++dropped;
        }
    }
    return dropped;
}

}
