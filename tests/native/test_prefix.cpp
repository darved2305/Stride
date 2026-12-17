#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "stride/pages.hpp"
#include "stride/prefix.hpp"

namespace {

using stride::PagedSequence;
using stride::PageHandle;
using stride::PagePool;
using stride::PoolUsage;
using stride::PrefixIndex;
using stride::PrefixNode;
using stride::SequenceId;
using stride::SharedPages;
using Tokens = std::vector<std::int64_t>;
using std::chrono::seconds;

constexpr std::size_t kNeverFail = std::numeric_limits<std::size_t>::max();
std::size_t allocations_before_failure = kNeverFail;

void check(bool condition, std::source_location where = std::source_location::current()) {
    if (!condition) {
        std::fprintf(stderr, "check failed at %s:%u\n", where.file_name(), where.line());
        std::exit(1);
    }
}

template <typename Error, typename Operation>
void check_throws(Operation operation,
                  std::source_location where = std::source_location::current()) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    check(false, where);
}

std::size_t pick(std::mt19937& generator, std::size_t first, std::size_t last) {
    return std::uniform_int_distribution<std::size_t>(first, last)(generator);
}

Tokens count_up(std::size_t tokens, std::int64_t first = 0) {
    Tokens ids(tokens);
    for (std::size_t index = 0; index < tokens; ++index) {
        ids[index] = first + static_cast<std::int64_t>(index);
    }
    return ids;
}

std::shared_ptr<SharedPages> make_pages(std::size_t capacity, std::size_t page_tokens) {
    return SharedPages::create(capacity, page_tokens, [](std::uint32_t) {});
}

void feed(PagedSequence& sequence, const Tokens& ids) {
    sequence.begin_step(std::span(ids).subspan(sequence.committed_tokens()));
    sequence.finish_step(true);
}

void run_and_publish(SharedPages& pages, const Tokens& ids, std::string_view scope = "a") {
    const auto sequence = pages.open_shared(ids.size(), ids, scope);
    check(sequence != nullptr);
    feed(*sequence, ids);
    sequence->publish();
}

std::size_t reused(SharedPages& pages, const Tokens& ids, std::string_view scope = "a") {
    const auto sequence = pages.open_shared(ids.size(), ids, scope);
    check(sequence != nullptr);
    return sequence->committed_tokens();
}

void test_reuse_stops_before_the_last_prompt_token() {
    for (const std::size_t page_tokens : {1U, 4U, 8U, 16U, 32U}) {
        const auto pages = make_pages(8, page_tokens);
        run_and_publish(*pages, count_up(3 * page_tokens));
        check(pages->usage().idle_pages == 3);
        check(pages->usage().held_pages == 0);
        for (std::size_t tokens = 1; tokens <= 3 * page_tokens + 1; ++tokens) {
            check(reused(*pages, count_up(tokens)) ==
                  (tokens - 1) / page_tokens * page_tokens);
        }
    }
}

void test_one_changed_token_stops_the_match() {
    const auto pages = make_pages(16, 4);
    run_and_publish(*pages, count_up(12));
    for (std::size_t changed = 0; changed < 12; ++changed) {
        Tokens ids = count_up(13);
        ids[changed] = 99;
        check(reused(*pages, ids) == changed / 4 * 4);
    }
    Tokens shifted = count_up(8, 4);
    shifted.push_back(0);
    check(reused(*pages, shifted) == 0);
}

void test_scopes_are_separate() {
    const auto pages = make_pages(8, 4);
    run_and_publish(*pages, count_up(8), "a");
    check(reused(*pages, count_up(9), "b") == 0);
    check(reused(*pages, count_up(9), "") == 0);
    check(reused(*pages, count_up(9), std::string_view("a\0", 2)) == 0);
    run_and_publish(*pages, count_up(8), "b");
    check(pages->usage().idle_pages == 4);
    check(reused(*pages, count_up(9), "a") == 8);
}

void test_unpublished_and_failed_steps_are_not_shared() {
    const auto pages = make_pages(8, 4);
    const Tokens ids = count_up(12);
    const auto sequence = pages->open_shared(12, ids, "a");
    sequence->begin_step(std::span(ids).first(8));
    sequence->finish_step(false);
    sequence->publish();
    check(reused(*pages, ids) == 0);
    sequence->begin_step(std::span(ids).first(7));
    sequence->finish_step(true);
    check(reused(*pages, ids) == 0);
    sequence->publish();
    check(reused(*pages, ids) == 4);

    const auto unshared = pages->open(8);
    feed(*unshared, count_up(8, 50));
    unshared->publish();
    check(reused(*pages, count_up(9, 50)) == 0);
}

void test_equal_pages_are_merged() {
    const auto pages = make_pages(12, 4);
    const Tokens ids = count_up(9);
    const auto first = pages->open_shared(12, ids, "a");
    const auto second = pages->open_shared(12, ids, "a");
    feed(*first, ids);
    feed(*second, ids);
    check(pages->usage().held_pages == 6);
    first->publish();
    second->publish();
    check(pages->usage().held_pages == 4);
    check(pages->usage().free_pages == 8);
    const Tokens next{7};
    const auto table = first->begin_step(next);
    const std::vector<PageHandle> first_pages(table.begin(), table.end());
    first->finish_step(true);
    const auto other = second->begin_step(next);
    check(std::equal(other.begin(), other.begin() + 2, first_pages.begin()));
    check(other[2].id != first_pages[2].id);
    second->finish_step(true);
}

void test_shared_pages_cannot_be_rewritten() {
    const auto pages = make_pages(8, 4);
    const Tokens ids = count_up(11);
    const auto sequence = pages->open_shared(12, ids, "a");
    feed(*sequence, ids);
    sequence->publish();
    check_throws<std::invalid_argument>([&] { sequence->truncate(7); });
    check(sequence->committed_tokens() == 11);
    sequence->truncate(8);
    const auto follower = pages->open_shared(12, ids, "a");
    check(follower->committed_tokens() == 8);
    check_throws<std::invalid_argument>([&] { follower->truncate(0); });
}

void test_room_is_made_from_the_oldest_idle_pages() {
    const auto pages = make_pages(6, 4);
    run_and_publish(*pages, count_up(8, 100));
    run_and_publish(*pages, count_up(8, 200));
    run_and_publish(*pages, count_up(8, 300));
    check(pages->usage().idle_pages == 6);
    check(reused(*pages, count_up(9, 100)) == 8);
    auto large = pages->open(12);
    check(large != nullptr);
    check(pages->usage().idle_pages == 3);
    check(pages->open(16) == nullptr);
    check(pages->usage().idle_pages == 3);
    large.reset();
    check(reused(*pages, count_up(8, 100)) == 4);
    check(reused(*pages, count_up(8, 200)) == 0);
    check(reused(*pages, count_up(8, 300)) == 4);
}

void test_pages_in_use_are_never_evicted() {
    const auto pages = make_pages(4, 4);
    const Tokens ids = count_up(9);
    const auto sequence = pages->open_shared(12, ids, "a");
    feed(*sequence, ids);
    sequence->publish();
    check(pages->drop_idle(0) == 0);
    check(pages->open(8) == nullptr);
    const auto follower = pages->open_shared(12, ids, "a");
    check(follower->committed_tokens() == 8);
    check(pages->open(1) == nullptr);
}

void test_a_match_is_not_evicted_to_make_its_own_room() {
    const auto pages = make_pages(4, 4);
    run_and_publish(*pages, count_up(8));
    run_and_publish(*pages, count_up(8, 50));
    const auto sequence = pages->open_shared(16, count_up(16), "a");
    check(sequence != nullptr);
    check(sequence->committed_tokens() == 8);
    check(pages->usage().idle_pages == 0);
}

void test_old_prefixes_expire_from_the_end() {
    PagePool pool(6, 2);
    PrefixIndex index(pool);
    const PrefixIndex::Time start{};
    const auto publish = [&](const Tokens& ids, PrefixIndex::Time now) {
        const SequenceId sequence = *pool.open(ids.size());
        pool.commit(pool.reserve(sequence, ids.size()));
        const PrefixNode* last = nullptr;
        for (std::size_t first = 0; first < ids.size(); first += 2) {
            last = index.extend("a", last, std::span(ids).subspan(first, 2), sequence);
        }
        index.touch(last, now);
        pool.close(sequence);
        while (!pool.unscrubbed().empty()) {
            pool.finish_scrub(pool.unscrubbed().front());
        }
    };
    publish({1, 2, 3, 4}, start);
    publish({1, 2, 5, 6}, start + seconds(10));
    check(index.size() == 3);
    check(index.drop_idle(start + seconds(19), 20) == 0);
    check(index.drop_idle(start + seconds(20), 20) == 1);
    check(index.match("a", Tokens{1, 2, 3, 4}).size() == 1);
    check(index.match("a", Tokens{1, 2, 5, 6}).size() == 2);
    check(index.drop_idle(start + seconds(30), 20) == 2);
    check(index.size() == 0);
    const auto pages = make_pages(2, 2);
    check_throws<std::invalid_argument>([&] { pages->drop_idle(-1); });
    check_throws<std::invalid_argument>(
        [&] { pages->drop_idle(std::numeric_limits<double>::quiet_NaN()); });
}

std::size_t idle_in(const SharedPages& pages, std::string_view scope) {
    const auto counts = pages.idle_pages_by_scope();
    const auto found = counts.find(scope);
    return found == counts.end() ? 0 : found->second;
}

void test_each_scope_keeps_at_most_its_idle_pages() {
    const auto pages = make_pages(16, 4);
    run_and_publish(*pages, count_up(8, 100), "a");
    run_and_publish(*pages, count_up(8, 200), "a");
    run_and_publish(*pages, count_up(12, 300), "b");
    check(idle_in(*pages, "a") == 4);
    check(idle_in(*pages, "b") == 3);
    check(pages->idle_pages_by_scope().size() == 2);
    check(pages->trim_scope("a", 4) == 0);
    check(pages->trim_scope("missing", 0) == 0);
    check(pages->trim_scope("a", 2) == 2);
    check(pages->usage().idle_pages == 5);
    check(reused(*pages, count_up(9, 100), "a") == 0);
    check(reused(*pages, count_up(9, 200), "a") == 8);
    check(pages->trim_scope("a", 1) == 1);
    check(reused(*pages, count_up(9, 200), "a") == 4);
    check(reused(*pages, count_up(13, 300), "b") == 12);
    {
        const auto holder = pages->open_shared(13, count_up(13, 300), "b");
        check(holder->committed_tokens() == 12);
        check(pages->trim_scope("b", 0) == 0);
        check(idle_in(*pages, "b") == 0);
    }
    check(idle_in(*pages, "b") == 3);
    check(pages->trim_scope("b", 0) == 3);
    check(reused(*pages, count_up(13, 300), "b") == 0);
    check(pages->usage().idle_pages == 1);
}

void test_invalid_sharing_is_rejected() {
    PagePool pool(4, 4);
    const SequenceId sequence = *pool.open(8);
    pool.commit(pool.reserve(sequence, 7));
    const PageHandle first = pool.sequence_pages(sequence)[0];
    check_throws<std::invalid_argument>([&] { pool.share(sequence, 1); });
    check_throws<std::invalid_argument>([&] { pool.open(8, std::vector{first}); });
    check_throws<std::invalid_argument>([&] { pool.unshare(first); });
    check_throws<std::invalid_argument>([&] { pool.substitute(sequence, 0, first); });
    pool.share(sequence, 0);
    check_throws<std::invalid_argument>([&] { pool.share(sequence, 0); });
    check_throws<std::invalid_argument>([&] { pool.open(3, std::vector{first}); });
    const auto step = pool.reserve(sequence, 1);
    check_throws<std::logic_error>([&] { pool.share(sequence, 1); });
    pool.close(sequence);
    check(!pool.is_idle(first));
    pool.commit(step);
    check(pool.is_idle(first));
    pool.unshare(first);
    check_throws<std::invalid_argument>([&] { pool.open(8, std::vector{first}); });
    const auto pages = make_pages(4, 4);
    check_throws<std::invalid_argument>([&] { pages->open_shared(4, {}, "a"); });
    check_throws<std::invalid_argument>([&] { pages->open_shared(4, count_up(5), "a"); });
    check_throws<std::invalid_argument>([&] { pages->open_shared(17, count_up(5), "a"); });
}

void test_unsharing_leaves_the_page_with_its_sequence() {
    PagePool pool(2, 4);
    const SequenceId sequence = *pool.open(8);
    pool.commit(pool.reserve(sequence, 4));
    const PageHandle page = pool.sequence_pages(sequence)[0];
    pool.share(sequence, 0);
    pool.unshare(page);
    check(pool.is_current(page));
    check(pool.usage().held_pages == 1);
    pool.close(sequence);
    check(!pool.is_current(page));
    check(pool.unscrubbed().size() == 1);
}

void test_publishing_during_a_step_changes_nothing() {
    const auto pages = make_pages(6, 4);
    const Tokens ids = count_up(9);
    const auto sequence = pages->open_shared(9, ids, "a");
    sequence->begin_step(std::span(ids).first(4));
    sequence->finish_step(true);
    sequence->begin_step(std::span(ids).subspan(4));
    check_throws<std::logic_error>([&] { sequence->publish(); });
    check(reused(*pages, ids) == 0);
    sequence->finish_step(true);
    sequence->publish();
    check(reused(*pages, ids) == 8);
}

struct Client {
    std::unique_ptr<PagedSequence> sequence;
    std::string scope;
    Tokens ids;
    std::size_t most_tokens;
};

std::uint64_t fingerprint(std::string_view scope, std::span<const std::int64_t> tokens) {
    std::uint64_t value = 1469598103934665603U;
    for (const char character : scope) {
        value = (value ^ static_cast<unsigned char>(character)) * 1099511628211U;
    }
    for (const std::int64_t token : tokens) {
        value = (value ^ static_cast<std::uint64_t>(token + 7)) * 1099511628211U;
    }
    return value | 1U;
}

void test_random_actions_keep_every_history_intact(std::mt19937& generator) {
    std::size_t reused_tokens = 0;
    std::size_t failed_allocations = 0;
    std::size_t evictions = 0;
    std::size_t trims = 0;
    for (int round = 0; round < 60; ++round) {
        const std::size_t capacity = pick(generator, 1, 14);
        const std::size_t page_tokens = std::size_t{1} << pick(generator, 0, 3);
        std::vector<std::uint64_t> storage(capacity * page_tokens);
        const auto pages =
            SharedPages::create(capacity, page_tokens, [&](std::uint32_t page) {
                std::fill_n(storage.begin() + static_cast<std::ptrdiff_t>(page * page_tokens),
                            page_tokens, 0);
            });
        std::vector<Client> clients;
        for (int action = 0; action < 4000; ++action) {
            const std::size_t choice = pick(generator, 0, 99);
            const bool may_fail = pick(generator, 0, 9) == 0;
            const std::size_t failure = may_fail ? pick(generator, 0, 12) : kNeverFail;
            if (choice < 25) {
                Client client;
                client.most_tokens = pick(generator, 1, capacity * page_tokens);
                client.scope = std::string(1, static_cast<char>('a' + pick(generator, 0, 1)));
                Tokens prompt(pick(generator, 1, client.most_tokens));
                for (std::int64_t& token : prompt) {
                    token = pick(generator, 0, 24) == 0 ? 1 : 0;
                }
                const bool shared = pick(generator, 0, 5) != 0;
                const PoolUsage before = pages->usage();
                bool failed = false;
                allocations_before_failure = failure;
                try {
                    client.sequence =
                        shared ? pages->open_shared(client.most_tokens, prompt, client.scope)
                               : pages->open(client.most_tokens);
                } catch (const std::bad_alloc&) {
                    failed = true;
                }
                allocations_before_failure = kNeverFail;
                failed_allocations += failed;
                evictions += pages->usage().idle_pages < before.idle_pages;
                const std::size_t needed = (client.most_tokens + page_tokens - 1) / page_tokens;
                if (client.sequence == nullptr) {
                    check(failed || needed > before.free_pages - before.promised_pages +
                                                 before.idle_pages);
                    check(failed || pages->usage() == before);
                    continue;
                }
                const std::size_t matched = client.sequence->committed_tokens();
                check(matched < prompt.size());
                check(matched % page_tokens == 0);
                check(shared || matched == 0);
                reused_tokens += matched;
                client.ids.assign(prompt.begin(),
                                  prompt.begin() + static_cast<std::ptrdiff_t>(matched));
                clients.push_back(std::move(client));
            } else if (!clients.empty() && choice < 99) {
                const std::size_t index = pick(generator, 0, clients.size() - 1);
                Client& client = clients[index];
                const std::size_t room = client.most_tokens - client.ids.size();
                if (choice < 65 && room > 0) {
                    Tokens added(pick(generator, 1, room));
                    for (std::int64_t& token : added) {
                        token = pick(generator, 0, 24) == 0 ? 1 : 0;
                    }
                    Tokens all = client.ids;
                    all.insert(all.end(), added.begin(), added.end());
                    const auto table = client.sequence->begin_step(added);
                    for (std::size_t position = 0; position < all.size(); ++position) {
                        std::uint64_t& cell =
                            storage[table[position / page_tokens].id * page_tokens +
                                    position % page_tokens];
                        const std::uint64_t expected =
                            fingerprint(client.scope, std::span(all).first(position + 1));
                        if (position < client.ids.size()) {
                            check(cell == expected);
                        } else {
                            cell = expected;
                        }
                    }
                    const bool succeeded = pick(generator, 0, 4) != 0;
                    client.sequence->finish_step(succeeded);
                    if (succeeded) {
                        client.ids = std::move(all);
                    }
                } else if (choice < 85) {
                    allocations_before_failure = failure;
                    try {
                        client.sequence->publish();
                    } catch (const std::bad_alloc&) {
                        ++failed_allocations;
                    }
                    allocations_before_failure = kNeverFail;
                } else if (choice < 90) {
                    const std::size_t kept = pick(generator, 0, client.ids.size());
                    try {
                        client.sequence->truncate(kept);
                        client.ids.resize(kept);
                    } catch (const std::invalid_argument&) {
                    }
                } else {
                    clients.erase(clients.begin() + static_cast<std::ptrdiff_t>(index));
                }
            } else if (choice == 99 && pick(generator, 0, 1) == 0) {
                pages->drop_idle(0);
                check(pages->usage().idle_pages == 0);
            } else if (choice == 99) {
                const std::string scope(1, static_cast<char>('a' + pick(generator, 0, 1)));
                const std::size_t most = pick(generator, 0, 3);
                const std::size_t before = idle_in(*pages, scope);
                const std::size_t trimmed = pages->trim_scope(scope, most);
                check(trimmed == (before > most ? before - most : 0));
                check(idle_in(*pages, scope) == std::min(before, most));
                trims += trimmed;
            }
            const PoolUsage usage = pages->usage();
            std::size_t idle_by_scope = 0;
            for (const auto& [scope, count] : pages->idle_pages_by_scope()) {
                idle_by_scope += count;
            }
            check(idle_by_scope == usage.idle_pages);
            check(usage.free_pages + usage.held_pages + usage.idle_pages +
                      usage.unscrubbed_pages ==
                  capacity);
            check(usage.promised_pages <= usage.free_pages);
            for (const Client& client : clients) {
                check(client.sequence->committed_tokens() == client.ids.size());
            }
        }
        clients.clear();
        check(pages->usage().held_pages == 0);
        check(pages->usage().promised_pages == 0);
        pages->drop_idle(0);
        check(pages->usage().free_pages == capacity);
        check(std::ranges::all_of(storage, [](std::uint64_t cell) { return cell == 0; }));
    }
    std::printf("reused %zu tokens, %zu failed allocations, %zu evictions, %zu trimmed\n",
                reused_tokens, failed_allocations, evictions, trims);
    check(trims > 0);
    check(reused_tokens > 10000);
    check(failed_allocations > 1000);
    check(evictions > 1000);
}

void* allocate(std::size_t bytes) {
    if (allocations_before_failure != kNeverFail && allocations_before_failure-- == 0) {
        allocations_before_failure = 0;
        throw std::bad_alloc();
    }
    if (void* memory = std::malloc(std::max<std::size_t>(bytes, 1))) {
        return memory;
    }
    throw std::bad_alloc();
}

}

void* operator new(std::size_t bytes) {
    return allocate(bytes);
}

void* operator new[](std::size_t bytes) {
    return allocate(bytes);
}

void operator delete(void* memory) noexcept {
    std::free(memory);
}

void operator delete[](void* memory) noexcept {
    std::free(memory);
}

void operator delete(void* memory, std::size_t) noexcept {
    std::free(memory);
}

void operator delete[](void* memory, std::size_t) noexcept {
    std::free(memory);
}

int main() {
    std::mt19937 generator(20261215);
    test_reuse_stops_before_the_last_prompt_token();
    test_one_changed_token_stops_the_match();
    test_scopes_are_separate();
    test_unpublished_and_failed_steps_are_not_shared();
    test_equal_pages_are_merged();
    test_shared_pages_cannot_be_rewritten();
    test_room_is_made_from_the_oldest_idle_pages();
    test_pages_in_use_are_never_evicted();
    test_a_match_is_not_evicted_to_make_its_own_room();
    test_old_prefixes_expire_from_the_end();
    test_each_scope_keeps_at_most_its_idle_pages();
    test_invalid_sharing_is_rejected();
    test_unsharing_leaves_the_page_with_its_sequence();
    test_publishing_during_a_step_changes_nothing();
    test_random_actions_keep_every_history_intact(generator);
    std::puts("all prefix checks passed");
}
