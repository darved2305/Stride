#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <new>
#include <random>
#include <set>
#include <source_location>
#include <stdexcept>
#include <vector>

#include "stride/pages.hpp"

namespace {

using stride::PageHandle;
using stride::PagePool;
using stride::PageSlot;
using stride::PoolUsage;
using stride::SequenceId;
using stride::StepId;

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

void scrub_all(PagePool& pool) {
    while (!pool.unscrubbed().empty()) {
        pool.finish_scrub(pool.unscrubbed().front());
    }
}

void test_page_boundaries() {
    for (const std::size_t tokens_per_page : {1U, 4U, 8U, 16U, 32U}) {
        PagePool pool(6, tokens_per_page);
        check(pool.pages_for(0) == 0);
        check(pool.pages_for(1) == 1);
        check(pool.pages_for(tokens_per_page) == 1);
        check(pool.pages_for(tokens_per_page + 1) == 2);
        const SequenceId sequence = *pool.open(6 * tokens_per_page);
        std::size_t position = 0;
        while (position < 6 * tokens_per_page) {
            pool.commit(pool.reserve(sequence, 1));
            check(pool.sequence_pages(sequence).size() == position / tokens_per_page + 1);
            check(pool.locate(sequence, position) ==
                  PageSlot{static_cast<std::uint32_t>(position / tokens_per_page),
                           static_cast<std::uint32_t>(position % tokens_per_page)});
            ++position;
            check_throws<std::out_of_range>([&] { pool.locate(sequence, position); });
        }
        check_throws<std::invalid_argument>([&] { pool.reserve(sequence, 1); });
    }
}

void test_invalid_requests() {
    check_throws<std::invalid_argument>([] { PagePool(0, 16); });
    check_throws<std::invalid_argument>([] { PagePool(4, 0); });
    check_throws<std::invalid_argument>(
        [] { PagePool(std::numeric_limits<std::size_t>::max(), 16); });
    PagePool pool(4, 16);
    check_throws<std::invalid_argument>([&] { pool.open(0); });
    check_throws<std::invalid_argument>([&] { pool.open(65); });
    check_throws<std::invalid_argument>(
        [&] { pool.open(std::numeric_limits<std::size_t>::max()); });
    const SequenceId sequence = *pool.open(64);
    check(!pool.open(1));
    check_throws<std::invalid_argument>([&] { pool.reserve(sequence, 0); });
    check_throws<std::invalid_argument>(
        [&] { pool.reserve(sequence, std::numeric_limits<std::size_t>::max()); });
    const StepId step = pool.reserve(sequence, 1);
    check_throws<std::logic_error>([&] { pool.reserve(sequence, 1); });
    check_throws<std::logic_error>([&] { pool.truncate(sequence, 0); });
    pool.commit(step);
    check_throws<std::invalid_argument>([&] { pool.commit(step); });
    check_throws<std::invalid_argument>([&] { pool.truncate(sequence, 2); });
    pool.close(sequence);
    check_throws<std::invalid_argument>([&] { pool.close(sequence); });
    check_throws<std::invalid_argument>([&] { pool.reserve(sequence, 1); });
}

void test_old_handles_are_recognized() {
    PagePool pool(1, 16);
    const SequenceId first = *pool.open(16);
    pool.commit(pool.reserve(first, 3));
    const PageHandle old = pool.sequence_pages(first)[0];
    check(pool.is_current(old));
    pool.close(first);
    check(!pool.is_current(old));
    check_throws<std::invalid_argument>([&] { pool.finish_scrub(old); });
    check(!pool.open(1));
    const PageHandle waiting = pool.unscrubbed()[0];
    pool.finish_scrub(waiting);
    check_throws<std::invalid_argument>([&] { pool.finish_scrub(waiting); });
    const SequenceId second = *pool.open(16);
    pool.commit(pool.reserve(second, 1));
    const PageHandle current = pool.sequence_pages(second)[0];
    check(current.id == old.id);
    check(current.generation != old.generation);
    check(pool.is_current(current));
    check(!pool.is_current(old));
    check(!pool.is_current({7, 0}));
}

void test_closing_waits_for_the_step() {
    for (const bool succeeds : {true, false}) {
        PagePool pool(3, 4);
        const SequenceId sequence = *pool.open(12);
        pool.commit(pool.reserve(sequence, 4));
        const StepId step = pool.reserve(sequence, 2);
        pool.close(sequence);
        check(pool.usage() == PoolUsage{3, 1, 0, 0, 2, 0, 2});
        check(pool.unscrubbed().empty());
        check(pool.step_pages(step).size() == 2);
        succeeds ? pool.commit(step) : pool.abort(step);
        check(pool.usage() == PoolUsage{3, 1, 0, 0, 0, 2, 2});
        scrub_all(pool);
        check(pool.usage() == PoolUsage{3, 3, 0, 0, 0, 0, 2});
    }
}

void test_promised_pages_stay_available() {
    PagePool pool(4, 4);
    const SequenceId first = *pool.open(12);
    const SequenceId second = *pool.open(4);
    check(!pool.open(1));
    pool.commit(pool.reserve(second, 4));
    pool.commit(pool.reserve(first, 12));
    check(pool.usage() == PoolUsage{4, 0, 0, 4, 0, 0, 4});
    pool.close(second);
    check(!pool.open(1));
    scrub_all(pool);
    check(pool.open(4).has_value());
}

void test_shortened_sequences_keep_their_pages() {
    PagePool pool(3, 4);
    const SequenceId sequence = *pool.open(12);
    pool.commit(pool.reserve(sequence, 10));
    const PoolUsage before = pool.usage();
    pool.truncate(sequence, 3);
    check(pool.usage() == before);
    check_throws<std::out_of_range>([&] { pool.locate(sequence, 3); });
    const StepId step = pool.reserve(sequence, 2);
    check(pool.step_pages(step).size() == 2);
    pool.abort(step);
    check(pool.committed_tokens(sequence) == 3);
    pool.commit(pool.reserve(sequence, 9));
    check(pool.committed_tokens(sequence) == 12);
    check(pool.usage() == before);
}

template <typename Operation>
void check_survives_failed_allocations(PagePool& pool, SequenceId sequence,
                                       Operation operation) {
    const PoolUsage usage = pool.usage();
    const std::vector<PageHandle> pages(pool.sequence_pages(sequence).begin(),
                                        pool.sequence_pages(sequence).end());
    std::size_t failures = 0;
    for (;; ++failures) {
        allocations_before_failure = failures;
        bool failed = false;
        try {
            operation();
        } catch (const std::bad_alloc&) {
            failed = true;
        }
        allocations_before_failure = kNeverFail;
        if (!failed) {
            break;
        }
        check(pool.usage() == usage);
        check(std::ranges::equal(pool.sequence_pages(sequence), pages));
        check(pool.committed_tokens(sequence) == 5);
    }
    check(failures >= 2);
}

void test_failed_allocations_change_nothing() {
    PagePool pool(40, 4);
    const SequenceId sequence = *pool.open(40);
    pool.commit(pool.reserve(sequence, 5));
    check_survives_failed_allocations(pool, sequence, [&] { pool.open(20); });
    check(pool.usage().promised_pages == 8 + 5);
    StepId step{};
    check_survives_failed_allocations(pool, sequence, [&] { step = pool.reserve(sequence, 9); });
    check(pool.step_pages(step).size() == 4);
    allocations_before_failure = 0;
    pool.close(sequence);
    pool.commit(step);
    scrub_all(pool);
    allocations_before_failure = kNeverFail;
    check(pool.usage().held_pages == 0);
    check(pool.usage().free_pages == 40);
}

struct ModelSequence {
    std::size_t most_tokens;
    std::vector<std::uint64_t> tokens;
    std::vector<std::uint64_t> pending;
    std::size_t held_pages = 0;
    bool has_step = false;
    bool closed = false;
    StepId step{};
};

void test_random_actions_match_a_simple_model(std::mt19937& generator) {
    for (int round = 0; round < 40; ++round) {
        const std::size_t capacity = pick(generator, 1, 12);
        const std::size_t tokens_per_page = std::size_t{1} << pick(generator, 0, 3);
        PagePool pool(capacity, tokens_per_page);
        std::vector<std::uint64_t> storage(capacity * tokens_per_page);
        std::map<SequenceId, ModelSequence> model;
        std::uint64_t next_token = 1;
        const auto cell = [&](PageSlot slot) -> std::uint64_t& {
            return storage[slot.page * tokens_per_page + slot.row];
        };
        for (int action = 0; action < 5000; ++action) {
            std::vector<SequenceId> live;
            std::vector<SequenceId> stepping;
            for (const auto& [id, sequence] : model) {
                if (!sequence.closed) {
                    live.push_back(id);
                }
                if (sequence.has_step) {
                    stepping.push_back(id);
                }
            }
            const std::size_t choice = pick(generator, 0, 99);
            if (choice < 15) {
                const std::size_t most = pick(generator, 1, capacity * tokens_per_page);
                std::size_t claimed = pool.unscrubbed().size();
                for (const auto& [id, sequence] : model) {
                    claimed += sequence.closed ? sequence.held_pages
                                               : pool.pages_for(sequence.most_tokens);
                }
                const auto opened = pool.open(most);
                check(opened.has_value() == (claimed + pool.pages_for(most) <= capacity));
                if (opened) {
                    check(model.emplace(*opened, ModelSequence{most, {}, {}}).second);
                }
            } else if (choice < 50 && !live.empty()) {
                const SequenceId id = live[pick(generator, 0, live.size() - 1)];
                ModelSequence& sequence = model.at(id);
                const std::size_t room = sequence.most_tokens - sequence.tokens.size();
                if (!sequence.has_step && room > 0) {
                    const std::size_t rows = pick(generator, 1, room);
                    sequence.step = pool.reserve(id, rows);
                    sequence.has_step = true;
                    for (std::size_t row = 0; row < rows; ++row) {
                        sequence.pending.push_back(next_token);
                        cell(pool.locate(id, sequence.tokens.size() + row)) = next_token++;
                    }
                    sequence.held_pages =
                        std::max(sequence.held_pages,
                                 pool.pages_for(sequence.tokens.size() + rows));
                }
            } else if (choice < 75 && !stepping.empty()) {
                const SequenceId id = stepping[pick(generator, 0, stepping.size() - 1)];
                ModelSequence& sequence = model.at(id);
                const auto pages = pool.step_pages(sequence.step);
                for (std::size_t row = 0; row < sequence.pending.size(); ++row) {
                    const std::size_t position = sequence.tokens.size() + row;
                    check(cell({pages[position / tokens_per_page].id,
                                static_cast<std::uint32_t>(position % tokens_per_page)}) ==
                          sequence.pending[row]);
                }
                if (pick(generator, 0, 3) == 0) {
                    pool.abort(sequence.step);
                } else {
                    pool.commit(sequence.step);
                    sequence.tokens.insert(sequence.tokens.end(), sequence.pending.begin(),
                                           sequence.pending.end());
                }
                sequence.pending.clear();
                sequence.has_step = false;
                if (sequence.closed) {
                    model.erase(id);
                }
            } else if (choice < 85 && !live.empty()) {
                const SequenceId id = live[pick(generator, 0, live.size() - 1)];
                pool.close(id);
                ModelSequence& sequence = model.at(id);
                sequence.closed = true;
                if (!sequence.has_step) {
                    model.erase(id);
                } else {
                    sequence.held_pages = pool.step_pages(sequence.step).size();
                }
            } else if (choice < 90 && !live.empty()) {
                const SequenceId id = live[pick(generator, 0, live.size() - 1)];
                ModelSequence& sequence = model.at(id);
                if (!sequence.has_step) {
                    sequence.tokens.resize(pick(generator, 0, sequence.tokens.size()));
                    pool.truncate(id, sequence.tokens.size());
                }
            } else if (!pool.unscrubbed().empty()) {
                const auto waiting = pool.unscrubbed();
                const PageHandle page = waiting[pick(generator, 0, waiting.size() - 1)];
                std::fill_n(storage.begin() +
                                static_cast<std::ptrdiff_t>(page.id * tokens_per_page),
                            tokens_per_page, 0);
                pool.finish_scrub(page);
            }

            std::set<std::uint32_t> held;
            std::size_t draining = 0;
            std::size_t promised = 0;
            for (const auto& [id, sequence] : model) {
                if (sequence.closed) {
                    draining += sequence.held_pages;
                    continue;
                }
                check(pool.committed_tokens(id) == sequence.tokens.size());
                check(pool.sequence_pages(id).size() == sequence.held_pages);
                promised += pool.pages_for(sequence.most_tokens) - sequence.held_pages;
                for (const PageHandle page : pool.sequence_pages(id)) {
                    check(pool.is_current(page));
                    check(held.insert(page.id).second);
                }
                for (std::size_t i = 0; i < sequence.tokens.size(); ++i) {
                    check(cell(pool.locate(id, i)) == sequence.tokens[i]);
                }
            }
            const PoolUsage usage = pool.usage();
            check(usage.held_pages == held.size());
            check(usage.draining_pages == draining);
            check(usage.promised_pages == promised);
            check(usage.promised_pages <= usage.free_pages);
            check(usage.free_pages + usage.held_pages + usage.draining_pages +
                      usage.unscrubbed_pages ==
                  capacity);
        }
        for (const auto& [id, sequence] : model) {
            if (!sequence.closed) {
                pool.close(id);
            }
            if (sequence.has_step) {
                pool.commit(sequence.step);
            }
        }
        scrub_all(pool);
        check(pool.usage().free_pages == capacity);
        check(pool.usage().promised_pages == 0);
    }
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
    std::mt19937 generator(20261214);
    test_page_boundaries();
    test_invalid_requests();
    test_old_handles_are_recognized();
    test_closing_waits_for_the_step();
    test_promised_pages_stay_available();
    test_shortened_sequences_keep_their_pages();
    test_failed_allocations_change_nothing();
    test_random_actions_match_a_simple_model(generator);
    std::puts("all page checks passed");
}
