#pragma once
#include "storage.hpp"
#include <memory>

namespace learners {
struct Panel;

// All callbacks run on the main thread at synchronized rollout boundaries.
// Disabled runs neither create AppKit objects nor split submissions.
struct Dashboard {
    std::unique_ptr<Panel> panel;
    explicit Dashboard(const Config& c);
    ~Dashboard();
    void interval(Scheduler& schedule, int begin, int end);
    void finish(const Scheduler& schedule, Log& log, double rate);
};
} // namespace learners
