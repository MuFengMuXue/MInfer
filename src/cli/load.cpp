#include "cli/load.hpp"
#include "cli/log.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace minfer::cli {
namespace {

using Clock = std::chrono::steady_clock;
constexpr double gib = 1024.0 * 1024.0 * 1024.0;
constexpr size_t bar_width = 20;

class LoadProgressView {
    struct Part {
        std::string label;
        uint64_t done{};
        uint64_t total{};
    };

    bool enabled_;
    bool interactive_;
    bool main_logged_;
    bool ple_logged_;
    std::mutex mutex_;
    std::vector<Part> parts_;
    Clock::time_point start_{};
    bool started_{};
    size_t drawn_lines_{};

    static std::string line_text(const std::string &label, uint64_t done, uint64_t total,
                                 double elapsed_seconds) {
        const double pct = total ? 100.0 * double(done) / double(total) : 100.0;
        const size_t filled = total
                                  ? std::min(bar_width, size_t(pct / 100.0 * double(bar_width)))
                                  : bar_width;
        std::string bar = "[";
        bar.append(filled, '#');
        bar.append(bar_width - filled, '.');
        bar += ']';
        const double speed = elapsed_seconds > 0 ? double(done) / elapsed_seconds / gib : 0.0;
        return std::format("{} {:<5}: {:5.1f}% {} {:.2f}/{:.2f} GiB {:.2f} GiB/s",
                           level_prefix(LogLevel::info), label, pct, bar,
                           double(done) / gib, double(total) / gib, speed);
    }

    void draw_locked() {
        const double elapsed =
            std::chrono::duration<double>(Clock::now() - start_).count();
        std::lock_guard lock(log_mutex());
        if (drawn_lines_)
            std::fprintf(stderr, "\033[%zuA", drawn_lines_);
        for (const auto &part : parts_) {
            const auto line = line_text(part.label, part.done, part.total, elapsed);
            std::fprintf(stderr, "\r\033[2K%s\n", line.c_str());
        }
        std::fflush(stderr);
        drawn_lines_ = parts_.size();
    }

public:
    LoadProgressView(bool main_logged, bool ple_logged)
        : enabled_([] {
              const char *value = std::getenv("MINFER_LOAD_PROGRESS");
              return !value || (std::string_view(value) != "0" &&
                                std::string_view(value) != "off" &&
                                std::string_view(value) != "false");
          }()),
          interactive_(enabled_ && ::isatty(STDERR_FILENO)),
          main_logged_(main_logged), ple_logged_(ple_logged) {}

    void update(const minfer::LoadProgress &progress) {
        std::lock_guard lock(mutex_);
        if (!started_) {
            started_ = true;
            start_ = Clock::now();
            if (!progress.model_path.empty() && !main_logged_) {
                log_info("loading model: {}", progress.model_path);
                main_logged_ = true;
            }
            if (progress.ple_total && !progress.ple_path.empty() && !ple_logged_) {
                log_info("loading PLE: {}", progress.ple_path);
                ple_logged_ = true;
            }
            if (progress.model_total)
                parts_.push_back({"model", 0, progress.model_total});
            if (progress.ple_total)
                parts_.push_back({"PLE", 0, progress.ple_total});
        }
        if (parts_.empty())
            return;
        parts_[0].done = progress.model_done;
        parts_[0].total = progress.model_total;
        if (progress.ple_total) {
            if (parts_.size() < 2)
                parts_.push_back({"PLE", 0, progress.ple_total});
            parts_[1].done = progress.ple_done;
            parts_[1].total = progress.ple_total;
        }
        if (interactive_)
            draw_locked();
    }

    void fail() {
        std::lock_guard lock(mutex_);
        if (!interactive_ || !drawn_lines_)
            return;
        std::lock_guard io(log_mutex());
        std::fprintf(stderr, "\033[%zuA", drawn_lines_);
        for (size_t i = 0; i < drawn_lines_; ++i)
            std::fprintf(stderr, "\r\033[2K\n");
        std::fflush(stderr);
        drawn_lines_ = 0;
    }
};


} // namespace

std::unique_ptr<Model> load_model(const std::filesystem::path &path, const PlanOptions &plan) {
    log_info("loading model: {}", path.string());
    if (!plan.ple.empty())
        log_info("loading PLE: {}", plan.ple.string());
    LoadProgressView progress(true, !plan.ple.empty());
    std::unique_ptr<Model> model;
    try {
        model = std::make_unique<Model>(path, plan, [&](const LoadProgress &update) {
            progress.update(update);
        });
    } catch (const PendingWork &) {
        progress.fail();
        throw;
    } catch (const std::exception &error) {
        progress.fail();
        throw std::runtime_error(std::string("model load failed: ") + error.what());
    }
    log_info("model ready");
    return model;
}

} // namespace minfer::cli
