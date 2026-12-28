#pragma once

#include <format>
#include <mutex>
#include <string_view>

namespace minfer::cli {

enum class LogLevel { debug = 0, info = 1, warn = 2, error = 3 };

void set_log_level(LogLevel level);
bool log_enabled(LogLevel level);
void write_log(LogLevel level, std::string_view message);
std::string level_prefix(LogLevel level);
std::mutex &log_mutex();
bool log_colors();

template <class... Args>
void log_debug(std::format_string<Args...> format, Args &&...args) {
    if (log_enabled(LogLevel::debug))
        write_log(LogLevel::debug, std::format(format, std::forward<Args>(args)...));
}

template <class... Args>
void log_info(std::format_string<Args...> format, Args &&...args) {
    if (log_enabled(LogLevel::info))
        write_log(LogLevel::info, std::format(format, std::forward<Args>(args)...));
}

template <class... Args>
void log_warn(std::format_string<Args...> format, Args &&...args) {
    if (log_enabled(LogLevel::warn))
        write_log(LogLevel::warn, std::format(format, std::forward<Args>(args)...));
}

template <class... Args>
void log_error(std::format_string<Args...> format, Args &&...args) {
    if (log_enabled(LogLevel::error))
        write_log(LogLevel::error, std::format(format, std::forward<Args>(args)...));
}

} // namespace minfer::cli
