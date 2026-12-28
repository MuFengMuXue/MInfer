#include "cli/log.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unistd.h>

namespace minfer::cli {
namespace {

std::mutex g_mutex;
bool g_colors = [] {
    const char *no_color = std::getenv("NO_COLOR");
    const char *setting = std::getenv("MINFER_LOG_COLOR");
    if (setting) {
        if (std::string_view(setting) == "0" || std::string_view(setting) == "off" ||
            std::string_view(setting) == "false")
            return false;
        if (std::string_view(setting) == "1" || std::string_view(setting) == "on" ||
            std::string_view(setting) == "true")
            return true;
    }
    return ::isatty(STDERR_FILENO) && (!no_color || !*no_color);
}();

LogLevel initial_level() {
    const char *setting = std::getenv("MINFER_LOG_LEVEL");
    if (!setting)
        return LogLevel::info;
    const std::string_view value = setting;
    if (value == "debug")
        return LogLevel::debug;
    if (value == "warn" || value == "warning")
        return LogLevel::warn;
    if (value == "error")
        return LogLevel::error;
    return LogLevel::info;
}

LogLevel g_level = initial_level();

constexpr const char *color_code(LogLevel level) {
    switch (level) {
    case LogLevel::debug: return "\033[90m";
    case LogLevel::info: return "\033[32m";
    case LogLevel::warn: return "\033[33m";
    case LogLevel::error: return "\033[31m";
    }
    return "\033[32m";
}

} // namespace

void set_log_level(LogLevel level) {
    std::lock_guard lock(g_mutex);
    g_level = level;
}

bool log_enabled(LogLevel level) {
    return int(level) >= int(g_level);
}

bool log_colors() {
    return g_colors;
}

std::mutex &log_mutex() {
    return g_mutex;
}

std::string level_prefix(LogLevel level) {
    static constexpr const char *tags[] = {"DEBUG", "INFO", "WARN", "ERROR"};
    std::string result;
    if (g_colors)
        result += color_code(level);
    result += '[';
    result += tags[int(level)];
    result += ']';
    if (g_colors)
        result += "\033[0m";
    return result;
}

void write_log(LogLevel level, std::string_view message) {
    std::string line = level_prefix(level);
    line.reserve(line.size() + message.size() + 2);
    if (!message.empty()) {
        line += ' ';
        line += message;
    }
    line += '\n';
    std::lock_guard lock(g_mutex);
    std::fwrite(line.data(), 1, line.size(), stderr);
    std::fflush(stderr);
}

} // namespace minfer::cli
