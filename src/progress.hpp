// SPDX-License-Identifier: Apache-2.0
// Lightweight DDIM denoising progress reporting.
//
// Design constraints (see docs/USAGE.md and docs/PROFILING.md):
//   * disabled / non-TTY-auto paths do no formatting, allocation or I/O:
//     the CLI only installs an active reporter when one is actually enabled,
//     and the sampler checks a single pointer per denoising step;
//   * enabled paths format into a fixed stack buffer and issue one stderr
//     write per DDIM step boundary (plus one start line and one finish/clear);
//   * only stderr is written; stdout and all generated artifacts are
//     untouched, so the numerical and on-disk outputs stay byte-identical;
//   * this header has no GGML dependencies so it can be included by the
//     model-free tests and by standalone tools that compile denoiser.cpp
//     directly.
#pragma once

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

#if defined(_WIN32)
#include <io.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

// Internal cross-translation-unit hook (CLI -> library).  It is exported with
// default visibility when kimodo is built as a shared library so kmd-generate
// and the library share one thread-local slot; for the default static build
// the macro is empty.
#if defined(KIMODO_SHARED)
#if defined(_WIN32) && !defined(__MINGW32__)
#if defined(KIMODO_BUILD)
#define KIMODO_PROGRESS_API __declspec(dllexport)
#else
#define KIMODO_PROGRESS_API __declspec(dllimport)
#endif
#else
#define KIMODO_PROGRESS_API __attribute__((visibility("default")))
#endif
#else
#define KIMODO_PROGRESS_API
#endif

namespace kimodo::detail {

enum class progress_mode {
    automatic,  // on when stderr is a TTY, off otherwise
    on,         // always report (live bar on a TTY, plain lines otherwise)
    off,        // never report
};

[[nodiscard]] inline bool parse_progress_mode_value(std::string_view value,
                                                    progress_mode &mode) noexcept {
    if (value == "auto") {
        mode = progress_mode::automatic;
        return true;
    }
    if (value == "on") {
        mode = progress_mode::on;
        return true;
    }
    if (value == "off") {
        mode = progress_mode::off;
        return true;
    }
    return false;
}

// Resolve KIMODO_PROGRESS.  Unset/empty or unrecognised values fall back to
// "auto" (documented); server mode maps auto to off so a TTY-attached server
// stays quiet unless progress is explicitly requested.
[[nodiscard]] inline progress_mode progress_mode_from_env(const char *value,
                                                          bool server_mode = false) noexcept {
    progress_mode mode = progress_mode::automatic;
    if (value && *value && !parse_progress_mode_value(value, mode))
        mode = progress_mode::automatic;
    if (server_mode && mode == progress_mode::automatic) mode = progress_mode::off;
    return mode;
}

[[nodiscard]] inline bool progress_fd_is_tty(int fd) noexcept {
#if defined(_WIN32)
    return ::_isatty(fd) != 0;
#else
    return ::isatty(fd) != 0;
#endif
}

// Returns 0 when the terminal width cannot be determined (unknown width).
[[nodiscard]] inline unsigned progress_terminal_width(int fd) noexcept {
#if defined(_WIN32)
    (void) fd;
    return 0;
#elif defined(TIOCGWINSZ)
    struct winsize size {};
    if (::ioctl(fd, TIOCGWINSZ, &size) == 0 && size.ws_col > 0) return size.ws_col;
    return 0;
#else
    (void) fd;
    return 0;
#endif
}

class progress_reporter;

// Thread-local active reporter installed by the CLI around generation calls.
// The library/C API leaves it null, so embedders never see progress output.
KIMODO_PROGRESS_API progress_reporter *active_progress_reporter() noexcept;
KIMODO_PROGRESS_API void set_active_progress_reporter(progress_reporter *reporter) noexcept;

class progress_reporter {
public:
    static constexpr unsigned default_width = 80;
    static constexpr unsigned maximum_width = 120;
    static constexpr unsigned maximum_bar_width = 40;
    static constexpr unsigned minimum_bar_width = 4;

    progress_reporter() noexcept = default;

    // mode==automatic probes fd for a TTY; tty_override (-1 = probe, 0 = force
    // non-TTY, 1 = force TTY) and width_override (0 = query ioctl) exist for
    // deterministic unit tests.
    explicit progress_reporter(progress_mode mode, int fd = 2,
                               int tty_override = -1,
                               unsigned width_override = 0) noexcept
        : fd_(fd) {
        if (mode == progress_mode::off) return;
        const bool tty = tty_override < 0 ? progress_fd_is_tty(fd) : tty_override != 0;
        if (mode == progress_mode::automatic && !tty) return;
        enabled_ = true;
        tty_ = tty;
        if (width_override != 0) {
            width_ = width_override > maximum_width ? maximum_width : width_override;
        } else if (tty) {
            const unsigned detected = progress_terminal_width(fd);
            if (detected == 0)
                width_ = default_width;
            else
                width_ = detected > maximum_width ? maximum_width : detected;
        } else {
            width_ = default_width;
        }
    }

    ~progress_reporter() { finish(false); }

    progress_reporter(const progress_reporter &) = delete;
    progress_reporter &operator=(const progress_reporter &) = delete;

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }
    [[nodiscard]] bool is_tty() const noexcept { return tty_; }
    [[nodiscard]] unsigned width() const noexcept { return width_; }
    [[nodiscard]] int fd() const noexcept { return fd_; }

    // Configure one generation's worth of DDIM work.  total_steps is the
    // number of denoising-step boundaries across all samples/segments;
    // steps_per_task is the number in one DDIM loop and task_count the number
    // of sequential DDIM loops (samples x segments).  Writes the initial 0%
    // frame/line once.
    void begin_session(std::uint64_t total_steps, std::uint64_t steps_per_task,
                       std::uint64_t task_count, unsigned sample_count,
                       unsigned segment_count, bool sequential_samples) noexcept {
        if (!enabled_) return;
        total_steps_ = total_steps;
        steps_per_task_ = steps_per_task;
        task_count_ = task_count == 0 ? 1 : task_count;
        sample_count_ = sample_count == 0 ? 1 : sample_count;
        segment_count_ = segment_count == 0 ? 1 : segment_count;
        sequential_samples_ = sequential_samples;
        current_sample_ = 0;
        current_segment_ = 0;
        completed_ = 0;
        last_step_in_task_ = 0;
        last_task_steps_ = steps_per_task;
        start_ = clock::now();
        started_ = true;
        finished_ = false;
        line_open_ = false;
        last_len_ = 0;
        draw(true, false);
    }

    void set_sample_position(unsigned index, unsigned count = 0) noexcept {
        if (!enabled_ || !started_ || finished_) return;
        current_sample_ = index;
        if (count != 0) sample_count_ = count;
    }

    void set_segment_position(unsigned index, unsigned count = 0) noexcept {
        if (!enabled_ || !started_ || finished_) return;
        current_segment_ = index;
        if (count != 0) segment_count_ = count;
    }

    // Called exactly once per executed DDIM step, at the step boundary.
    // step_in_task is 1-based within the current DDIM loop.
    void on_denoise_step(std::uint64_t step_in_task, std::uint64_t task_steps) noexcept {
        if (!enabled_ || !started_ || finished_) return;
        last_step_in_task_ = step_in_task;
        if (task_steps != 0) last_task_steps_ = task_steps;
        if (total_steps_ == 0) {
            draw(false, false);
            return;
        }
        if (completed_ < total_steps_) ++completed_;
        const bool final = completed_ >= total_steps_;
        draw(false, final);
        if (final) finished_ = true;
    }

    // Finish the session.  Success renders the final frame and a newline;
    // failure clears the live TTY frame (leaving a clean line for the error
    // message on stderr).  Safe to call multiple times and from a destructor.
    void finish(bool success) noexcept {
        if (!enabled_ || finished_ || !started_) return;
        if (success) {
            if (tty_) {
                if (line_open_) draw(completed_ == 0, true);
            } else if (completed_ > 0) {
                // A normal last step already emitted the 100% line; only an
                // aborted/zero-step success needs an explicit final line.
                if (total_steps_ == 0 || completed_ < total_steps_) draw(false, true);
            }
            finished_ = true;
        } else {
            clear_tty_line();
            finished_ = true;
        }
    }

private:
    using clock = std::chrono::steady_clock;

    struct text_buffer {
        char data[512];
        std::size_t size = 0;

        void append_char(char character) noexcept {
            if (size < sizeof(data)) data[size++] = character;
        }
        void append(std::string_view text) noexcept {
            for (const char character : text) append_char(character);
        }
        void append_uint(std::uint64_t value) noexcept {
            char digits[24];
            std::size_t count = 0;
            do {
                digits[count++] = static_cast<char>('0' + static_cast<int>(value % 10));
                value /= 10;
            } while (value != 0);
            while (count != 0) append_char(digits[--count]);
        }
        // Time in seconds with one decimal, or "--" when unknown.
        void append_seconds(double value, bool known) noexcept {
            if (!known) {
                append("--");
                return;
            }
            if (!(value >= 0.0)) value = 0.0;
            if (value > 99999999.0) value = 99999999.0;
            const std::uint64_t tenths =
                static_cast<std::uint64_t>(value * 10.0 + 0.5);
            append_uint(tenths / 10);
            append_char('.');
            append_char(static_cast<char>('0' + static_cast<int>(tenths % 10)));
            append_char('s');
        }
    };

    static void write_all(int fd, const char *data, std::size_t size) noexcept {
        while (size != 0) {
#if defined(_WIN32)
            const unsigned chunk =
                static_cast<unsigned>(size > 0x7fffffffu ? 0x7fffffffu : size);
            const int written = ::_write(fd, data, chunk);
            if (written < 0) {
                if (errno == EINTR) continue;
                return;
            }
            if (written == 0) return;
            data += written;
            size -= static_cast<std::size_t>(written);
#else
            const ssize_t written = ::write(fd, data, size);
            if (written < 0) {
                if (errno == EINTR) continue;
                return;
            }
            if (written == 0) return;
            data += written;
            size -= static_cast<std::size_t>(written);
#endif
        }
    }

    [[nodiscard]] std::uint64_t percentage() const noexcept {
        if (total_steps_ == 0) return 0;
        if (completed_ >= total_steps_) return 100;
        return (completed_ * 100) / total_steps_;
    }

    [[nodiscard]] bool eta_known(bool initial) const noexcept {
        return !initial && completed_ > 0 && total_steps_ > 0;
    }

    [[nodiscard]] double eta_seconds(double elapsed, bool initial) const noexcept {
        if (!eta_known(initial)) return 0.0;
        if (completed_ >= total_steps_) return 0.0;
        return elapsed * static_cast<double>(total_steps_ - completed_) /
               static_cast<double>(completed_);
    }

    void format_counts_and_time(text_buffer &out, double elapsed, bool initial,
                                bool tty_style) const noexcept {
        out.append_uint(completed_);
        out.append_char('/');
        out.append_uint(total_steps_);
        out.append(" (");
        out.append_uint(percentage());
        out.append("%) ");
        out.append(tty_style ? "elapsed " : "elapsed=");
        out.append_seconds(elapsed, true);
        out.append(tty_style ? " eta " : " eta=");
        out.append_seconds(eta_seconds(elapsed, initial), eta_known(initial));
    }

    void format_context(text_buffer &out, bool tty_style) const noexcept {
        bool first = true;
        const auto add_number = [&](const char *label, std::uint64_t value) {
            if (!first) out.append_char(' ');
            first = false;
            out.append(label);
            if (tty_style)
                out.append_char(' ');
            else
                out.append_char('=');
            out.append_uint(value);
        };
        const auto add_ratio = [&](const char *label, unsigned current,
                                   unsigned count, bool one_based) {
            if (!first) out.append_char(' ');
            first = false;
            out.append(label);
            out.append(tty_style ? " " : "=");
            out.append_uint(static_cast<std::uint64_t>(current) + (one_based ? 1 : 0));
            out.append_char('/');
            out.append_uint(count);
        };
        if (sequential_samples_ && sample_count_ > 1)
            add_ratio("sample", current_sample_, sample_count_, true);
        else if (sample_count_ > 1)
            add_number("samples", sample_count_);
        if (segment_count_ > 1)
            add_ratio("segment", current_segment_, segment_count_, true);
        if (task_count_ > 1 && last_task_steps_ > 0 && completed_ > 0)
            add_ratio("step", static_cast<unsigned>(last_step_in_task_ > last_task_steps_
                                                         ? last_task_steps_
                                                         : last_step_in_task_),
                      static_cast<unsigned>(last_task_steps_), false);
    }

    void emit_plain(bool initial, bool final) noexcept {
        (void) final;
        const auto now = clock::now();
        double elapsed = std::chrono::duration<double>(now - start_).count();
        if (!(elapsed >= 0.0)) elapsed = 0.0;
        text_buffer line;
        line.append("progress denoise ");
        format_counts_and_time(line, elapsed, initial, false);
        text_buffer context;
        format_context(context, false);
        if (context.size != 0) {
            line.append_char(' ');
            line.append(std::string_view(context.data, context.size));
        }
        line.append_char('\n');
        write_all(fd_, line.data, line.size);
    }

    void emit_tty(bool initial, bool final) noexcept {
        const auto now = clock::now();
        double elapsed = std::chrono::duration<double>(now - start_).count();
        if (!(elapsed >= 0.0)) elapsed = 0.0;
        text_buffer info;
        format_counts_and_time(info, elapsed, initial, true);
        text_buffer context;
        format_context(context, true);
        const std::string_view label("Denoising ");
        const std::string_view info_view(info.data, info.size);
        const std::string_view context_view(context.data, context.size);
        const std::size_t width = width_ == 0 ? default_width : width_;
        const std::size_t max_bar = maximum_bar_width;
        const std::size_t min_bar = minimum_bar_width;
        text_buffer line;
        const auto append_label = [&]() { line.append(label); };
        const auto append_bar = [&](std::size_t bar) {
            line.append_char('[');
            std::size_t filled = 0;
            if (total_steps_ != 0) {
                filled = static_cast<std::size_t>((completed_ * bar) / total_steps_);
                if (filled > bar) filled = bar;
            }
            for (std::size_t index = 0; index < bar; ++index)
                line.append_char(index < filled ? '#' : '-');
            line.append("] ");
        };
        const auto append_info = [&]() { line.append(info_view); };
        const auto append_context = [&]() {
            if (!context_view.empty()) {
                line.append_char(' ');
                line.append(context_view);
            }
        };

        const auto try_bar = [&](bool with_context) -> bool {
            const std::size_t fixed = label.size() + 2 + 1 + info_view.size() +
                                      (with_context && !context_view.empty()
                                           ? 1 + context_view.size()
                                           : 0);
            if (width <= fixed || width - fixed < min_bar) return false;
            std::size_t bar = width - fixed;
            if (bar > max_bar) bar = max_bar;
            append_label();
            append_bar(bar);
            append_info();
            if (with_context) append_context();
            return true;
        };
        const auto try_plain = [&](bool with_label, bool with_context) -> bool {
            const std::size_t total = (with_label ? label.size() : 0) +
                                      info_view.size() +
                                      (with_context && !context_view.empty()
                                           ? 1 + context_view.size()
                                           : 0);
            if (total > width) return false;
            if (with_label) append_label();
            append_info();
            if (with_context) append_context();
            return true;
        };
        const auto try_compact = [&](bool with_percent) -> bool {
            text_buffer compact;
            compact.append_uint(completed_);
            compact.append_char('/');
            compact.append_uint(total_steps_);
            compact.append_char(' ');
            if (with_percent) {
                compact.append_uint(percentage());
                compact.append_char('%');
                compact.append_char(' ');
            }
            compact.append_seconds(elapsed, true);
            if (compact.size > width) return false;
            line.append(std::string_view(compact.data, compact.size));
            return true;
        };
        const auto try_minimal = [&]() -> bool {
            text_buffer compact;
            compact.append_uint(completed_);
            compact.append_char('/');
            compact.append_uint(total_steps_);
            compact.append_char(' ');
            compact.append_uint(percentage());
            compact.append_char('%');
            if (compact.size > width) return false;
            line.append(std::string_view(compact.data, compact.size));
            return true;
        };

        if (!try_bar(true) && !try_bar(false)) {
            if (!try_plain(true, true) && !try_plain(true, false) &&
                !try_plain(false, true) && !try_plain(false, false)) {
                if (!try_compact(true) && !try_compact(false) && !try_minimal()) {
                    // Extremely narrow terminal: truncate the compact info to
                    // the width so the redraw never wraps.
                    text_buffer compact;
                    compact.append_uint(completed_);
                    compact.append_char('/');
                    compact.append_uint(total_steps_);
                    compact.append_char(' ');
                    compact.append_uint(percentage());
                    compact.append_char('%');
                    const std::size_t count =
                        compact.size < width ? compact.size : width;
                    line.append(std::string_view(compact.data, count));
                }
            }
        }
        if (line.size > width) line.size = width;

        text_buffer out;
        out.append_char('\r');
        out.append(std::string_view(line.data, line.size));
        if (final) {
            // Erase leftover characters from a longer previous frame, then
            // finish the line so subsequent log/error output starts cleanly.
            if (last_len_ > line.size) {
                for (std::size_t index = line.size; index < last_len_; ++index)
                    out.append_char(' ');
            }
            out.append_char('\n');
            line_open_ = false;
            last_len_ = 0;
        } else {
            if (last_len_ > line.size) {
                for (std::size_t index = line.size; index < last_len_; ++index)
                    out.append_char(' ');
            }
            line_open_ = true;
            last_len_ = static_cast<unsigned>(line.size);
        }
        write_all(fd_, out.data, out.size);
    }

    void draw(bool initial, bool final) noexcept {
        if (tty_)
            emit_tty(initial, final);
        else
            emit_plain(initial, final);
    }

    void clear_tty_line() noexcept {
        if (!tty_ || !line_open_ || last_len_ == 0) return;
        text_buffer out;
        out.append_char('\r');
        const std::size_t count = last_len_ <= 400 ? last_len_ : 400;
        for (std::size_t index = 0; index < count; ++index) out.append_char(' ');
        out.append_char('\r');
        write_all(fd_, out.data, out.size);
        line_open_ = false;
        last_len_ = 0;
    }

    bool enabled_ = false;
    bool tty_ = false;
    int fd_ = 2;
    unsigned width_ = default_width;
    std::uint64_t total_steps_ = 0;
    std::uint64_t steps_per_task_ = 0;
    std::uint64_t task_count_ = 1;
    unsigned sample_count_ = 1;
    unsigned segment_count_ = 1;
    unsigned current_sample_ = 0;
    unsigned current_segment_ = 0;
    bool sequential_samples_ = false;
    bool started_ = false;
    bool finished_ = false;
    bool line_open_ = false;
    unsigned last_len_ = 0;
    std::uint64_t completed_ = 0;
    std::uint64_t last_step_in_task_ = 0;
    std::uint64_t last_task_steps_ = 0;
    clock::time_point start_{};
};

} // namespace kimodo::detail
