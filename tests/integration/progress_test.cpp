// Model-free unit tests for the DDIM progress reporter and option handling.
//
// Covers TTY vs non-TTY mode resolution, forced on/off, flag/env precedence,
// fixed-width rendering (narrow/wide/unknown widths), carriage-return redraw
// and padding, completion and error cleanup, steps=1 and zero-step edges, and
// multi-sample/segment context labels.  No model weights or GGML needed.

#include "cli_options.hpp"
#include "progress.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#define KIMODO_TEST_CLOSE _close
#define KIMODO_TEST_READ _read
#define KIMODO_TEST_WRITE _write
#else
#include <unistd.h>
#define KIMODO_TEST_CLOSE ::close
#define KIMODO_TEST_READ ::read
#define KIMODO_TEST_WRITE ::write
#endif

namespace {

using kimodo::detail::progress_mode;
using kimodo::detail::progress_reporter;

#if !defined(_WIN32)

struct pipe_capture {
    int read_fd = -1;
    int write_fd = -1;
    pipe_capture() {
        int fds[2] = {-1, -1};
        assert(::pipe(fds) == 0);
        read_fd = fds[0];
        write_fd = fds[1];
    }
    ~pipe_capture() {
        if (read_fd >= 0) ::close(read_fd);
        if (write_fd >= 0) ::close(write_fd);
    }
    std::string finish() {
        if (write_fd >= 0) {
            ::close(write_fd);
            write_fd = -1;
        }
        std::string output;
        char buffer[4096];
        for (;;) {
            const ssize_t count = ::read(read_fd, buffer, sizeof(buffer));
            if (count <= 0) break;
            output.append(buffer, static_cast<std::size_t>(count));
        }
        return output;
    }
};

bool contains(const std::string &text, const char *needle) {
    return text.find(needle) != std::string::npos;
}

std::size_t count_occurrences(const std::string &text, char character) {
    std::size_t count = 0;
    for (const char value : text)
        if (value == character) ++count;
    return count;
}

// Splits TTY output on carriage returns/newlines; every rendered frame content
// must stay within the requested terminal width.
void assert_tty_frame_widths(const std::string &output, std::size_t width) {
    std::string frame;
    for (const char character : output) {
        if (character == '\r' || character == '\n') {
            assert(frame.size() <= width);
            frame.clear();
        } else {
            frame.push_back(character);
        }
    }
    assert(frame.size() <= width);
}

void test_mode_parsing_and_env() {
    progress_mode mode = progress_mode::off;
    assert(kimodo::detail::parse_progress_mode_value("auto", mode) &&
           mode == progress_mode::automatic);
    assert(kimodo::detail::parse_progress_mode_value("on", mode) && mode == progress_mode::on);
    assert(kimodo::detail::parse_progress_mode_value("off", mode) && mode == progress_mode::off);
    assert(!kimodo::detail::parse_progress_mode_value("bogus", mode));
    assert(!kimodo::detail::parse_progress_mode_value("ON", mode));
    assert(!kimodo::detail::parse_progress_mode_value("", mode));

    assert(kimodo::detail::progress_mode_from_env(nullptr) == progress_mode::automatic);
    assert(kimodo::detail::progress_mode_from_env("") == progress_mode::automatic);
    assert(kimodo::detail::progress_mode_from_env("auto") == progress_mode::automatic);
    assert(kimodo::detail::progress_mode_from_env("on") == progress_mode::on);
    assert(kimodo::detail::progress_mode_from_env("off") == progress_mode::off);
    assert(kimodo::detail::progress_mode_from_env("unexpected") == progress_mode::automatic);
    // Server mode maps auto (including unset/invalid) to off, explicit values stay.
    assert(kimodo::detail::progress_mode_from_env(nullptr, true) == progress_mode::off);
    assert(kimodo::detail::progress_mode_from_env("auto", true) == progress_mode::off);
    assert(kimodo::detail::progress_mode_from_env("on", true) == progress_mode::on);
    assert(kimodo::detail::progress_mode_from_env("off", true) == progress_mode::off);
}

void test_flag_parsing_and_precedence() {
    const auto parse = [](std::initializer_list<std::string> extra) {
        std::vector<std::string> storage{"kmd-generate", "ignored.gguf", "ignored-text"};
        storage.insert(storage.end(), extra.begin(), extra.end());
        std::vector<char *> argv;
        argv.reserve(storage.size());
        for (std::string &argument : storage) argv.push_back(argument.data());
        return kimodo_cli::parse_flags(static_cast<int>(argv.size()), argv.data());
    };
    const auto parse_throws = [&](std::initializer_list<std::string> extra) {
        try {
            (void) parse(extra);
            return false;
        } catch (const std::runtime_error &) {
            return true;
        }
    };
    {
        const auto options = parse({});
        assert(!options.progress_given);
        assert(options.progress == progress_mode::automatic);
    }
    {
        const auto options = parse({"--progress"});
        assert(options.progress_given && options.progress == progress_mode::on);
    }
    {
        const auto options = parse({"--progress", "off"});
        assert(options.progress_given && options.progress == progress_mode::off);
    }
    {
        const auto options = parse({"--progress", "auto", "--frames", "2"});
        assert(options.progress_given && options.progress == progress_mode::automatic);
        assert(options.frames == 2);
    }
    {
        const auto options = parse({"--progress=on"});
        assert(options.progress_given && options.progress == progress_mode::on);
    }
    {
        const auto options = parse({"--progress=off"});
        assert(options.progress_given && options.progress == progress_mode::off);
    }
    {
        const auto options = parse({"--no-progress"});
        assert(options.progress_given && options.progress == progress_mode::off);
    }
    {
        // Last flag wins.
        const auto options = parse({"--progress", "on", "--no-progress"});
        assert(options.progress_given && options.progress == progress_mode::off);
    }
    assert(parse_throws({"--progress=bogus"}));
    assert(parse_throws({"--progress="}));

    // Flag > env > default.  Save/restore KIMODO_PROGRESS so the test process
    // environment is unchanged.
    const char *const saved = std::getenv("KIMODO_PROGRESS");
    const std::string saved_value = saved ? saved : "";
    const bool had_saved = saved != nullptr;
    const auto set_env = [](const char *value) {
#if defined(_WIN32)
        _putenv_s("KIMODO_PROGRESS", value ? value : "");
#else
        if (value)
            (void) setenv("KIMODO_PROGRESS", value, 1);
        else
            (void) unsetenv("KIMODO_PROGRESS");
#endif
    };
    set_env(nullptr);
    assert(kimodo_cli::resolve_progress_mode(parse({})) == progress_mode::automatic);
    set_env("on");
    assert(kimodo_cli::resolve_progress_mode(parse({})) == progress_mode::on);
    assert(kimodo_cli::resolve_progress_mode(parse({"--no-progress"})) == progress_mode::off);
    assert(kimodo_cli::resolve_progress_mode(parse({"--progress=off"})) == progress_mode::off);
    set_env("off");
    assert(kimodo_cli::resolve_progress_mode(parse({})) == progress_mode::off);
    assert(kimodo_cli::resolve_progress_mode(parse({"--progress", "on"})) == progress_mode::on);
    assert(kimodo_cli::resolve_progress_mode(parse({"--progress=auto"})) ==
           progress_mode::automatic);
    set_env("bogus");
    assert(kimodo_cli::resolve_progress_mode(parse({})) == progress_mode::automatic);
    // Server resolution: default auto -> off; explicit on honored.
    set_env(nullptr);
    assert(kimodo_cli::resolve_progress_mode(parse({}), true) == progress_mode::off);
    set_env("auto");
    assert(kimodo_cli::resolve_progress_mode(parse({}), true) == progress_mode::off);
    set_env("on");
    assert(kimodo_cli::resolve_progress_mode(parse({}), true) == progress_mode::on);
    set_env("off");
    assert(kimodo_cli::resolve_progress_mode(parse({}), true) == progress_mode::off);
    set_env(had_saved ? saved_value.c_str() : nullptr);

    progress_reporter reporter(progress_mode::off);
    progress_reporter *const previous = kimodo::detail::active_progress_reporter();
    kimodo::detail::set_active_progress_reporter(&reporter);
    assert(kimodo::detail::active_progress_reporter() == &reporter);
    kimodo::detail::set_active_progress_reporter(previous);
    assert(kimodo::detail::active_progress_reporter() == previous);
}

void test_auto_and_off_emit_nothing() {
    pipe_capture capture;
    {
        progress_reporter reporter(progress_mode::automatic, capture.write_fd, 0);
        assert(!reporter.enabled());
        assert(!reporter.is_tty());
        reporter.begin_session(3, 3, 1, 1, 1, false);
        reporter.on_denoise_step(1, 3);
        reporter.on_denoise_step(2, 3);
        reporter.on_denoise_step(3, 3);
        reporter.finish(true);
    }
    assert(capture.finish().empty());

    pipe_capture forced_off;
    {
        progress_reporter reporter(progress_mode::off, forced_off.write_fd, 1, 80);
        assert(!reporter.enabled());
        reporter.begin_session(3, 3, 1, 1, 1, false);
        reporter.on_denoise_step(1, 3);
        reporter.finish(true);
    }
    assert(forced_off.finish().empty());
}

void test_plain_forced_non_tty() {
    pipe_capture capture;
    {
        progress_reporter reporter(progress_mode::on, capture.write_fd, 0);
        assert(reporter.enabled());
        assert(!reporter.is_tty());
        reporter.begin_session(3, 3, 1, 1, 1, false);
        reporter.on_denoise_step(1, 3);
        reporter.on_denoise_step(2, 3);
        reporter.on_denoise_step(3, 3);
        reporter.finish(true);
    }
    const std::string output = capture.finish();
    assert(!output.empty());
    assert(output.find('\r') == std::string::npos);
    assert(contains(output, "progress denoise 0/3 (0%) elapsed=0.0s eta=--\n"));
    assert(contains(output, "progress denoise 1/3 (33%) elapsed="));
    assert(contains(output, "progress denoise 2/3 (66%) elapsed="));
    assert(contains(output, "progress denoise 3/3 (100%) elapsed="));
    assert(contains(output, " eta=0.0s\n"));
    assert(count_occurrences(output, '\n') == 4);
}

void test_tty_live_bar_and_final_line() {
    pipe_capture capture;
    {
        progress_reporter reporter(progress_mode::on, capture.write_fd, 1, 80);
        assert(reporter.enabled());
        assert(reporter.is_tty());
        assert(reporter.width() == 80);
        reporter.begin_session(3, 3, 1, 1, 1, false);
        reporter.on_denoise_step(1, 3);
        reporter.on_denoise_step(2, 3);
        reporter.on_denoise_step(3, 3);
        reporter.finish(true);
    }
    const std::string output = capture.finish();
    assert(output.size() > 20);
    assert(output.back() == '\n');
    assert(count_occurrences(output, '\r') >= 4);
    assert(contains(output, "Denoising ["));
    assert(contains(output, "] 0/3 (0%) elapsed 0.0s eta --"));
    assert(contains(output, "1/3 (33%)"));
    assert(contains(output, "2/3 (66%)"));
    assert(contains(output, "3/3 (100%)"));
    assert(contains(output, "eta 0.0s"));
    assert(contains(output, "#"));
    assert_tty_frame_widths(output, 80);
}

void test_auto_tty_enabled() {
    pipe_capture capture;
    {
        progress_reporter reporter(progress_mode::automatic, capture.write_fd, 1, 80);
        assert(reporter.enabled());
        assert(reporter.is_tty());
        reporter.begin_session(1, 1, 1, 1, 1, false);
        reporter.on_denoise_step(1, 1);
        reporter.finish(true);
    }
    const std::string output = capture.finish();
    assert(contains(output, "0/1 (0%)"));
    assert(contains(output, "1/1 (100%)"));
    assert(output.back() == '\n');
}

void test_steps_one_and_zero_steps() {
    pipe_capture one;
    {
        progress_reporter reporter(progress_mode::on, one.write_fd, 0);
        reporter.begin_session(1, 1, 1, 1, 1, false);
        reporter.on_denoise_step(1, 1);
        reporter.finish(true);
    }
    const std::string one_output = one.finish();
    assert(contains(one_output, "0/1 (0%)"));
    assert(contains(one_output, "1/1 (100%)"));
    assert(count_occurrences(one_output, '\n') == 2);

    pipe_capture zero;
    {
        progress_reporter reporter(progress_mode::on, zero.write_fd, 0);
        reporter.begin_session(0, 0, 1, 1, 1, false);
        reporter.on_denoise_step(0, 0);
        reporter.finish(true);
    }
    const std::string zero_output = zero.finish();
    assert(contains(zero_output, "0/0 (0%)"));
    assert(!contains(zero_output, "nan"));
    assert(!contains(zero_output, "inf"));

    pipe_capture tty_zero;
    {
        progress_reporter reporter(progress_mode::on, tty_zero.write_fd, 1, 60);
        reporter.begin_session(0, 0, 1, 1, 1, false);
        reporter.on_denoise_step(0, 0);
        reporter.finish(true);
    }
    const std::string tty_zero_output = tty_zero.finish();
    assert(contains(tty_zero_output, "0/0 (0%)"));
    assert(tty_zero_output.back() == '\n');
    assert_tty_frame_widths(tty_zero_output, 60);
}

void test_narrow_wide_and_unknown_widths() {
    // Narrow: no frame may overflow the requested width.
    {
        pipe_capture capture;
        {
            progress_reporter reporter(progress_mode::on, capture.write_fd, 1, 12);
            assert(reporter.width() == 12);
            reporter.begin_session(2, 2, 1, 1, 1, false);
            reporter.on_denoise_step(1, 2);
            reporter.on_denoise_step(2, 2);
        }
        const std::string output = capture.finish();
        assert_tty_frame_widths(output, 12);
        assert(contains(output, "1/2"));
        assert(contains(output, "2/2"));
    }
    // Very narrow: truncated without wrapping.
    {
        pipe_capture capture;
        {
            progress_reporter reporter(progress_mode::on, capture.write_fd, 1, 7);
            reporter.begin_session(2, 2, 1, 1, 1, false);
            reporter.on_denoise_step(1, 2);
            reporter.on_denoise_step(2, 2);
        }
        const std::string output = capture.finish();
        assert_tty_frame_widths(output, 7);
        assert(contains(output, "1/2"));
    }
    // Wide terminals are capped at maximum_width and still contain the bar.
    {
        pipe_capture capture;
        {
            progress_reporter reporter(progress_mode::on, capture.write_fd, 1, 300);
            assert(reporter.width() == progress_reporter::maximum_width);
            reporter.begin_session(2, 2, 1, 1, 1, false);
            reporter.on_denoise_step(1, 2);
            reporter.on_denoise_step(2, 2);
        }
        const std::string output = capture.finish();
        assert_tty_frame_widths(output, progress_reporter::maximum_width);
        assert(contains(output, "Denoising ["));
        assert(contains(output, "]"));
    }
    // Unknown width on a non-terminal fd falls back to the 80-column default.
    {
        pipe_capture capture;
        progress_reporter reporter(progress_mode::on, capture.write_fd, 1, 0);
        assert(reporter.width() == 80);
    }
}

void test_context_labels_and_padding() {
    pipe_capture tty;
    {
        progress_reporter reporter(progress_mode::on, tty.write_fd, 1, 120);
        reporter.begin_session(2, 1, 2, 2, 2, true);
        reporter.set_sample_position(1, 2);
        reporter.set_segment_position(1, 2);
        reporter.on_denoise_step(1, 1);
        reporter.on_denoise_step(1, 1);
    }
    const std::string output = tty.finish();
    assert(contains(output, "sample 2/2 segment 2/2 step 1/1"));
    assert(contains(output, "2/2 (100%)"));

    // A shorter frame after a longer one is space-padded before the newline so
    // no stale characters remain on the terminal line.
    pipe_capture padded;
    {
        progress_reporter reporter(progress_mode::on, padded.write_fd, 1, 120);
        reporter.begin_session(2, 1, 2, 2, 1, true);
        reporter.set_sample_position(0, 100);
        reporter.on_denoise_step(1, 1);
        reporter.set_sample_position(0, 2);
        reporter.on_denoise_step(1, 1);
    }
    const std::string padded_output = padded.finish();
    assert(contains(padded_output, "sample 1/100"));
    assert(contains(padded_output, "sample 1/2"));
    assert(padded_output.size() >= 3);
    assert(padded_output[padded_output.size() - 1] == '\n');
    assert(padded_output[padded_output.size() - 2] == ' ');
}

void test_finish_and_error_cleanup() {
    // Successful finish before any step still terminates the live line.
    {
        pipe_capture success;
        {
            progress_reporter reporter(progress_mode::on, success.write_fd, 1, 80);
            reporter.begin_session(1, 1, 1, 1, 1, false);
            reporter.finish(true);
        }
        const std::string output = success.finish();
        assert(contains(output, "0/1 (0%)"));
        assert(output.back() == '\n');
        assert_tty_frame_widths(output, 80);
    }
    // Error path: destructor without finish clears the open TTY line and does
    // not leave a newline (the caller's error message replaces it).
    {
        pipe_capture failure;
        {
            progress_reporter reporter(progress_mode::on, failure.write_fd, 1, 80);
            reporter.begin_session(3, 3, 1, 1, 1, false);
            reporter.on_denoise_step(1, 3);
        }
        const std::string output = failure.finish();
        assert(!output.empty());
        assert(output.back() == '\r');
        assert(output.back() != '\n');
        const auto previous = output.find_last_of('\r', output.size() - 2);
        assert(previous != std::string::npos);
        // Between the last rendered frame and the final carriage return the
        // frame content was replaced with spaces (length of the rendered line).
        for (std::size_t index = previous + 1; index + 1 < output.size(); ++index)
            assert(output[index] == ' ');
        assert(output.size() - 2 > previous);
    }
    // Explicit finish(false) is idempotent and clears once.
    {
        pipe_capture failure;
        {
            progress_reporter reporter(progress_mode::on, failure.write_fd, 1, 80);
            reporter.begin_session(2, 2, 1, 1, 1, false);
            reporter.finish(false);
            reporter.finish(false);
        }
        const std::string output = failure.finish();
        assert(output.back() == '\r');
    }
    // Non-TTY forced-on error keeps complete newline-terminated lines.
    {
        pipe_capture failure;
        {
            progress_reporter reporter(progress_mode::on, failure.write_fd, 0);
            reporter.begin_session(2, 2, 1, 1, 1, false);
            reporter.on_denoise_step(1, 2);
        }
        const std::string output = failure.finish();
        assert(count_occurrences(output, '\n') == 2);
        assert(!contains(output, "\r"));
    }
}

#endif  // !defined(_WIN32)

} // namespace

int main() {
    test_mode_parsing_and_env();
    test_flag_parsing_and_precedence();
#if !defined(_WIN32)
    test_auto_and_off_emit_nothing();
    test_plain_forced_non_tty();
    test_tty_live_bar_and_final_line();
    test_auto_tty_enabled();
    test_steps_one_and_zero_steps();
    test_narrow_wide_and_unknown_widths();
    test_context_labels_and_padding();
    test_finish_and_error_cleanup();
#endif
    std::printf("progress tests passed\n");
    return 0;
}
