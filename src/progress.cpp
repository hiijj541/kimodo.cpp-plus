// SPDX-License-Identifier: Apache-2.0
// Thread-local active progress reporter shared between kmd-generate and the
// kimodo library.  Kept in one small translation unit so the hook has a single
// definition in both static and shared library builds.
#include "progress.hpp"

namespace kimodo::detail {
namespace {
thread_local progress_reporter *active_reporter = nullptr;
} // namespace

KIMODO_PROGRESS_API progress_reporter *active_progress_reporter() noexcept {
    return active_reporter;
}

KIMODO_PROGRESS_API void set_active_progress_reporter(progress_reporter *reporter) noexcept {
    active_reporter = reporter;
}

} // namespace kimodo::detail
