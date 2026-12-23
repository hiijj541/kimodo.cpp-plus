#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>

namespace kimodo {

// Conflict-resolution policy for constraints that write different values to
// the same conditioning feature cell (for example a fullbody constraint and an
// end-effector constraint on the same frame and hand).
//
//   upstream_last_wins     (default) Reproduce upstream
//                          ConditionWriters.gather(): the last constraint in
//                          the JSON list wins.  This is bit-identical to the
//                          upstream Python reference and required for
//                          conditioning parity.
//   deterministic_priority Apply the same deterministic total order as the
//                          vendored Python post-processing target merge
//                          (kimodo/postprocess.py): priority rank
//                          end-effector < root2d < fullbody, then name,
//                          joint_names and the canonical payload SHA-256
//                          digest.  The merged condition is independent of the
//                          JSON list order and selects the same winning
//                          constraint as post-processing for every shared
//                          target cell.
//
// This mirrors cfg_type.h: one definition shared by the public C++ API, the
// constraint module and the stable C ABI (kimodo_capi.h asserts the values).
enum class constraint_conflict_policy : std::uint8_t {
    upstream_last_wins = 0,
    deterministic_priority = 1,
};

[[nodiscard]] inline constexpr bool is_valid_constraint_conflict_policy(
    constraint_conflict_policy policy) noexcept {
    return policy == constraint_conflict_policy::upstream_last_wins ||
           policy == constraint_conflict_policy::deterministic_priority;
}

// Canonical name used by metadata, CLI output and C API accessors.
// Returns "invalid" for out-of-range values.
[[nodiscard]] inline constexpr const char *constraint_conflict_policy_name(
    constraint_conflict_policy policy) noexcept {
    switch (policy) {
        case constraint_conflict_policy::upstream_last_wins:
            return "upstream_last_wins";
        case constraint_conflict_policy::deterministic_priority:
            return "deterministic_priority";
    }
    return "invalid";
}

// Accepts the canonical names plus the documented short CLI spellings:
//   "upstream", "upstream_last_wins", "upstream-last-wins", "last-wins"
//   "priority", "deterministic", "deterministic_priority", "deterministic-priority"
[[nodiscard]] inline std::expected<constraint_conflict_policy, std::string>
parse_constraint_conflict_policy(std::string_view name) {
    if (name == "upstream" || name == "upstream_last_wins" || name == "upstream-last-wins" ||
        name == "last-wins" || name == "last_wins") {
        return constraint_conflict_policy::upstream_last_wins;
    }
    if (name == "priority" || name == "deterministic" || name == "deterministic_priority" ||
        name == "deterministic-priority") {
        return constraint_conflict_policy::deterministic_priority;
    }
    return std::unexpected("invalid constraint conflict policy \"" + std::string(name) +
                           "\" (expected upstream or priority)");
}

} // namespace kimodo
