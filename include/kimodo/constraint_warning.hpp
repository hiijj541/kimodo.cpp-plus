#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace kimodo {

// Structured diagnostic for overlapping/conflicting constraint targets.
// Returned on condition_tensors/condition_batch warnings and on the model
// feature/generation results so programmatic callers can inspect conflicts
// without parsing stderr.
struct constraint_warning {
    std::string code;        // stable machine-readable code
    std::string feature;     // feature block: smooth_root_pos, global_root_heading,
                             // local_joints_positions, global_rot_data
    std::string field;       // source field: smooth_root_2d, root_y_pos,
                             // global_root_heading, global_joints_positions,
                             // global_joints_rots
    std::int64_t frame = 0;
    std::vector<std::int64_t> joints;            // sorted conflicting joints; empty for per-frame blocks
    std::vector<std::size_t> constraint_indices; // participating constraints, ascending JSON/input indices
    std::size_t winning_constraint = 0;          // conditioning winner
    std::string message;                         // complete human-readable diagnostic
    // -- structured policy/consistency details (additive) -------------------
    std::string conflict_policy;   // canonical policy name used to build the condition
    std::int64_t postprocess_winning_constraint = -1; // Python post-processing winner when applicable, else -1
    bool consistent_with_postprocess = false; // true when both paths select the same target
    bool ambiguous = false; // true when JSON order can still change the result (priority-key tie)
};

} // namespace kimodo
