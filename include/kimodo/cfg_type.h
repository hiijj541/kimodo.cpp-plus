#pragma once

namespace kimodo {

// Upstream kimodo/model/cfg.py CFG_TYPES, in upstream order.
//
// This is the single definition of the classifier-free-guidance strategy enum.
// The public API (<kimodo/kimodo.hpp>) and the internal diffusion helpers
// (kimodo::detail::cfg_type, an alias declared in src/diffusion.hpp) both use
// it, so the two can never drift.  The stable C ABI mirrors these values in
// kimodo_cfg_type (include/kimodo/kimodo_capi.h); src/capi.cpp static_asserts
// the correspondence.
enum class cfg_type { nocfg = 0, regular = 1, separated = 2 };

} // namespace kimodo
