#pragma once

#include <algorithm>

#include "src/turbomind/kernels/linear_attn/gdn_arch_gate.h"

namespace turbomind::linear_attn::delta_rule::detail {

inline int SelectPreSm90PrefillVBlock(int arch, int hv, int sm_count, int token_num, int override_value) noexcept
{
    if (override_value == 32 || override_value == 64 || override_value == 128) {
        return override_value;
    }
    if (!NativeGdnArch(arch)) {
        return 128;
    }
    if (token_num < 256) {
        return 128;
    }
    const int heads = std::max(hv, 1);
    const int sms   = std::max(sm_count, 1);
    return heads >= sms ? 128 : (heads * 4 >= sms ? 64 : 32);
}

}  // namespace turbomind::linear_attn::delta_rule::detail
