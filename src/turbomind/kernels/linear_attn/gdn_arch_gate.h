#pragma once

namespace turbomind::linear_attn::delta_rule {

inline constexpr bool NativeGdnArch(int arch) noexcept
{
    return arch == 700 || arch == 750;
}

}  // namespace turbomind::linear_attn::delta_rule
