#include "src/turbomind/kernels/linear_attn/gdn_arch_gate.h"
#include "src/turbomind/kernels/linear_attn/kernel/pre_sm90/selection.h"

#include "catch2/catch_test_macros.hpp"

using namespace turbomind::linear_attn::delta_rule;

TEST_CASE("NativeGdnArch is true only on SM70/SM75", "[gdn][arch]")
{
    REQUIRE(NativeGdnArch(700));
    REQUIRE(NativeGdnArch(750));

    REQUIRE_FALSE(NativeGdnArch(800));
    REQUIRE_FALSE(NativeGdnArch(860));
    REQUIRE_FALSE(NativeGdnArch(890));
    REQUIRE_FALSE(NativeGdnArch(900));
    REQUIRE_FALSE(NativeGdnArch(1200));
}

TEST_CASE("SelectPreSm90PrefillVBlock splits only on SM70/SM75", "[gdn][prefill]")
{
    using detail::SelectPreSm90PrefillVBlock;

    REQUIRE(SelectPreSm90PrefillVBlock(700, 24, 68, 8192, 0) == 64);
    REQUIRE(SelectPreSm90PrefillVBlock(750, 24, 68, 8192, 0) == 64);
    REQUIRE(SelectPreSm90PrefillVBlock(700, 24, 80, 8192, 0) == 64);
    REQUIRE(SelectPreSm90PrefillVBlock(750, 24, 80, 8192, 0) == 64);

    REQUIRE(SelectPreSm90PrefillVBlock(800, 24, 68, 8192, 0) == 128);
    REQUIRE(SelectPreSm90PrefillVBlock(860, 24, 68, 8192, 0) == 128);
    REQUIRE(SelectPreSm90PrefillVBlock(890, 24, 68, 8192, 0) == 128);

    REQUIRE(SelectPreSm90PrefillVBlock(700, 24, 68, 255, 0) == 128);
    REQUIRE(SelectPreSm90PrefillVBlock(750, 24, 68, 0, 0) == 128);

    REQUIRE(SelectPreSm90PrefillVBlock(700, 24, 68, 8192, 32) == 32);
    REQUIRE(SelectPreSm90PrefillVBlock(750, 24, 68, 8192, 64) == 64);
    REQUIRE(SelectPreSm90PrefillVBlock(800, 24, 68, 8192, 32) == 32);
    REQUIRE(SelectPreSm90PrefillVBlock(700, 24, 68, 16, 64) == 64);

    REQUIRE(SelectPreSm90PrefillVBlock(700, 24, 68, 8192, 96) == 64);
}
