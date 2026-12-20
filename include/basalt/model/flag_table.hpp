// Minimal stub for flag_table.hpp - provides the Flag enum used by loop flags.
#pragma once

#include "basalt/model/flags.hpp"

namespace basalt::model {

// Flag enum for the loop adapter flags.
enum class Flag {
    loop_adapter,
    loop_adaptive,
    loop_cache_1x,
    loop_tau_p1,
    loop_tau_p2,
    loop_cal_dump,
    loop_stats,
};

}  // namespace basalt::model
