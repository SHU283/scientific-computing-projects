#pragma once

#include <cstdlib>
#include <string>
#include <stdexcept>

namespace {

bool use_weno_rk_fusion() {
    const char* setting = std::getenv("FP_WENO_FUSE_RK");
    if (!setting || std::string(setting) == "0") return false;
    if (std::string(setting) == "1") return true;
    throw std::runtime_error("FP_WENO_FUSE_RK expects 0 or 1");
}

}  // namespace
