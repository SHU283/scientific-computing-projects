#pragma once

#include <string>

#include "euler1d.h"

namespace fp {

// 把1D结果写到 csv 文件里
void write_result_csv(const std::string& path, const SimulationResult1D& result, double gamma);

}  // namespace fp
