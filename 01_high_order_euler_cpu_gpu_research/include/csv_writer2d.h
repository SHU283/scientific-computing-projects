#pragma once

#include <string>

#include "euler2d.h"

namespace fp {

// 把2D结果写到 csv 文件里
void write_result_csv_2d(const std::string& path, const SimulationResult2D& result, double gamma);

}  // namespace fp
