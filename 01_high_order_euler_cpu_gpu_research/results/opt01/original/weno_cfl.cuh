#pragma once

#include "euler2d.h"

namespace fp {

void launch_weno_cfl(bool block_reduce, int blocks, const fp::Conservative2D* cells,
                     int count, double gamma, double* max_x, double* max_y);

}  // namespace fp
