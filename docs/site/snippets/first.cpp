#include <cstdio>

#include <numerical/numerical.hpp>

int main()
{
  const numerical::matrix<double> a {{4.0, 1.0, 0.0}, {1.0, 3.0, 1.0}, {0.0, 1.0, 2.0}};
  const numerical::vector<double> b {1.0, 2.0, 3.0};

  const numerical::vector<double>  x     {numerical::solve(a, b)}; // LU, partial pivoting
  const numerical::symmetric_eigen eigen {a};                      // A = V L V^T
  std::printf("x = (%.4f, %.4f, %.4f)\n", x[0], x[1], x[2]);
  std::printf("smallest eigenvalue %.4f\n", eigen.values()[0]);
}
