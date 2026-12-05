#include <iostream>
#include <windows.h>
#include <mpi.h>
#include "matrix.h"

int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    setlocale(LC_ALL, ".UTF8");

    MPI_Init(&argc, &argv);

    int rank = 0;
    int num_procs = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    Matrix_mult(rank, num_procs);

    MPI_Finalize();
    return 0;
}
