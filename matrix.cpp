#include "matrix.h"
#include <omp.h>
#include <mpi.h>

int rows= 2048; //4096
int cols= 2048;
std::vector<double> matrix_1(rows*cols);
std::vector<double> matrix_2(rows*cols);
std::vector<double> matrix_res(rows*cols);
std::vector<double> matrix_mpi_res(rows*cols);

std::mt19937 gen(12345); 

void Fillmatrix(std::vector<double>& matrix)
{
   std::uniform_real_distribution<double> dist(0.0, 100.0);

    for(int i=0; i <rows; i++)
    {
        for(int j=0;j<cols;j++)
        {
            matrix[i*cols +j] = dist(gen);
        }
    }
}

double Usual_mul()
{
    std::fill(matrix_res.begin(), matrix_res.end(), 0.0);

    double t1 = omp_get_wtime();
    for (int i = 0; i < rows; ++i) {
        for (int k = 0; k < cols; ++k) {
            double a = matrix_1[i * cols + k];
            int i_base = i * cols;
            int k_base = k * cols;
            for (int j = 0; j < cols; ++j) {
                matrix_res[i_base + j] += a * matrix_2[k_base + j];
            }
        }
    }
    double t2 = omp_get_wtime();

    return (t2 - t1) * 1000.0;
}

double Sse_mul()
{
    std::fill(matrix_res.begin(), matrix_res.end(), 0.0);

    double t1 = omp_get_wtime();

    for (int i = 0; i < rows; ++i) {
        for (int k = 0; k < cols; ++k) {
            double a = matrix_1[i * cols + k];
            __m128d va = _mm_set1_pd(a);

            int i_base = i * cols;
            int k_base = k * cols;

            int j = 0;
            for (; j + 2 <= cols; j += 2) {
                __m128d vb = _mm_loadu_pd(&matrix_2[k_base + j]);
                __m128d vc = _mm_loadu_pd(&matrix_res[i_base + j]);
                vc = _mm_add_pd(vc, _mm_mul_pd(va, vb));
                _mm_storeu_pd(&matrix_res[i_base + j], vc);
            }
            // хвост
            for (; j < cols; ++j) {
                matrix_res[i_base + j] += a * matrix_2[k_base + j];
            }
        }
    }
    double t2 = omp_get_wtime();

    return (t2 - t1) * 1000.0;
}

double Thread_mul()
{
    std::fill(matrix_res.begin(), matrix_res.end(), 0.0);

    unsigned int threads = std::thread::hardware_concurrency();
    int rows_per_thread = rows / static_cast<int>(threads);

    double t1 = omp_get_wtime();

    auto worker = [&](int row_start, int row_end)
    {
        for (int i = row_start; i < row_end; ++i) {
            for (int k = 0; k < cols; ++k) {
                double a = matrix_1[i * cols + k];
                int i_base = i * cols;
                int k_base = k * cols;
                for (int j = 0; j < cols; ++j) {
                    matrix_res[i_base + j] += a * matrix_2[k_base + j];
                }
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(threads);

    for (unsigned int t = 0; t < threads; ++t) {
        int rstart = static_cast<int>(t) * rows_per_thread;
        int rend   = (t == threads - 1) ? rows : rstart + rows_per_thread;
        pool.emplace_back(worker, rstart, rend);
    }
    for (auto& th : pool) th.join();

    double t2 = omp_get_wtime();

    return (t2 - t1) * 1000.0;
}

double Thread_and_sse_mul(){
    std::fill(matrix_res.begin(), matrix_res.end(), 0.0);

    unsigned int threads = std::thread::hardware_concurrency();
    if (threads == 0) threads = 2;
    int rows_per_thread = rows / static_cast<int>(threads);

    double t1 = omp_get_wtime();
    auto worker = [&](int row_start, int row_end)
    {
        for (int i = row_start; i < row_end; ++i) {
            for (int k = 0; k < cols; ++k) {
                double a = matrix_1[i * cols + k];
                __m128d va = _mm_set1_pd(a);

                int i_base = i * cols;
                int k_base = k * cols;

                int j = 0;
                for (; j + 2 <= cols; j += 2) {
                    __m128d vb = _mm_loadu_pd(&matrix_2[k_base + j]);
                    __m128d vc = _mm_loadu_pd(&matrix_res[i_base + j]);
                    vc = _mm_add_pd(vc, _mm_mul_pd(va, vb));
                    _mm_storeu_pd(&matrix_res[i_base + j], vc);
                }
                for (; j < cols; ++j) {
                    matrix_res[i_base + j] += a * matrix_2[k_base + j];
                }
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(threads);

    for (unsigned int t = 0; t < threads; ++t) {
        int rstart = static_cast<int>(t) * rows_per_thread;
        int rend   = (t == threads - 1) ? rows : rstart + rows_per_thread;
        pool.emplace_back(worker, rstart, rend);
    }
    for (auto& th : pool) th.join();

    double t2 = omp_get_wtime();

    return (t2 - t1) * 1000.0;
}

double Omp_mul()
{
    std::fill(matrix_res.begin(), matrix_res.end(), 0.0);

    double t1 = omp_get_wtime();

    #pragma omp parallel for num_threads(16) schedule(static)
    for (int i = 0; i < rows; ++i) {
        for (int k = 0; k < cols; ++k) {
            double a = matrix_1[i * cols + k];
            int i_base = i * cols;
            int k_base = k * cols;
            for (int j = 0; j < cols; ++j) {
                matrix_res[i_base + j] += a * matrix_2[k_base + j];
            }
        }
    }

    double t2 = omp_get_wtime();

    return (t2 - t1) * 1000.0;
}

double Mpi_mul(int rank, int num_procs)
{
    int rows_per_proc = rows / num_procs;
    int elements_per_proc = rows_per_proc * cols;

    std::vector<double> local_A(elements_per_proc);
    std::vector<double> local_C(elements_per_proc, 0.0);

    // Синхронизируем все процессы перед стартом замера
    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    // Раздаем каждому процессу его горизонтальную полосу матрицы A
    MPI_Scatter(matrix_1.data(), elements_per_proc, MPI_DOUBLE,
                local_A.data(), elements_per_proc, MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    // Рассылаем всю матрицу B (matrix_2) всем процессам
    MPI_Bcast(matrix_2.data(), rows * cols, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    for (int i = 0; i < rows_per_proc; ++i) {
        int i_base = i * cols;
        for (int k = 0; k < cols; ++k) {
            double a = local_A[i_base + k];
            int k_base = k * cols;
            for (int j = 0; j < cols; ++j) {
                local_C[i_base + j] += a * matrix_2[k_base + j];
            }
        }
    }

    MPI_Gather(local_C.data(), elements_per_proc, MPI_DOUBLE,
               matrix_mpi_res.data(), elements_per_proc, MPI_DOUBLE,
               0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t2 = MPI_Wtime();

    return (t2 - t1) * 1000.0; // в миллисекундах
}

void Matrix_mult(int rank, int num_procs)
{
    std::vector<double> ref_res;
    bool thread_results_match = true;
    bool omp_results_match = true;
    bool mpi_results_match = true;

    if (rank == 0) {
        Fillmatrix(matrix_1);
        Fillmatrix(matrix_2);

        for (int i = 0; i < 10; ++i) {
            double time = Usual_mul();
            if (i == 0) {
                ref_res = matrix_res;
            }
            std::cout << "Sequential, run " << (i + 1)
                      << ": " << time << " ms / " << time / 1000.0
                      << " s" << std::endl;
        }

        for (int i = 0; i < 10; ++i) {
            double time = Thread_mul();
            if (ref_res != matrix_res) {
                thread_results_match = false;
            }
            std::cout << "Multithreaded, run " << (i + 1)
                      << ": " << time << " ms / " << time / 1000.0
                      << " s" << std::endl;
        }

        for (int i = 0; i < 10; ++i) {
            double time = Omp_mul();
            if (ref_res != matrix_res) {
                omp_results_match = false;
            }
            std::cout << "OpenMP, run " << (i + 1)
                      << ": " << time << " ms / " << time / 1000.0
                      << " s" << std::endl;
        }
    }

    for (int i = 0; i < 10; ++i) {
        double mpi_time = Mpi_mul(rank, num_procs);
        if (rank == 0) {
            if (ref_res != matrix_mpi_res) {
                mpi_results_match = false;
            }
            std::cout << "MPI, run " << (i + 1)
                      << ": " << mpi_time << " ms / " << mpi_time / 1000.0
                      << " s" << std::endl;
        }
    }

    if (rank == 0) {
        std::cout << "Thread results match sequential: "
                  << (thread_results_match ? "YES" : "NO") << std::endl;
        std::cout << "OpenMP results match sequential: "
                  << (omp_results_match ? "YES" : "NO") << std::endl;
        std::cout << "MPI results match sequential: "
                  << (mpi_results_match ? "YES" : "NO") << std::endl;
    }
}
  
    
    /*
    //тест матрицы
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            std::cout << matrix_1[i * cols + j] << "\t";
        }
        std::cout << "\n";
    }
    */



