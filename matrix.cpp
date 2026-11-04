#include "matrix.h"
#include <omp.h>

int rows= 2048; //4096
int cols= 2048;
std::vector<double> matrix_1(rows*cols);
std::vector<double> matrix_2(rows*cols);
std::vector<double> matrix_res(rows*cols);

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

    #pragma omp parallel for schedule(static)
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

void Matrix_mult()
{
    Fillmatrix(matrix_1);
    Fillmatrix(matrix_2);

    std::cout << "\n=== Умножение матриц (" << rows << "x" << cols << ") ===" << std::endl;

    std::vector<double> ref_res;

    for (int i = 0; i < 10; ++i) {
        double seq_time = Usual_mul();
        if (i == 0) ref_res = matrix_res;

        double omp_time = Omp_mul();

        std::cout << "Запуск " << (i + 1)
                  << ": Последовательно = " << seq_time << " мс"
                  << ", OpenMP = " << omp_time << " мс"
                  << ", Ускорение = " << (seq_time / omp_time) << "x" << std::endl;
    }

    if (ref_res == matrix_res) {
        std::cout << "Результаты совпадают: ДА" << std::endl;
    } else {
        std::cout << "Результаты совпадают: НЕТ" << std::endl;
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



