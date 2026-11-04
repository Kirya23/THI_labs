#include <iostream>
#include <windows.h> 
#include <string>
#include <vector>
#include <windows.h>
#include <mpi.h>
#include "md5.h"

// Алфавит из 62 символов: 10 цифр + 26 строчных + 26 заглавных
const char ALPHABET[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
const int ALPHABET_SIZE = 62;

// Перевод целого числа в пароль (62-ричная система счисления)
std::string index_to_password(unsigned long long index, int length) {
    std::string res(length, '0');
    for (int i = length - 1; i >= 0; --i) {
        res[i] = ALPHABET[index % ALPHABET_SIZE];
        index /= ALPHABET_SIZE;
    }
    return res;
}

int main(int argc, char** argv) {
    // Включаем UTF-8 для корректного вывода русского текста
    SetConsoleOutputCP(CP_UTF8);
    setlocale(LC_ALL, ".UTF8");

    MPI_Init(&argc, &argv);

    int rank = 0;
    int num_procs = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    // ========================================================
    // РУЧНОЙ ВВОД ПАРОЛЯ ПРЯМО В КОДЕ
    // Можно задать любой пароль до 5 символов из алфавита 0-9, a-z, A-Z
    std::string secret_password = "3129"; 
    // ========================================================

    int password_length = static_cast<int>(secret_password.length());
    char target_hash[33] = {0};

    // 1. Процесс 0 считает MD5-хэш от заданного пароля и выводит инфо
    if (rank == 0) {
        std::string computed_hash = md5(secret_password);
        std::copy(computed_hash.begin(), computed_hash.end(), target_hash);
        target_hash[32] = '\0';

        unsigned long long total_variants = 1;
        for (int i = 0; i < password_length; ++i) total_variants *= ALPHABET_SIZE;

        std::cout << "========================================================\n";
        std::cout << "ЗАДАНИЕ 1: Распределенный подбор пароля (MPI)\n";
        std::cout << "Количество процессов MPI: " << num_procs << "\n";
        std::cout << "Заданный пароль:          " << secret_password << " (" << password_length << " символов)\n";
        std::cout << "Целевой MD5 хэш:          " << target_hash << "\n";
        std::cout << "Общее число комбинаций:   " << total_variants << " (62^" << password_length << ")\n";
        std::cout << "Комбинаций на 1 процесс:  ~" << total_variants / num_procs << "\n";
        std::cout << "========================================================\n";
        std::cout << "Запуск перебора...\n" << std::endl;
    }

    // 2. Рассылаем целевой хэш и длину пароля всем процессам
    MPI_Bcast(target_hash, 33, MPI_CHAR, 0, MPI_COMM_WORLD);
    MPI_Bcast(&password_length, 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::string target_hash_str(target_hash);

    // 3. Вычисляем общее число комбинаций: 62^length
    unsigned long long total_combinations = 1;
    for (int i = 0; i < password_length; ++i) {
        total_combinations *= ALPHABET_SIZE;
    }

    // 4. Делим диапазон [0, total_combinations) поровну между процессами
    unsigned long long chunk = total_combinations / num_procs;
    unsigned long long my_start = rank * chunk;
    unsigned long long my_end = (rank == num_procs - 1) ? total_combinations : my_start + chunk;

    // Синхронизируем все процессы перед стартом таймера
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    bool found = false;
    std::string found_password = "";

    // 5. Перебор своей части диапазона
    for (unsigned long long idx = my_start; idx < my_end; ++idx) {
        std::string candidate = index_to_password(idx, password_length);
        if (md5(candidate) == target_hash_str) {
            found = true;
            found_password = candidate;
            break; // Нашли пароль!
        }
    }

    double t_end = MPI_Wtime();
    double duration = t_end - t_start;

    // 6. Процесс, нашедший пароль, выводит результат
    if (found) {
        std::cout << ">>> [Процесс " << rank << "] УСПЕХ! Пароль подобран: '" 
                  << found_password << "' за " << duration << " сек. <<<\n";
    }

    MPI_Finalize();
    return 0;
}