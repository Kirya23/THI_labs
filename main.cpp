#include <algorithm>
#include <clocale>
#include <iostream>
#include <random>
#include <string>
#include <windows.h>
#include <mpi.h>
#include "md5.h"

const char ALPHABET[] =
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
const int ALPHABET_SIZE = 62;

std::string index_to_password(unsigned long long index, int length) {
    std::string password(length, '0');
    for (int i = length - 1; i >= 0; --i) {
        password[i] = ALPHABET[index % ALPHABET_SIZE];
        index /= ALPHABET_SIZE;
    }
    return password;
}

std::string find_password(int length, const std::string& target_hash,
                          int rank, int num_procs) {
    unsigned long long total = 1;
    for (int i = 0; i < length; ++i) {
        total *= ALPHABET_SIZE;
    }

    const unsigned long long stride = static_cast<unsigned long long>(num_procs);
    const unsigned long long round_size = 4096 * stride;
    char password_buffer[6] = {};

    // Проверяем порциями, чтобы все процессы могли остановиться после находки.
    for (unsigned long long base = 0; base < total; base += round_size) {
        const unsigned long long end = (std::min)(base + round_size, total);
        int local_winner = num_procs;

        for (unsigned long long index = base + rank; index < end; index += stride) {
            const std::string candidate = index_to_password(index, length);
            if (md5(candidate) == target_hash) {
                local_winner = rank;
                std::copy(candidate.begin(), candidate.end(), password_buffer);
                break;
            }
        }

        // Минимальный номер нашедшего процесса становится известен всем.
        int winner = num_procs;
        MPI_Allreduce(&local_winner, &winner, 1, MPI_INT, MPI_MIN,
                      MPI_COMM_WORLD);
        if (winner != num_procs) {
            MPI_Bcast(password_buffer, 6, MPI_CHAR,
                      winner, MPI_COMM_WORLD);
            return std::string(password_buffer);
        }
    }

    return "";
}

int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8);
    setlocale(LC_ALL, ".UTF8");

    MPI_Init(&argc, &argv);

    int rank = 0;
    int num_procs = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    int password_length = 4; // Длина пароля: от 1 до 5.
    char target_hash[33] = {};

    // Процесс 0 генерирует случайный пароль и предварительно вычисляет MD5.
    if (rank == 0) {
        // std::random_device random_source;
        // std::mt19937 generator(random_source());
        std::mt19937 generator(12345);
        std::uniform_int_distribution<int> symbol(0, ALPHABET_SIZE - 1);

        std::string password(password_length, '0');
        for (char& ch : password) {
            ch = ALPHABET[symbol(generator)];
        }

        const std::string hash = md5(password);
        std::copy(hash.begin(), hash.end(), target_hash);

        std::cout << "Количество процессов MPI: " << num_procs << '\n'
                  << "Сгенерированный пароль: " << password << '\n'
                  << "Длина пароля: " << password_length << '\n'
                  << "MD5: " << target_hash << std::endl;
    }

    MPI_Bcast(&password_length, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(target_hash, 33, MPI_CHAR, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    const double start_time = MPI_Wtime();

    const std::string found_password = find_password(
        password_length, std::string(target_hash), rank, num_procs);

    const double local_time = MPI_Wtime() - start_time;
    double search_time = 0.0;
    MPI_Reduce(&local_time, &search_time, 1, MPI_DOUBLE, MPI_MAX,
               0, MPI_COMM_WORLD);

    if (rank == 0) {
        if (!found_password.empty()) {
            std::cout << "Найден пароль: " << found_password << std::endl;
        } else {
            std::cout << "Пароль не найден." << std::endl;
        }
        std::cout << "Время поиска: " << search_time << " сек." << std::endl;
    }

    MPI_Finalize();
    return found_password.empty() ? 1 : 0;
}
