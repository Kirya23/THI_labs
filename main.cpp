#include <iostream>
#include <string>
#include <omp.h>
#include "image.h"

void test_image(const std::string& filename, const std::string& out_filename) {
    Image src = load_bmp(filename);
    if (src.data.empty()) {
        std::cout << "Файл не найден: " << filename << std::endl;
        return;
    }

    std::cout << "\n=== " << filename << " (" << src.width << "x" << src.height << ") ===" << std::endl;

    Image seq_res, omp_res;

    for (int i = 0; i < 10; ++i) {
        double t1 = omp_get_wtime();
        seq_res = scale_up_grayscale_seq(src);
        double t2 = omp_get_wtime();
        double seq_time = (t2 - t1) * 1000.0;

        double t3 = omp_get_wtime();
        omp_res = scale_up_grayscale_omp(src);
        double t4 = omp_get_wtime();
        double omp_time = (t4 - t3) * 1000.0;

        std::cout << "Запуск " << (i + 1)
                  << ": Последовательно = " << seq_time << " мс"
                  << ", OpenMP = " << omp_time << " мс"
                  << ", Ускорение = " << (seq_time / omp_time) << "x" << std::endl;
    }

    if (seq_res.data == omp_res.data) {
        std::cout << "Результаты совпадают: ДА" << std::endl;
    } else {
        std::cout << "Результаты совпадают: НЕТ" << std::endl;
    }

    save_bmp(out_filename, omp_res);
}

int main() {
    setlocale(LC_ALL, ".UTF8");
    
    // omp_set_dynamic(0); //тест
    // omp_set_max_active_levels(2); //тест

    std::cout << "Потоков процессора: " << omp_get_max_threads() << std::endl;

    test_image("input_1024x768.bmp", "output_2048x1536.bmp");
    test_image("input_1280x960.bmp", "output_2560x1920.bmp");
    test_image("input_2048x1536.bmp", "output_4096x3072.bmp");

    return 0;
}
