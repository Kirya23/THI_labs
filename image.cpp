#include "image.h"
#include <fstream>
#include <iostream>
#include <cmath>
#include <omp.h>

Image load_bmp(const std::string& filename) {
    Image img;
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error: cannot open file " << filename << "\n";
        return img;
    }

    BMPheader header;
    BMPInfoHeader info;
    file.read(reinterpret_cast<char*>(&header), sizeof(header));
    file.read(reinterpret_cast<char*>(&info), sizeof(info));

    if (header.type != 0x4D42 || info.bit_count != 24) {
        std::cerr << "Error: only 24-bit supported\n";
        return img;
    }

    img.width = info.width;
    img.height = std::abs(info.height);
    bool flip_vertically = (info.height > 0); 

    size_t row_stride = (img.width * 3 + 3) & ~3;
    size_t pixel_row_bytes = img.width * 3;
    img.data.resize(pixel_row_bytes * img.height);

    file.seekg(header.offset, std::ios::beg);

    std::vector<uint8_t> row_buffer(row_stride);
    for (int y = 0; y < img.height; ++y) {
        file.read(reinterpret_cast<char*>(row_buffer.data()), row_stride);
        //если файл снизу вверх
        int target_y = flip_vertically ? (img.height - 1 - y) : y;
        std::copy(row_buffer.begin(), row_buffer.begin() + pixel_row_bytes,
                  img.data.begin() + target_y * pixel_row_bytes);
    }

    return img;
}

bool save_bmp(const std::string& filename, const Image& img) {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error: cannot open file for writing " << filename << "\n";
        return false;
    }

    size_t pixel_row_bytes = img.width * 3;
    size_t row_stride = (pixel_row_bytes + 3) & ~3;
    size_t padding = row_stride - pixel_row_bytes;
    uint32_t image_size = static_cast<uint32_t>(row_stride * img.height);

    BMPheader header;
    header.size = sizeof(BMPheader) + sizeof(BMPInfoHeader) + image_size;
    header.offset = 54;

    BMPInfoHeader info;
    info.width = img.width;
    info.height = img.height; // стандартный BMP (снизу вверх)
    info.size_image = image_size;

    file.write(reinterpret_cast<const char*>(&header), sizeof(header));
    file.write(reinterpret_cast<const char*>(&info), sizeof(info));

    const uint8_t pad_bytes[3] = {0, 0, 0};

    // Записываем снизу вверх: y от height - 1 до 0
    for (int y = img.height - 1; y >= 0; --y) {
        const uint8_t* row_ptr = &img.data[y * pixel_row_bytes];
        file.write(reinterpret_cast<const char*>(row_ptr), pixel_row_bytes);
        if (padding > 0) {
            file.write(reinterpret_cast<const char*>(pad_bytes), padding);
        }
    }

    return true;
}

Image scale_up_grayscale_seq(const Image& src) {
    Image dst;
    dst.width = src.width * 2;
    dst.height = src.height * 2;
    dst.data.resize(static_cast<size_t>(dst.width) * dst.height * 3);

    size_t dst_row_bytes = dst.width * 3;

    for (int y = 0; y < src.height; ++y) {
        int dst_y1 = y * 2; // верхняя строка блока 2x2
        int dst_y2 = dst_y1 + 1; // нижняя строка блока 2x2

        uint8_t* row1 = &dst.data[dst_y1 * dst_row_bytes];
        uint8_t* row2 = &dst.data[dst_y2 * dst_row_bytes];

        for (int x = 0; x < src.width; ++x) {
            size_t src_idx = (static_cast<size_t>(y) * src.width + x) * 3;
            uint8_t b = src.data[src_idx];
            uint8_t g = src.data[src_idx + 1];
            uint8_t r = src.data[src_idx + 2];
            // усреднение
            uint8_t gray = static_cast<uint8_t>((static_cast<int>(r) + g + b) / 3);

            int dst_x1 = (x * 2) * 3;
            int dst_x2 = (x * 2 + 1) * 3;

            // Пиксель (2x, 2y)
            row1[dst_x1]     = gray;
            row1[dst_x1 + 1] = gray;
            row1[dst_x1 + 2] = gray;

            // Пиксель (2x + 1, 2y)
            row1[dst_x2]     = gray;
            row1[dst_x2 + 1] = gray;
            row1[dst_x2 + 2] = gray;

            // Пиксель (2x, 2y + 1)
            row2[dst_x1]     = gray;
            row2[dst_x1 + 1] = gray;
            row2[dst_x1 + 2] = gray;

            // Пиксель (2x + 1, 2y + 1)
            row2[dst_x2]     = gray;
            row2[dst_x2 + 1] = gray;
            row2[dst_x2 + 2] = gray;
        }
    }
    return dst;
}


Image scale_up_grayscale_omp(const Image& src) {

    Image dst;
    dst.width = src.width * 2;
    dst.height = src.height * 2;
    dst.data.resize(static_cast<size_t>(dst.width) * dst.height * 3);

    size_t dst_row_bytes = dst.width * 3;

    #pragma omp parallel for collapse(2) schedule(static)
    // collapse
    //#pragma omp parallel for num_threads(4) schedule(static)
    for (int y = 0; y < src.height; ++y) {
        // int dst_y1 = y * 2;
        // int dst_y2 = dst_y1 + 1;

        // uint8_t* row1 = &dst.data[dst_y1 * dst_row_bytes];
        // uint8_t* row2 = &dst.data[dst_y2 * dst_row_bytes];

        // #pragma omp parallel for num_threads(4) schedule(static) //тест
        //#pragma omp parallel for schedule(static) //тест
        for (int x = 0; x < src.width; ++x) {
        int dst_y1 = y * 2;
        int dst_y2 = dst_y1 + 1;

        uint8_t* row1 = &dst.data[dst_y1 * dst_row_bytes];
        uint8_t* row2 = &dst.data[dst_y2 * dst_row_bytes];

            // if (y == 0 && x == 0) {
            //     std::cout
            //     << "Размер внутренней команды: "
            //     << omp_get_num_threads()
            //     << ", активных уровней: "
            //     << omp_get_active_level()
            //     << '\n';
            // }    // тест

            size_t src_idx = (static_cast<size_t>(y) * src.width + x) * 3;
            uint8_t b = src.data[src_idx];
            uint8_t g = src.data[src_idx + 1];
            uint8_t r = src.data[src_idx + 2];

            uint8_t gray = static_cast<uint8_t>((static_cast<int>(r) + g + b) / 3);

            int dst_x1 = (x * 2) * 3;
            int dst_x2 = (x * 2 + 1) * 3;

            row1[dst_x1]     = gray;
            row1[dst_x1 + 1] = gray;
            row1[dst_x1 + 2] = gray;

            row1[dst_x2]     = gray;
            row1[dst_x2 + 1] = gray;
            row1[dst_x2 + 2] = gray;

            row2[dst_x1]     = gray;
            row2[dst_x1 + 1] = gray;
            row2[dst_x1 + 2] = gray;

            row2[dst_x2]     = gray;
            row2[dst_x2 + 1] = gray;
            row2[dst_x2 + 2] = gray;
        }
    }
    return dst;
}