#pragma once
#include <vector>
#include <cstdint>
#include <string>

#pragma pack(push,1)

struct BMPheader
{
    uint16_t type{0x4D42};      // Сигнатура 'BM' (0x4D42)
    uint32_t size{0};           // Размер файла в байтах
    uint16_t reserved1{0};
    uint16_t reserved2{0};
    uint32_t offset{54};        // Смещение до данных пикселей
};

struct BMPInfoHeader {
    uint32_t size{40};          // Размер этой структуры
    int32_t  width{0};          // Ширина изображения
    int32_t  height{0};         // Высота изображения
    uint16_t planes{1};         // Число цветовых плоскостей
    uint16_t bit_count{24};     // 24 бит на пиксель (BGR)
    uint32_t compression{0};    // 0 = без сжатия (BI_RGB)
    uint32_t size_image{0};     // Размер массива пикселей (можно 0 для BI_RGB)
    int32_t  x_pels_per_meter{0};
    int32_t  y_pels_per_meter{0};
    uint32_t clr_used{0};
    uint32_t clr_important{0};
};
#pragma pack(pop)

struct Image
{
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data;

};

//функции
Image load_bmp(const std::string& filename);
bool save_bmp(const std::string& filename, const Image& img);

// Однопоточная версия
Image scale_up_grayscale_seq(const Image& src);
// Многопоточная версия с OpenMP
Image scale_up_grayscale_omp(const Image& src );