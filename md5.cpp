#include "md5.h"
#include <vector>
#include <cstdint>
#include <sstream>
#include <iomanip>
#include <cstring>

namespace {
    // Циклический сдвиг влево на n бит
    inline uint32_t left_rotate(uint32_t x, uint32_t c) {
        return (x << c) | (x >> (32 - c));
    }

    // Таблица сдвигов для каждого из 64 раундов
    const uint32_t S[64] = {
        7, 12, 17, 22,  7, 12, 17, 22,  7, 12, 17, 22,  7, 12, 17, 22,
        5,  9, 14, 20,  5,  9, 14, 20,  5,  9, 14, 20,  5,  9, 14, 20,
        4, 11, 16, 23,  4, 11, 16, 23,  4, 11, 16, 23,  4, 11, 16, 23,
        6, 10, 15, 21,  6, 10, 15, 21,  6, 10, 15, 21,  6, 10, 15, 21
    };

    // Константы K (целая часть от 2^32 * abs(sin(i + 1)))
    const uint32_t K[64] = {
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee,
        0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
        0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be,
        0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
        0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa,
        0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
        0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
        0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
        0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
        0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05,
        0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
        0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039,
        0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
        0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391
    };
}

std::string md5(const std::string& input) {
    // 1. Инициализация регистров магическими константами
    uint32_t a0 = 0x67452301;
    uint32_t b0 = 0xefcdab89;
    uint32_t c0 = 0x98badcfe;
    uint32_t d0 = 0x10325476;

    // 2. Подготовка сообщения: дополнение до кратности 64 байтам
    uint64_t original_length_bits = input.size() * 8;

    std::vector<uint8_t> message(input.begin(), input.end());
    message.push_back(0x80); // Добавляем бит 1

    while ((message.size() % 64) != 56) {
        message.push_back(0x00);
    }

    // Дописываем исходную длину (8 байт в формате little-endian)
    for (int i = 0; i < 8; ++i) {
        message.push_back(static_cast<uint8_t>((original_length_bits >> (i * 8)) & 0xFF));
    }

    // 3. Обработка блоков по 64 байта
    for (size_t chunk_idx = 0; chunk_idx < message.size(); chunk_idx += 64) {
        uint32_t M[16];
        for (int i = 0; i < 16; ++i) {
            M[i] = static_cast<uint32_t>(message[chunk_idx + i * 4]) |
                  (static_cast<uint32_t>(message[chunk_idx + i * 4 + 1]) << 8) |
                  (static_cast<uint32_t>(message[chunk_idx + i * 4 + 2]) << 16) |
                  (static_cast<uint32_t>(message[chunk_idx + i * 4 + 3]) << 24);
        }

        uint32_t A = a0;
        uint32_t B = b0;
        uint32_t C = c0;
        uint32_t D = d0;

        for (uint32_t i = 0; i < 64; ++i) {
            uint32_t F, g;
            if (i < 16) {
                F = (B & C) | ((~B) & D);
                g = i;
            } else if (i < 32) {
                F = (D & B) | ((~D) & C);
                g = (5 * i + 1) % 16;
            } else if (i < 48) {
                F = B ^ C ^ D;
                g = (3 * i + 5) % 16;
            } else {
                F = C ^ (B | (~D));
                g = (7 * i) % 16;
            }

            uint32_t temp = D;
            D = C;
            C = B;
            B = B + left_rotate(A + F + K[i] + M[g], S[i]);
            A = temp;
        }

        a0 += A;
        b0 += B;
        c0 += C;
        d0 += D;
    }

    // 4. Формирование 32-значной шестнадцатеричной строки
    uint8_t digest[16];
    for (int i = 0; i < 4; ++i) {
        digest[i]      = (a0 >> (i * 8)) & 0xFF;
        digest[i + 4]  = (b0 >> (i * 8)) & 0xFF;
        digest[i + 8]  = (c0 >> (i * 8)) & 0xFF;
        digest[i + 12] = (d0 >> (i * 8)) & 0xFF;
    }

    std::ostringstream oss;
    for (int i = 0; i < 16; ++i) {
        oss << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(digest[i]);
    }

    return oss.str();
}