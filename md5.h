#pragma once

#include <string>

// Вычисляет MD5-хэш от входной строки 
// Возвращает его в виде 32 hex-символов в нижнем регистре
std::string md5(const std::string& input);