#include <iostream>
#include <thread>
#include <chrono>
#include <vector>
#include <emmintrin.h>
#include "matrix.h"

// без sse
void handler_vector (std::vector<double>& numbers, size_t start, size_t end )
{
    for(size_t i = start; i < end ; i++)
    {
        numbers[i] = numbers[i]* 2.0 + 1.0 ;
    }
}
// c sse
void handler_vector_sse(std::vector<double>& numbers, size_t start, size_t end)
{
    __m128d one = _mm_set1_pd(1.0);
    __m128d two = _mm_set1_pd(2.0);

    size_t i = start;

    for(; i+2 <= end; i += 2)
    {
        __m128d x = _mm_loadu_pd(&numbers[i]);
        __m128d y = _mm_mul_pd(x, two);
        y = _mm_add_pd(y,one);
        _mm_storeu_pd(&numbers[i],y);
    }
    for(; i < end ; i++)
    {
        numbers[i] = numbers[i]* 2.0 + 1.0 ;
    }
}


template <typename Fn>
long long Handler(Fn fn, std::vector<double>& numbers_, unsigned int threads)
{
    size_t piece = numbers_.size() / threads;

    std::vector<std::thread> pool;
    pool.reserve(threads); //??

    
    auto start = std::chrono::high_resolution_clock::now();
    for(unsigned int i = 0 ; i < threads; i++)
    {
        size_t start_piece = i * piece;
        size_t end_piece = (i == threads - 1) ? numbers_.size() : start_piece + piece;
        pool.emplace_back(fn,std::ref(numbers_),start_piece,end_piece);
    }
    for (auto& i : pool) i.join();

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    return duration.count();
}


int main(){
    std::setlocale(LC_ALL, ".UTF8"); 

    
    const size_t N = 10'000'000;
    std::vector<double> numbers(N);
    for (size_t i = 0; i < N; ++i) {
        numbers[i] = static_cast<double>(i % 1000) + 1.0;
    }

    std::vector<double> numbers_for_see = numbers;
    std::vector<double> numbers_without_see = numbers;
    // 16 ядер
    unsigned int threads = std::thread::hardware_concurrency();
    
    //std::cout<<"Без sse: " << Handler(handler_vector, numbers_without_see, threads) << " мкс"<<std::endl;
    //std::cout<<"Вместе с sse: " << Handler(handler_vector_sse, numbers_for_see, threads) << " мкс"<<std::endl;
    
    Matrix_mult();
}
