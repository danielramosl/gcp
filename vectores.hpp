/** @file vectores.hpp
 * Operaciones vectoriales utilizadas en las recurrencias de GCP.
 */
#pragma once
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/parallel_reduce.h>
#include <functional>
#include <vector>

namespace gcp {

/**
 * @brief Distribuye una actualización por componentes entre los hilos.
 * @param n Longitud del vector.
 * @param operar Operación sobre un índice, independiente de los demás.
 */
template<class Funcion>
void porComponente(int n, Funcion operar) {
    oneapi::tbb::parallel_for(oneapi::tbb::blocked_range<int>(0, n, 8192),
        [&](const auto& bloque) {
            for (int i = bloque.begin(); i < bloque.end(); ++i) operar(i);
        });
}

/**
 * @brief Calcula a^T b mediante una reducción paralela.
 * @pre Los dos vectores tienen igual dimensión.
 * @return Suma de los productos componente a componente.
 */
inline double punto(const std::vector<double>& a, const std::vector<double>& b) {
    return oneapi::tbb::parallel_reduce(
        oneapi::tbb::blocked_range<int>(0, static_cast<int>(a.size()), 8192), 0.0,
        [&](const auto& bloque, double suma) {
            for (int i = bloque.begin(); i < bloque.end(); ++i) suma += a[i] * b[i];
            return suma;
        }, std::plus<double>{});
}

} // namespace gcp
