/** @file salida.hpp
 * Parámetros y estadísticas de una sola resolución.
 */
#pragma once
#include "gradiente.hpp"
#include <string>

namespace gcp {

/** @brief Opciones disponibles en el orden del menú de GCP. */
enum class Metodo { Jacobi = 1, FSAI, SAINV, AIB };

/** @brief Parámetros de la ejecución. Solo se registran los aplicables al método. */
struct Opciones {
    Metodo metodo = Metodo::Jacobi;
    double tau = 0;            /**< Umbral de descarte de SAINV o AIB. */
    int q = 1;                 /**< Nivel del patrón estático de FSAI. */
    int l = 40;                /**< Límite de entradas por borde en AIB. */
    double tolerancia = 1e-10;
    int maxIter = 1000000;
    int hilos = 1;             /**< Paralelismo máximo permitido para oneTBB. */
};

/** @brief Costos de construcción y resolución, sin lectura, verificación ni escritura. */
struct Costos {
    int nnzFactor;
    double construccion;       /**< Segundos empleados en construir M. */
    double resolucion;         /**< Segundos empleados por el algoritmo 3. */
};

/**
 * @brief Guarda x, anexa una fila al CSV y presenta las estadísticas.
 * @param archivo Ruta del sistema tal como se introdujo en la terminal.
 * @param A Matriz utilizada en la ejecución.
 * @param op Opciones elegidas en el menú.
 * @param costos Tiempos medidos y tamaño del factor.
 * @param sol Última aproximación con el residuo verificado.
 */
void informar(const std::string& archivo, const Matriz& A, const Opciones& op,
              const Costos& costos, const Aproximacion& sol);

} // namespace gcp
