/** @file matriz.hpp
 * Almacenamiento por filas comprimidas (CSR) de la sección 3.1.
 */
#pragma once
#include <climits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gcp {

/**
 * @brief Matriz cuadrada dispersa con índices desde cero.
 *
 * La fila i ocupa el intervalo [inicio[i], inicio[i+1]). Las columnas se
 * almacenan en orden creciente. Una matriz de entrada contiene ambos
 * triángulos, mientras que un factor puede ser triangular.
 */
class Matriz {
    std::vector<double> valores;
    std::vector<int> columnas;
    std::vector<int> inicio{0};

public:
    /** @brief Crea un factor aún sin construir. */
    Matriz() = default;

    /**
     * @brief Toma posesión de tres arreglos CSR ya validados.
     * @param val Valores de las entradas almacenadas.
     * @param col Índice de columna correspondiente a cada valor.
     * @param filas Desplazamientos de las n filas y posición final.
     */
    Matriz(std::vector<double> val, std::vector<int> col, std::vector<int> filas)
        : valores(std::move(val)), columnas(std::move(col)), inicio(std::move(filas)) {}

    /** @return Valores almacenados en el orden de recorrido de las filas. */
    const auto& getVal() const { return valores; }
    /** @return Columnas asociadas al arreglo de valores. */
    const auto& getIdCol() const { return columnas; }
    /** @return Desplazamientos CSR, incluido el centinela final. */
    const auto& getIniFil() const { return inicio; }
    /** @return Orden de la matriz. */
    int getTam() const { return static_cast<int>(inicio.size() - 1); }
    /** @return Número de entradas almacenadas. */
    int nnz() const { return static_cast<int>(valores.size()); }

    /**
     * @brief Calcula el producto disperso Ax en paralelo por filas.
     * @param x Vector de tamaño n.
     * @param[out] res Destino distinto de x, de tamaño n.
     */
    void Ax(const std::vector<double>& x, std::vector<double>& res) const;

    /**
     * @brief Cuenta las entradas por columna y las redistribuye como filas.
     * @return Transpuesta en CSR, sin formar una matriz densa.
     */
    Matriz transponer() const {
        std::vector<int> offsets(getTam() + 1);
        for (int j : columnas) ++offsets[j + 1];
        for (int i = 0; i < getTam(); ++i) offsets[i + 1] += offsets[i];
        auto siguiente = offsets;
        std::vector<double> val(nnz());
        std::vector<int> col(nnz());
        for (int i = 0; i < getTam(); ++i) {
            for (int j = inicio[i]; j < inicio[i + 1]; ++j) {
                int k = siguiente[columnas[j]]++;
                val[k] = valores[j];
                col[k] = i;
            }
        }
        return Matriz(std::move(val), std::move(col), std::move(offsets));
    }
};

/**
 * @brief Comprueba que un desplazamiento se pueda representar en CSR.
 * @throws std::overflow_error Si el factor excede la capacidad de los índices.
 */
inline int indiceCSR(std::size_t posicion) {
    if (posicion > INT_MAX) throw std::overflow_error("Demasiadas entradas para CSR de 32 bits.");
    return static_cast<int>(posicion);
}

} // namespace gcp
