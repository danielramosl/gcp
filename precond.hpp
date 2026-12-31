/** @file precond.hpp
 * Interfaz común de los precondicionadores de la sección 3.2.
 */
#pragma once
#include "matriz.hpp"
#include "vectores.hpp"
#include <cmath>
#include <string>

namespace gcp {

/**
 * @brief Verifica un pivote antes de invertirlo o calcular su raíz.
 * @throws std::runtime_error Si el pivote no es positivo y finito.
 */
inline double positivo(double valor, const char* nombre) {
    if (!(valor > 0) || !std::isfinite(valor))
        throw std::runtime_error(std::string(nombre) +
            " no es positivo y finito. Revise la definitud positiva de A y la escala de los datos.");
    return valor;
}

/**
 * @brief Acción de una aproximación M de la inversa de A.
 * @note La matriz original debe vivir durante todo el uso del precondicionador.
 */
class precond {
protected:
    const Matriz& A;
public:
    /** @param matriz Matriz simétrica definida positiva del sistema. */
    explicit precond(const Matriz& matriz) : A(matriz) {}
    /** @brief Libera el factor concreto al destruirlo mediante la interfaz común. */
    virtual ~precond() = default;
    /** @brief Construye los factores una sola vez antes de iterar. */
    virtual void construir() = 0;
    /**
     * @brief Aplica z = Mr sin formar la inversa de A.
     * @param r Residuo de entrada.
     * @param[out] z Residuo precondicionado, de la misma dimensión.
     */
    virtual void aplicar(const std::vector<double>& r, std::vector<double>& z) const = 0;
    /** @return Entradas del factor principal según la sección 4.3. */
    virtual int nnz() const = 0;
};

/**
 * @brief Representación común M = Z D^{-1} Z^T de SAINV y AIB.
 * Las columnas de Z se construyen independientemente de su posterior
 * aplicación. Se almacena también Z^T para multiplicar por filas.
 */
class factorizado : public precond {
    Matriz Z, Zt;
    mutable std::vector<double> y;

protected:
    using precond::precond;
    std::vector<double> Dinv;

    /**
     * @brief Empaqueta las columnas de Z como filas de Z^T.
     * @param indices Índices de fila de cada columna.
     * @param valores Coeficientes correspondientes.
     */
    void guardarFactor(const std::vector<std::vector<int>>& indices,
                       const std::vector<std::vector<double>>& valores) {
        std::vector<int> filas{0};
        for (const auto& columna : indices)
            filas.push_back(indiceCSR(filas.back() + columna.size()));
        std::vector<int> col;
        std::vector<double> val;
        col.reserve(filas.back());
        val.reserve(filas.back());
        for (int j = 0; j < A.getTam(); ++j) {
            col.insert(col.end(), indices[j].begin(), indices[j].end());
            val.insert(val.end(), valores[j].begin(), valores[j].end());
        }
        Zt = Matriz(std::move(val), std::move(col), std::move(filas));
        Z = Zt.transponer();
        y.resize(A.getTam());
    }

public:
    /** @brief Aplica sucesivamente Z^T, D^{-1} y Z al residuo. */
    void aplicar(const std::vector<double>& r, std::vector<double>& z) const override {
        Zt.Ax(r, y);
        porComponente(A.getTam(), [&](int i) { y[i] *= Dinv[i]; });
        Z.Ax(y, z);
    }

    /** @return nnz(Z), excluyendo la transpuesta y la diagonal auxiliar. */
    int nnz() const override { return Z.nnz(); }
};

} // namespace gcp
