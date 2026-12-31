/** @file jacobi.hpp
 * Escalamiento diagonal de Jacobi.
 */
#pragma once
#include "precond.hpp"

namespace gcp {

/** @brief Aproximación diagonal M = diag(A)^{-1} del algoritmo 4. */
class jacobi final : public precond {
    std::vector<double> inversos;

public:
    using precond::precond;

    /** @brief Extrae la diagonal de la matriz CSR validada y calcula sus inversos. */
    void construir() override {
        inversos.resize(A.getTam());
        for (int i = 0; i < A.getTam(); ++i) {
            for (int k = A.getIniFil()[i]; k < A.getIniFil()[i + 1]; ++k) {
                if (A.getIdCol()[k] == i) {
                    inversos[i] = positivo(1.0 / A.getVal()[k], "El inverso diagonal de Jacobi");
                    break;
                }
            }
        }
    }

    /** @brief Calcula z_i = r_i / a_ii en paralelo. */
    void aplicar(const std::vector<double>& r, std::vector<double>& z) const override {
        porComponente(A.getTam(), [&](int i) { z[i] = inversos[i] * r[i]; });
    }

    /** @return Número de elementos de la diagonal. */
    int nnz() const override { return A.getTam(); }
};

} // namespace gcp
