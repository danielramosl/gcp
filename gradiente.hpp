/** @file gradiente.hpp
 * Gradiente conjugado precondicionado para sistemas reales simétricos definidos positivos.
 */
#pragma once
#include "precond.hpp"
#include <algorithm>

namespace gcp {

/** @brief Última aproximación y medida del residuo del algoritmo 3. */
struct Aproximacion {
    std::vector<double> x;   /**< Aproximación a la solución de Ax = b. */
    int iteraciones;         /**< Número de actualizaciones de x. */
    double residuo;          /**< Medida de la ecuación (5), inicialmente por recurrencia. */
};

/**
 * @brief Resuelve Ax = b con x_0 = 0 mediante el algoritmo 3 del artículo.
 *
 * La recurrencia usa z_k = M r_k y rho_k = r_k^T z_k. Comprueba el
 * criterio de paro antes de formar la siguiente dirección para evitar
 * divisiones innecesarias al alcanzar la solución.
 * @param A Matriz simétrica definida positiva.
 * @param b Vector independiente de longitud n.
 * @param M Precondicionador ya construido para A.
 * @param tolerancia Umbral positivo para la medida del residuo.
 * @param maxIter Máximo de actualizaciones de x.
 * @return Última aproximación, incluso si se agotó el límite de iteraciones.
 * @throws std::runtime_error Si falla la aritmética o aparece curvatura no positiva.
 */
inline Aproximacion gradiente(const Matriz& A, const std::vector<double>& b, const precond& M,
                              double tolerancia, int maxIter) {
    const int n = A.getTam();
    Aproximacion sol{std::vector<double>(n, 0.0), 0, 0.0};
    if (std::ranges::all_of(b, [](double v) { return v == 0; })) return sol;

    const double normaB = std::sqrt(positivo(punto(b, b), "El cuadrado de la norma de b"));
    sol.residuo = 1.0;
    if (tolerancia >= 1 || maxIter == 0) return sol;

    std::vector<double> r = b, z(n), Ap(n);
    M.aplicar(r, z);
    std::vector<double> p = z;
    double rho = positivo(punto(r, z), "El producto r^T M r");

    while (sol.iteraciones < maxIter) {
        A.Ax(p, Ap);
        const double pAp = positivo(punto(p, Ap), "El producto p^T A p");
        const double alfa = positivo(rho / pAp, "El paso alfa");
        porComponente(n, [&](int i) {
            sol.x[i] += alfa * p[i];
            r[i] -= alfa * Ap[i];
        });
        ++sol.iteraciones;
        sol.residuo = std::sqrt(punto(r, r)) / normaB;
        if (!std::isfinite(sol.residuo)) throw std::runtime_error("Residuo no finito.");
        if (sol.residuo <= tolerancia || sol.iteraciones == maxIter) break;

        M.aplicar(r, z);
        const double nuevo = positivo(punto(r, z), "El producto r^T M r");
        const double beta = positivo(nuevo / rho, "El coeficiente beta");
        porComponente(n, [&](int i) { p[i] = z[i] + beta * p[i]; });
        rho = nuevo;
    }
    return sol;
}

/**
 * @brief Verifica el residuo a partir de x, fuera de la medición de tiempos.
 *
 * La recurrencia puede acumular errores de redondeo. Para el informe se
 * vuelve a calcular b - Ax y se usa la medida de la ecuación (5).
 * @return Norma relativa si b es distinto de cero y absoluta en otro caso.
 */
inline double verificarResiduo(const Matriz& A, const std::vector<double>& b,
                               const std::vector<double>& x) {
    std::vector<double> Ax(b.size());
    A.Ax(x, Ax);
    double normaR = 0, normaB = 0;
    for (int i = 0; i < A.getTam(); ++i) {
        normaR = std::hypot(normaR, b[i] - Ax[i]);
        normaB = std::hypot(normaB, b[i]);
    }
    const double medida = normaB == 0 ? normaR : normaR / normaB;
    if (!std::isfinite(medida)) throw std::runtime_error("No se pudo verificar el residuo.");
    return medida;
}

} // namespace gcp
