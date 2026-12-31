/** @file aib.hpp
 * Inversa aproximada por ampliaciones sucesivas de la matriz (algoritmo 8).
 */
#pragma once
#include "precond.hpp"
#include <algorithm>
#include <iterator>

namespace gcp {
using std::vector;

/** @brief Inversa aproximada por ampliaciones sucesivas de la matriz (algoritmo 8). */
class aib final : public factorizado {
    double tau;
    int l;

    /**
     * @brief Extrae el borde v y el elemento diagonal alfa de la fila k.
     */
    void extraer_borde(int k, vector<double>& v, vector<int>& idV, double& alpha) const {
        const vector<double>& val = A.getVal();
        const vector<int>& idCol = A.getIdCol();
        const vector<int>& iniFil = A.getIniFil();

        idV.clear();
        alpha = 0.0;

        for (int j = iniFil[k]; j < iniFil[k + 1]; ++j) {
            int columna = idCol[j];

            if (columna < k) {
                v[columna] = val[j];
                idV.push_back(columna);
            } else if (columna == k) {
                alpha = val[j];
            }
        }
    }

    /**
     * @brief Calcula s = D^{-1} Z^T v usando las filas activas de Z.
     */
    void calcular_s(const vector<int>& idV, const vector<double>& v,
            const vector<vector<int>>& idPorFil, const vector<vector<double>>& valPorFil,
            vector<double>& s, vector<int>& idS, vector<int>& marcaS, int actual) const {
        idS.clear();

        for (std::size_t i = 0; i < idV.size(); ++i) {
            int fila = idV[i];
            double valorV = v[fila];

            if (valorV == 0.0) {
                continue;
            }

            for (std::size_t j = 0; j < idPorFil[fila].size(); ++j) {
                int columna = idPorFil[fila][j];

                if (marcaS[columna] != actual) {
                    marcaS[columna] = actual;
                    s[columna] = 0.0;
                    idS.push_back(columna);
                }

                s[columna] += valPorFil[fila][j] * valorV;
            }
        }

        for (std::size_t i = 0; i < idS.size(); ++i) {
            int pos = idS[i];
            s[pos] *= Dinv[pos];
        }
    }

    /**
     * @brief Calcula la parte superior g = -Z s de la nueva columna.
     */
    void calcular_g(const vector<int>& idS, const vector<double>& s,
            const vector<vector<int>>& idPorCol, const vector<vector<double>>& valPorCol,
            vector<double>& g, vector<int>& idG, vector<int>& marcaG, int actual) const {
        idG.clear();

        for (std::size_t i = 0; i < idS.size(); ++i) {
            int columna = idS[i];
            double valorS = s[columna];

            if (valorS == 0.0) {
                continue;
            }

            for (std::size_t j = 0; j < idPorCol[columna].size(); ++j) {
                int fila = idPorCol[columna][j];

                if (marcaG[fila] != actual) {
                    marcaG[fila] = actual;
                    g[fila] = 0.0;
                    idG.push_back(fila);
                }

                g[fila] -= valPorCol[columna][j] * valorS;
            }
        }
    }

    /**
     * @brief Descarta coeficientes pequeños de g y retiene a lo sumo l por magnitud.
     */
    void truncar(vector<int>& idG, const vector<double>& g, vector<int>& marcaG) const {
        int nuevos = 0;

        for (std::size_t i = 0; i < idG.size(); ++i) {
            int pos = idG[i];

            if (g[pos] != 0.0 && std::abs(g[pos]) >= tau) {
                idG[nuevos] = pos;
                ++nuevos;
            } else {
                marcaG[pos] = -1;
            }
        }

        idG.resize(nuevos);

        if (std::ssize(idG) > l) {
            std::nth_element(idG.begin(), idG.begin() + l, idG.end(), [&g](int a, int b) {
                return std::abs(g[a]) > std::abs(g[b]);
            });

            for (std::size_t i = l; i < idG.size(); ++i) {
                marcaG[idG[i]] = -1;
            }

            idG.resize(l);
        }

        std::sort(idG.begin(), idG.end());
    }

    /**
     * @brief Calcula el pivote después de truncar el borde.
     * @return alfa + 2 v^T g + g^T A_k g para la submatriz principal A_k.
     */
    double calcular_delta(double alpha, const vector<int>& idV, const vector<double>& v,
            const vector<int>& idG, const vector<double>& g, const vector<int>& marcaG,
            int actual) const {
        const vector<double>& valA = A.getVal();
        const vector<int>& idColA = A.getIdCol();
        const vector<int>& iniFilA = A.getIniFil();

        double vg = 0.0;

        for (std::size_t i = 0; i < idV.size(); ++i) {
            int pos = idV[i];

            if (marcaG[pos] == actual) {
                vg += v[pos] * g[pos];
            }
        }

        double gAg = 0.0;

        for (std::size_t i = 0; i < idG.size(); ++i) {
            int fila = idG[i];
            double gi = g[fila];

            for (int j = iniFilA[fila]; j < iniFilA[fila + 1]; ++j) {
                int columna = idColA[j];

                if (marcaG[columna] == actual) {
                    gAg += gi * valA[j] * g[columna];
                }
            }
        }

        return alpha + gAg + 2.0 * vg;
    }

public:
    /**
     * @brief Configura el descarte por magnitud y por cantidad.
     * @param matriz Matriz del sistema.
     * @param tolerancia Umbral absoluto tau.
     * @param maxElementos Máximo l de entradas fuera de la diagonal por columna.
     */
    aib(const Matriz& matriz, double tolerancia, int maxElementos) : factorizado(matriz) {
        tau = std::abs(tolerancia);
        l = std::max(0, maxElementos);
    }

    /**
     * @brief Amplía el factor de cada submatriz principal añadiendo la columna (g,1).
     */
    void construir() override {
        int n = A.getTam();

        vector<vector<int>> idPorCol(n);
        vector<vector<double>> valPorCol(n);

        vector<vector<int>> idPorFil(n);
        vector<vector<double>> valPorFil(n);

        vector<double> v(n);
        vector<int> idV;

        vector<double> s(n);
        vector<int> idS;
        vector<int> marcaS(n, -1);

        vector<double> g(n);
        vector<int> idG;
        vector<int> marcaG(n, -1);

        Dinv.resize(n);

        // La primera fila comienza en la diagonal en el CSR validado.
        Dinv[0] = positivo(1.0 / A.getVal().front(), "El inverso diagonal de AIB");

        idPorCol[0].push_back(0);
        valPorCol[0].push_back(1.0);

        idPorFil[0].push_back(0);
        valPorFil[0].push_back(1.0);

        for (int k = 1; k < n; ++k) {
            double alpha;
            extraer_borde(k, v, idV, alpha);

            calcular_s(idV, v, idPorFil, valPorFil, s, idS, marcaS, k);

            calcular_g(idS, s, idPorCol, valPorCol, g, idG, marcaG, k);

            truncar(idG, g, marcaG);

            double delta = calcular_delta(alpha, idV, v, idG, g, marcaG, k);

            Dinv[k] = positivo(1.0 / positivo(delta, "El pivote de AIB"), "El inverso de AIB");

            for (std::size_t i = 0; i < idG.size(); ++i) {
                int fila = idG[i];
                double valor = g[fila];

                idPorCol[k].push_back(fila);
                valPorCol[k].push_back(valor);

                idPorFil[fila].push_back(k);
                valPorFil[fila].push_back(valor);
            }

            idPorCol[k].push_back(k);
            valPorCol[k].push_back(1.0);

            idPorFil[k].push_back(k);
            valPorFil[k].push_back(1.0);
        }

        guardarFactor(idPorCol, valPorCol);
    }
};

} // namespace gcp
