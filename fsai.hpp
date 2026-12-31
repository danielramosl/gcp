/** @file fsai.hpp
 * FSAI con patrón estático de nivel q (algoritmos 5 y 6).
 */
#pragma once
#include "precond.hpp"
#include <algorithm>
#include <iterator>

namespace gcp {
using std::vector;

/** @brief FSAI con patrón estático de nivel q (algoritmos 5 y 6). */
class fsai final : public precond {
    Matriz G;
    Matriz Gt;
    mutable vector<double> y;
    int q;

    /**
     * @brief Expande q veces las vecindades del patrón triangular inferior.
     * @return Índices ordenados S_i de cada subproblema local.
     */
    vector<vector<int>> patron_estatico() const {
        int n = A.getTam();
        const vector<int>& idCol = A.getIdCol();
        const vector<int>& iniFil = A.getIniFil();
        vector<vector<int>> patron(n);
        for (int i = 0; i < n; ++i) {
            patron[i].push_back(i);
        }
        vector<int> marca(n, -1);
        int actual = 0;
        for (int nivel = 0; nivel < q; ++nivel) {
            vector<vector<int>> nuevoPatron(n);
            for (int i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < patron[i].size(); ++j) {
                    int fila = patron[i][j];
                    for (int k = iniFil[fila]; k < iniFil[fila + 1]; ++k) {
                        int columna = idCol[k];
                        if (columna <= i && marca[columna] != actual) {
                            marca[columna] = actual;
                            nuevoPatron[i].push_back(columna);
                        }
                    }
                }
                if (++actual == INT_MAX) {
                    std::fill(marca.begin(), marca.end(), -1);
                    actual = 0;
                }
            }
            // La diagonal positiva garantiza que los patrones son crecientes.
            bool estable = true;
            for (int i = 0; i < n; ++i)
                estable &= patron[i].size() == nuevoPatron[i].size();
            patron.swap(nuevoPatron);
            if (estable) break;
        }
        for (int i = 0; i < n; ++i) {
            std::sort(patron[i].begin(), patron[i].end());
        }
        return patron;
    }

    /**
     * @brief Extrae A[S_i,S_i] mediante marcas para evitar limpiar n posiciones por fila.
     */
    void extraer_submatriz(const vector<int>& indices, vector<vector<double>>& sub,
            vector<int>& posicion, vector<int>& marca, int actual) const {
        const vector<double>& val = A.getVal();
        const vector<int>& idCol = A.getIdCol();
        const vector<int>& iniFil = A.getIniFil();
        int m = indices.size();
        sub.assign(m, vector<double>(m, 0.0));
        for (int j = 0; j < m; ++j) {
            int indice = indices[j];
            marca[indice] = actual;
            posicion[indice] = j;
        }
        for (int i = 0; i < m; ++i) {
            int fila = indices[i];
            for (int j = iniFil[fila]; j < iniFil[fila + 1]; ++j) {
                int columna = idCol[j];
                if (marca[columna] == actual) {
                    int colLocal = posicion[columna];
                    sub[i][colLocal] = val[j];
                }
            }
        }
    }

    /**
     * @brief Factoriza la submatriz por Cholesky y resuelve A[S_i,S_i] g = e_m.
     * @param[in,out] sub Almacena el factor triangular al terminar.
     * @param[out] g Fila local antes de la normalización.
     */
    void resolver_local(vector<vector<double>>& sub, vector<double>& g) const {
        int m = sub.size();
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j <= i; ++j) {
                double suma = sub[i][j];
                for (int k = 0; k < j; ++k) {
                    suma -= sub[i][k] * sub[j][k];
                }
                if (i == j) {
                    sub[i][j] = std::sqrt(positivo(suma, "El pivote de Cholesky de FSAI"));
                } else {
                    sub[i][j] = suma / sub[j][j];
                }
            }
        }
        g.resize(m);
        for (int i = 0; i < m; ++i) {
            double suma = (i == m - 1) ? 1.0 : 0.0;
            for (int j = 0; j < i; ++j) {
                suma -= sub[i][j] * g[j];
            }
            g[i] = suma / sub[i][i];
        }
        for (int i = m - 1; i >= 0; --i) {
            double suma = g[i];
            for (int j = i + 1; j < m; ++j) {
                suma -= sub[j][i] * g[j];
            }
            g[i] = suma / sub[i][i];
        }
    }

public:
    /**
     * @brief Configura el patrón de dispersión.
     * @param matriz Matriz del sistema.
     * @param nivel Número q de expansiones del patrón.
     */
    fsai(const Matriz& matriz, int nivel) : precond(matriz) {
        q = nivel;
    }

    /**
     * @brief Normaliza cada fila local para que la diagonal de G A G^T sea unitaria.
     */
    void construir() override {
        int n = A.getTam();
        vector<vector<int>> patron = patron_estatico();
        int nnzG = 0;
        for (int i = 0; i < n; ++i) {
            nnzG = indiceCSR(nnzG + patron[i].size());
        }
        vector<double> valG;
        vector<int> idColG;
        vector<int> iniFilG(n + 1);
        valG.reserve(nnzG);
        idColG.reserve(nnzG);
        vector<int> posicion(n);
        vector<int> marca(n, -1);
        vector<vector<double>> sub;
        vector<double> g;
        iniFilG[0] = 0;
        for (int i = 0; i < n; ++i) {
            extraer_submatriz(patron[i], sub, posicion, marca, i);
            resolver_local(sub, g);
            double escala = std::sqrt(positivo(g.back(), "La normalización de FSAI"));
            for (std::size_t j = 0; j < g.size(); ++j) {
                g[j] /= escala;
            }
            for (std::size_t j = 0; j < patron[i].size(); ++j) {
                idColG.push_back(patron[i][j]);
                valG.push_back(g[j]);
            }
            iniFilG[i + 1] = valG.size();
        }
        G = Matriz(std::move(valG), std::move(idColG), std::move(iniFilG));
        Gt = G.transponer();
        y.resize(n);
    }

    /**
     * @brief Evalúa z = G^T (G r), ecuación (13).
     */
    void aplicar(const vector<double>& x, vector<double>& res) const override {
        G.Ax(x, y);
        Gt.Ax(y, res);
    }

    /**
     * @brief Cuenta las entradas de G una sola vez.
     */
    int nnz() const override {
        return G.nnz();
    }
};

} // namespace gcp
