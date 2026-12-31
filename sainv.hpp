/** @file sainv.hpp
 * Inversa aproximada estabilizada mediante ortogonalización incompleta (algoritmo 7).
 */
#pragma once
#include "precond.hpp"
#include <algorithm>
#include <iterator>

namespace gcp {
using std::vector;

/** @brief Inversa aproximada estabilizada mediante ortogonalización incompleta (algoritmo 7). */
class sainv final : public factorizado {
    double tau;

    /**
     * @brief Calcula A z_i a partir del soporte de z_i aprovechando la simetría de A.
     * Las marcas identifican los índices activos en la columna actual.
     */
    void Ax_disp(const vector<int>& idX, const vector<double>& valX, vector<double>& res,
            vector<int>& idRes, vector<int>& marca, int actual) const {
        const vector<double>& valA = A.getVal();
        const vector<int>& idColA = A.getIdCol();
        const vector<int>& iniFilA = A.getIniFil();

        idRes.clear();

        for (std::size_t i = 0; i < idX.size(); ++i) {
            int fila = idX[i];
            double valor = valX[i];

            for (int j = iniFilA[fila]; j < iniFilA[fila + 1]; ++j) {
                int pos = idColA[j];

                if (marca[pos] != actual) {
                    marca[pos] = actual;
                    res[pos] = 0.0;
                    idRes.push_back(pos);
                }

                res[pos] += valor * valA[j];
            }
        }
    }

    /**
     * @brief Registra una columna en la lista de incidencia de una fila.
     */
    void agregar(vector<int>& lista, int columna) const {
        if (std::find(lista.begin(), lista.end(), columna) == lista.end()) {
            lista.push_back(columna);
        }
    }

    /**
     * @brief Retira una columna de la lista al descartar su coeficiente.
     */
    void quitar(vector<int>& lista, int columna) const {
        auto it = std::find(lista.begin(), lista.end(), columna);

        if (it != lista.end()) {
            lista.erase(it);
        }
    }

    /**
     * @brief Fusiona dos columnas ordenadas para calcular z_j - alfa z_i.
     * Preserva la diagonal, descarta magnitudes menores que tau y actualiza
     * las listas de incidencia usadas para localizar las siguientes columnas.
     */
    void actualizar(vector<int>& idJ, vector<double>& valJ, const vector<int>& idI,
            const vector<double>& valI, double alpha, int diagonal, vector<vector<int>>& porIndice,
            vector<int>& nuevoId, vector<double>& nuevoVal) const {
        nuevoId.clear();
        nuevoVal.clear();

        nuevoId.reserve(idJ.size() + idI.size());
        nuevoVal.reserve(valJ.size() + valI.size());

        std::size_t a = 0;
        std::size_t b = 0;

        while (a < idJ.size() || b < idI.size()) {
            int id;
            double valor;
            bool estaba;

            if (b == idI.size() || (a < idJ.size() && idJ[a] < idI[b])) {
                id = idJ[a];
                valor = valJ[a];
                estaba = true;
                ++a;
            } else if (a == idJ.size() || idI[b] < idJ[a]) {
                id = idI[b];
                valor = -alpha * valI[b];
                estaba = false;
                ++b;
            } else {
                id = idJ[a];
                valor = valJ[a] - alpha * valI[b];
                estaba = true;
                ++a;
                ++b;
            }

            if (id == diagonal || std::abs(valor) >= tau) {
                nuevoId.push_back(id);
                nuevoVal.push_back(valor);

                if (!estaba) {
                    agregar(porIndice[id], diagonal);
                }
            } else {
                if (estaba) {
                    quitar(porIndice[id], diagonal);
                }
            }
        }

        idJ.swap(nuevoId);
        valJ.swap(nuevoVal);
    }

public:
    /**
     * @brief Configura el descarte de SAINV.
     * @param matriz Matriz del sistema.
     * @param tolerancia Umbral absoluto tau.
     */
    sainv(const Matriz& matriz, double tolerancia) : factorizado(matriz) {
        tau = tolerancia;
    }

    /**
     * @brief Ortogonaliza las columnas de Z con el producto interno inducido por A.
     * Cada pivote d_i = z_i^T A z_i se calcula después del descarte anterior.
     */
    void construir() override {
        int n = A.getTam();

        vector<vector<int>> idTemp(n);
        vector<vector<double>> valTemp(n);
        vector<vector<int>> porIndice(n);

        vector<double> v(n);
        vector<int> idV;
        vector<int> marcaV(n, -1);

        vector<double> p(n);
        vector<int> candidatos;
        vector<int> marcaP(n, -1);

        vector<int> nuevoId;
        vector<double> nuevoVal;

        Dinv.resize(n);

        for (int i = 0; i < n; ++i) {
            idTemp[i].push_back(i);
            valTemp[i].push_back(1.0);
            porIndice[i].push_back(i);
        }

        for (int i = 0; i < n; ++i) {
            Ax_disp(idTemp[i], valTemp[i], v, idV, marcaV, i);

            double d = 0.0;

            for (std::size_t k = 0; k < idTemp[i].size(); ++k) {
                int pos = idTemp[i][k];

                if (marcaV[pos] == i) {
                    d += valTemp[i][k] * v[pos];
                }
            }

            Dinv[i] = positivo(1.0 / positivo(d, "El pivote de SAINV"), "El inverso de SAINV");

            candidatos.clear();

            for (std::size_t k = 0; k < idV.size(); ++k) {
                int pos = idV[k];

                if (v[pos] == 0.0) {
                    continue;
                }

                for (std::size_t h = 0; h < porIndice[pos].size(); ++h) {
                    int j = porIndice[pos][h];

                    if (j <= i) {
                        continue;
                    }

                    auto it = std::lower_bound(idTemp[j].begin(), idTemp[j].end(), pos);
                    int indice = it - idTemp[j].begin();

                    if (marcaP[j] != i) {
                        marcaP[j] = i;
                        p[j] = 0.0;
                        candidatos.push_back(j);
                    }

                    p[j] += valTemp[j][indice] * v[pos];
                }
            }

            for (std::size_t k = 0; k < candidatos.size(); ++k) {
                int j = candidatos[k];

                if (p[j] == 0.0) {
                    continue;
                }

                double alpha = p[j] * Dinv[i];

                actualizar(idTemp[j], valTemp[j], idTemp[i], valTemp[i], alpha, j, porIndice, nuevoId, nuevoVal);
            }
        }

        guardarFactor(idTemp, valTemp);
    }
};

} // namespace gcp
