/** @file matriz.cpp
 * Producto matriz-vector paralelo de la sección 3.3.
 */
#include "matriz.hpp"
#include <oneapi/tbb/parallel_for.h>

namespace gcp {

/** @brief Calcula cada componente de Ax en una fila independiente del CSR. */
void Matriz::Ax(const std::vector<double>& x, std::vector<double>& res) const {
    oneapi::tbb::parallel_for(0, getTam(), [&](int i) {
        double suma = 0;
        for (int k = inicio[i]; k < inicio[i + 1]; ++k)
            suma += valores[k] * x[columnas[k]];
        res[i] = suma;
    });
}

} // namespace gcp
