/** @file main.cpp
 * Selección interactiva de un precondicionador y resolución de un sistema CSR.
 */
#include "entrada.hpp"
#include "salida.hpp"
#include "jacobi.hpp"
#include "fsai.hpp"
#include "sainv.hpp"
#include "aib.hpp"
#include <oneapi/tbb/global_control.h>
#include <chrono>
#include <limits>
#include <memory>
#include <thread>

using namespace std;
using namespace gcp;

namespace {

/**
 * @brief Permite usar los ajustes fijos de la sección 4.5 o introducir otros.
 * @return Opciones validadas para una sola ejecución.
 */
Opciones configurar() {
    Opciones op;
    cout << "\nSeleccione un precondicionador\n"
         << "  1. Jacobi\n  2. FSAI\n  3. SAINV\n  4. AIB\n";
    op.metodo = static_cast<Metodo>(pedirNumero<int>("Opción", 1, 4));
    constexpr double maxReal = numeric_limits<double>::max();
    if (op.metodo != Metodo::Jacobi) {
        op.tau = op.metodo == Metodo::SAINV ? 0.2 : 0.1;
        cout << "\nHiperparámetros\n  1. Valores ajustados del artículo (sección 4.5)\n"
             << "  2. Valores personalizados\n";
        if (pedirNumero<int>("Opción", 1, 2) == 2) {
            if (op.metodo == Metodo::FSAI)
                op.q = pedirNumero<int>("Nivel q (entero positivo)", 1, INT_MAX);
            else
                op.tau = pedirNumero<double>("Tau (no negativo)", 0, maxReal);
            if (op.metodo == Metodo::AIB)
                op.l = pedirNumero<int>("Máximo l (entero no negativo)", 0, INT_MAX);
        }
        if (op.metodo == Metodo::FSAI) cout << "q = " << op.q << '\n';
        else cout << "Tau = " << op.tau << '\n';
        if (op.metodo == Metodo::AIB) cout << "l = " << op.l << '\n';
    }
    op.tolerancia = pedirNumero<double>("Tolerancia", numeric_limits<double>::min(),
                                         maxReal, op.tolerancia);
    op.maxIter = pedirNumero<int>("Máximo de iteraciones", 0, INT_MAX, op.maxIter);
    const int disponibles = max(1u, thread::hardware_concurrency());
    op.hilos = pedirNumero<int>("Número de hilos", 1, INT_MAX, disponibles);
    return op;
}

/**
 * @brief Instancia únicamente el método elegido, sin construir los demás.
 * @return Precondicionador que conserva una referencia a A.
 */
unique_ptr<precond> seleccionar(const Matriz& A, const Opciones& op) {
    switch (op.metodo) {
        case Metodo::Jacobi: return make_unique<jacobi>(A);
        case Metodo::FSAI: return make_unique<fsai>(A, op.q);
        case Metodo::SAINV: return make_unique<sainv>(A, op.tau);
        case Metodo::AIB: return make_unique<aib>(A, op.tau, op.l);
    }
    throw invalid_argument("Precondicionador desconocido.");
}

} // namespace

/**
 * @brief Lee, configura, resuelve y registra un único sistema.
 * @return 0 si se completó la ejecución, 1 si ocurrió un error.
 */
int main() {
    iniciarTerminal();
    try {
        cout << "Gradiente conjugado precondicionado\n";
        string archivo = pedirRuta("Archivo de entrada CSR: ");
        auto [A, b] = leerSistema(archivo);
        cout << "Dimensión: " << A.getTam() << "\nnnz(A): " << A.nnz() << '\n';
        Opciones op = configurar();
        using Control = oneapi::tbb::global_control;
        Control limite(Control::max_allowed_parallelism, op.hilos);
        auto M = seleccionar(A, op);

        using Reloj = chrono::steady_clock;
        using Segundos = chrono::duration<double>;
        cout << "\nConstruyendo el precondicionador...\n" << flush;
        auto inicio = Reloj::now();
        M->construir();
        double construccion = Segundos(Reloj::now() - inicio).count();

        cout << "Resolviendo el sistema...\n" << flush;
        inicio = Reloj::now();
        auto sol = gradiente(A, b, *M, op.tolerancia, op.maxIter);
        double resolucion = Segundos(Reloj::now() - inicio).count();

        double estimado = sol.residuo;
        sol.residuo = verificarResiduo(A, b, sol.x);
        if (estimado <= op.tolerancia && sol.residuo > op.tolerancia)
            cout << "El residuo de la recurrencia (" << estimado << ") alcanzó la tolerancia, "
                    "pero el de b - Ax la supera. Se conserva la última aproximación.\n";
        informar(archivo, A, op, {M->nnz(), construccion, resolucion}, sol);
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
