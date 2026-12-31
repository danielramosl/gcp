/** @file salida.cpp
 * Escritura del vector actual y del historial de resoluciones.
 */
#include "salida.hpp"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>

namespace gcp {
using namespace std;

namespace {

/** @brief Protege comas y comillas de la ruta según las reglas del formato CSV. */
string campoCSV(const string& texto) {
    if (texto.find_first_of(",\"\r\n") == string::npos) return texto;
    string campo = "\"";
    for (char c : texto) {
        if (c == '"') campo += '"';
        campo += c;
    }
    return campo + '"';
}

/** @brief Sustituye la aproximación anterior conservando la precisión de cada double. */
void guardarVector(const vector<double>& x) {
    ofstream salida("solucion.txt");
    salida << setprecision(numeric_limits<double>::max_digits10);
    for (double valor : x) salida << valor << '\n';
    salida.close();
    if (!salida) throw runtime_error("No se pudo guardar solucion.txt.");
}

} // namespace

/**
 * @brief Anexa el historial sin repetir la cabecera ni rellenar parámetros ajenos.
 * @note Una ejecución sin convergencia conserva tanto x como su registro.
 */
void informar(const string& archivo, const Matriz& A, const Opciones& op,
              const Costos& costos, const Aproximacion& sol) {
    constexpr const char* nombres[] = {"", "Jacobi", "FSAI", "SAINV", "AIB"};
    const auto nombre = nombres[static_cast<int>(op.metodo)];
    const double total = costos.construccion + costos.resolucion;
    const bool convergio = sol.residuo <= op.tolerancia;

    ofstream csv("resultados.csv", ios::app);
    if (!csv) throw runtime_error("No se pudo abrir resultados.csv para añadir la ejecución.");
    guardarVector(sol.x);
    if (filesystem::file_size("resultados.csv") == 0)
        csv << "archivo,n,nnzA,metodo,tau,q,l,tolerancia,maxIter,hilos,nnzFactor,"
               "construccion,resolucion,total,iteraciones,residuo,convergio\n";

    csv << setprecision(15) << campoCSV(archivo) << ',' << A.getTam() << ',' << A.nnz()
        << ',' << nombre << ',';
    if (op.metodo == Metodo::SAINV || op.metodo == Metodo::AIB) csv << op.tau;
    csv << ',';
    if (op.metodo == Metodo::FSAI) csv << op.q;
    csv << ',';
    if (op.metodo == Metodo::AIB) csv << op.l;
    csv << ',' << op.tolerancia << ',' << op.maxIter << ',' << op.hilos
        << ',' << costos.nnzFactor << ',' << costos.construccion << ',' << costos.resolucion
        << ',' << total << ',' << sol.iteraciones << ',' << sol.residuo << ','
        << (convergio ? "Sí" : "No") << '\n';
    csv.close();
    if (!csv) throw runtime_error("Se guardó solucion.txt, pero falló la escritura de resultados.csv.");

    cout << "\nResultados de " << nombre << "\n"
         << "Dimensión:             " << A.getTam() << "\n"
         << "nnz(A):                " << A.nnz() << "\n"
         << "nnz(F):                " << costos.nnzFactor << "\n"
         << "Convergencia:          " << (convergio ? "Sí" : "No") << "\n"
         << "Iteraciones:           " << sol.iteraciones << "\n"
         << "Residuo verificado:    " << scientific << setprecision(8) << sol.residuo << "\n"
         << "Construcción (s):      " << fixed << setprecision(9) << costos.construccion << "\n"
         << "Resolución (s):        " << costos.resolucion << "\n"
         << "Total (s):             " << total << "\n";
    if (!convergio) {
        if (sol.iteraciones == op.maxIter) cout << "Se alcanzó el límite de iteraciones.\n";
        cout << "La última aproximación no satisface la tolerancia solicitada.\n";
    }
    cout << (convergio ? "Solución" : "Última aproximación") << " guardada en solucion.txt\n"
         << "Ejecución añadida a resultados.csv\n";
}

} // namespace gcp
