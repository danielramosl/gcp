/** @file conversor.cpp
 * Construye un sistema CSR a partir de una matriz en formato Matrix Market.
 */
#include "entrada.hpp"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <limits>

using namespace std;
using namespace gcp;

namespace {

/**
 * @brief Lee las coordenadas de un triángulo simétrico o de una matriz completa.
 *
 * Las coordenadas de Matrix Market empiezan en 1. Se suman los duplicados
 * antes de eliminar los ceros y ordenar las columnas de cada fila.
 * @param archivo Ruta de la matriz sin comprimir.
 * @return Matriz CSR con ambos triángulos y diagonal positiva.
 */
Matriz leerMatrixMarket(const string& archivo) {
    ifstream entrada(ruta(archivo));
    if (!entrada) throw runtime_error("No se pudo abrir " + archivo);
    string linea, marca, objeto, formato, tipo, simetria, extra;
    getline(entrada, linea);
    istringstream cabecera(linea);
    if (!(cabecera >> marca >> objeto >> formato >> tipo >> simetria) || cabecera >> extra ||
        marca != "%%MatrixMarket" || objeto != "matrix" || formato != "coordinate" ||
        (tipo != "real" && tipo != "integer") || (simetria != "symmetric" && simetria != "general"))
        throw runtime_error("Se esperaba Matrix Market coordinate real o integer, symmetric o general.");
    do {
        if (!getline(entrada, linea)) throw runtime_error("Faltan las dimensiones de la matriz.");
        auto p = linea.find_first_not_of(" \t\r");
        if (p != string::npos && linea[p] != '%') break;
    } while (true);
    int n, m, cantidad;
    istringstream dimensiones(linea);
    if (!(dimensiones >> n >> m >> cantidad) || dimensiones >> extra || n <= 0 ||
        n != m || n == INT_MAX || cantidad < n ||
        filesystem::file_size(ruta(archivo)) < 6ULL * cantidad)
        throw runtime_error("Se requiere una matriz cuadrada no vacía con datos suficientes.");

    vector<vector<pair<int, double>>> filas(n);
    int triangulo = 0;
    for (int k = 0; k < cantidad; ++k) {
        int i, j;
        double v;
        if (!(entrada >> i >> j >> v) || i < 1 || i > n || j < 1 || j > n || !isfinite(v))
            throw runtime_error("Coordenada inválida en la entrada " + to_string(k + 1));
        --i;
        --j;
        if (v == 0) continue;
        filas[i].emplace_back(j, v);
        if (simetria == "symmetric" && i != j) {
            int lado = i > j ? 1 : -1;
            if (triangulo && triangulo != lado)
                throw runtime_error("En symmetric se debe proporcionar un solo triángulo.");
            triangulo = lado;
            filas[j].emplace_back(i, v);
        }
    }
    if (entrada >> extra || entrada.bad()) throw runtime_error("Revise la cantidad de coordenadas.");

    vector<double> val;
    vector<int> col, inicio{0};
    size_t total = 0;
    for (const auto& fila : filas) total += fila.size();
    indiceCSR(total);
    val.reserve(total);
    col.reserve(total);
    for (auto& fila : filas) {
        stable_sort(fila.begin(), fila.end(), [](auto a, auto b) { return a.first < b.first; });
        for (size_t k = 0; k < fila.size();) {
            int j = fila[k].first;
            double suma = 0;
            do { suma += fila[k++].second; } while (k < fila.size() && fila[k].first == j);
            if (suma != 0) {
                col.push_back(j);
                val.push_back(suma);
            }
        }
        inicio.push_back(indiceCSR(val.size()));
    }
    Matriz A(move(val), move(col), move(inicio));
    validar(A);
    return A;
}

/**
 * @brief Genera b = A·1 por suma de filas o lee el vector del usuario.
 * @return Un valor finito por cada fila de A.
 */
vector<double> obtenerB(const Matriz& A) {
    cout << "\nVector independiente b\n"
         << "  1. Generar b = A * 1 (solución de prueba con todos los componentes iguales a 1)\n"
         << "  2. Leer b desde un archivo de texto\n";
    if (pedirNumero<int>("Opción", 1, 2) == 2) {
        cout << "Se esperan " << A.getTam() << " números separados por espacios o saltos de línea.\n";
        ifstream datos(ruta(pedirRuta("Archivo del vector b: ")));
        if (!datos) throw runtime_error("No se pudo abrir el archivo de b.");
        return leerVector(datos, A.getTam());
    }
    vector<double> b(A.getTam());
    for (int i = 0; i < A.getTam(); ++i) {
        for (int j = A.getIniFil()[i]; j < A.getIniFil()[i + 1]; ++j)
            b[i] += A.getVal()[j];
        if (!isfinite(b[i])) throw runtime_error("Desbordamiento al formar b.");
    }
    return b;
}

/** @brief Escribe un arreglo completo en una línea separando elementos con espacios. */
void escribirFila(ostream& salida, const auto& datos) {
    for (size_t k = 0; k < datos.size(); ++k)
        salida << (k ? " " : "") << datos[k];
    salida << '\n';
}

/** @brief Conserva el formato original de seis líneas y la precisión de double. */
void guardarSistema(const string& archivo, const Matriz& A, const vector<double>& b) {
    ofstream salida(ruta(archivo));
    if (!salida) throw runtime_error("No se pudo crear " + archivo);
    salida << setprecision(numeric_limits<double>::max_digits10)
           << A.getTam() << '\n' << A.nnz() << '\n';
    escribirFila(salida, A.getVal());
    escribirFila(salida, A.getIdCol());
    escribirFila(salida, A.getIniFil());
    escribirFila(salida, b);
    salida.close();
    if (!salida) throw runtime_error("No se pudo terminar de guardar el sistema.");
}

} // namespace

/** @brief Ejecuta la conversión interactiva de una matriz y su vector independiente. */
int main() {
    iniciarTerminal();
    try {
        cout << "Conversor de Matrix Market a CSR\n";
        Matriz A = leerMatrixMarket(pedirRuta("Archivo Matrix Market: "));
        cout << "Dimensión: " << A.getTam() << "\nnnz(A): " << A.nnz() << '\n';
        auto b = obtenerB(A);
        string destino = pedirRuta("Archivo de salida: ");
        guardarSistema(destino, A, b);
        cout << "Sistema guardado en " << destino << ". Ábralo con gcp.\n";
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
