/** @file entrada.cpp
 * Validación de los arreglos CSR y lectura interactiva.
 */
#include "entrada.hpp"
#include <fstream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace gcp {
using namespace std;

/** @brief Activa UTF-8 en Windows y desacopla los flujos de C y C++. */
void iniciarTerminal() {
#ifdef _WIN32
    SetConsoleCP(CP_UTF8);
    SetConsoleOutputCP(CP_UTF8);
#endif
    ios::sync_with_stdio(false);
}

/** @brief Conserva los espacios internos y distingue Enter del fin de la entrada. */
string preguntar(const string& mensaje) {
    cout << mensaje << flush;
    string linea;
    if (!getline(cin, linea)) throw runtime_error("Se interrumpió la entrada de datos.");
    auto inicio = linea.find_first_not_of(" \t\r");
    if (inicio == string::npos) return {};
    return linea.substr(inicio, linea.find_last_not_of(" \t\r") - inicio + 1);
}

/** @brief Acepta también rutas pegadas entre comillas dobles desde el explorador. */
string pedirRuta(const string& mensaje) {
    auto texto = preguntar(mensaje);
    if (texto.size() >= 2 && texto.front() == '"' && texto.back() == '"')
        texto = texto.substr(1, texto.size() - 2);
    if (texto.empty()) throw runtime_error("Falta el nombre del archivo.");
    return texto;
}

/** @brief Interpreta como UTF-8 los bytes de la ruta introducida. */
filesystem::path ruta(const string& texto) {
    return filesystem::path(u8string(texto.begin(), texto.end()));
}

/**
 * @brief Lee b del final de un CSR o de un archivo de texto independiente.
 * @throws runtime_error Si faltan o sobran componentes o alguno no es finito.
 */
vector<double> leerVector(istream& entrada, int n) {
    vector<double> b(n);
    for (double& componente : b) {
        if (!(entrada >> componente) || !isfinite(componente))
            throw runtime_error("b debe contener " + to_string(n) + " números reales finitos.");
    }
    entrada >> ws;
    if (!entrada.eof() || entrada.bad())
        throw runtime_error("Hay datos sobrantes o ilegibles después de b.");
    return b;
}

/**
 * @brief Valida los índices antes de utilizarlos para comprobar la simetría.
 * @note La diagonal positiva es necesaria, pero no certifica la definitud positiva.
 */
void validar(const Matriz& A) {
    const auto& filas = A.getIniFil();
    const auto& col = A.getIdCol();
    const auto& val = A.getVal();
    int n = A.getTam();
    if (n <= 0 || filas.front() != 0 || filas.back() != A.nnz() || val.size() != col.size())
        throw runtime_error("Dimensiones CSR incompatibles.");
    for (int i = 0; i < n; ++i) {
        if (filas[i] >= filas[i + 1] || filas[i + 1] > A.nnz())
            throw runtime_error("Desplazamientos CSR inválidos o fila vacía.");
        bool diagonal = false;
        int anterior = -1;
        for (int k = filas[i]; k < filas[i + 1]; ++k) {
            if (col[k] <= anterior || col[k] >= n)
                throw runtime_error("Las columnas de cada fila deben ser crecientes y de 0 a n-1.");
            if (!isfinite(val[k])) throw runtime_error("Valor no finito en A.");
            if (col[k] == i) diagonal = val[k] > 0;
            anterior = col[k];
        }
        if (!diagonal) throw runtime_error("Falta una diagonal positiva en la fila " + to_string(i + 1));
    }

    // Al recorrer las filas, las entradas transpuestas llegan en orden de columna.
    // Un cursor por fila permite comprobar A = A^T en O(n + nnz).
    auto siguiente = filas;
    for (int i = 0; i < n; ++i) {
        for (int k = filas[i]; k < filas[i + 1]; ++k) {
            int j = col[k], t = siguiente[j];
            if (t >= filas[j + 1] || col[t] != i || val[t] != val[k])
                throw runtime_error("La matriz CSR no es simétrica.");
            ++siguiente[j];
        }
    }
}

/**
 * @brief Lee los tres arreglos CSR en el orden utilizado por el conversor.
 * @return Sistema validado con el vector b proporcionado en el archivo.
 */
Sistema leerSistema(const string& archivo) {
    auto nombre = ruta(archivo);
    ifstream entrada(nombre);
    if (!entrada) throw runtime_error("No se pudo abrir " + archivo);
    int n, nnz;
    if (!(entrada >> n >> nnz) || n <= 0 || n == INT_MAX || nnz < n ||
        nnz > 1LL * n * n || filesystem::file_size(nombre) < 4ULL * nnz + 4ULL * n)
        throw runtime_error("Dimensiones CSR inválidas o archivo truncado. Use el conversor para .mtx.");
    vector<double> valores(nnz);
    vector<int> columnas(nnz), inicio(n + 1);
    for (auto& valor : valores)
        if (!(entrada >> valor)) throw runtime_error("Valor CSR inválido.");
    for (auto& j : columnas)
        if (!(entrada >> j)) throw runtime_error("Índice de columna inválido.");
    for (auto& k : inicio)
        if (!(entrada >> k)) throw runtime_error("Inicio de fila inválido.");
    Matriz A(move(valores), move(columnas), move(inicio));
    validar(A);
    return {move(A), leerVector(entrada, n)};
}

} // namespace gcp
