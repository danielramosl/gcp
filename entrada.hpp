/** @file entrada.hpp
 * Lectura de sistemas y opciones comunes a los dos programas.
 */
#pragma once
#include "matriz.hpp"
#include <cmath>
#include <filesystem>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>

namespace gcp {

/** @brief Datos de un sistema Ax = b en el formato de la investigación. */
struct Sistema {
    Matriz A;                /**< Matriz simétrica definida positiva. */
    std::vector<double> b;   /**< Un término independiente por fila. */
};

/** @brief Configura la terminal para que las rutas y mensajes usen UTF-8. */
void iniciarTerminal();

/** @brief Muestra una pregunta y captura una línea sin espacios en los extremos. */
std::string preguntar(const std::string& mensaje);

/** @brief Lee una ruta, incluidas las que contienen espacios. */
std::string pedirRuta(const std::string& mensaje);

/** @brief Convierte el texto UTF-8 de la terminal a una ruta nativa. */
std::filesystem::path ruta(const std::string& texto);

/**
 * @brief Solicita un número finito dentro de los límites indicados.
 * @param etiqueta Mensaje visible, sin incluir el valor predeterminado.
 * @param minimo Límite inferior permitido.
 * @param maximo Límite superior permitido.
 * @param defecto Valor que se acepta con Enter si está presente.
 * @return Valor validado. Repite la pregunta ante una respuesta inválida.
 */
template<class T>
T pedirNumero(const std::string& etiqueta, T minimo, T maximo,
              std::optional<T> defecto = std::nullopt) {
    std::ostringstream mensaje;
    mensaje << etiqueta;
    if (defecto) mensaje << " [" << *defecto << ']';
    while (true) {
        auto texto = preguntar(mensaje.str() + ": ");
        if (texto.empty() && defecto) return *defecto;
        std::istringstream entrada(texto);
        T valor;
        if (entrada >> valor && entrada.eof() && std::isfinite(valor)
                && valor >= minimo && valor <= maximo)
            return valor;
        std::cerr << "Valor inválido para " << etiqueta << ". Intente de nuevo.\n";
    }
}

/** @brief Exige exactamente n números reales finitos separados por espacios o saltos de línea. */
std::vector<double> leerVector(std::istream& entrada, int n);

/** @brief Comprueba estructura CSR, valores, simetría y diagonal positiva. */
void validar(const Matriz& A);

/**
 * @brief Lee un sistema CSR con los índices desde cero y el vector b al final.
 * @throws std::runtime_error Si el archivo está incompleto o es inconsistente.
 */
Sistema leerSistema(const std::string& archivo);

} // namespace gcp
