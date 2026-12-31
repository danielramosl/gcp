"""Pruebas de extremo a extremo de conversor y gcp, sin dependencias externas."""

import csv
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

RAIZ = Path(__file__).resolve().parent
EJEMPLO = RAIZ / "datos" / "prueba"
CABECERA = (
    "archivo,n,nnzA,metodo,tau,q,l,tolerancia,maxIter,hilos,nnzFactor,"
    "construccion,resolucion,total,iteraciones,residuo,convergio"
).split(",")


class PruebasGCP(unittest.TestCase):
    """Aísla las ejecuciones para no tocar las soluciones ni el CSV del usuario."""

    def setUp(self):
        temporal = tempfile.TemporaryDirectory()
        self.addCleanup(temporal.cleanup)
        self.carpeta = Path(temporal.name)
        self.csv = self.carpeta / "resultados.csv"
        self.x = self.carpeta / "solucion.txt"

    def ejecutar(self, programa, *lineas, error=False):
        ruta = RAIZ / (programa + (".exe" if os.name == "nt" else ""))
        proceso = subprocess.run(
            [ruta], cwd=self.carpeta, capture_output=True, encoding="utf-8",
            input="".join(f"{linea}\n" for linea in lineas), timeout=30,
        )
        self.assertEqual(proceso.returncode, int(error), proceso.stdout + proceso.stderr)
        if error:
            self.assertIn("Error:", proceso.stderr)
        return proceso.stdout

    def registros(self):
        with self.csv.open(encoding="utf-8", newline="") as datos:
            lector = csv.DictReader(datos)
            self.assertEqual(lector.fieldnames, CABECERA)
            return list(lector)

    def verificar_x(self, esperado):
        valores = [float(v) for v in self.x.read_text().splitlines()]
        self.assertEqual(len(valores), len(esperado))
        for valor, referencia in zip(valores, esperado):
            self.assertAlmostEqual(valor, referencia, delta=1e-10)
        return valores

    def test_conversion_y_acumulacion(self):
        nombre = "sistema, número 1.txt"
        self.ejecutar("conversor", EJEMPLO / "ejemplo.mtx", 2, EJEMPLO / "b.txt", nombre)
        self.assertEqual((self.carpeta / nombre).read_text().split(),
                         (EJEMPLO / "sistema.txt").read_text().split())
        metodos = [("Jacobi", "", "", ""), ("FSAI", "", "1", ""),
                   ("SAINV", "0.2", "", ""), ("AIB", "0.1", "", "40")]
        for i, esperado in enumerate(metodos, 1):
            with self.subTest(metodo=esperado[0]):
                opciones = [] if i == 1 else [1]
                self.ejecutar("gcp", nombre, i, *opciones, "", "", "")
                registros = self.registros()
                self.assertEqual(len(registros), i)
                fila = registros[-1]
                self.assertEqual(fila["archivo"], nombre)
                self.assertEqual(tuple(fila[k] for k in ("metodo", "tau", "q", "l")), esperado)
                self.assertEqual((fila["n"], fila["nnzA"], fila["convergio"]), ("3", "7", "Sí"))
                self.assertEqual(float(fila["tolerancia"]), 1e-10)
                self.assertEqual(fila["maxIter"], "1000000")
                self.assertGreaterEqual(int(fila["hilos"]), 1)
                self.assertAlmostEqual(float(fila["total"]),
                                       float(fila["construccion"]) + float(fila["resolucion"]))
                x, y, z = self.verificar_x([1, 2, 3])
                residuo = math.hypot(6 - (4*x+y), 10 - (x+3*y+z), 8 - (y+2*z))
                self.assertAlmostEqual(float(fila["residuo"]), residuo / math.hypot(6, 10, 8),
                                       delta=1e-15)

    def test_renombrar_csv_y_sobrescribir_solucion(self):
        self.csv.touch()
        self.ejecutar("gcp", EJEMPLO / "sistema.txt", 1, "", "", 1)
        self.verificar_x([1, 2, 3])
        self.assertEqual(len(self.registros()), 1)
        copia = self.csv.rename(self.carpeta / "anteriores.csv")
        self.ejecutar("conversor", EJEMPLO / "ejemplo.mtx", 1, "generado.txt")
        self.ejecutar("gcp", "generado.txt", 2, 1, "", "", 1)
        self.verificar_x([1, 1, 1])
        self.assertEqual(len(self.registros()), 1)
        self.assertIn("Jacobi", copia.read_text(encoding="utf-8"))
        self.assertEqual(self.registros()[0]["metodo"], "FSAI")

    def test_personalizados(self):
        for opciones in [(2, 2), (3, 0.05), (4, 0.01, 1)]:
            self.ejecutar("gcp", EJEMPLO / "sistema.txt", opciones[0], 2, *opciones[1:],
                          "1e-8", 100, 2)
            self.verificar_x([1, 2, 3])
        filas = self.registros()
        self.assertEqual(filas[0]["q"], "2")
        self.assertEqual(filas[1]["tau"], "0.05")
        self.assertEqual((filas[2]["tau"], filas[2]["l"]), ("0.01", "1"))
        self.assertTrue(all(f["hilos"] == "2" and f["maxIter"] == "100" for f in filas))

    def test_vector_cero_y_limite(self):
        (self.carpeta / "b").write_text("0 0\n0\n")
        self.ejecutar("conversor", EJEMPLO / "ejemplo.mtx", 2, "b", "cero")
        self.ejecutar("gcp", "cero", 4, 1, "", "", 1)
        self.verificar_x([0, 0, 0])
        self.ejecutar("gcp", EJEMPLO / "sistema.txt", 1, "", 1, 1)
        cero, limite = self.registros()
        self.assertEqual((cero["iteraciones"], cero["residuo"], cero["convergio"]), ("0", "0", "Sí"))
        self.assertEqual((limite["iteraciones"], limite["convergio"]), ("1", "No"))
        self.assertGreater(float(limite["residuo"]), 1e-10)
        self.assertEqual(len(self.x.read_text().splitlines()), 3)

    def test_residuo_verificado(self):
        # Una tolerancia menor que la precisión de double puede separar los dos residuos.
        informe = self.ejecutar("gcp", EJEMPLO / "sistema.txt", 1, "1e-19", 100, 1)
        x, y, z = self.verificar_x([1, 2, 3])
        residuo = math.hypot(6 - (4*x+y), 10 - (x+3*y+z), 8 - (y+2*z)) / math.hypot(6, 10, 8)
        fila = self.registros()[0]
        self.assertAlmostEqual(float(fila["residuo"]), residuo, delta=1e-28)
        self.assertEqual(fila["convergio"], "Sí" if residuo <= 1e-19 else "No")
        if residuo > 1e-19 and int(fila["iteraciones"]) < 100:
            self.assertIn("recurrencia", informe)

    def test_duplicados_ceros_y_orden(self):
        (self.carpeta / "a.mtx").write_text(
            "%%MatrixMarket matrix coordinate real symmetric\n% prueba\n"
            "2 2 5\n2 2 2\n2 1 0.5\n1 1 3\n2 1 0\n2 1 0.5\n")
        self.ejecutar("conversor", "a.mtx", 1, "csr")
        self.assertEqual((self.carpeta / "csr").read_text().split(),
                         "2 4 3 1 1 2 0 1 0 1 0 2 4 4 3".split())

    def test_datos_invalidos(self):
        for b in ("1 2", "1 2 3 4", "1 nan 3", "1 2 a"):
            (self.carpeta / "b").write_text(b)
            self.ejecutar("conversor", EJEMPLO / "ejemplo.mtx", 2, "b", "csr", error=True)
        self.assertFalse((self.carpeta / "csr").exists())
        for csr in ("2 2 1 1 0 2 0 1 2 1 1", "2 2 1 1 0 1 0 3 2 1 1",
                    "2 4 1 2 3 1 0 1 0 1 0 2 4 1 1", "1 1 0 0 0 1 1"):
            (self.carpeta / "csr").write_text(csr)
            self.ejecutar("gcp", "csr", 1, "", "", 1, error=True)
        (self.carpeta / "a.mtx").write_text(
            "%%MatrixMarket matrix coordinate real symmetric\n2 2 2\n1 1 1\n3 2 1\n")
        self.ejecutar("conversor", "a.mtx", 1, "csr", error=True)
        self.assertFalse(self.csv.exists())
        self.assertFalse(self.x.exists())

    def test_pivote_invalido(self):
        (self.carpeta / "indefinida").write_text("2 4 1 2 2 1 0 1 0 1 0 2 4 1 -1")
        self.ejecutar("gcp", "indefinida", 2, 1, "", "", 1, error=True)
        self.assertFalse(self.csv.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
