# Gradiente conjugado precondicionado

GCP resuelve sistemas lineales $Ax=b$ con una matriz real, dispersa, simétrica y definida positiva. En cada ejecución eliges **un precondicionador** y obtienes el vector $x$ y las estadísticas del cálculo.

- **`conversor`** prepara el sistema a partir de una matriz Matrix Market y un vector de tu elección.
- **`gcp`** lee el sistema, pide los parámetros y guarda la última solución en `solucion.txt`. Cada ejecución añade una fila a `resultados.csv`.

Puedes empezar directamente con el [sistema de ejemplo](datos/prueba/sistema.txt). Su solución es $x=(1,2,3)^T$.

## 1. Compilar

Ejecuta los comandos desde la carpeta que contiene `main.cpp`. El conversor solo requiere un compilador de C++23. El solucionador también utiliza [oneTBB](https://github.com/uxlfoundation/oneTBB). El entorno de referencia del artículo fue Ubuntu 26.04 LTS con g++ 15.2.0, optimización `-O3` y oneTBB 2022.3.0.

### Ubuntu

```bash
sudo apt update
sudo apt install g++ libtbb-dev
```

Compila los dos programas con

```bash
g++ conversor.cpp entrada.cpp -O3 -std=c++23 -o conversor
g++ main.cpp entrada.cpp matriz.cpp salida.cpp -O3 -std=c++23 -o gcp -ltbb
```

### Windows con MSYS2

Abre la terminal **UCRT64** de [MSYS2](https://www.msys2.org/) e instala el compilador y [oneTBB para UCRT64](https://packages.msys2.org/packages/mingw-w64-ucrt-x86_64-tbb).

```bash
pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-tbb
```

Compila los dos programas con

```bash
g++ conversor.cpp entrada.cpp -O3 -std=c++23 -o conversor.exe
g++ main.cpp entrada.cpp matriz.cpp salida.cpp -O3 -std=c++23 -o gcp.exe -ltbb12
```

Si tienes oneTBB en la carpeta local `.deps/ucrt64`, usa este comando para el solucionador y conserva `libtbb12.dll` junto a `gcp.exe`.

```bash
g++ main.cpp entrada.cpp matriz.cpp salida.cpp -O3 -std=c++23 -I.deps/ucrt64/include -L.deps/ucrt64/lib -o gcp.exe -ltbb12
```

Usa `./conversor.exe` y `./gcp.exe` desde esa misma terminal. En PowerShell, si el directorio `C:\msys64\ucrt64\bin` está en el PATH, usa `.\conversor.exe` y `.\gcp.exe`.

## 2. Resolver el ejemplo

El [archivo de la matriz](datos/prueba/ejemplo.mtx) y el [vector independiente](datos/prueba/b.txt) representan el sistema

$$
\begin{pmatrix}
4 & 1 & 0 \\
1 & 3 & 1 \\
0 & 1 & 2
\end{pmatrix}
\begin{pmatrix}x_1\\x_2\\x_3\end{pmatrix}
=
\begin{pmatrix}6\\10\\8\end{pmatrix}.
$$

El archivo ya convertido está en `datos/prueba/sistema.txt`. Ejecuta

```bash
./gcp
```

| Cuando el programa solicite | Introduce |
|---|---|
| Archivo de entrada CSR | `datos/prueba/sistema.txt` |
| Precondicionador | `4` para AIB |
| Hiperparámetros | `1` para usar los valores del artículo |
| Tolerancia, máximo de iteraciones e hilos | Pulsa Enter en cada pregunta |

Comprueba que la terminal indique **Convergencia: Sí**. En `solucion.txt` encontrarás tres valores cercanos a los siguientes, con posibles diferencias por redondeo.

```text
1
2
3
```

Puedes verificar el resultado a mano. La primera fila da $4(1)+2=6$, la segunda $1+3(2)+3=10$ y la tercera $2+2(3)=8$.

Para repetir la conversión desde cero, ejecuta `./conversor` y responde en este orden.

```text
datos/prueba/ejemplo.mtx
2
datos/prueba/b.txt
mi_sistema.txt
```

Ejecuta `./gcp` con `mi_sistema.txt` como entrada. El programa añadirá una segunda fila al mismo CSV.

## 3. Preparar un sistema propio

### Matriz

Descomprime el archivo de [Matrix Market](https://math.nist.gov/MatrixMarket/formats.html) antes de abrirlo con `conversor`. Para una matriz simétrica basta con escribir un triángulo y la diagonal. El ejemplo incluido usa el inferior.

```text
%%MatrixMarket matrix coordinate real symmetric
3 3 5
1 1 4
2 1 1
2 2 3
3 2 1
3 3 2
```

La primera línea de datos indica filas, columnas y número de coordenadas. Cada línea siguiente contiene fila, columna y valor. Los índices empiezan en 1. En el ejemplo, las cinco coordenadas producen siete entradas después de reconstruir el otro triángulo.

El conversor acepta matrices `coordinate` de tipo `real` o `integer`. Con `symmetric` escribe un solo triángulo. Con `general` proporciona ambos y asegúrate de que coincidan. El conversor suma coordenadas repetidas y elimina ceros explícitos.

**La matriz debe ser definida positiva.** Se comprueban la estructura, la simetría y la diagonal positiva. Estas verificaciones por sí solas no certifican la definitud positiva. Un pivote inválido o una curvatura no positiva durante el cálculo interrumpen la ejecución.

### Vector independiente

| Opción en el conversor | Uso |
|---|---|
| `1` · Generar $b=A\mathbf{1}$ | Suma cada fila de $A$. Sirve para probar el método con solución conocida $x=\mathbf{1}$. |
| `2` · Leer un archivo | Resuelve tu sistema con los datos reales de $b$. |

Para la segunda opción, escribe exactamente $n$ números separados por espacios o saltos de línea, sin cabecera, tamaño ni índices. Se admiten punto decimal y notación científica. Por ejemplo, `6 10 8` y el archivo [b.txt](datos/prueba/b.txt) representan el mismo vector.

Elige una ruta de salida en una carpeta existente. El conversor escribe el sistema completo en esa ruta y reemplaza su contenido anterior. Puedes reutilizarlo en todas las ejecuciones de GCP que necesites.

### Formato CSR del sistema

El conversor genera seis líneas. Si ya dispones de este formato, puedes usar `gcp` directamente.

| Línea | Contenido | Ejemplo |
|---|---|---|
| 1 | Orden $n$ | `3` |
| 2 | Número de entradas almacenadas | `7` |
| 3 | Valores por fila, incluidos ambos triángulos | `4 1 1 3 1 1 2` |
| 4 | Columna de cada valor, con índices desde cero | `0 1 0 1 2 1 2` |
| 5 | Inicio de cada fila y posición final | `0 2 5 7` |
| 6 | Vector $b$ | `6 10 8` |

Las columnas deben aparecer en orden estrictamente creciente dentro de cada fila. Los desplazamientos empiezan en cero y terminan en el número de entradas. Los índices y desplazamientos se representan con enteros de 32 bits.

## 4. Elegir el precondicionador

La configuración del artículo corresponde a los valores fijos usados en la sección 4.5. Puedes elegir la opción personalizada para introducir tus propios parámetros. El programa solo preguntará por los que usa el método seleccionado.

| Opción | Método | Valores del artículo | Interpretación |
|---|---|---|---|
| 1 | Jacobi | Sin parámetros | Aplica los inversos de la diagonal. |
| 2 | FSAI | $q=1$ | Nivel del patrón estático del factor $G$. |
| 3 | SAINV | $\tau=0.2$ | Umbral de descarte durante la ortogonalización. |
| 4 | AIB | $\tau=0.1$, $\ell=40$ | Umbral de descarte y límite de entradas fuera de la diagonal en cada borde. |

Usa un entero positivo para $q$, un real no negativo para $\tau$ y un entero no negativo para $\ell$. Un patrón más amplio o un descarte menos agresivo pueden aumentar el almacenamiento y el tiempo de construcción. Los valores del artículo son un punto de partida para otras matrices.

El método comienza en $x_0=0$. Pulsa Enter para aceptar la tolerancia `1e-10`, el máximo de `1000000` iteraciones y el límite de hilos detectado en tu equipo. La construcción es secuencial. oneTBB distribuye las operaciones de la resolución entre los hilos disponibles.

## 5. Interpretar y conservar los resultados

Los dos archivos se escriben en el **directorio desde el que ejecutaste GCP**.

- **`solucion.txt`** contiene la última aproximación, un componente por línea. Si quieres conservarla, copia o renombra el archivo antes de la siguiente ejecución.
- **`resultados.csv`** acumula una fila por resolución, incluidas las que alcanzan el límite de iteraciones. Para iniciar otra serie, renombra o mueve el CSV. La siguiente ejecución creará uno nuevo con su cabecera.

El CSV usa UTF-8, coma como separador y punto decimal. Los campos de los hiperparámetros que no se aplican quedan vacíos.

| Columnas | Significado |
|---|---|
| `archivo`, `n`, `nnzA` | Ruta de entrada, dimensión y entradas almacenadas de $A$. |
| `metodo`, `tau`, `q`, `l` | Precondicionador y sus valores efectivos. |
| `tolerancia`, `maxIter`, `hilos` | Criterio de paro, máximo de iteraciones y límite de paralelismo. |
| `nnzFactor` | Entradas de la diagonal de Jacobi, de $G$ en FSAI o de $Z$ en SAINV y AIB. Se excluyen las transpuestas y $D^{-1}$. |
| `construccion`, `resolucion`, `total` | Tiempos en segundos. El total suma las dos fases y excluye lectura, verificación y escritura. |
| `iteraciones`, `residuo`, `convergio` | Actualizaciones de $x$, residuo verificado y cumplimiento de la tolerancia (`Sí` o `No`). |

GCP usa el residuo de la recurrencia para detener las iteraciones. Al terminar, vuelve a calcular $b-Ax$ para verificar la solución. El valor registrado es $\lVert b-Ax\rVert_2/\lVert b\rVert_2$ cuando $b\ne 0$. Si $b=0$, se usa la norma absoluta del residuo y la solución inicial ya es exacta.

**¿Por qué puede aparecer `No` antes del límite de iteraciones?** En los experimentos del artículo se empleó el residuo actualizado por recurrencia. El redondeo puede hacer que ese valor alcance la tolerancia mientras que el residuo recalculado aún la supera. En ese caso la terminal informa de la diferencia, el CSV registra `No` y se conserva la última aproximación.

Los errores de lectura o de cálculo se anuncian en la terminal y no generan una fila de resolución. Si abres el CSV en una hoja de cálculo y se bloquea la escritura, ciérralo antes de volver a ejecutar GCP.

## 6. Probar con una matriz de SuiteSparse

1. Abre la ficha de [HB/bcsstk18](https://sparse.tamu.edu/HB/bcsstk18) y elige **Matrix Market**.
2. Descomprime el archivo y proporciona la ruta de `bcsstk18.mtx` al conversor.
3. Elige la opción 1 para generar $b=A\mathbf{1}$ y guarda el sistema como `bcsstk18.txt`.
4. Ejecuta `gcp`, abre ese sistema, elige FSAI y utiliza los valores del artículo.

Deberías obtener $n=11\,948$, $\mathrm{nnz}(A)=149\,090$ y $\mathrm{nnz}(G)=80\,519$. En la tabla 2 del artículo, FSAI con $q=1$ requirió 442 iteraciones. El orden de las reducciones paralelas puede cambiar ligeramente las iteraciones y el residuo. Los tiempos dependen del equipo.

## 7. Pruebas y documentación del código

Después de compilar ambos programas, ejecuta `python3 pruebas.py` en Ubuntu o `python pruebas.py` en Windows. Las pruebas se ejecutan en carpetas temporales y conservan tu historial. Python 3 solo se utiliza para estas pruebas.

Los comentarios de estilo Javadoc describen las operaciones y su relación con el artículo. El [algoritmo de GCP](gradiente.hpp) usa una [interfaz común](precond.hpp) para [Jacobi](jacobi.hpp), [FSAI](fsai.hpp), [SAINV](sainv.hpp) y [AIB](aib.hpp).

### Artículo de referencia

Luis Daniel Ramos López. *Evaluación del desempeño de precondicionadores de inversa aproximada para gradiente conjugado*. Universidad Autónoma Metropolitana, Unidad Iztapalapa. [Repositorio del proyecto](https://github.com/danielramosl/gcp).
