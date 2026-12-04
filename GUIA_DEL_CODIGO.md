# Guía del código de XAI-EcoMYPE

Esta guía explica qué hace cada parte del software, en el mismo orden de los componentes C1 a C7 del artículo. Sirve para preparar la exposición.

## Idea general en una frase

Python entrena y evalúa los modelos con datos reales. Luego se exportan a un archivo JSON, y la página web los usa para predecir, explicar con SHAP y simular acciones en el navegador. Al final, la API de Gemini redacta el resultado en lenguaje simple para el dueño de la MYPE.

## Las tres tecnologías de IA que pide el curso

| Tecnología | Dónde está | Qué hace |
|---|---|---|
| Machine Learning | `codigo/escenario1_sesiones_uci.py` y `codigo/escenario2_mypes_olist.py`, función `modelos` | Entrena regresión logística, Random Forest, HistGradientBoosting y XGBoost, y elige hiperparámetros con búsqueda en rejilla y validación cruzada de 5 pliegues |
| XAI | función `shap_xgb` (escenario 1), bloque SHAP de `main` y función `contrafactuales` (escenario 2), y `crearArboles` en `web/index.html` | SHAP dice cuánto sube o baja cada variable la predicción. DiCE dice qué cambio pequeño llevaría al vendedor a rendimiento alto |
| API de IA | `web/asistente_gemini.js` | Envía a Gemini los KPIs, los factores SHAP y las acciones de DiCE, y muestra una explicación en lenguaje simple |

## Carpeta `codigo` (Python, lo usa el analista de datos)

### `comun.py` (39 líneas)
Funciones que comparten los dos escenarios.
* `metricas` calcula F1, ROC-AUC, PR-AUC, precisión, recall, exactitud, Brier y la matriz de confusión a partir de las probabilidades.
* `ic_bootstrap` remuestrea la prueba 1 000 veces y devuelve el intervalo de confianza al 95 %.
* `mejor_umbral` busca el umbral que maximiza F1, pero solo con predicciones del entrenamiento, nunca con la prueba.

### `escenario1_sesiones_uci.py` (sesiones UCI, experimentos S1, S2 y S3)
* **C1.** `cargar` lee el CSV y verifica que estén las 18 columnas.
* **C2.** `limpiar` cuenta faltantes y duplicados, elimina los 125 duplicados y revisa los rangos. `preprocesador` arma el Pipeline: `log(1 + x)` en conteos y tiempos, escalado (solo para la regresión logística) y One-Hot en las categóricas.
* **C4.** `modelos` define los cuatro clasificadores con su rejilla y su forma de compensar el desbalance (`class_weight` o `scale_pos_weight`). `correr` hace la búsqueda en rejilla con CV de 5 pliegues, calcula el umbral, evalúa en la prueba y saca los intervalos de confianza.
* **C5.** `shap_xgb` aplica TreeSHAP al XGBoost y suma las columnas One-Hot de cada variable original para obtener la importancia global.
* `main` ejecuta S1 (todas las variables), S2 (sin PageValues) y S3 (entrena febrero a octubre y prueba noviembre y diciembre), y guarda `resultados.json` y los modelos.

### `escenario2_mypes_olist.py` (vendedores Olist, experimento V1)
* **Constantes del inicio.** `KPI_INDICE` lista los seis KPIs y su sentido (+1 si más es mejor, −1 si más es peor). `ACCIONABLES` lista las seis variables que la MYPE puede cambiar y sus límites.
* **C1.** `cargar` lee las 7 tablas de Olist.
* **C2.** `integrar` une pedidos, ítems, productos, reseñas, clientes, vendedores y pagos. Promedia las reseñas repetidas, imputa con la mediana, calcula los días de despacho y entrega, y descarta las fechas inconsistentes.
* **C3.** `kpis` calcula los KPIs por vendedor y trimestre, convierte cada uno en percentil dentro del trimestre, los promedia en el índice de 0 a 100 y marca "alto" si el índice es mayor o igual a la mediana.
* `pares` une cada trimestre t con el t + 1 del mismo vendedor. Así el modelo predice el futuro y no recalcula la etiqueta.
* **C4.** `modelos` arma las mismas cuatro familias. En `main` la validación cruzada es por grupos de vendedor (`StratifiedGroupKFold`) y la prueba es temporal (2018-T1 y T2).
* **C5.** En `main`, TreeSHAP sobre XGBoost da la importancia global.
* **C6.** `contrafactuales` usa DiCE solo sobre las 6 variables accionables y con rangos factibles. Despacho, plazo y flete solo pueden bajar, fotos y descripción solo pueden subir, y el precio puede variar ±20 %. Después mide validez, factibilidad, proximidad, esparsidad y diversidad.

### `exportar_web.py`
Toma los modelos XGBoost entrenados y guarda sus árboles en `web/datos.json`, junto con los parámetros de preprocesamiento, los KPIs por vendedor, los contrafactuales y las métricas. Así la página web puede predecir sin Python.

### `figuras_resultados.py`
Dibuja las figuras 10 a 13 del artículo a partir de los JSON de resultados.

## Carpeta `web` (lo que usa el dueño de la MYPE)

### `index.html` (dos vistas, un panel de explicación)
La interfaz usa **Bootstrap 5.3** (tarjetas, formularios, tablas, insignias, avisos, toasts y tema claro u oscuro), **Bootstrap Icons** y **Chart.js** para los gráficos. Las tres librerías están en `web/vendor`, así que la página funciona sin internet (salvo la llamada a Gemini).
* **Dos vistas.** El interruptor de la barra superior cambia entre la vista **Mi negocio** (para el dueño de la tienda, 6 pasos en lenguaje simple, secciones `n1` a `n6`) y la vista **Vista técnica** (para el equipo, módulos `c1` a `c7`). `VISTAS` define los pasos de cada vista y `ponerVista` guarda la elección en el navegador. La vista del negocio no repite cálculos: `pintarNegocio` reutiliza lo que ya calcula el modelo (probabilidad, SHAP, plan DiCE) y lo traduce con `ETQ_N` (nombres simples de las variables).
* **Tarjetas compartidas.** El simulador, el asistente de Gemini, el registro de acciones y la carga de CSV existen una sola vez (`#movil-sim`, `#movil-ia`, `#movil-reg`, `#movil-carga`). Al entrar a un paso, `ir` las mueve al hueco `[data-slot]` de ese paso, así ambas vistas usan los mismos elementos y los mismos datos.
* **Navegación.** `ir` muestra solo la sección elegida, actualiza el indicador "Paso n de N" y la barra de progreso, anima la entrada de las tarjetas y vuelve a dibujar los gráficos de esa sección. Cada sección termina con botones para ir a la anterior o a la siguiente. Atajos de teclado Alt + ← y Alt + → para cambiar de paso, y flechas dentro del menú.
* **Panel de explicación (siempre a la derecha).** Cada tarjeta tiene un atributo `data-ayuda`. `AYUDA` guarda el resumen y el consejo de cada paso, y `AYUDA_ITEM` la explicación de cada tarjeta (en simple y en técnico). `pintarAyuda` llena el panel al cambiar de paso y `activarAyuda` resalta la tarjeta que está bajo el mouse o en el centro de la pantalla (`seguirVista`). En pantallas angostas el panel se abre con el botón flotante "?".
* **Plan y simulador.** `planDe` toma el contrafactual DiCE válido más simple del vendedor y lo convierte en pasos. "Probar este plan en el simulador" (`probarCambios`) carga esos cambios en las barras y la tarjeta de resultado lista "Cambios que estás probando". Mientras una barra no se mueve se usa el valor real del vendedor (la barra redondea al paso), así la probabilidad inicial coincide exactamente con la del modelo.
* **Deshacer.** Guardar o borrar acciones muestra un aviso con el botón "Deshacer" (`aviso`).
* **Animaciones.** Anillos SVG (`anillo`), números que cuentan hasta su valor (`tween`, `contar`) y gráficos con degradado (`degradado`). Si el sistema pide reducir movimiento (`prefers-reduced-motion`), las animaciones se desactivan.
* **Vendedor en análisis.** De C3 a C7 aparece una barra con el vendedor elegido. Las flechas saltan al vendedor anterior o siguiente que tiene contrafactual DiCE (marcado con ★).
* **Piezas de interfaz.** `chip`, `kpi`, `barra`, `alerta` y `tabla` generan el HTML de Bootstrap que usan todos los módulos.
* **`crearArboles`** recorre los árboles de XGBoost para dar la probabilidad (`prob`) y calcula TreeSHAP exacto (`shap`) en JavaScript. La suma de las contribuciones da el log-odds (exactitud aditiva).
* **C1.** `validarFilas` revisa el CSV que sube la MYPE (columnas, duplicados, faltantes y rangos) y puntúa cada sesión con el modelo. Desde C1 se descargan `plantilla_sesiones.csv` (las 17 columnas vacías, para la Capa 2) y `ejemplo_sesiones.csv` (204 sesiones de prueba de UCI con 4 filas erróneas a propósito para ver la validación).
* **C2.** Muestra el informe de limpieza que viene de Python.
* **C3.** Muestra los KPIs del vendedor contra la mediana de su grupo, la trayectoria del índice y su posición.
* **C4.** Contiene el formulario de una sesión y la probabilidad en vivo, la predicción del vendedor y la tabla comparativa de modelos.
* **C5.** Muestra las gráficas SHAP locales (del caso actual) y globales.
* **C6.** `rangoDe` y `simular` forman el simulador con los mismos límites que DiCE. Debajo están los contrafactuales DiCE del vendedor.
* **C7.** `pintarC7` arma el tablero (KPIs, probabilidad, 4 factores SHAP y acciones) y prepara `contextoC7`, que es lo que se envía a Gemini. También guarda el registro de acciones.

### `asistente_gemini.js` (API de IA generativa)
1. `INSTRUCCIONES` es el rol y las reglas que se le dan a Gemini. Debe escribir en lenguaje simple, en tres partes, y usar solo los números recibidos.
2. `listarModelos` pide la lista de modelos disponibles para la clave y los ordena (primero los Flash Lite). Si uno no tiene cuota o está saturado, se prueba el siguiente.
3. `armarPrompt` convierte los resultados del modelo en texto.
4. `pedirExplicacion` llama al método `generateContent` de la API con la clave en la cabecera `x-goog-api-key`.
5. `aHTML` muestra la respuesta de forma segura (escapa cualquier código).
6. `iniciarAsistente` conecta el campo de la clave y el botón "Explicar con IA".

La IA generativa no predice ni decide. Solo redacta lo que ya calcularon el modelo de ML (XGBoost) y la explicación XAI (SHAP y DiCE).

## Comprobaciones que respaldan el artículo
* Las dos corridas del escenario 2 con semilla 42 dieron resultados idénticos, y el escenario 1 reproduce exactamente las tablas del artículo.
* La diferencia máxima entre la probabilidad del navegador y la de Python es menor que 3 × 10⁻⁷ (200 sesiones y 941 vendedores).
* En SHAP, el valor base más la suma de contribuciones coincide con el log-odds (diferencia de orden 10⁻¹⁵).
