# Preparación para la sustentación de XAI-EcoMYPE

Guía corta para explicar la página y responder las preguntas típicas del profesor sobre datos, entradas y salidas, modelos y métricas. Todas las cifras salen del artículo y de la carpeta `resultados`.

---

## 1. Guion para presentar la página (unos 4 minutos)

**Apertura (el problema)**
Las MYPES de Lima ya venden en línea, pero el dueño no sabe con evidencia qué tan bien rinde su tienda, por qué y qué debería cambiar. Las plataformas guardan pedidos, entregas y reseñas, pero esos datos no se convierten en decisiones. XAI-EcoMYPE resuelve eso con aprendizaje automático explicable.

**Qué hace en una frase**
Mide el rendimiento de la tienda, predice si el próximo trimestre será bueno o malo, explica por qué y recomienda el cambio más pequeño que lo mejoraría. Luego permite registrar lo que se hizo para comprobar si funcionó.

**Las tres tecnologías de IA que pide el curso**
1. Aprendizaje automático, con XGBoost, Random Forest, HistGradientBoosting y regresión logística.
2. IA explicable, con SHAP para saber por qué predice algo y DiCE para saber qué cambiar.
3. Una API de IA, Gemini de Google, que redacta la explicación en palabras simples.

**La página tiene dos vistas**
Arriba hay un interruptor.
* **Mi negocio** es para el dueño de la tienda. Son seis pasos en lenguaje simple. Mi tienda hoy, ¿Por qué?, ¿Qué hago?, Asesor con IA, Seguimiento y Mis visitas.
* **Vista técnica** es para nosotros, los ingenieros. Tiene los siete módulos C1 a C7 con todo el detalle.
* A la derecha siempre hay un panel que explica lo que se está viendo.

**Los siete módulos (uno por componente del modelo)**
1. **C1 Adquisición.** Muestra los datos abiertos que usamos (UCI y Olist) y permite subir el CSV de una MYPE, que se valida y se puntúa.
2. **C2 Preprocesamiento.** Muestra la limpieza, es decir duplicados, faltantes, fechas inconsistentes y transformaciones.
3. **C3 Rendimiento.** Calcula seis indicadores del vendedor y un índice de 0 a 100 comparado con los demás vendedores del mismo trimestre.
4. **C4 Predicción.** Calcula en vivo la probabilidad de compra de una sesión y la probabilidad de que el vendedor tenga rendimiento alto el próximo trimestre.
5. **C5 Explicación.** Con SHAP muestra qué variables suben o bajan esa probabilidad, para un caso y en general.
6. **C6 Recomendación.** Con DiCE propone cambios pequeños y realistas, y tiene un simulador para probar cambios propios.
7. **C7 Tablero.** Junta todo en una sola pantalla, pide a Gemini la explicación simple y registra las acciones para el seguimiento.

**Recorrido sugerido para la demo**
1. Abrir en Mi negocio, paso 1, y mostrar el índice y la probabilidad.
2. Paso 2 para ver qué ayuda y qué frena.
3. Paso 3 y pulsar «Probar este plan en el simulador». La probabilidad sube de 30.6 % a 50.5 %.
4. Paso 4 y pedir la explicación a Gemini.
5. Cambiar a Vista técnica y mostrar C4 y C5 para enseñar que el cálculo es real y exacto.

**Cierre**
El modelo funciona de extremo a extremo con datos reales. Predice bien la compra por sesión (F1 de 0.691), predice de forma moderada el rendimiento futuro (ROC-AUC de 0.636) y las recomendaciones son 100 % válidas y factibles. Lo que falta es validarlo con MYPES reales de Lima.

---

## 2. Datos y base de datos

**¿Usan una base de datos?**
No usamos un gestor de base de datos como MySQL o PostgreSQL. Trabajamos con conjuntos abiertos en archivos CSV. El de Olist sí es relacional, con siete tablas unidas por claves (pedidos, ítems, productos, reseñas, clientes, pagos y vendedores), y las integramos en Python con pandas, igual que un JOIN. Después de entrenar, exportamos los modelos y los resultados a un archivo JSON (`web/datos.json` y su copia `datos.js`) que lee la página.

**¿Por qué no una base de datos?**
Porque la página es estática y funciona sin servidor. Así los datos de la MYPE no salen de su computadora, salvo los indicadores resumidos que se envían a Gemini cuando se pide la explicación. Como trabajo futuro, con MYPES reales sí convendría una base de datos para guardar el historial.

**¿Dónde se guarda lo que hace el usuario?**
En el almacenamiento local del navegador (localStorage). Ahí quedan la clave de Gemini, las acciones registradas, la vista y el tema elegidos. Es una limitación reconocida en el artículo porque no se comparte entre dispositivos.

**Conjunto 1, UCI Online Shoppers (sesiones de navegación)**
* 12 330 sesiones de una tienda en línea durante un año, 17 variables y la variable objetivo Revenue (si compró o no).
* Quitamos 125 duplicados exactos y quedaron 12 205 sesiones, 1 908 con compra (15.6 %).
* Partición 80/20 estratificada con 9 764 de entrenamiento y 2 441 de prueba.

**Conjunto 2, Olist (marketplace de Brasil, como aproximación de MYPES)**
* Unos 99 441 pedidos y 3 095 vendedores.
* Limpieza con 551 reseñas promediadas, 610 productos sin descripción imputados con la mediana y 1 398 fechas inconsistentes descartadas.
* Con un mínimo de 5 pedidos por trimestre quedaron 3 788 vendedor-trimestres de 1 435 vendedores.
* Enlazando cada trimestre con el siguiente salieron 2 238 pares. Entrenamiento hasta 2017-T4 (1 297) y prueba 2018-T1 y T2 (941).

**¿Por qué Olist si el proyecto es para Lima?**
Porque no hay datos abiertos de MYPES peruanas. Olist reúne miles de pequeños vendedores en línea y sirve como aproximación. La Capa 2 del modelo está pensada para cargar los datos reales de una MYPE de Lima con su consentimiento, y esa validación queda pendiente.

---

## 3. Entradas y salidas

**Del sistema completo**
* Entra lo que registra la tienda, es decir sesiones, pedidos, entregas, reseñas y pagos.
* Sale un índice de rendimiento, una probabilidad, los factores que la explican, las acciones recomendadas y un registro de seguimiento.

**Modelo de sesiones (Escenario 1)**
* Entrada con 17 variables de una visita. Páginas vistas y tiempo en cada tipo (administrativas, informativas y de producto), BounceRates, ExitRates, PageValues, SpecialDay, mes, sistema operativo, navegador, región, tipo de tráfico, tipo de visitante y si fue fin de semana.
* Salida con la probabilidad de que la sesión termine en compra. Si supera el umbral (0.62 en el XGBoost de la página), se clasifica como compra.

**Modelo de vendedores (Escenario 2)**
* Entrada con 24 variables del trimestre actual. Volumen de pedidos, ticket, precio, flete, días de aprobación y despacho, plazo prometido, fotos, largo de la descripción, peso, categorías, cuotas, ubicación, antigüedad, más los seis indicadores y el índice del trimestre.
* Salida con la probabilidad de tener rendimiento alto el próximo trimestre. El umbral es 0.36.

**Índice de rendimiento (C3)**
* Entran seis indicadores, que son valoración media, porcentaje de reseñas negativas, puntualidad, tiempo de entrega, cancelación y recompra.
* Cada indicador se convierte en su percentil dentro del mismo trimestre (invirtiendo los que son mejores cuando bajan) y se promedian.
* Sale un número de 0 a 100. Es «alto» si está en la mediana o por encima.

**Recomendación (C6)**
* Entra el vendedor con su probabilidad.
* Salen hasta tres escenarios que cambian solo variables que el vendedor controla.

**Gemini (C7)**
* Entran los números ya calculados por el modelo (índice, probabilidad, factores SHAP y plan).
* Sale un texto corto en lenguaje simple. Gemini no calcula nada, solo redacta.

---

## 4. Modelos

**¿Qué modelos usaron y por qué cuatro?**
Regresión logística como base sencilla e interpretable, Random Forest, HistGradientBoosting y XGBoost, que son los más usados en la literatura para datos tabulares. Compararlos permite justificar la elección.

**¿Cómo eligieron los hiperparámetros?**
Con búsqueda en rejilla (GridSearchCV) y validación cruzada estratificada de 5 pliegues, usando F1 como criterio y semilla 42. En vendedores los pliegues se arman por vendedor para que uno mismo no aparezca a la vez en entrenamiento y validación.

**¿Qué es la validación cruzada?**
Se divide el entrenamiento en 5 partes. Se entrena con 4 y se valida con la que queda, cinco veces, y se promedia. Así el resultado no depende de una sola división.

**¿Cómo evitaron la fuga de información?**
El conjunto de prueba se separa primero y solo se usa una vez al final. Todo el preprocesamiento va dentro de un Pipeline que se ajusta en cada pliegue. En vendedores la prueba es temporal, es decir, se entrena con el pasado y se evalúa con trimestres posteriores.

**¿Cómo manejaron el desbalance?**
Solo el 15.6 % de las sesiones compra. Usamos pesos de clase (class_weight = balanced) y en XGBoost scale_pos_weight = 5.40, que es la cantidad de negativos por cada positivo.

**¿Por qué el umbral no es 0.5?**
Porque con clases desbalanceadas 0.5 no es el mejor punto. Elegimos el umbral que maximiza F1 usando predicciones fuera de pliegue del entrenamiento, sin tocar la prueba.

**¿Qué es XGBoost en palabras simples?**
Muchos árboles de decisión pequeños entrenados uno tras otro, donde cada árbol corrige los errores de los anteriores. La predicción es la suma de todos los árboles pasada por una función sigmoide para obtener una probabilidad.

**¿Y Random Forest?**
Muchos árboles entrenados en paralelo con muestras y variables al azar, y la predicción es el promedio de sus votos.

**¿Si Random Forest ganó en S1, por qué la página usa XGBoost?**
Porque las diferencias entre modelos no son significativas, ya que los intervalos de confianza se superponen (XGBoost tuvo F1 de 0.678 frente a 0.691). XGBoost se exporta en árboles pequeños que la página puede recorrer, y con ellos se calcula SHAP exacto (TreeSHAP) directamente en el navegador.

**¿Cómo predice la página sin servidor?**
En Python exportamos los árboles de XGBoost a JSON. La página en JavaScript recorre cada árbol, suma las hojas y aplica la sigmoide. Verificamos que la diferencia con Python es menor que 3 × 10⁻⁷.

**¿Qué preprocesamiento hicieron?**
Eliminación de duplicados, imputación con la mediana, log(1 + x) para variables sesgadas como conteos y tiempos, One-Hot para categorías y escalado solo para la regresión logística, porque los árboles no lo necesitan.

---

## 5. Métricas

**Matriz de confusión (Random Forest en S1, 2 441 sesiones de prueba)**
* 280 compras detectadas (verdaderos positivos).
* 102 compras no detectadas (falsos negativos).
* 148 falsas alarmas (falsos positivos).
* 1 911 no compras bien clasificadas (verdaderos negativos).

**Definiciones en simple**
* **Exactitud (accuracy).** De todos los casos, cuántos acertó. No la usamos para elegir porque con 84 % de no compras un modelo que diga siempre «no compra» ya tendría 84 %.
* **Precisión.** De los que el modelo dijo «compra», cuántos compraron de verdad. VP / (VP + FP). En S1 fue 0.654.
* **Recall o sensibilidad.** De los que compraron de verdad, cuántos detectó. VP / (VP + FN). En S1 fue 0.733.
* **F1.** Equilibra precisión y recall con su media armónica, 2PR / (P + R). Fue la métrica para elegir modelos. En S1 fue 0.691.
* **ROC-AUC.** Probabilidad de que el modelo ponga a un caso positivo por encima de uno negativo. 0.5 es azar y 1 es perfecto. No depende del umbral. En S1 fue 0.931.
* **PR-AUC.** Resume la curva de precisión contra recall. Es más honesta cuando la clase positiva es minoritaria. El azar daría 0.156 (la proporción de compras) y obtuvimos 0.735.
* **Brier.** Error cuadrático medio de las probabilidades. Mientras más bajo, mejor calibradas. En vendedores estuvo cerca de 0.24.
* **Intervalo de confianza al 95 %.** Calculado con bootstrap (1 000 remuestreos de la prueba). Indica cuánto podría variar la métrica.

**Resultados principales**

| Experimento | Qué prueba | Mejor modelo | Resultado |
|---|---|---|---|
| S1 | Sesiones con las 17 variables | Random Forest | F1 0.691, ROC-AUC 0.931, PR-AUC 0.735 |
| S2 | Sesiones sin PageValues | XGBoost | F1 0.434, ROC-AUC 0.787 |
| S3 | Prueba temporal (nov. y dic.) | Regresión logística | F1 0.622, ROC-AUC entre 0.825 y 0.842 |
| V1 | Rendimiento del vendedor en t + 1 | Random Forest | ROC-AUC 0.636, F1 0.660 |

**¿Por qué quitaron PageValues?**
Porque resume el valor de las páginas que vio el usuario antes de una compra y casi delata la respuesta. Sin ella el F1 baja de 0.691 a 0.434. S2 representa una predicción temprana, que es más realista para una MYPE que quiere actuar durante la visita.

**¿Por qué el resultado de vendedores es bajo?**
Porque predecir el futuro de un negocio es más difícil que predecir una compra. Depende de cosas que los datos no ven, como demanda, competencia o estrategia. Aun así supera a la línea base de repetir la etiqueta actual (ROC-AUC 0.597). En este escenario el F1 engaña, porque decir siempre «alto» ya da 0.649, por eso miramos ROC-AUC.

---

## 6. Explicabilidad (XAI)

**¿Qué es SHAP?**
Reparte la predicción entre las variables según los valores de Shapley de teoría de juegos. El valor base más la suma de las contribuciones da exactamente la predicción en log-odds. Sirve para un caso (local) y, promediando, para todo el modelo (global).

**¿Qué salió con SHAP?**
* En sesiones domina PageValues (2.10), seguida del mes (1.17) y la tasa de salida (0.43).
* En vendedores pesan más el tiempo de entrega (0.31), los días hasta despachar (0.27) y las cuotas de pago (0.14). Es decir, la logística.

**¿SHAP indica causas?**
No. Muestra asociaciones que aprendió el modelo. Por eso el tablero registra las acciones y compara el trimestre siguiente.

**¿Qué es DiCE?**
Genera contrafactuales, es decir, el cambio más pequeño en las entradas que haría que el modelo prediga «alto». Lo restringimos a seis variables que el vendedor controla.
* Días de despacho, plazo prometido y flete sobre precio solo pueden bajar.
* Fotos y largo de la descripción solo pueden subir.
* El precio puede moverse 20 % arriba o abajo.

**Métricas de DiCE (100 vendedores con predicción baja)**
* Encontró contrafactuales para 24 de 100, con 71 contrafactuales en total.
* Validez de 100 %, es decir, todos superan el umbral.
* Factibilidad de 100 %, porque todos respetan los rangos.
* Esparsidad de 2.04, el número medio de variables cambiadas.
* Proximidad de 1.13, la distancia al caso original normalizada por MAD.
* Diversidad de 0.46, la distancia entre contrafactuales del mismo caso.
* La probabilidad media subió de 32.1 % a 51.5 %.

**¿Por qué solo 24 de 100?**
Porque para el resto ningún cambio realista en las variables controlables alcanza el umbral. Su problema depende de otras cosas, y eso también es información útil.

---

## 7. Gemini

**¿Para qué lo usan?**
Para traducir los números del modelo a una explicación corta para el dueño. No predice ni calcula, solo redacta con los datos que le damos.

**¿Qué modelo y cómo se conecta?**
La página llama a la API de Gemini (método generateContent) y elige automáticamente un modelo Gemini Flash disponible, empezando por la versión Lite porque tiene más cuota gratuita.

**¿Y la seguridad de la clave?**
Cada usuario pega su propia clave. Se guarda solo en su navegador y nunca está en el código ni en GitHub.

**¿Puede inventar cosas?**
El texto que se le envía tiene todos los números y la instrucción de no inventar datos. En la Vista técnica, C7 muestra exactamente qué se le envía.

---

## 8. Preguntas difíciles que conviene tener listas

* **¿Cuál es el aporte frente a otros trabajos?** Ningún trabajo revisado cubre los siete componentes. Los demás predicen o explican, pero no miden el rendimiento de la empresa, no dicen qué cambiar con variables controlables ni hacen seguimiento (Tabla 9 del artículo).
* **¿Cuáles son las limitaciones?** Los datos no son de MYPES de Lima, el índice usa pesos iguales, SHAP y DiCE muestran asociaciones y no causas, DiCE encuentra solución en 24 % de los casos y el registro de acciones vive solo en el navegador.
* **¿Qué harían después?** Validar con MYPES reales de Lima (Capa 2), agregar conversión y abandono de carrito al índice, guardar el historial en una base de datos y reentrenar periódicamente.
* **¿Cuánto tarda en entrenar?** S1 a S3 tardaron 7.6 minutos y V1 3.8 minutos, en un Xeon de 2 núcleos con 8 GB de RAM.

---

## 9. Cifras para memorizar

| Dato | Valor |
|---|---|
| Sesiones UCI tras limpiar | 12 205 (15.6 % compra) |
| Vendedor-trimestres Olist | 3 788 de 1 435 vendedores |
| Pares t a t + 1 | 2 238 (1 297 entrenamiento, 941 prueba) |
| Mejor F1 en sesiones | 0.691 (Random Forest, S1) |
| F1 sin PageValues | 0.434 |
| ROC-AUC en vendedores | 0.636 |
| DiCE | 24 de 100, validez 100 %, 2.04 cambios |
| Umbrales en la página | 0.62 sesiones y 0.36 vendedores |
| Diferencia navegador y Python | menor que 3 × 10⁻⁷ |
