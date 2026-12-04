# Introducción

Las áreas de compras y calidad suelen tener los datos de sus proveedores, pero no una forma ágil de preguntarles. Este proyecto parte de la aplicación de Supplier Risk Management de Supply Chain Solutions, una empresa ficticia cuya tabla publica más de 17,000 registros que nadie puede interrogar en lenguaje natural. A lo largo del certificado se construyó, por etapas, un asistente para resolverlo: en el Avance 1, un chatbot basado en reglas; en el Avance 2, un clasificador estadístico de intenciones y un clasificador visual de cajas de cartón con ResNet50. Este documento presenta la versión final, que integra esos componentes en una aplicación web desplegable, coordinados por un agente inteligente y expuestos mediante una API REST.

La solución final permite a un analista consultar el riesgo de un proveedor escribiendo una pregunta, y a un inspector de recibo adjuntar la foto de una caja para obtener un dictamen, vincularlo con el proveedor y recibir una propuesta de acción que él mismo debe confirmar. El énfasis del proyecto no está solo en que cada modelo funcione, sino en que el conjunto sea utilizable, observable y honesto sobre lo que no sabe.

El documento sigue la estructura solicitada: problema, arquitectura, módulos de procesamiento de lenguaje natural y visión por computadora, agente, desarrollo web, API, despliegue, resultados, consideraciones éticas y conclusiones con el plan de mejoras. Todas las cifras que se reportan provienen de ejecuciones del código incluido en el repositorio, y los archivos de evidencia que las respaldan se encuentran en la carpeta evidencias.

## Cambios respecto a los avances

El enfoque del proyecto se mantiene. Para la versión final se corrigieron o ampliaron los siguientes elementos:

| Elemento | En los avances | En la versión final |
|---|---|---|
| Ejecución | Scripts y Google Colab | Aplicación web con API REST |
| Modelo visual | Keras, 215 MB, requiere TensorFlow | TFLite cuantizado, 23.9 MB |
| Dictamen de una foto | Sugerencia fija de texto | Decisión de un agente con plan, memoria y confirmación humana |
| Errores | Mensajes del chatbot | Validación, códigos HTTP, límite de peticiones y bitácora |
| Pruebas automáticas | 36 | 51 |

**Tabla 1.** Correcciones y ampliaciones de la versión final.

# Descripción del problema

## Situación actual

La tabla de proveedores contiene los métricos de calidad, entrega y salud financiera, un desempeño global, una bandera de riesgo y el gasto anual. El dato está, pero responder preguntas operativas exige filtrar y ordenar a mano.

| Síntoma | Consecuencia operativa |
|---|---|
| Más de 17,000 registros en una sola tabla | El analista no sabe por dónde empezar a revisar |
| La bandera de riesgo indica el estado, no su causa | No se sabe qué componente arrastró el puntaje |
| El desglose del cálculo está disperso | Reconstruir un puntaje toma minutos por proveedor |
| El riesgo no está cruzado con el gasto | Un proveedor en rojo con poco gasto pesa igual que uno crítico |
| La evidencia de recibo vive fuera del sistema | Una caja dañada tarda en reflejarse en la calidad del proveedor |

**Tabla 2.** Síntomas del problema y su consecuencia.

El último síntoma justifica el componente visual. El métrico de calidad se calcula en 45 % con partes por millón (PPM) de defectos, 25 % con no conformidades (NC) abiertas y 30 % con el puntaje de auditoría. Una NC nace, con frecuencia, de una inspección de recibo: alguien ve una caja golpeada y levanta el reporte.

## Objetivo

**Objetivo general.** Implementar, desplegar y validar una aplicación web inteligente que permita consultar y priorizar el riesgo de proveedores en lenguaje natural, inspeccionar visualmente las cajas recibidas y coordinar ambas capacidades mediante un agente inteligente.

**Objetivos específicos:**

- Integrar el chatbot y el clasificador visual bajo un agente híbrido con memoria y política de decisión explícita.
- Exponer la inferencia mediante una API REST en Flask con validación y manejo de errores.
- Ofrecer una interfaz en Streamlit adecuada para un analista o inspector.
- Desplegar la aplicación a partir de un repositorio de GitHub y obtener una URL pública.
- Medir desempeño, probar la aplicación integrada y analizar sus implicaciones éticas.

## Usuarios

| Usuario | Qué necesita |
|---|---|
| Analista de Supplier Risk | Saber por qué un proveedor está en rojo y qué componente lo arrastra |
| Category Manager | Ver qué proveedores de su categoría concentran riesgo y gasto |
| Supplier Quality Engineer | Detalle de calidad y evidencia de daños en recibo |
| Inspector de recibo | Dictaminar rápido una caja y saber qué hacer con ella |
| Dirección de Supply Chain | Dinero expuesto y casos que deben escalarse |

**Tabla 3.** Usuarios de la solución.

El inspector de recibo es un usuario que se hizo explícito al integrar la visión: no consulta indicadores, sino que toma una foto y necesita una respuesta corta y accionable.

## Alcance

**Dentro del alcance:** consultas en español sobre 400 proveedores sintéticos con la estructura de datos real; 13 intenciones conversacionales; clasificación binaria de cajas de cartón (íntegra o con daño); agente que propone acciones; API REST; interfaz web; despliegue público con fines académicos; monitoreo básico.

**Fuera del alcance:** conexión con sistemas productivos, escritura en el sistema de calidad, autenticación de usuarios, clasificación del tipo o gravedad del daño, detección de objetos distintos de cajas y predicción de la bandera de riesgo, que el asistente consume ya calculada.

# Arquitectura general

La solución se organiza en capas con responsabilidades separadas. La interfaz no contiene lógica de inferencia: envía solicitudes HTTP a la API. La API valida la entrada, localiza la sesión y entrega la petición al agente, que decide qué componentes invocar. Los modelos y los datos de proveedores se cargan una sola vez y se comparten entre sesiones como recursos de solo lectura; la memoria de la conversación, en cambio, es propia de cada usuario.

![Diagrama de arquitectura final](figuras/arquitectura-final.png)

**Figura 1.** Arquitectura final de la aplicación.

| Capa | Tecnología | Archivo | Responsabilidad |
|---|---|---|---|
| Interfaz | Streamlit | app.py | Capturar texto y foto, mostrar dictamen, plan y métricas |
| Servicio | Flask | api/server.py | Validar, enrutar, manejar sesiones y errores |
| Agente | Python | src/agent.py | Decidir y coordinar |
| NLP | NLTK y scikit-learn | src/multimodal.py, src/text_classifier.py | Intención, entidades y contexto |
| Visión | TFLite | src/vision_lite.py | Preprocesar la foto y estimar el daño |
| Conocimiento | pandas | src/knowledge_base.py, src/rules.py | Datos de proveedores y reglas de negocio |
| Monitoreo | Python | src/monitoring.py | Contadores, latencias, errores y bitácora |

**Tabla 4.** Módulos de la solución.

## Flujo de coordinación

Una solicitud recorre el sistema en este orden:

1. El usuario escribe un mensaje, adjunta una foto o hace ambas cosas en la interfaz.
2. Streamlit envía un POST al punto de acceso /agent con el identificador de sesión.
3. La API comprueba la frecuencia de peticiones, el tamaño, el formato real de la imagen y la longitud del texto.
4. La API recupera el agente de la sesión y le entrega las entradas ya validadas.
5. El agente determina si basta una respuesta reactiva o si debe deliberar.
6. El chatbot interpreta la intención y las entidades; si hay foto, el modelo visual estima la probabilidad de daño.
7. En la ruta deliberativa, el agente consulta el riesgo del proveedor, revisa su memoria y aplica la política de decisión.
8. La API devuelve un JSON con la respuesta, la capa que la produjo, el plan seguido y, si aplica, la acción pendiente de confirmar.

La dependencia es en un solo sentido: la interfaz conoce la API, la API conoce el agente y el agente conoce los modelos. Ningún modelo sabe que existe una interfaz web, lo que permite sustituirlos sin reescribirla.

# Módulo de NLP

## Datos de entrenamiento

El conjunto de intenciones tiene 896 mensajes en 13 intenciones, generados a partir de 442 plantillas escritas a mano en registro formal, telegráfico, coloquial y mezclado con inglés. Cada plantilla se instancia hasta tres veces con números de proveedor, unidades y métricos del dataset, con semilla fija para que el archivo sea reproducible.

La partición se hace por plantilla y no por mensaje. Tres instancias de la misma plantilla son casi idénticas; si se repartieran entre entrenamiento y prueba, el modelo reconocería la frase en lugar de generalizarla. Con GroupShuffleSplit quedan 675 mensajes para entrenar y 221 para probar, sin plantillas en común.

## Preprocesamiento

| Etapa | Técnica | Ejemplo sobre «¿Por qué bajó el Quality de 104823 en Metals?» |
|---|---|---|
| 1 | Normalización | por que bajo el quality de 104823 en metals |
| 2 | Tokenización | por, que, bajo, el, quality, de, 104823, en, metals |
| 3 | Eliminación de stopwords | bajo, quality, 104823, metals |
| 4 | Stemming en español | baj, quality, 104823, metals |
| 5 | Enmascarado de entidades | baj, quality, numx, unidadx |

**Tabla 5.** Pipeline de preprocesamiento de texto.

Se conservan nueve palabras que normalmente se eliminarían (no, sin, mas, menos, mayor, menor, arriba, abajo, entre) porque en este dominio cambian el significado. El enmascarado evita que cada número de proveedor sea un término distinto: el identificador dice de quién se pregunta, no qué se pregunta.

## Representación y clasificación

El texto se vectoriza con TF-IDF de unigramas y bigramas, con un vocabulario de 950 términos. Se compararon Bag of Words y TF-IDF con Naive Bayes y SVM lineal:

| Representación | Modelo | Exactitud | F1 macro | F1 en validación cruzada |
|---|---|---|---|---|
| Bag of Words | Naive Bayes | 77.8 % | 75.9 % | 71.3 % |
| Bag of Words | SVM lineal | 80.5 % | 79.2 % | 77.4 % |
| TF-IDF | Naive Bayes | 71.0 % | 67.8 % | 63.4 % |
| TF-IDF | SVM lineal | 79.2 % | 78.7 % | 75.0 % |

**Tabla 6.** Comparación de representaciones y clasificadores.

El SVM supera a Naive Bayes en ambas representaciones. Entre Bag of Words y TF-IDF con SVM la diferencia es menor que la variación entre pliegues; se eligió TF-IDF con SVM por su menor varianza.

## Diálogo

El modo por defecto es híbrido: cada intención combina, en partes iguales, el puntaje del SVM y el de las reglas del Avance 1. El modelo tolera redacciones nuevas; las reglas aportan el conocimiento de las entidades. El chatbot conserva el contexto (si se pregunta por un proveedor y luego «¿y el desglose de quality?», entiende que habla del mismo), pide los datos que faltan y responde con la cifra y la fuente. Si la confianza no alcanza el umbral de 0.40, reconoce que no entendió y orienta al usuario.

# Módulo de visión por computadora

## Conjunto de imágenes

Se utiliza el conjunto público Cardboard Box Anomaly Detection (Gabriel8, 2025), con licencia CC BY-NC-SA 4.0. Contiene 553 fotografías de 43 cajas físicas tomadas con dos teléfonos en tres lugares: 167 fotos de 14 cajas íntegras y 386 fotos de 29 cajas con anomalía. La clase con daño es la positiva, porque lo costoso es no detectarlo.

La partición se hace por caja completa, ya que cada una aparece en unas 13 fotos; así el modelo se evalúa sobre cajas que nunca vio.

| Conjunto | Cajas íntegras | Cajas dañadas | Fotos íntegras | Fotos dañadas |
|---|---|---|---|---|
| Entrenamiento | 8 | 17 | 106 | 212 |
| Validación | 3 | 6 | 34 | 89 |
| Prueba | 3 | 6 | 27 | 85 |

**Tabla 7.** Partición del conjunto de imágenes por caja.

![Muestras del conjunto de imágenes](../evidencias/muestras-dataset.png)

**Figura 2.** Muestras: fila superior íntegras, fila inferior con anomalía.

## Modelo y entrenamiento

La red es ResNet50 preentrenada en ImageNet (He et al., 2016) con una cabeza de agrupamiento global, Dropout de 0.3 y una salida sigmoide que estima la probabilidad de que la caja esté íntegra. El aumento de datos (giro, rotación, zoom, brillo y contraste) se aplica solo al entrenar y el desbalance se compensa con pesos de clase. El entrenamiento tiene dos fases: primero la cabeza con el cuerpo congelado y después el ajuste fino del último bloque convolucional con una tasa de aprendizaje de 0.00001.

![Curvas de entrenamiento](../evidencias/curvas-entrenamiento.png)

**Figura 3.** Pérdida y exactitud por época.

## Umbral de decisión

Con el umbral convencional de 0.5 el modelo dejaba pasar 21 de 85 fotos dañadas. Como dejar pasar una caja dañada cuesta más que revisar una sana, se eligió en validación el umbral más alto que todavía detecta al menos 90 % de las dañadas: 0.82 sobre la probabilidad de caja íntegra. En términos prácticos, se alerta desde 18 % de probabilidad de daño.

## Optimización para producción

El modelo original pesa 215 MB, por encima del límite de 100 MB por archivo de GitHub, y requiere instalar TensorFlow completo. Se convirtió a TFLite con cuantización de rango dinámico, retirando del grafo las capas de aumento, que no participan en la inferencia. El preprocesamiento se reimplementó con NumPy para igualar el redimensionamiento del entrenamiento, y se corrige la orientación de las fotos de celular. La conversión se verificó sobre las mismas 112 fotos de prueba.

| Métrica | Modelo original | Modelo cuantizado |
|---|---|---|
| Tamaño | 215 MB | 23.9 MB |
| Exactitud | 87.5 % | 86.6 % |
| Precisión (daño) | 96.1 % | 94.9 % |
| Recall (daño) | 87.1 % | 87.1 % |
| F1 (daño) | 91.4 % | 90.8 % |
| ROC-AUC | 0.959 | 0.957 |

**Tabla 8.** Efecto de la cuantización.

Ambos modelos coinciden en 95.5 % de las fotos. Se aceptó la pérdida de un punto de exactitud, una falsa alarma adicional, a cambio de un archivo nueve veces más pequeño que conserva íntegra la detección de daño.

# Arquitectura del agente inteligente

## Elección del tipo de agente

Se eligió un agente híbrido. Un agente puramente reactivo respondería bien a las consultas, pero no podría decidir qué hacer con una caja, porque esa decisión depende del dictamen, del proveedor, de su riesgo y de lo ocurrido antes. Un agente puramente deliberativo gastaría un plan completo en contestar un saludo. La arquitectura híbrida reserva la deliberación para los casos que la necesitan.

## Percepción, memoria, meta y política

Siguiendo el modelo funcional del Tema 11, la acción depende de la observación, la memoria, la meta y la política:

- **Observación:** texto del usuario, foto y probabilidad de daño estimada.
- **Memoria:** último proveedor mencionado, contexto conversacional, inspecciones de la sesión y acción pendiente.
- **Meta:** que ninguna caja dañada pase sin ser revisada y que cada hallazgo quede ligado a su proveedor.
- **Política:** tabla de decisión explícita, sin aprendizaje, que se puede leer y auditar.

![Flujo del agente híbrido](figuras/flujo-agente.png)

**Figura 4.** Flujo de decisión del agente híbrido.

## Capa reactiva

Aplica reglas de condición y acción de efecto inmediato: rechaza entradas vacías o de más de 500 caracteres, atiende las órdenes de confirmar o cancelar, responde las consultas informativas mediante el chatbot y, si el modelo visual no está disponible, sigue funcionando solo con texto.

## Capa deliberativa

Se activa con una foto o con un seguimiento sobre una foto anterior. Ejecuta un plan: percibir, identificar al proveedor, consultar su riesgo, revisar la memoria, decidir y proponer. El nivel de daño se divide en tres zonas: daño (el modelo marca anomalía con probabilidad de 50 % o más), duda (anomalía con menos de 50 % o caja íntegra con más de 10 % de probabilidad de daño) e íntegra.

| Condición | Acción propuesta | Requiere confirmación |
|---|---|---|
| Íntegra | Aceptar la recepción | No |
| Duda | Apartar y pedir inspección humana | No |
| Daño sin proveedor identificado | Retener y pedir el proveedor | No |
| Daño, sin agravantes | Retener y levantar NC | Sí |
| Daño y riesgo alto, prioridad alta o crítica, o daño previo en la sesión | Retener, levantar NC y escalar a compras | Sí |

**Tabla 9.** Política de decisión del agente.

La prioridad proviene de la matriz de riesgo por gasto ya definida en el Avance 1. Cuando falta el proveedor, el agente no descarta la foto: la recuerda y completa el plan cuando el usuario da el número.

## Autonomía limitada

El agente propone, pero no ejecuta acciones con consecuencias. Retener y levantar una NC exige que la persona confirme; el resultado es un borrador dentro de la sesión que no modifica ningún dato. La persona también puede cancelar, y ese desacuerdo queda registrado como una cancelación en las métricas, una señal útil para vigilar la calidad de las propuestas. Cada respuesta deliberativa incluye la traza de pasos, visible en la interfaz bajo «¿Por qué?».

El agente no aprende en línea. El aprendizaje por refuerzo se descartó para esta versión porque no existe una señal de recompensa confiable ni volumen de interacciones, y porque una política que se ajusta sola sería difícil de auditar en una decisión que afecta la evaluación de un proveedor.

# Desarrollo web

## Interfaz en Streamlit

La interfaz se diseñó para dos formas de trabajo: preguntar y fotografiar. Tiene tres pestañas (Asistente, Monitoreo y Acerca y limitaciones) y un panel lateral con ejemplos.

Las figuras 5 a 7 muestran la aplicación en funcionamiento.

## Experiencia de usuario en el dominio

| Principio | Cómo se aplica |
|---|---|
| Claridad | Un solo cuadro de entrada que acepta texto y foto |
| Retroalimentación | Dictamen con color, barra de probabilidad y tiempo de respuesta |
| Transparencia | Aviso permanente de que responde una IA y plan del agente desplegable |
| Control del usuario | Botones para confirmar, cancelar y borrar la sesión |
| Prevención de errores | Solo admite JPG y PNG de hasta 5 MB y textos de 500 caracteres |
| Privacidad | Aviso de no subir personas ni datos confidenciales |
| Facilidad de evaluación | Fotos de ejemplo tomadas del conjunto de prueba |

**Tabla 10.** Principios de diseño aplicados.

El historial conversacional se conserva en el estado de sesión de Streamlit y la dirección de la API se resuelve una sola vez mediante la caché de recursos, de modo que los modelos no se recargan en cada interacción.

![Inicio y consulta](../evidencias/capturas/par-inicio-chat.png)

**Figura 5.** Pantalla inicial con el aviso de IA (izquierda) y consulta de un proveedor (derecha).

![Inspección de una caja dañada](../evidencias/capturas/03-inspeccion.png)

**Figura 6.** Inspección de una caja dañada con el plan del agente.

![Confirmación y caja íntegra](../evidencias/capturas/par-confirmacion-integra.png)

**Figura 7.** Confirmación humana con borrador de NC (izquierda) y caja íntegra (derecha).

# API REST

## Puntos de acceso

La API en Flask separa la inferencia de la presentación y permite que otros clientes, no solo la interfaz, usen los modelos.

| Método y ruta | Entrada | Salida |
|---|---|---|
| GET /health | Ninguna | Estado del servicio y de los modelos |
| GET /metrics | Ninguna | Contadores, latencias y errores |
| POST /chat | JSON con message y session_id | Respuesta, intención, confianza y sesión |
| POST /predict-image | Archivo image | Clase, probabilidad de daño, nivel y umbral |
| POST /agent | message, image y session_id | Respuesta, capa, acción, plan y confirmación |
| DELETE /session/{id} | Ninguna | Confirmación del borrado |

**Tabla 11.** Puntos de acceso de la API.

Ejemplo de uso del clasificador desde una terminal:

```
curl -F "image=@data/ejemplos/caja_dano.jpg" http://127.0.0.1:5001/predict-image

{"archivo": "caja_dano.jpg", "clase": "bad", "nivel": "dano",
 "p_dano": 1.0, "umbral_good": 0.82,
 "modelo": "resnet50_cajas_q.tflite", "request_id": "…"}
```

## Validación y manejo de errores

La API no confía en la extensión del archivo: abre la imagen, comprueba que sea JPEG o PNG, limita la cantidad de píxeles y la decodifica por completo para detectar archivos truncados. El nombre se sanea antes de usarlo. Todos los errores devuelven un JSON con un mensaje comprensible y un identificador de petición, sin exponer detalles internos.

| Situación | Código | Respuesta al usuario |
|---|---|---|
| Texto vacío, demasiado largo o cuerpo inválido | 400 | Qué dato corregir |
| Archivo que no es una imagen JPG o PNG | 415 | Formato no admitido |
| Archivo mayor de 5 MB | 413 | Límite de tamaño |
| Más de 60 peticiones por minuto | 429 | Esperar un minuto |
| Ruta o método incorrectos | 404 o 405 | Ruta no encontrada |
| Modelo visual no disponible | 503 | El resto del servicio sigue activo |
| Fallo no previsto | 500 | Mensaje genérico; el detalle va a la bitácora |

**Tabla 12.** Manejo de errores.

En la interfaz, un tiempo de espera de 30 segundos y la captura de fallas de red evitan que el usuario vea trazas de error.

## Sesiones y monitoreo

Cada sesión tiene su propio agente, protegido por un candado, y expira a los 30 minutos sin uso; hay un máximo de 200 sesiones. El módulo de monitoreo cuenta peticiones por ruta y estado, calcula latencia media y percentil 95, tasa de respuestas no entendidas, probabilidad media de daño y acciones del agente, y guarda los últimos errores. La probabilidad media de daño sirve como indicador temprano de cambio en los datos de entrada. La bitácora registra metadatos, nunca el texto ni la imagen.

![Panel de monitoreo](../evidencias/capturas/06-monitoreo.png)

**Figura 8.** Panel de monitoreo dentro de la aplicación.

# Despliegue en la nube

## Estrategia

El repositorio de GitHub es la fuente del despliegue. Streamlit Community Cloud lee el archivo app.py y las dependencias de requirements.txt, y publica la aplicación en una URL permanente. Como esa plataforma ejecuta un solo proceso por aplicación, la interfaz levanta la API de Flask en un hilo interno que escucha únicamente en la propia máquina y le habla por HTTP. Si se define la variable API_URL, la interfaz usa una API externa sin cambiar el código, lo que permite separar ambos servicios más adelante.

Cloudflare Tunnel se usa para exponer la API REST a clientes externos: el script scripts/tunel.sh inicia Flask en el equipo local y abre un túnel con una URL temporal. No se eligió como medio principal de publicación porque la URL rápida cambia en cada arranque y depende de que el equipo permanezca encendido.

## Procedimiento

1. Subir la carpeta Proyecto-Final como raíz de un repositorio de GitHub.
2. En Streamlit Community Cloud, crear una aplicación con ese repositorio, la rama principal y el archivo app.py.
3. En las opciones avanzadas, seleccionar Python 3.12.
4. Desplegar y verificar con las fotos de ejemplo y la pestaña de monitoreo.
5. Para la API pública temporal, instalar cloudflared y ejecutar bash scripts/tunel.sh.

## Enlaces y evidencias del despliegue

| Recurso | Enlace |
|---|---|
| Repositorio de código | {{repo_url}} |
| Aplicación pública | {{app_url}} |
| API mediante Cloudflare Tunnel (temporal) | {{tunnel_url}} |
| Video de demostración | {{video_url}} |

**Tabla 13.** Enlaces de entrega.

{{capturas_despliegue}}

# Resultados

## Métricas del clasificador visual

Evaluación sobre 112 fotos de 9 cajas no vistas, con el modelo que corre en producción.

| Métrica | Valor |
|---|---|
| Exactitud | 86.6 % |
| Precisión (daño) | 94.9 % |
| Recall (daño) | 87.1 % |
| F1 (daño) | 90.8 % |
| F1 macro | 83.1 % |
| ROC-AUC | 0.957 |
| Matriz de confusión | 74 daños detectados, 11 omitidos, 4 falsas alarmas, 23 íntegras correctas |

**Tabla 14.** Métricas de clasificación de imágenes.

![Matriz de confusión del modelo original](../evidencias/matriz-confusion-vision.png)

**Figura 9.** Matriz de confusión del modelo original (Avance 2). El cuantizado difiere en una falsa alarma adicional.

![Curva ROC](../evidencias/roc-vision.png)

**Figura 10.** Curva ROC del modelo original.

## Métricas del chatbot

El clasificador TF-IDF con SVM alcanza 79.2 % de exactitud, 84.8 % de precisión macro, 77.6 % de recall macro y 78.7 % de F1 macro sobre 221 mensajes de plantillas no vistas. Además se compararon tres modos sobre dos conjuntos: los 54 mensajes con los que se afinaron las reglas y un conjunto ciego de 32 mensajes nuevos.

| Modo | 54 mensajes del Avance 1 | 32 mensajes ciegos | Dentro del dominio | Fuera del dominio |
|---|---|---|---|---|
| Reglas | 51 de 54 | 25 de 32 | 22 de 28 | 3 de 4 |
| Aprendizaje automático | 43 de 54 | 26 de 32 | 23 de 28 | 3 de 4 |
| Híbrido (en producción) | 49 de 54 | 26 de 32 | 24 de 28 | 2 de 4 |

**Tabla 15.** Aciertos de intención por modo.

![Matriz de confusión de intenciones](../evidencias/matriz-confusion-texto.png)

**Figura 11.** Matriz de confusión del clasificador de intenciones.

No hay un ganador claro: la diferencia de un mensaje en el conjunto ciego no es concluyente. El error principal es que consultar_proveedor absorbe mensajes de otras intenciones que casi solo contienen un número. El modo híbrido, además, es el que peor rechaza preguntas ajenas.

## Pruebas funcionales

Las 51 pruebas automáticas pasan: 36 heredadas de los avances y 15 nuevas sobre el agente y la API. Además se ejecutaron 16 casos contra la API en marcha.

| Caso | Descripción | HTTP | Resultado |
|---|---|---|---|
| F01 a F04 | Estado, saludo, consulta y contexto conversacional | 200 | Correctos |
| F05 | Pregunta fuera de dominio («cuánto cuesta el flete a Monterrey») | 200 | Falla |
| F06 y F07 | Clasificación visual y caja dañada sin proveedor | 200 | Correctos |
| F08 y F09 | Decisión de escalar y confirmación humana | 200 | Correctos |
| F10 y F11 | Caja dudosa y caja íntegra | 200 | Correctos |
| E01 a E05 | Archivo falso, 6 MB, texto largo, sin JSON y ruta inexistente | 4xx | Correctos |

**Tabla 16.** Resumen de pruebas funcionales: 15 de 16 correctas.

El caso F05 se reporta como falla y no se ajustaron las reglas para ocultarlo: la frase se clasifica como consulta de gasto porque comparte vocabulario con el dominio. Corregir ese ejemplo en particular no demostraría que el problema esté resuelto; la solución requiere más datos fuera de dominio y volver a medir con un conjunto nuevo.

## Desempeño

Se enviaron 100 peticiones por escenario a la API en una computadora Mac local, con distintos niveles de concurrencia. Las cifras no representan a Streamlit Community Cloud, cuyos recursos son más limitados.

| Ruta | Usuarios simultáneos | Peticiones por segundo | Latencia p50 | Latencia p95 | Errores |
|---|---|---|---|---|---|
| /chat | 1 | 300.9 | 3.3 ms | 3.6 ms | 0 |
| /chat | 10 | 218.3 | 45.7 ms | 49.1 ms | 0 |
| /chat | 20 | 205.9 | 92.9 ms | 116.6 ms | 0 |
| /predict-image | 1 | 66.9 | 14.9 ms | 15.1 ms | 0 |
| /predict-image | 10 | 71.5 | 138.8 ms | 149.6 ms | 0 |
| /predict-image | 20 | 78.4 | 242.4 ms | 269.3 ms | 0 |

**Tabla 17.** Prueba de carga.

El rendimiento total se mantiene estable al subir la concurrencia, mientras la latencia crece casi en proporción: las peticiones esperan turno. En el caso de las imágenes, el intérprete atiende una a la vez. El proceso de la API ocupó alrededor de 300 MB de memoria con los modelos cargados.

## Escalabilidad

La solución es adecuada para una demostración y un equipo pequeño, no para una operación grande. Los límites son concretos: las sesiones viven en la memoria de un proceso, por lo que no se pueden repartir usuarios entre réplicas; el modelo visual atiende una petición a la vez; y las métricas se pierden al reiniciar. Para crecer habría que llevar las sesiones a un almacén externo, separar la API en su propio servicio con varios procesos, encolar las inferencias si la demanda es irregular y enviar las métricas a un sistema como Prometheus.

## Mantenibilidad

La separación por módulos permite cambiar el modelo visual modificando un solo archivo, o la política del agente sin tocar los modelos. Las versiones de las dependencias están fijadas, las 51 pruebas detectan regresiones y los scripts regeneran el modelo cuantizado y las evidencias. Las deudas conocidas son que el chatbot concentra mucha lógica en un archivo extenso, que el modelo de texto serializado depende de la versión exacta de scikit-learn y que no hay integración continua que ejecute las pruebas en cada cambio.

# Consideraciones éticas

El análisis toma como guía las funciones del marco de gestión de riesgos de IA del NIST (2023): gobernar, mapear, medir y gestionar. El riesgo principal del dominio es que una decisión automatizada perjudique injustamente la evaluación, y por tanto el negocio, de un proveedor.

| Riesgo | Cómo podría ocurrir | Mitigación aplicada | Riesgo residual |
|---|---|---|---|
| Daño injusto a un proveedor | Una falsa alarma genera una NC que baja su calidad | Confirmación humana y borrador sin escritura | La persona podría confirmar sin revisar |
| Caja dañada aceptada | Falso negativo del modelo | Umbral conservador y zona de duda | 11 de 85 fotos dañadas no se detectaron |
| Sesgo de automatización | El inspector confía más en el modelo que en sus ojos | Probabilidad visible, aviso y plan explicado | Requiere capacitación |
| Sesgo de los datos | Entrenamiento con cajas de una sola planta | Declarado en la aplicación | Desempeño desconocido en otros contextos |
| Agravamiento acumulado | Un proveedor ya en riesgo se escala con más facilidad | Regla visible y motivo escrito | Puede reforzar una mala reputación |
| Privacidad | Fotos con personas o etiquetas con datos | No se almacenan; aviso; bitácora sin contenido | La foto viaja a servidores de terceros |
| Uso indebido de la API | Exceso de peticiones o archivos maliciosos | Validación y límite de frecuencia | No hay autenticación |
| Licencia de datos | Uso comercial de imágenes no comerciales | Atribución y uso académico | Un uso real exige otro conjunto |

**Tabla 18.** Riesgos éticos, mitigaciones y riesgo residual.

**Equidad hacia el proveedor.** La regla que escala cuando el proveedor ya está en riesgo alto es útil para priorizar, pero puede generar un círculo: a quien ya está mal se le examina y castiga más. Una operación real debería auditar periódicamente las NC propuestas y canceladas por proveedor, y ofrecer al proveedor un mecanismo para impugnar un hallazgo con la foto como evidencia.

**Explicabilidad.** La parte deliberativa es completamente explicable: la política es una tabla y cada paso queda en la traza. El dictamen visual no lo es en la misma medida. El análisis Grad-CAM del Avance 2 mostró que, en dos de tres fotos dañadas revisadas, la zona más activa caía fuera de la caja, sobre la banda o el piso. Con seis imágenes no se puede concluir que exista un atajo, pero sí es motivo suficiente para no automatizar la decisión.

![Mapas Grad-CAM](../evidencias/gradcam-vision.png)

**Figura 12.** Mapas de activación Grad-CAM del modelo visual.

**Límites del alcance visual.** El clasificador no sabe decir «esto no es una caja». Ante cualquier imagen responderá íntegra o dañada. La aplicación lo advierte y exige confirmación, pero un sistema real necesitaría detectar entradas fuera de distribución antes de dictaminar.

**Privacidad y transparencia.** La aplicación informa que responde una IA, procesa las fotos en memoria, no las guarda y permite borrar la sesión. Los datos de proveedores son sintéticos; con datos reales serían información confidencial y la URL pública sin autenticación sería inaceptable.

**Responsabilidad.** La decisión final es de la persona inspectora. Quien despliegue el sistema es responsable de vigilar sus errores, actualizar el modelo y retirar la función si el desempeño se degrada.

**Impacto laboral.** El asistente está pensado para reducir búsquedas y registro manual, no para sustituir al inspector. Usarlo para reducir la revisión humana contradiría las condiciones bajo las que se midió su desempeño.

# Conclusiones

Se implementó una aplicación web que integra procesamiento de lenguaje natural, visión por computadora y un agente híbrido para un mismo problema: entender el riesgo de proveedores y actuar sobre la evidencia que llega al recibo. La integración aporta algo que los componentes sueltos no tenían: el dictamen de una foto se convierte en una propuesta contextualizada por el riesgo y el gasto del proveedor, explicada paso a paso y sujeta a la aprobación de una persona.

En los resultados, el clasificador visual cuantizado detecta 87.1 % de las fotos dañadas con 94.9 % de precisión en cajas no vistas; el clasificador de intenciones acierta 79.2 % en redacciones nuevas; la API responde en milisegundos y sin errores en la prueba de carga local. También quedan claras las debilidades: datos de texto sintéticos, una prueba visual con solo tres cajas íntegras, dificultad para rechazar preguntas ajenas cercanas al dominio y una arquitectura de un solo proceso.

La principal lección es que llevar un modelo a una aplicación obliga a decisiones que el entrenamiento no plantea: el tamaño del archivo, el formato de las entradas reales, qué hacer cuando algo falla, quién decide y cómo se explica la decisión. La cuantización, la validación de entradas y la confirmación humana resultaron tan importantes para la utilidad del sistema como la exactitud de los modelos.

## Plan de mejoras futuras

| Prioridad | Mejora | Cómo se verificaría | Plazo estimado |
|---|---|---|---|
| 1 | Recoger mensajes reales de analistas y ejemplos fuera de dominio; reentrenar | Nuevo conjunto ciego de al menos 200 mensajes | 1 mes |
| 2 | Ampliar el conjunto visual, sobre todo con cajas íntegras y fotos de recibo real | Recall de daño de 90 % o más con intervalo de confianza | 1 a 3 meses |
| 3 | Detectar imágenes que no son cajas antes de dictaminar | Tasa de rechazo sobre imágenes ajenas | 1 mes |
| 4 | Recortar o segmentar la caja para eliminar el entorno | Grad-CAM concentrado en la caja | 3 meses |
| 5 | Autenticación, roles y registro de quién confirma cada NC | Pruebas de acceso y auditoría | 3 meses |
| 6 | Sesiones y métricas en almacenes externos; API separada con réplicas | Prueba de carga con varias réplicas | 3 a 6 meses |
| 7 | Integración continua que ejecute pruebas en cada cambio | Ejecución automática en GitHub | 1 semana |
| 8 | Clasificar tipo y gravedad del daño | Métricas por clase | 6 meses |
| 9 | Integrar con el sistema de calidad, conservando la confirmación humana | Piloto controlado | 6 meses o más |

**Tabla 19.** Plan de mejoras.

# Referencias

Bird, S., Klein, E., & Loper, E. (2009). Natural language processing with Python. O'Reilly Media.

Cloudflare. (2026). Cloudflare Tunnel: Quick tunnels. https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/

Gabriel8. (2025). Cardboard box anomaly detection [Conjunto de datos]. Hugging Face. https://huggingface.co/datasets/Gabriel8/cardboard-box-anomaly-detection

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. IEEE Conference on Computer Vision and Pattern Recognition, 770-778. https://doi.org/10.1109/CVPR.2016.90

National Institute of Standards and Technology. (2023). Artificial Intelligence Risk Management Framework (AI RMF 1.0). https://www.nist.gov/itl/ai-risk-management-framework

Pallets Projects. (2025). Flask documentation. https://flask.palletsprojects.com/

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., … Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. IEEE International Conference on Computer Vision, 618-626. https://doi.org/10.1109/ICCV.2017.74

Streamlit. (2026). Streamlit documentation. https://docs.streamlit.io/

TensorFlow. (2024). Post-training quantization. https://www.tensorflow.org/lite/performance/post_training_quantization

Universidad Tecmilenio. (2026). Desarrollo de aplicaciones con inteligencia artificial: Temas 11 a 14 [Material del curso CC.MBIA2602FLE.105.202665.1].
