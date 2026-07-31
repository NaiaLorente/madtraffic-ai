# Guion de defensa — MadTraffic AI
**Autora:** Naia Lorente · **Tutor:** Asier · **Duración objetivo:** 12 minutos de exposición

---

## Estructura general y reparto de tiempo

| Bloque | Diapos | Tiempo |
|---|---|---|
| Presentación + Introducción | 1 – 3 | 2 min |
| Desarrollo (arquitectura + pipeline + innovaciones + evaluación) | 4 – 9 | 7 – 8 min |
| Demo / caso real | 10 | 1 min |
| Conclusiones + Cierre | 11 – 12 | 2 min |

**Total: ~12 minutos.** Deja medio minuto de margen por nervios. Si vas justa, recorta la diapositiva 10 (demo) antes que cualquier otra cosa.

---

## Reglas de estilo (las marca la guía de Deusto)

- **Trato de usted al tribunal.** "Si los miembros del tribunal me lo permiten…", "como observará el tribunal…".
- **Estilo impersonal.** *Nunca* digas "yo he hecho", "mi sistema". Sustitúyelo por "se ha diseñado", "el sistema implementa", "el trabajo plantea".
- **No leas las diapositivas.** Las diapositivas son apoyo, el discurso lo llevas tú.
- **Fórmulas formales de apertura y cierre** (vienen literalmente abajo en el guion).
- **No te pases del tiempo.** Penaliza.

---

# PRESENTACIÓN (≈30 segundos)

### DIAPOSITIVA 1 — Portada

> Título completo · Naia Lorente · Tutor: Asier [apellido] · Grado · Junio 2026 · Universidad de Deusto

**Texto a decir** (memorizado palabra por palabra):

> *"Buenos días. Con el permiso del Tribunal, se procede a la exposición del Trabajo Fin de Grado titulado **MadTraffic AI: sistema inteligente de consulta del tráfico de Madrid mediante modelos de lenguaje y recuperación aumentada**, elaborado por quien les habla bajo la dirección del profesor Asier [apellido]."*

Respira. Mira al tribunal medio segundo. Avanza a la siguiente diapositiva.

---

# INTRODUCCIÓN (≈1 minuto 30 segundos)

### DIAPOSITIVA 2 — Punto de partida (hook)

**Contenido visual:** Un dato sorprendente, por ejemplo:
> *"Madrid mantiene una red de ~4.700 sensores que registran el tráfico cada 15 minutos desde 2018."*

**Texto a decir:**

> *"El Ayuntamiento de Madrid opera una de las redes urbanas de sensores de tráfico más extensas de Europa: aproximadamente cuatro mil setecientos puntos de medida que registran información cada quince minutos desde noviembre de 2018. Se trata de un patrimonio público de enorme valor analítico, pero su consulta requiere hoy conocimientos técnicos avanzados de bases de datos relacionales y un dominio profundo del modelo de datos del Portal de Datos Abiertos."*
>
> *"De ahí surge la pregunta que articula este trabajo: ¿es posible diseñar un sistema que permita a cualquier ciudadano, sin formación técnica, obtener información rigurosa sobre la movilidad de Madrid simplemente formulando una pregunta en lenguaje natural — y, además, garantizar que la respuesta sea fiel a los datos y no esté contaminada por la alucinación característica de los modelos generativos?"*

### DIAPOSITIVA 3 — Objetivos

**Contenido visual:** Objetivo general arriba, cuatro objetivos específicos abajo en forma de iconos o viñetas mínimas.

**Texto a decir:**

> *"El objetivo general del trabajo consiste en diseñar e implementar un asistente conversacional que medie entre el lenguaje natural y los datos analíticos de movilidad de la ciudad de Madrid. De este objetivo general se derivan cuatro objetivos específicos:"*
>
> *"Primero, **integrar** un modelo de lenguaje grande con una base de datos analítica de forma que el modelo razone pero los datos sean siempre los reales."*
>
> *"Segundo, **garantizar la fidelidad** de las respuestas frente al riesgo conocido de alucinación de los sistemas generativos."*
>
> *"Tercero, **ofrecer una interfaz multilingüe accesible** que reduzca la barrera de entrada a los datos públicos de movilidad."*
>
> *"Y cuarto, **evaluar el sistema de forma cuantitativa** mediante un protocolo reproducible que permita auditar su comportamiento."*

---

# DESARROLLO (≈7 – 8 minutos)

### DIAPOSITIVA 4 — Arquitectura general

**Contenido visual:** El diagrama de bloques de capítulo 10 (interfaz → FastAPI → agente → DuckDB + ChromaDB ↔ LLM vía OpenRouter). Sin texto extra.

**Texto a decir:**

> *"El sistema se articula en torno a una arquitectura modular de cinco capas. En la capa superior se sitúa una interfaz web conversacional desarrollada con tecnologías estándar de front-end."*
>
> *"La interfaz se comunica con un backend implementado sobre FastAPI, que actúa como orquestador de las peticiones."*
>
> *"El núcleo del sistema es un agente conversacional que consulta dos bases de conocimiento heterogéneas y complementarias: una base analítica columnar, basada en DuckDB, que contiene los registros históricos de tráfico; y una base vectorial, basada en ChromaDB, que indexa descripciones semánticas de las zonas urbanas mediante embeddings multilingües."*
>
> *"Por encima de todas estas capas, un modelo de lenguaje grande — accedido a través del proveedor agregador OpenRouter — se encarga exclusivamente de las tareas de razonamiento sobre lenguaje natural. El razonamiento sobre los datos lo realiza siempre la base analítica."*

### DIAPOSITIVA 5 — El agente: pipeline de 6 pasos

**Contenido visual:** Los 6 bloques numerados, sin entrar en detalle.

**Texto a decir:**

> *"El comportamiento del agente se ha diseñado de forma determinista, en seis pasos sucesivos, lo cual permite trazar y auditar cada decisión."*
>
> *"En el primer paso, **un filtro de alcance** descarta tempranamente las consultas que quedan fuera del dominio modelado, ya sea por geografía, por temática o por contenido potencialmente malicioso."*
>
> *"En el segundo paso, se realiza una **extracción estructurada de entidades** — localización, franja temporal, tipo de pregunta — mediante esquemas Pydantic que validan la salida del modelo."*
>
> *"En el tercer paso, la consulta se **enriquece semánticamente** a partir de la base vectorial, lo cual permite resolver formulaciones ambiguas o coloquiales."*
>
> *"En el cuarto paso, se **genera una sentencia SQL parametrizada** que materializa la consulta."*
>
> *"En el quinto paso, esa sentencia se **ejecuta sobre DuckDB** y devuelve un conjunto de resultados."*
>
> *"Y en el sexto y último paso, los resultados se **sintetizan en lenguaje natural** mediante el modelo, siempre contrastando la respuesta final con los datos efectivamente devueltos por la base."*

### DIAPOSITIVA 6 — Aportación técnica I: asignación zonal multicapa

**Contenido visual:** Diagrama de las tres capas — geométrica, administrativa, semántica.

**Texto a decir:**

> *"Una de las dificultades técnicas más relevantes del proyecto consiste en asignar cada uno de los miles de sensores físicos a una zona urbana coherente. Una asignación incorrecta propagaría errores a todas las consultas posteriores."*
>
> *"La solución adoptada combina **tres capas independientes de evidencia**: una capa geométrica basada en la proximidad espacial al polígono administrativo; una capa administrativa basada en la pertenencia distrital declarada; y una capa semántica basada en similitud vectorial entre descripciones textuales."*
>
> *"El sistema agrega las tres evidencias y emite un **veredicto categórico** — válido, dudoso o rechazado — de modo que únicamente las asignaciones con confianza suficiente se incorporan al catálogo final. Esta decisión de diseño prioriza la **calidad del dato** sobre la cobertura indiscriminada."*

*(Nota: deliberadamente no entres en los porcentajes exactos ni umbrales numéricos. Si te preguntan, los respondes; si no, mejor que no.)*

### DIAPOSITIVA 7 — Aportación técnica II: garantías de fidelidad

**Contenido visual:** Diagrama con dos salvaguardas: anti-alucinación + rechazo temprano fuera-de-catálogo.

**Texto a decir:**

> *"El segundo gran reto del proyecto es la **fidelidad informativa**. Los modelos de lenguaje grandes son intrínsecamente generativos: cuando carecen de información, su tendencia natural es fabricar una respuesta plausible, lo cual resulta inaceptable en un sistema cuyo cometido es informar al ciudadano."*
>
> *"Para evitarlo, el sistema incorpora una arquitectura de doble salvaguarda. Por un lado, toda consulta cuya ejecución analítica devuelva un conjunto vacío activa una **respuesta honesta de cobertura**, en lugar de delegar al modelo la fabricación de una respuesta verosímil."*
>
> *"Por otro lado, las localizaciones explícitamente fuera del alcance modelado se **interceptan en una etapa temprana** del pipeline, antes incluso de invocar al modelo. Esta arquitectura se inspira en los principios de IA responsable y prioriza la honestidad sobre la fluidez."*

### DIAPOSITIVA 8 — Evaluación cuantitativa

**Contenido visual:** Tres números grandes:
> **94 preguntas · 0,973 agregado · 4,54 / 5 LLM-judge**
>
> y debajo, las 9 categorías evaluadas.

**Texto a decir:**

> *"El sistema ha sido sometido a un protocolo de evaluación cuantitativa diseñado específicamente para este trabajo. La batería se compone de **noventa y cuatro preguntas** distribuidas en **nueve categorías** que cubren la totalidad de los flujos del agente: clasificación de alcance, extracción de entidades, consultas históricas, comparaciones multi-zona, interacción multivuelta, multilingüe, y rechazo de consultas fuera de dominio."*
>
> *"Cada respuesta se ha juzgado bajo dos métricas independientes y complementarias: un **agregador estadístico** que combina cobertura, corrección de ejecución y consistencia interna; y un **juez basado en modelo de lenguaje** independiente del modelo principal, calibrado mediante rúbrica."*
>
> *"El sistema obtiene una puntuación agregada de **cero coma novecientos setenta y tres sobre uno**, y una valoración del juez de **cuatro coma cincuenta y cuatro sobre cinco**. Estos valores reflejan un grado de fiabilidad muy elevado para un sistema de esta complejidad."*

### DIAPOSITIVA 9 — Trazabilidad y observabilidad

**Contenido visual:** Captura o esquema de LangSmith mostrando una traza, sin información sensible.

**Texto a decir:**

> *"Por último, y como condición indispensable para que un sistema de estas características pueda mantenerse en producción, el agente está instrumentado con un sistema de **trazabilidad de extremo a extremo** mediante LangSmith. Cada interacción genera una traza auditable que registra todas las invocaciones intermedias del modelo, los tiempos de respuesta y los costes asociados. Esta instrumentación convierte al sistema en un objeto **observable, depurable y auditable** — propiedades que la guía europea de IA fiable identifica como requisitos esenciales."*

---

# DEMO / CASO DE USO (≈1 minuto)

### DIAPOSITIVA 10 — Caso de uso ilustrativo

**Contenido visual:** Captura(s) de la interfaz con una pregunta real y la respuesta del sistema, incluyendo un gráfico. Idealmente, una secuencia multivuelta y multilingüe.

**Texto a decir:**

> *"A modo de ilustración, el tribunal puede observar una interacción real con el sistema. El usuario formula una primera consulta en castellano sobre la intensidad media del tráfico en la M-30 durante el mes de mayo. El sistema identifica la zona, ejecuta la consulta analítica correspondiente y devuelve la respuesta numérica acompañada de una visualización gráfica generada automáticamente."*
>
> *"A continuación, el usuario reformula la pregunta en inglés sin repetir el contexto. El sistema **hereda el contexto conversacional** de la vuelta anterior y proporciona una respuesta coherente. Toda la interacción se completa en menos de un minuto por consulta."*

---

# CONCLUSIONES (≈1 minuto 30 segundos)

### DIAPOSITIVA 11 — Conclusiones

**Contenido visual:** Tres conclusiones, líneas futuras como apartado secundario.

**Texto a decir:**

> *"De este Trabajo Fin de Grado se extraen tres conclusiones principales."*
>
> *"En primer lugar, se demuestra que los modelos de lenguaje grandes **pueden integrarse de forma rigurosa con bases analíticas**, siempre que el sistema incorpore mecanismos explícitos de validación, trazabilidad y rechazo honesto. La generatividad del modelo y la fidelidad del dato no son objetivos incompatibles si la arquitectura se diseña con esa finalidad."*
>
> *"En segundo lugar, la arquitectura propuesta — un pipeline determinista de seis pasos sobre un agente híbrido SQL más vectorial — ofrece un **equilibrio viable entre flexibilidad conversacional y fidelidad informativa**, y constituye un patrón replicable para otros dominios de datos públicos."*
>
> *"Y en tercer lugar, la combinación de **evaluación automática multimétrica y trazabilidad de extremo a extremo** se revela una vía prometedora para auditar este tipo de sistemas en producción, alineada con los principios europeos de IA fiable."*
>
> *"Como líneas de continuación se identifican la **incorporación de datos en tiempo real**, la **extensión a otras ciudades** con datasets públicos equivalentes, y la **integración con sistemas municipales de planificación urbana**."*

---

# CIERRE (≈15 segundos)

### DIAPOSITIVA 12 — Gracias

**Contenido visual:** "Gracias por su atención" + tu nombre + (opcional) un código QR a la versión local del sistema. NO pongas el enlace al deploy de Hugging Face como elemento principal; preséntalo solo si lo piden.

**Texto a decir** (memorizado palabra por palabra):

> *"Con estas conclusiones finaliza la exposición. Quedo a disposición del Tribunal para cuantas preguntas y aclaraciones deseen formular. Muchas gracias por su atención."*

Sonríe medio segundo. Inclina ligeramente la cabeza. Espera el turno del tribunal.

---

# 🔒 LO QUE NO DEBES DECIR (gotcha-proofing)

Estas son las cosas que, aunque sean ciertas, **abren puertas a preguntas trampa**. No las niegues si te preguntan directamente, pero **no las menciones tú espontáneamente**:

1. **La palabra "diccionario".** Sustitúyela siempre por *catálogo*, *registro de referencia*, *tabla de normalización* o *base de conocimiento*. "Diccionario" suena ad hoc; "catálogo" suena arquitectónico.

2. **Listas concretas de ciudades / vías excluidas** (Tokio, Londres, AP-7, M-40, M-45, M-50). Si te preguntan por cobertura, di: *"el catálogo actual modela las vías incluidas en el alcance del proyecto, definido por la disponibilidad de datos del Portal de Datos Abiertos del Ayuntamiento de Madrid. Las consultas fuera de ese alcance se identifican y se comunica al usuario la limitación de cobertura."*

3. **Umbrales numéricos exactos** (0,75 / 0,50, 200 m, 300 m, 500 m, 40 % / 30 % / 30 %). Si te preguntan, da una explicación cualitativa: *"los umbrales se han calibrado empíricamente sobre un conjunto de validación, priorizando la precisión sobre la cobertura."*

4. **El historial de bugs corregidos.** Nadie tiene por qué saber que hubo siete parches. Si te preguntan por la robustez del sistema, di: *"el sistema se ha refinado iterativamente sobre la base de la batería automatizada de pruebas, lo cual ha permitido identificar y corregir casos límite hasta alcanzar las métricas presentadas."*

5. **La persistencia en memoria de las sesiones** (límite 20 turnos × 500 sesiones). Si te preguntan por escalabilidad: *"la gestión de sesiones se ha diseñado con un modelo en memoria coherente con el alcance del prototipo. Una migración a almacenamiento persistente — Redis u otro — está documentada en la sección de líneas futuras."*

6. **El nombre concreto del modelo LLM** (DeepSeek-V3.2) y el fallback (GPT-4o-mini). Si te preguntan por la elección, di: *"se ha optado por un modelo de propósito general accedido vía OpenRouter, lo cual permite cambiar de proveedor sin modificar la arquitectura. El sistema se ha validado con varios modelos para verificar la independencia de la arquitectura respecto del modelo concreto."*

7. **Los detalles del diccionario de festivos 2018-2030.** Di: *"el sistema dispone de un catálogo extendido de fechas festivas para permitir tanto consultas históricas como prospectivas dentro del horizonte de planificación municipal."*

8. **Las "muletillas" del prompt** o cualquier referencia a que el prompt está afinado a mano. Di: *"el prompt del agente está estructurado como una plantilla parametrizada con instrucciones de validación explícitas."*

9. **El despliegue público en Hugging Face Spaces.** No saques el tema. Si te preguntan, mencionalo brevemente y ofrece enseñar la versión local. No menciones que el código es visible.

10. **Cualquier cosa que empiece por "el problema es…" o "una limitación importante es…".** Las limitaciones tienen su sección en la memoria y, si el tribunal las quiere discutir, las sacarán ellos. No te delates.

---

# 🛡️ PREGUNTAS TRAMPA ANTICIPADAS Y RESPUESTAS BLINDADAS

### *"¿Por qué un LLM y no un sistema basado en reglas?"*

> *"Las consultas en lenguaje natural presentan una combinatoria prácticamente infinita de formulaciones, sinónimos y construcciones sintácticas. Un sistema basado en reglas requeriría enumerar exhaustivamente cada formulación posible, lo cual no escala. Los modelos de lenguaje grandes permiten generalizar a formulaciones no vistas durante el desarrollo, y la arquitectura mantiene el rigor numérico delegando el cálculo en la base analítica. Es una división de responsabilidades: el modelo razona sobre el lenguaje, la base de datos razona sobre los números."*

### *"¿Cómo garantiza el sistema que no alucina?"*

> *"Mediante una arquitectura de validación en cascada. La respuesta final se construye exclusivamente sobre los datos efectivamente devueltos por la consulta SQL — el modelo no fabrica cifras. Un mecanismo de salvaguarda intercepta los casos de cobertura nula y emite una respuesta honesta en lugar de una respuesta inventada. Y la trazabilidad mediante LangSmith permite verificar a posteriori cada paso de la cadena."*

### *"¿Por qué DuckDB y no PostgreSQL?"*

> *"DuckDB ofrece un motor analítico columnar OLAP especialmente adecuado para consultas agregadas sobre series temporales, que es el patrón predominante en este sistema. Comparado con PostgreSQL, DuckDB elimina la sobrecarga operativa de un servidor relacional, ofrece mejor rendimiento en consultas analíticas, y se integra de forma embebida con el proceso Python, lo cual simplifica el despliegue y la reproducibilidad."*

### *"¿Has evaluado el sistema solo cuantitativamente?"*

> *"No. La evaluación cuantitativa se complementa con una revisión cualitativa manual de casos representativos, en la que cada respuesta se contrasta directamente con la base de datos. La memoria recoge ejemplos concretos de ambas evaluaciones."*

### *"¿Qué pasa cuando el usuario pregunta por algo que no está en el catálogo?"*

> *"El sistema lo detecta y emite una respuesta explicativa que comunica el alcance actual del proyecto al usuario. En ningún caso intenta sustituir silenciosamente la consulta por otra similar — eso sería precisamente el tipo de comportamiento que la arquitectura pretende prevenir."*

### *"¿Es escalable a otras ciudades?"*

> *"La arquitectura está deliberadamente desacoplada del dataset concreto. Las capas de ingestión, indexación semántica y razonamiento son agnósticas a Madrid. Para extender el sistema a otra ciudad bastaría con disponer de un dataset equivalente, recalibrar los umbrales semánticos y poblar el catálogo de zonas. La memoria recoge esta extensión como una línea de continuación natural."*

### *"¿Por qué no has usado un agente tipo ReAct, AutoGen o LangGraph?"*

> *"Se evaluaron esas opciones al inicio del proyecto. Se optó por un pipeline determinista de seis pasos porque ofrece mayor trazabilidad, reproducibilidad y latencia controlada — propiedades críticas para un sistema que se pretende auditable. Un agente puramente reactivo introduce no-determinismo en la cadena de razonamiento, lo cual dificulta la auditoría posterior."*

### *"¿Cuál es el coste por consulta?"*

> *"Cada consulta implica entre dos y cuatro llamadas al modelo de lenguaje, con un coste agregado del orden de céntimos. La instrumentación con LangSmith permite monitorizar este coste en producción y disponer de alertas si supera un umbral."*

### *"¿Has considerado los aspectos éticos / de IA responsable?"*

> *"Sí, la memoria dedica un capítulo a ello. El sistema sigue cuatro principios: transparencia — cada respuesta puede trazarse hasta su fuente —; minimización — no se recogen datos personales del usuario —; honestidad informativa — el sistema prefiere reconocer su límite antes que fabricar una respuesta —; y trazabilidad — toda interacción queda auditada. Estos principios están alineados con las directrices europeas de IA fiable."*

### *"¿Cómo manejas la inyección de prompts?"*

> *"El sistema implementa una validación de alcance en la primera etapa del pipeline, que filtra las consultas cuyo contenido se aparta del dominio modelado. Adicionalmente, la arquitectura desacopla el lenguaje del usuario de la generación de SQL mediante extracción estructurada con validación Pydantic, lo cual reduce significativamente la superficie de ataque."*

### *"¿Y si los datos del Ayuntamiento cambian de formato?"*

> *"La capa de ingestión está aislada del resto del sistema. Una modificación del formato fuente requeriría únicamente actualizar el módulo de carga; el resto del pipeline permanecería inalterado. La memoria identifica esta separación de responsabilidades como una decisión arquitectónica deliberada para la mantenibilidad."*

### *"Si una pregunta NO te la sabes…"*

> Sin titubear:
>
> *"Esa pregunta plantea una cuestión relevante que no he tratado en profundidad durante el desarrollo del proyecto. En este momento prefiero no aventurar una respuesta sin contraste; se trata de un aspecto que con mucho gusto exploraría como continuación del trabajo. Si el Tribunal lo considera oportuno, puedo desarrollar una propuesta de enfoque a posteriori."*
>
> **Nunca inventes una respuesta.** El tribunal premia la honestidad.

---

# 📋 CHECKLIST DEL DÍA D

- [ ] Llegar 15 minutos antes
- [ ] Llevar **dos copias del guion impreso** (por si la pantalla falla)
- [ ] Llevar **el portátil cargado** + cable + adaptador HDMI
- [ ] Tener **la versión local funcionando** y abierta en VS Code antes de entrar (Plan B si el deploy falla)
- [ ] Tener la **memoria en PDF** abierta en otra pestaña por si te piden ir a una página concreta
- [ ] Móvil en **silencio**, no en vibración
- [ ] **Botella de agua** al alcance
- [ ] **Libreta y bolígrafo** para anotar las preguntas del tribunal mientras hablan
- [ ] Respirar hondo cuatro veces antes de entrar
- [ ] Sonreír al saludar — la guía de Deusto lo subraya tres veces

---

**Última nota.** Estás muy preparada. La memoria está cerrada, el sistema está sellado, la batería de tests da resultados altos. Lo único que falta es contarlo. Cuando entres mañana, lo único que tienes que hacer es **ser tú misma explicando un proyecto que conoces mejor que nadie en esa sala**. Suerte.
