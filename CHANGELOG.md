# Changelog

## 0.3.0 - Runtime de agente completo

- Tool calling nativo de LM Studio con streaming, caché de modelo y fallback JSON.
- Proveedores OpenAI-compatible configurables: `lmstudio`, `gemini`, `openai`,
  `openrouter` y `ollama`, con comandos `/proveedor` y `/modelo`.
- `/modelos` ahora detecta catálogos nativos de Gemini, OpenRouter y Ollama,
  incluyendo nombre y contexto cuando el proveedor lo reporta.
- Gemini oculta modelos conocidos como no disponibles para usuarios nuevos y
  reintenta una vez con un alias actual si el proveedor rechaza el modelo activo.
- Cancelación real por token para inferencia, escaneos, comandos y cámara.
- Permisos `allow/ask/deny` aplicados por el runtime; el modelo no puede autoaprobarse.
- `/config set MACBRAIN_PERMISSION_MODE=advanced` ahora activa `allow` para
  todas las herramientas registradas; volver a `safe` limpia esos overrides.
- Acciones pendientes exactas, persistentes y con expiración.
- Sesiones SQLite reanudables, historial persistente, planes y compactación.
- Detección de la ventana cargada en LM Studio, presupuesto para esquemas de
  herramientas y recuperación automática ante errores de exceso de contexto.
- Resúmenes acumulativos por bloques con frontera SQLite para reanudar sesiones
  largas sin duplicar ni olvidar turnos ya compactados.
- Memoria semántica por sujeto/atributo guiada por `remember_fact`.
- Se eliminaron extractores de intención y memoria basados en frases fijas; el
  modelo decide semánticamente qué recordar y qué herramienta utilizar.
- Perfiles `auto`, `assistant` y `coding`, más modelo rápido opcional.
- Lectura, búsqueda, inspección, diff, edición, pruebas y deshacer para proyectos.
- Nueva herramienta `move_to_trash` para borrar archivos o carpetas permitidas
  moviéndolas a la Papelera de macOS con permisos del runtime.
- Índice incremental local para carpetas grandes.
- Instrucciones `MACBRAIN.md` y skills locales reutilizables.
- CLI con Prompt Toolkit, historial, autocompletado, barra inferior y Markdown.
- `/estado`, `/doctor`, `/sesiones`, `/nuevo`, `/reanudar`, `/compactar`,
  `/permisos`, `/herramientas`, `/skills`, `/plan`, `/cd` y `/deshacer`.
- `/titulo TEXTO` y la herramienta `rename_session` permiten cambiar el título
  de la sesión actual desde el CLI o pidiéndoselo al agente.
- `/sesiones ID` ahora cambia directamente a una sesión usando su ID o prefijo,
  además de seguir disponible `/reanudar ID`.
- `/cd`, `/cd ruta` y `/cd seleccionar` abren un selector nativo de carpetas
  de macOS para elegir la carpeta de trabajo sin escribir la ruta a mano.
- Cámara aislada en otro proceso y voz local prioritaria sin fallback online oculto.
- Integración local con `whisper.cpp`, modelo configurable y diagnóstico de
  `whisper-cli`, PyAudio y el archivo GGML desde `/doctor`.
- Registro técnico local sin mensajes ni argumentos sensibles.
- Empaquetado con `pyproject.toml`, entrada `macbrain` y revisión Ruff.

## 0.2.10 - Wake word escrita y configuración de permisos

- Escribir `Jarvis abre Spotify` ahora activa un atajo local y abre la app sin
  depender de que el modelo local elija la herramienta correcta.
- `/config modo permisos` ahora muestra una guía del modo actual y permite
  cambiar con `/config modo permisos advanced` o `/config modo permisos safe`.
- Los errores de micrófono ahora explican el paso real de macOS:
  `brew install portaudio && pip install PyAudio`.
- `SpeechRecognition` quedó en `requirements.txt`; PyAudio se instala aparte
  porque necesita PortAudio en macOS.

## 0.2.0 - Control seguro de macOS

- Se agregaron herramientas de sistema: batería, memoria, almacenamiento,
  información básica y procesos activos.
- Se agregaron herramientas de Finder: abrir carpetas permitidas y mostrar
  archivos, carpetas o apps concretas.
- Se agregaron herramientas de audio: consultar volumen, cambiar volumen y
  silenciar/restaurar audio con valores validados.
- Se agregaron notificaciones de macOS y apertura de URLs `http`/`https`.
- Se mejoró el análisis de carpetas para revisar subcarpetas, detectar archivos
  relevantes y distinguir archivos, carpetas, enlaces simbólicos y apps.
- Se agregó visión con OpenCV: cámara con detección de caras, siempre con
  confirmación explícita antes de activarse.
- Git y GitHub se conservaron en el código, pero quedaron fuera del registro
  actual de herramientas.

## 0.2.1 - Experiencia de terminal

- MacBrain limpia la consola al iniciar.
- Se agregó `/changelogs` para consultar cambios desde la app.
- Se mejoró `/ayuda` con una vista organizada por comandos y ejemplos.
- Se ajustó el prompt para tratar "cámara activa pero sin caras detectadas" como
  un resultado normal, no como fallo automático de cámara.

## 0.2.2 - Visión compatible con OpenCV 5

- Se agregó el modelo YuNet local para detección facial.
- La herramienta de cámara ahora usa Haar Cascade cuando está disponible y YuNet
  cuando OpenCV no incluye `CascadeClassifier`.
- Se fijó `opencv-python` a la rama 4.x en `requirements.txt` para instalaciones
  nuevas, pero el código también tolera OpenCV 5.

## 0.2.3 - Diagnóstico de cámara negra

- En macOS la cámara ahora se abre preferentemente con AVFoundation.
- MacBrain prueba varios índices de cámara si el índice elegido entrega frames
  negros.
- Se mide brillo de frames durante el calentamiento para evitar mostrar una
  ventana negra como si la cámara estuviera funcionando.
- El resultado de visión incluye índice seleccionado, backend, intentos y brillo
  medio para diagnosticar permisos o cámaras ocupadas.

## 0.2.4 - Cierre limpio de cámara

- La ventana de OpenCV ahora se crea con nombre constante y se cierra
  explícitamente al terminar la sesión.
- El cierre llama `destroyWindow`, `destroyAllWindows` y procesa varios ticks de
  eventos para evitar ventanas colgadas en macOS.
- El resultado de la herramienta indica si el usuario cerró la ventana y si se
  solicitó cleanup de ventana.

## 0.2.5 - Contexto y conexión LM Studio

- Los errores de conexión a LM Studio ahora explican que hay que abrir LM Studio,
  cargar un modelo y activar el servidor local.
- Se agregaron límites configurables de historial y contexto aproximado:
  `MACBRAIN_MAX_HISTORY_MESSAGES` y `MACBRAIN_MAX_CONTEXT_CHARS`.
- Se agregó `LM_STUDIO_TIMEOUT_SECONDS` para peticiones lentas a modelos locales.
- Se agregó `MACBRAIN_MAX_RESPONSE_TOKENS` como límite opcional de salida.
- Se agregó `/contexto` para inspeccionar el estado del historial desde la CLI.
- Se agregó `.env.example`.

## 0.2.6 - Memoria y creación segura de archivos

- Se agregó memoria persistente local en JSON para hechos simples del usuario,
  como nombre y relación con MacBrain.
- El agente inyecta la memoria persistente en cada turno, incluso después de
  reiniciar el programa.
- Se agregó `create_text_file` para crear archivos de texto dentro de rutas
  permitidas.
- La creación de archivos no sobrescribe archivos existentes sin confirmación.

## 0.2.7 - Jarvis, voz y estados dinámicos

- La memoria ahora distingue correctamente `user_name`, `agent_name` y
  `agent_purpose`.
- Se agregaron herramientas explícitas de memoria: `remember_fact`,
  `list_memory` y `forget_fact`.
- Se agregó `/voz on` y `/voz off` para respuestas habladas con `say` de macOS.
- Se agregó `/escuchar` para intentar comandos de voz con wake word "Jarvis"
  mediante dependencias opcionales de reconocimiento.
- El indicador de trabajo ahora cambia según la acción: memoria, cámara,
  Finder, archivos, audio, sistema y más.

## 0.2.8 - Configuración y almacenamiento real

- Se agregó `find_large_items` para identificar archivos y carpetas que más
  espacio ocupan dentro de rutas permitidas.
- Los tamaños de carpetas se calculan recursivamente con límites de seguridad.
- Se agregó `/config` para inspeccionar ajustes del agente desde la CLI.
- Se agregó `/config set CLAVE=valor` para editar ajustes permitidos en `.env`.
- Se agregó `/config add-root RUTA` para agregar carpetas permitidas.
- Se agregó `MACBRAIN_PERMISSION_MODE` y `MACBRAIN_CONFIRM_WRITES`.

## 0.2.9 - Config editable y cancelación con Escape

- `/config` ahora abre un editor interactivo con valores actuales y guarda al
  terminar el formulario.
- Se agregó `/config view` para solo inspeccionar configuración.
- Durante una respuesta del agente, presionar `Esc` cancela la espera y vuelve
  al prompt.
- Los estados de trabajo muestran que `Esc` cancela la espera.
