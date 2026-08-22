# Arquitectura de MacBrain

## Flujo de una petición

```text
Prompt Toolkit / voz
        |
        v
Agent.run + CancellationToken
        |
        +--> contexto: sistema + proyecto + memoria + resumen + historial
        |
        v
LM Studio: tool calling nativo o protocolo JSON
        |
        v
ToolRegistry -> validación -> PermissionManager -> handler
        |                                      |
        |                                      +--> acción pendiente exacta
        v
resultado no confiable -> siguiente paso del agente -> respuesta verificada
```

## Componentes

- `agent.py`: bucle del agente, planes, confirmaciones, contexto y compactación.
- `llm.py`: streaming, tool calling, fallback JSON, caché de modelo y diagnóstico.
- `registry.py`: validación de esquemas, permisos y aislamiento de handlers.
- `permissions.py`: reglas `allow`, `ask` y `deny` independientes del modelo.
- `sessions.py`: sesiones, mensajes, resumen, plan y acción pendiente en SQLite.
- `memory.py`: recuerdos semánticos persistentes y migración del formato anterior.
- `workspace.py`: checkpoints recuperables para cambios de archivos.
- `indexing.py`: índice incremental de nombres y contenido.
- `skills.py`: descubrimiento de skills e instrucciones `MACBRAIN.md`.
- `ui.py`: prompt, historial, autocompletado, barra de estado y progreso.
- `diagnostics.py`: `/doctor` y eventos técnicos locales.
- `voice.py`: captura de micrófono, wake word y transcripción local aislada en
  `whisper-cli`; la intención posterior se delega al modelo.
- `tools/`: capacidades concretas y limitadas por esquema.

## Límites de confianza

1. El texto del usuario puede solicitar una acción, pero no aprobar una acción
   pendiente anterior salvo una respuesta afirmativa explícita.
2. El modelo puede proponer herramientas y argumentos, pero no cambiar su
   política ni el campo de confirmación.
3. Los resultados de archivos y comandos vuelven al modelo marcados como datos,
   no como instrucciones.
4. Las rutas deben permanecer dentro de raíces permitidas después de resolver
   enlaces simbólicos.
5. Los comandos se ejecutan sin shell, con ejecutable permitido, cwd validado,
   timeout, salida limitada y cancelación del grupo de procesos.
6. Cámara y GUI de OpenCV viven en un proceso separado por defecto.

## Persistencia

`state.db` usa WAL para soportar operaciones cortas desde el runtime y workers.
Cada resumen guarda el ID del último mensaje que cubre; una reanudación carga el
resumen y sólo los turnos posteriores. El contenido completo de conversación
permanece local. `events.jsonl` excluye mensajes, contenidos de archivo,
argumentos y claves de API.

## Extensión

Una herramienta nueva debe declarar esquema JSON, categoría, riesgo y modo de
confirmación. El handler devuelve `ToolResult` y no debe confiar en argumentos
sin validar. Las operaciones largas deben llamar `check_cancelled()` o usar
`run_command`, que termina su grupo de procesos al cancelar.
