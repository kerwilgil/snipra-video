<p align="center">
  <img src="docs/assets/snipra-logo.png" width="120" alt="Logotipo de Snipra">
</p>

<h1 align="center">Snipra Video</h1>

<p align="center">
  <strong>De un video a clips, composiciones y entregables, con control editorial desde tu equipo.</strong>
</p>

<p align="center">
  <img src="docs/assets/badges/header-version.png" height="20" alt="Versión 1.0.0">
  <img src="docs/assets/badges/header-flujo.png" height="20" alt="Local-first">
</p>

<p align="center">
  <a href="#vista-previa">Capturas</a> ·
  <a href="#funcionalidades">Funcionalidades</a> ·
  <a href="#proveedores-de-ia">Proveedores de IA</a> ·
  <a href="#plataformas-y-estado-real">Plataformas</a> ·
  <a href="#instalación-y-desarrollo">Instalación</a> ·
  <a href="#configuración">Configuración</a> ·
  <a href="#validación-y-limitaciones">Pruebas</a>
</p>

> **Snipra 1.0.0 · macOS Apple Silicon (arm64) y Ubuntu 24.04 amd64.** Descarga `Snipra.app` o `snipra_1.0.0_amd64.deb` desde [Releases](https://github.com/kerwilgil/snipra-video/releases/tag/v1.0.0). La app de macOS **no está notarizada** (firma ad hoc): macOS pedirá autorizarla manualmente. En Windows, Snipra se ejecuta desde el código fuente.

### Descargar para macOS (Apple Silicon)

1. Descarga `snipra-macos-1.0.0-arm64.zip` y verifica su SHA-256 con `SHA256SUMS`: `shasum -a 256 -c SHA256SUMS`.
2. Descomprime, arrastra `Snipra.app` a `/Applications` y ábrela. macOS la bloqueará: ve a **Ajustes del Sistema → Privacidad y seguridad → Abrir igualmente**.
3. Requisitos: Mac con chip Apple Silicon (M1 o posterior) y macOS 27.0 o superior. **No funciona en Intel.**
4. Es una build sin Developer ID ni notarización. No desactives Gatekeeper; sigue la guía [`docs/INSTALL_MACOS.md`](docs/INSTALL_MACOS.md).
5. Licencias y código fuente: la app incluye FFmpeg (GPL-3.0-or-later) y otras bibliotecas. Los avisos van en `LICENSES/` y el código fuente correspondiente es `snipra-macos-1.0.0-corresponding-source.zip` en la misma release. Detalle y límites: [`docs/LICENSE_COMPLIANCE.md`](docs/LICENSE_COMPLIANCE.md) (sin revisión jurídica; patentes de códecs no evaluadas).

### Descargar para Ubuntu 24.04 (amd64)

1. Descarga [`snipra_1.0.0_amd64.deb`](https://github.com/kerwilgil/snipra-video/releases/download/v1.0.0/snipra_1.0.0_amd64.deb) (**115 MB** / 115,524,964 bytes) y el checksum [`snipra_1.0.0_amd64.deb.sha256`](https://github.com/kerwilgil/snipra-video/releases/download/v1.0.0/snipra_1.0.0_amd64.deb.sha256). Verifica con `sha256sum -c snipra_1.0.0_amd64.deb.sha256`. SHA-256: `8d8a838c5b11bf887cbfca6c4885c4b95d3535684510006519405c7b825ba4cf`.
2. Instala con `sudo apt install ./snipra_1.0.0_amd64.deb`. El paquete instala `ffmpeg` y las dependencias del sistema automáticamente.
3. Abre `snipra` desde el menú de aplicaciones o la terminal.
4. Requisitos: **solo Ubuntu 24.04 amd64**. No hay paquete para otras versiones, otras arquitecturas ni otras distribuciones Linux.
5. Los datos locales se guardan en `~/.local/share/snipra`. El modelo Whisper `base` se descarga en el primer uso.
6. Límites: el extra `vision` **no está incluido** (el reencuadre degrada a center/blur, igual que en macOS). No hay actualización automática ni repositorio APT firmado.
7. SBOM CycloneDX: [`SNIPRA-1.0.0-ubuntu-amd64.cdx.json`](https://github.com/kerwilgil/snipra-video/releases/download/v1.0.0/SNIPRA-1.0.0-ubuntu-amd64.cdx.json) en la misma release.

Snipra es una aplicación **local-first** para importar archivos o URLs compatibles, analizar medios, producir clips en varios formatos, componer videos y revisar la calidad de salida. El procesamiento principal y los datos de trabajo residen en el equipo. Los proveedores de IA externos son **optativos** y solo se utilizan cuando se configuran y seleccionan explícitamente.

## Vista previa

Capturas de una ejecución anterior con material de demostración. Los catálogos de modelos pueden cambiar. Consulta la [galería y sus créditos](docs/screenshots/promo/README.md).

### 01 · Panel principal

![Snipra: panel de creación y tarjetas de configuración sincronizadas](docs/screenshots/promo/snipra-01-dashboard.png)

### 02 · Ingesta y configuración de medios

| Ingesta de archivos | Media Foundation |
|:---:|:---:|
| ![Snipra: selección de archivo de video y perfiles](docs/screenshots/promo/snipra-02-ingest.png) | ![Snipra: opciones de color, estabilización, ruido y audio](docs/screenshots/promo/snipra-05-media-foundation.png) |

### 03 · Clips procesados

![Snipra: clips generados, miniaturas y salidas en distintos formatos](docs/screenshots/promo/snipra-03-clips.png)

### 04 · Composición y montaje

![Snipra: selección y orden de clips para composición](docs/screenshots/promo/snipra-04-composicion.png)

### 05 · NVIDIA NIM: modelos de texto y visión

| Catálogo dinámico de modelos | Configuración de visión |
|:---:|:---:|
| ![Snipra: ajustes NVIDIA y opción automática](docs/screenshots/promo/snipra-06-ajustes-nvidia.png) | ![Snipra: selección de modelos de visión](docs/screenshots/promo/snipra-07-vision.png) |

> Fotogramas de **Big Buck Bunny © 2008 Blender Foundation**, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). [Créditos y fuente](docs/screenshots/promo/README.md).

## Funcionalidades

### Ingesta, descarga y procesamiento

- Importación de **archivos locales** o URLs de páginas públicas compatibles con [yt-dlp](https://github.com/yt-dlp/yt-dlp).
- Flujos para generar clips, descargar video o extraer audio, sujetos a disponibilidad y permisos del origen.
- Ejecución de trabajos en segundo plano con **API FastAPI + worker** y persistencia local en SQLite.
- Transcripción con **faster-whisper**, configuraciones de calidad y análisis editorial con reglas heurísticas locales por defecto.

### Clips, subtítulos y composición

- Extracción de momentos candidatos y exportación en **9:16, 1:1 y 16:9**.
- Reencuadre, subtítulos y opciones de personalización de entrega.
- Biblioteca de clips y **composición** con orden y transiciones.
- Motor backend de proyectos, operaciones de timeline, reedición acumulativa y versionado. **La experiencia del editor dedicado aún no se considera terminada en la navegación principal**; la captura promocional corresponde al compositor operativo.

### Media Foundation y control de entrega

- Inspección de medios: resolución, FPS y VFR, color, HDR, bit depth y características relevantes para exportación.
- Opciones de **HDR → SDR**, estabilización, reducción de ruido de video, limpieza de audio y tratamiento de subtítulos, según fuente y capacidades FFmpeg disponibles.
- Perfiles de destino y formato independientes.
- **FFmpeg Doctor** y **Delivery QC** con estados PASS/WARN/FAIL; un trabajo renderizado puede conservar advertencias reales. No se presenta un WARN como PASS.

### Extensión de navegador

- Extensión **Manifest V3** para navegadores basados en Chromium, incluidos Chrome, Edge y Brave.
- Detección de contexto de la pestaña activa y envío al backend local de la **URL de la página**, nunca de blobs o URLs CDN como sustitutos.
- Emparejamiento con aprobación humana y token local, creación de trabajos y consulta de progreso.
- Contrato **PAGE_URL_ONLY**: no intercepta streams, no descifra DRM ni garantiza disponibilidad de todos los sitios.

## Proveedores de IA

Snipra funciona sin IA externa. Por defecto usa el proveedor `naive`, que trabaja sin conexión y sin claves. Los demás son opcionales y se eligen en Ajustes o en `backend/.env` (`LLM_PROVIDER`):

| Proveedor | Valor | Qué necesita |
|---|---|---|
| Local (por defecto) | `naive` | Nada. Reglas heurísticas locales. |
| OpenAI | `openai` | `OPENAI_API_KEY`. |
| Claude API | `claude` | `ANTHROPIC_API_KEY`. |
| NVIDIA NIM | `nvidia` | `NVIDIA_API_KEY`. Catálogo dinámico de texto y visión (ver abajo). |
| Claude Code (CLI) | `claude_code` | El CLI instalado y con sesión en el equipo. Consume la cuota de tu suscripción, no créditos de API. |
| Codex (CLI) | `codex` | El CLI instalado y con sesión en el equipo. Consume la cuota de tu suscripción, no créditos de API. |

Si el proveedor elegido falla, la detección vuelve al modo local y lo deja anotado en el trabajo. Los proveedores por CLI son más lentos porque lanzan un proceso por llamada.

## NVIDIA NIM: modelos dinámicos

El selector de NVIDIA no está atado a una lista fija de modelos. Snipra consulta el catálogo del proveedor, presenta opciones compatibles de **texto y visión** y permite elegir entre:

- **Automático (recomendado):** conserva `auto` en Ajustes y resuelve un ID real al ejecutar cada tarea. Si el candidato deja de estar disponible, vuelve a evaluar el catálogo y la política.
- **Selección manual:** conserva exactamente el ID seleccionado. Si desaparece, muestra un error o aviso explícito; no cambia silenciosamente de modelo ni de proveedor.

El catálogo tiene caché local (TTL predeterminado: **5 minutos**), actualización manual y una ventana limitada para uso de caché desactualizada cuando falla la red. La política en `storage/nvidia_policy.json` es editable y se aplica sin recompilar Snipra. El modelo concreto utilizado queda registrado para trazabilidad.

**Límite importante:** NVIDIA no siempre publica metadatos suficientes para determinar si un modelo admite visión. Algunas clasificaciones se infieren y están identificadas como tales. El modo automático prioriza compatibilidad, **no garantiza el mejor modelo en calidad o latencia**. La presencia en el catálogo tampoco garantiza acceso para cada cuenta. [Diseño, caché y política](docs/NVIDIA_CATALOG.md)

## Arquitectura

```text
Archivo / URL / Extensión (PAGE_URL_ONLY)
                    │
                    ▼
          Frontend React + TypeScript
                    │
                    ▼
             API local FastAPI
                    │
             Cola / SQLite
                    │
                    ▼
           Worker de procesamiento
          ├─ yt-dlp / ingesta
          ├─ faster-whisper / transcripción
          ├─ reglas editoriales e IA opcional
          ├─ FFmpeg / clips / subtítulos
          └─ composición / Delivery QC
                    │
                    ▼
              Exportaciones locales
```

El frontend de **Windows/desarrollo** utiliza `http://localhost:5173` y la API local normalmente `127.0.0.1:8000`, con `8001` como alternativa. La extensión busca la API en ambos puertos. En el empaquetado macOS, la interfaz se sirve desde la propia API.

Toda la arquitectura técnica: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Plataformas y estado real

| Plataforma | Alcance |
|---|---|
| Windows | Ejecución de escritorio desde el código fuente. |
| macOS Apple Silicon | `Snipra.app` arm64 en [Releases](https://github.com/kerwilgil/snipra-video/releases/tag/v1.0.0). Firma ad hoc, **sin notarización**: autorización manual en Gatekeeper. |
| Ubuntu 24.04 amd64 | Paquete `.deb` en [Releases](https://github.com/kerwilgil/snipra-video/releases/tag/v1.0.0). Instala `ffmpeg` y dependencias con `apt`. Extra `vision` no incluido; sin actualización automática ni repositorio APT firmado. |
| macOS Intel y otras distribuciones Linux | Sin distribución nativa oficial. |
| Chromium | Extensión descomprimida para Chrome, Edge y Brave con la API local activa. |

## Instalación y desarrollo

En Ubuntu 24.04 amd64 instala el paquete `.deb`. En Windows y en macOS de desarrollo, ejecuta Snipra desde el código fuente.

### Windows (entorno de desarrollo)

Requisitos: Python 3.11+, [uv](https://docs.astral.sh/uv/), Node.js compatible con `package-lock.json`, FFmpeg y ffprobe en `PATH`.

```powershell
git clone https://github.com/kerwilgil/snipra-video.git
cd snipra-video
cd backend
uv sync --locked --python 3.11
cd ../frontend
npm ci
cd ..
powershell -ExecutionPolicy Bypass -File scripts/start-snipra.ps1 -NoVision -NoOpen
```

Abrir `http://localhost:5173`.

Opciones del script: `-NoVision` instala el backend sin el extra de visión (el reencuadre usa recorte centrado o desenfoque), `-NoOpen` no abre el navegador, y `-BackendPort` y `-FrontendPort` cambian los puertos (8000 y 5173 por defecto). `Start-Snipra.bat` y `Stop-Snipra.bat` arrancan y detienen Snipra con doble clic.

### Ubuntu 24.04 (amd64)

Requisitos: Ubuntu 24.04 amd64. El paquete `.deb` instala `ffmpeg` y las dependencias del sistema.

```sh
# Descarga snipra_1.0.0_amd64.deb y snipra_1.0.0_amd64.deb.sha256 desde Releases
sha256sum -c snipra_1.0.0_amd64.deb.sha256
sudo apt install ./snipra_1.0.0_amd64.deb
snipra
```

También puedes abrir `snipra` desde el menú de aplicaciones. Los datos locales quedan en `~/.local/share/snipra`; el modelo Whisper `base` se descarga en el primer uso. El extra `vision` no va incluido: el reencuadre usa recorte centrado o desenfoque. No hay actualización automática ni repositorio APT firmado.

### macOS desde el código fuente

Requisitos: Node.js con npm. El launcher instala con Homebrew lo que falte (`uv` y FFmpeg) y, si Homebrew no está, también lo instala.

```sh
git clone https://github.com/kerwilgil/snipra-video.git
cd snipra-video
./Start-Snipra.command
```

El launcher crea `backend/.env` a partir de `backend/.env.example` si no existe, instala el backend con el extra de visión (o la base si eso falla; `NO_VISION=1` lo omite), instala el frontend y abre el navegador. `BACKEND_PORT` y `FRONTEND_PORT` cambian los puertos.

### Extensión

1. Arranca Snipra y comprueba que responde la API.
2. En Chrome, Edge o Brave, abre la página de extensiones, activa modo desarrollador y carga `extension/` como extensión descomprimida.
3. Pulsa **Conectar con Snipra** y aprueba el emparejamiento en el frontend local.

La extensión no instala el backend ni lo mantiene activo por sí sola. Más detalles en [`docs/BROWSER_EXTENSION.md`](docs/BROWSER_EXTENSION.md).

## Configuración

La configuración del backend vive en `backend/.env`. Los launchers lo crean desde [`backend/.env.example`](backend/.env.example) la primera vez, y la mayoría de opciones también se cambian desde **Ajustes** en la app.

| Variable | Por defecto | Para qué sirve |
|---|---|---|
| `LLM_PROVIDER` / `LLM_MODEL` | `naive` / vacío | Proveedor de IA y modelo. Vacío usa el modelo por defecto del proveedor. |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `NVIDIA_API_KEY` | vacías | Claves de los proveedores opcionales. |
| `WHISPER_MODEL` | `base` | Modelo de transcripción: `tiny`, `base`, `small`, `medium` o `large-v3`. |
| `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE` | `cpu` / `int8` | Dispositivo (`cpu`, `cuda`, `auto`) y precisión. |
| `REFRAME_MODE` | `auto` | Modo de reencuadre. El seguimiento de sujeto necesita el extra `vision`. |
| `DEFAULT_FORMATS` | `9x16` | Formatos de salida por defecto. |
| `DECISION_ENGINE_ENABLED` | `false` | Recomendaciones de decisión opcionales; la detección y el scoring siguen mandando. |
| `YT_DLP_COOKIES_FROM_BROWSER` | `auto` | Sesión de navegador para yt-dlp: `auto`, `none`, `chrome`, `brave`, `edge`, `firefox` o `cookies_file`. |
| `YT_DLP_COOKIES_PATH` | vacía | Ruta absoluta a un archivo de cookies `.txt`. |
| `ALLOW_PRIVATE_DOWNLOADS` | `false` | Permite descargar desde direcciones de red privada. Actívalo solo en una LAN de confianza. |

Los datos de trabajo, la base SQLite, los logs y las exportaciones se guardan en `storage/`, en la raíz del proyecto. En el paquete de Ubuntu 24.04 amd64 se guardan en `~/.local/share/snipra`.

## Validación y limitaciones

Estas comprobaciones corresponden al [primer commit público](https://github.com/kerwilgil/snipra-video/commit/81e5a0322ef85370a209a029a519e187821ab72f).

| Componente | Resultado verificado |
|---|---|
| Backend | 109 pruebas dirigidas de proveedores, catálogo y robustez de VIA. Ruff aprobado. |
| Frontend | 128 pruebas, incluidas 3 de Canales. ESLint, TypeScript y build Vite aprobados. |
| Extensión | ESLint aprobado sobre la exportación. La suite anterior de 66 pruebas pasó en el código consolidado y no se repitió para esta exportación. |
| Visión opcional | Instalación del lock y prueba básica de importación en Windows. |
| Dependencias | La auditoría Python del lock para Windows y las auditorías npm de producción no reportaron avisos conocidos. Quedan avisos npm de herramientas de desarrollo. |

La página de Canales comparte un ancho máximo de 1200 px entre el resumen, el estado vacío y la lista. Su prueba lee el CSS desde el sistema de archivos para funcionar también en Windows.

El lock público incorpora `certifi 2026.10.23`, `httpx2 2.16.2`, `filelock 4.2.11` y `setuptools 84.2.1`, además de `Pillow 13.0.0` y `urllib3 2.8.0` para el extra de visión. El frontend usa `Vite 8.3.8` y `Vitest 4.1.12`. Las pruebas dirigidas no certifican un instalador ni la compatibilidad con todos los sitios y modelos externos.

### Ejecutar regresiones

```sh
# Backend (con FFmpeg/ffprobe disponibles)
cd backend
uv sync --locked --python 3.11
uv run --locked ruff check app tests
uv run --locked pytest tests -q

# Frontend
cd ../frontend
npm ci
npm test
npm run lint
npx tsc -b
npm run build

# Extensión
cd ../extension
npm ci
npm test
npm run lint
```

Las pruebas completas de medios requieren que los componentes y capacidades FFmpeg correspondientes estén disponibles. El extra `vision` es opcional para el flujo base.

## Privacidad y seguridad

- Datos, trabajos y exportaciones se almacenan localmente; los servicios del producto escuchan en **loopback**.
- Los proveedores externos de IA son opcionales. Si se activan, se transmiten al proveedor elegido los datos necesarios para la tarea.
- Los tokens y secretos de instalación no se incorporan a Git ni a las capturas. La extensión no pide permisos de `cookies` ni `webRequest`.
- Las opciones de cookies de yt-dlp son independientes de la extensión. El modo `auto` de cookies existente puede acceder a sesiones del navegador; revísalo en Ajustes si prefieres acceso público o ninguna cookie.
- El catálogo NVIDIA no debe cambiar silenciosamente de un modelo manual a otro ni consumir APIs de pago sin elección explícita.

## Tecnología

<p>
  <img src="docs/assets/badges/tech-python.png" height="20" alt="Python">
  <img src="docs/assets/badges/tech-typescript.png" height="20" alt="TypeScript">
  <img src="docs/assets/badges/tech-javascript.png" height="20" alt="JavaScript">
  <img src="docs/assets/badges/tech-react.png" height="20" alt="React">
  <img src="docs/assets/badges/tech-fastapi.png" height="20" alt="FastAPI">
  <img src="docs/assets/badges/tech-vite.png" height="20" alt="Vite">
  <img src="docs/assets/badges/tech-sqlite.png" height="20" alt="SQLite">
  <img src="docs/assets/badges/tech-ffmpeg.png" height="20" alt="FFmpeg">
  <img src="docs/assets/badges/tech-yt-dlp.png" height="20" alt="yt-dlp">
  <img src="docs/assets/badges/tech-nodejs.png" height="20" alt="Node.js">
  <img src="docs/assets/badges/tech-manifest-v3.png" height="20" alt="Manifest V3">
  <img src="docs/assets/badges/tech-windows.png" height="20" alt="Windows">
  <img src="docs/assets/badges/tech-macos.png" height="20" alt="macOS arm64">
</p>

## Documentación y repositorios

| Recurso | Contenido |
|---|---|
| [Galería](docs/screenshots/promo/README.md) | Capturas de referencia, créditos y licencia de la demo |
| [Catálogo NVIDIA](docs/NVIDIA_CATALOG.md) | Caché, política dinámica, resolución y compatibilidad |
| [Media y arquitectura](docs/ARCHITECTURE.md) | API, pipeline, worker, editor y datos |
| [Extensión](docs/BROWSER_EXTENSION.md) | Instalación, emparejamiento y PAGE_URL_ONLY |
| [Flujo de trabajo con IA](docs/AI_WORKFLOW.md) | Evidencia y límites del desarrollo asistido |
| [Caso de estudio con IA](docs/AI_CASE_STUDY.md) | Dependencia de ejecución y aprendizaje |
| [Instalación en macOS](docs/INSTALL_MACOS.md) | Gatekeeper, verificación y límites de la build arm64 |
| [Cumplimiento de licencias](docs/LICENSE_COMPLIANCE.md) | FFmpeg, bibliotecas incluidas y código fuente correspondiente |
| [Página del proyecto](docs/index.html) | Landing estática lista para GitHub Pages (carpeta `docs/`) |

## Licencia

Código fuente bajo licencia [MIT](LICENSE), © 2026 Kerwil Gil. Los componentes de terceros conservan sus propias licencias; la app de macOS incluye FFmpeg bajo GPL-3.0-or-later. Detalle en [`docs/LICENSE_COMPLIANCE.md`](docs/LICENSE_COMPLIANCE.md).

---

<p align="center"><strong>Snipra 1.0.0 · Local-first · Código fuente público · macOS arm64 sin notarizar · Ubuntu 24.04 amd64</strong></p>
