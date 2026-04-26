"""
RAG (Retrieval-Augmented Generation) para los 3 documentos de política.

ESTRATEGIA ELEGIDA — por qué NO usamos Bedrock Knowledge Bases + OpenSearch:
  OpenSearch Serverless cuesta mínimo ~$350/mes (2 OCUs × $0.24/hora × 730h).
  Con un presupuesto de $25 eso agota el dinero en menos de 2 horas.

  En cambio, este módulo hace RAG en memoria Python:
    - Carga los 3 Markdown desde S3 UNA SOLA VEZ al iniciar (lru_cache)
    - Los divide en secciones por encabezados ##
    - Busca el chunk más relevante con scoring por palabras clave
    - Costo total: $0 (solo los tokens que ocupa el chunk en el prompt de Bedrock)

FLUJO DEL RAG:
  1. [Offline — una vez] Cargar .md desde S3 → dividir en chunks → guardar en RAM
  2. [Online — por consulta] Normalizar pregunta → calcular score vs cada chunk
                             → retornar el top-1 como contexto para el LLM

CÓMO SE USA EN EL AGENTE:
  Cuando el LLM llama a la @tool search_policy("pregunta del usuario"),
  este módulo devuelve el chunk más relevante. Ese chunk se convierte en
  el contexto que el LLM usa para responder. El agente NUNCA responde sobre
  políticas desde su conocimiento interno — solo desde este contexto.
"""

from __future__ import annotations
import re
import unicodedata
import logging
import boto3
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

# ── Configuración del bucket ───────────────────────────────────────────────────
# Ruta EXACTA de tu carpeta en S3 (mayúscula, sin tilde, tal como aparece en consola)
S3_BUCKET = "datasets-strands"
S3_PREFIX = "Politicas/"   # <-- tu carpeta se llama Politicas/ con P mayúscula

# ── Vocabulario de boost por dominio ─────────────────────────────────────────
# Las keys deben ser el stem exacto de cada archivo (nombre sin extensión).
# Tus archivos en S3 se llaman:
#   Política de devoluciones.md  → stem = "Política de devoluciones"
#   Política de garantía.md      → stem = "Política de garantía"
#   Políticas de envío.md        → stem = "Políticas de envío"
_DOMAIN_BOOST: dict[str, set[str]] = {
    "Política de devoluciones": {
        "devolucion", "devolver", "cambio", "cambiar", "reembolso",
        "cancelar", "cancelacion", "retorno", "plazo", "devuelto",
    },
    "Política de garantía": {
        "garantia", "garantizar", "falla", "defecto", "reparacion",
        "reparar", "reemplazo", "tecnico", "fabrica", "averiado",
    },
    "Políticas de envío": {
        "envio", "entrega", "despacho", "transportadora", "guia",
        "tracking", "seguimiento", "domicilio", "paquete", "demora",
    },
}


# ═════════════════════════════════════════════════════════════════════════════
# SECCIÓN 1 — CARGA Y CHUNKING
# Responsabilidad: bajar los .md de S3 y dividirlos en secciones manejables.
# ═════════════════════════════════════════════════════════════════════════════

def _fetch_markdown_files() -> list[dict]:
    """
    Descarga todos los archivos .md de la carpeta S3 y los divide en chunks.

    Un chunk = una sección ## de un documento.
    Cada chunk es un dict con: source (nombre archivo), title (título sección),
    text (texto completo de la sección).

    Fallback: si S3 no está disponible, busca los archivos en disco local
    (útil para desarrollar sin conexión a AWS).
    """
    s3 = boto3.client("s3", region_name="us-east-1")
    chunks: list[dict] = []

    try:
        # Lista todos los objetos dentro del prefijo (carpeta)
        response = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=S3_PREFIX)
        objects  = response.get("Contents", [])
        logger.info("RAG: encontrados %d objetos en s3://%s/%s",
                    len(objects), S3_BUCKET, S3_PREFIX)
    except Exception as exc:
        logger.error("RAG: no pude listar S3 (%s). Usando fallback local.", exc)
        return _fallback_local()

    for obj in objects:
        key = obj["Key"]
        if not key.endswith(".md"):
            continue
        try:
            body   = s3.get_object(Bucket=S3_BUCKET, Key=key)["Body"].read()
            text   = body.decode("utf-8")
            source = Path(key).stem          # ej: "Política_de_devoluciones"
            chunks.extend(_split_by_sections(text, source))
        except Exception as exc:
            logger.error("RAG: error leyendo %s: %s", key, exc)

    if not chunks:
        logger.warning("RAG: 0 chunks desde S3. Usando fallback local.")
        return _fallback_local()

    logger.info("RAG: %d chunks cargados desde S3.", len(chunks))
    return chunks


def _split_by_sections(text: str, source: str) -> list[dict]:
    """
    Divide un Markdown en chunks por encabezado ##.

    Estrategia: re.split en líneas que empiezan con ##.
    Preserva el encabezado dentro de cada chunk para que el título
    sea buscable y el LLM sepa de qué sección viene.

    Ejemplo para Política_de_devoluciones.md:
      chunk 1 → ## Nuestra Garantía de Satisfacción  + su texto
      chunk 2 → ## Plazos para Devoluciones y Cambios + su texto
      ...
    """
    chunks: list[dict] = []

    # Divide cuando encuentra una línea que empieza con "##"
    # El (?=) es lookahead: no consume el ## al dividir
    sections = re.split(r'\n(?=## )', text.strip())

    for section in sections:
        section = section.strip()
        if len(section) < 60:          # descarta fragmentos insignificantes
            continue

        # Extrae el título: primera línea sin los # y sin negritas **
        first_line = section.split('\n')[0]
        title = re.sub(r'^#+\s*', '', first_line).strip()
        title = re.sub(r'\*+', '', title).strip()

        chunks.append({
            "source": source,   # nombre del archivo sin extensión
            "title":  title,    # título de la sección (ej: "Plazos para Devoluciones")
            "text":   section,  # texto completo de la sección
        })

    return chunks


def _fallback_local() -> list[dict]:
    """Carga .md desde disco local cuando S3 no está disponible."""
    chunks: list[dict] = []
    candidates = [
        Path("data/policies"),
        Path("policies"),
        Path(__file__).parent.parent / "data" / "policies",
    ]
    for directory in candidates:
        if not directory.exists():
            continue
        for md_file in sorted(directory.glob("*.md")):
            text = md_file.read_text(encoding="utf-8")
            chunks.extend(_split_by_sections(text, md_file.stem))
        if chunks:
            logger.info("RAG fallback: %d chunks desde %s", len(chunks), directory)
            break
    return chunks


@lru_cache(maxsize=1)
def _get_chunks() -> tuple[dict, ...]:
    """
    Punto de entrada para obtener los chunks.
    lru_cache garantiza que S3 se descarga UNA SOLA VEZ por proceso
    (no en cada query del usuario). Los chunks viven en RAM.
    Costo de la carga: ~$0 (3 archivos pequeños en S3).
    """
    return tuple(_fetch_markdown_files())


# ═════════════════════════════════════════════════════════════════════════════
# SECCIÓN 2 — NORMALIZACIÓN DE TEXTO
# Convierte texto a un set de palabras comparables, sin tildes ni ruido.
# ═════════════════════════════════════════════════════════════════════════════

def _normalize(text: str) -> set[str]:
    """
    Convierte texto a set de palabras normalizadas.

    Pasos:
      1. NFD decomposition: separa letra base de su tilde → "á" = "a" + acento
      2. Filtra categoría Mn (marcas no-espaciadoras = tildes, diéresis, etc.)
      3. Extrae solo palabras de ≥4 letras → elimina artículos y preposiciones
         ("que", "los", "con") que aportan ruido al score.

    Resultado: "¿Cuántos días para devolver?" → {"dias", "para", "devolver", "cuantos"}
    """
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return set(re.findall(r"[a-z]{4,}", text))


# ═════════════════════════════════════════════════════════════════════════════
# SECCIÓN 3 — RANKING Y BÚSQUEDA
# Calcula qué chunk responde mejor la pregunta del usuario.
# ═════════════════════════════════════════════════════════════════════════════

def search_policy(query: str) -> str:
    """
    Función principal del RAG. Recibe la pregunta del usuario y devuelve
    el chunk más relevante, listo para inyectar en el prompt del LLM.

    FÓRMULA DE SCORE (mayor = más relevante):
      score = base_match
            + domain_boost × 3   ← peso alto: orienta hacia el documento correcto
            + title_boost  × 2   ← peso medio: sección que habla del tema exacto

    Por qué esta fórmula:
      - base_match solo cuenta palabras en común → puede empatar muchos chunks
      - domain_boost rompe empates entre documentos (devoluciones vs garantía)
      - title_boost premia la sección cuyo título habla del tema exactamente

    Ejemplo:
      query = "cuántos días para devolver un televisor"
      chunk  = "## Plazos para Devoluciones" de Política_de_devoluciones.md
        base_match  = len({"dias","para","devolver"} ∩ chunk_words)    = ~6
        domain_boost= len({"devolver"} ∩ _DOMAIN_BOOST[devoluciones]) = 1×3 = 3
        title_boost = len({"plazos","devolucion"} ∩ query_words)      = 1×2 = 2
        TOTAL = 11 → gana sobre cualquier chunk de garantía o envío

    Returns:
        String con encabezado de fuente + texto de la sección (máx 2000 chars).
        El LLM usa este string como contexto y no puede inventar más allá de él.
    """
    chunks  = _get_chunks()
    q_words = _normalize(query)

    if not chunks:
        return "No hay documentos de política disponibles en este momento."

    scored: list[tuple[int, dict]] = []

    for chunk in chunks:
        base_match   = len(q_words & _normalize(chunk["text"]))
        domain_boost = len(q_words & _DOMAIN_BOOST.get(chunk["source"], set())) * 3
        title_boost  = len(q_words & _normalize(chunk["title"])) * 2
        total        = base_match + domain_boost + title_boost
        scored.append((total, chunk))

    # Ordena de mayor a menor score
    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_chunk = scored[0]

    # Si el score es 0, ningún chunk tiene relación con la pregunta
    if best_score == 0:
        return (
            "No encontré información específica sobre eso en nuestras políticas. "
            "Puedes contactarnos en soporte@omniretail.com."
        )

    # Formatea el contexto para el LLM: fuente + sección + texto (máx 2000 chars)
    # El límite de 2000 chars evita inflar el contexto con secciones muy largas,
    # lo que reduciría tokens disponibles para la respuesta y aumentaría el costo.
    return (
        f"[POLÍTICA OFICIAL — {best_chunk['source']} | "
        f"Sección: {best_chunk['title']}]\n\n"
        f"{best_chunk['text'][:2000]}"
    )