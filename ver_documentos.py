#!/usr/bin/env python3
"""
=============================================================================
 EXPORTADOR DE DOCUMENTOS RAG A PDF - VERSIÓN AUTOMÁTICA
 Genera un PDF con TODOS los documentos almacenados en ChromaDB,
 agrupados automáticamente por prefijo (sensor_, zona_, ctx_, perfil_,
 umbral_, ruta_, evento_, geo_, y cualquier otro que aparezca en el futuro).
 Imprime el texto completo de cada documento, sin truncar.
=============================================================================
"""
import os
import sys
import logging
from datetime import datetime
from collections import defaultdict, OrderedDict

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

# =====================================================================
#  IMPORTACIONES DE REPORTLAB
# =====================================================================
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        PageBreak,
    )
except ImportError as e:
    print(f"Error: install reportlab — pip install --upgrade reportlab ({e})")
    sys.exit(1)

try:
    import chromadb
except ImportError:
    print("Error: install chromadb — pip install chromadb")
    sys.exit(1)

try:
    import duckdb  # kept for parity with the original (not strictly required)
except ImportError:
    duckdb = None  # script still works without it


# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
DB_PATH = os.environ.get(
    "DB_PATH",
    os.path.join(os.path.dirname(__file__), "data", "trafico_madrid.duckdb"),
)
CHROMA_PATH = os.environ.get(
    "CHROMA_PATH",
    os.path.join(os.path.dirname(__file__), "data", "chroma_db"),
)
PDF_OUTPUT_PATH = os.environ.get(
    "PDF_OUTPUT_PATH",
    os.path.join(os.path.dirname(__file__), "data", "documentos_rag_sensores.pdf"),
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("export_rag_pdf")


# =====================================================================
#  PREFIJOS CONOCIDOS Y SUS TÍTULOS DE SECCIÓN
#  - Cualquier prefijo que NO esté aquí se incluye igualmente con un
#    título auto-generado (por ejemplo "📄 DOCUMENTOS DE NUEVOPREFIJO").
#  - El orden de esta lista determina el orden de las secciones en el PDF;
#    los prefijos desconocidos se añaden al final, ordenados alfabéticamente.
# =====================================================================
PREFIX_TITLES = OrderedDict([
    ("sensor_", "🔍 DOCUMENTOS DE SENSORES"),
    ("zona_",   "🗺️ DOCUMENTOS DE ZONAS"),
    ("perfil_", "📊 PERFILES ESTADÍSTICOS POR ZONA"),
    ("umbral_", "🚦 UMBRALES DE CONGESTIÓN POR ZONA"),
    ("ctx_",    "📚 DOCUMENTOS DE CONTEXTO (clima, ZBE, festivos…)"),
    ("ruta_",   "🛣️ DOCUMENTOS DE RUTAS DE ACCESO"),
    ("evento_", "🎉 DOCUMENTOS DE EVENTOS"),
    ("geo_",    "🌍 DOCUMENTOS DE GEOGRAFÍA"),
])


def detectar_prefijo(doc_id: str) -> str:
    """
    Extracts the prefix from a document ID.
    Returns everything up to and including the first underscore.

    Examples:
        "sensor_42_norte_a1" -> "sensor_"
        "ruta_a1_destinos"   -> "ruta_"
        "ctx_niebla_viento"  -> "ctx_"
        "myprefix_xyz"        -> "myprefix_"
        "noprefix"           -> "noprefix"   (fallback)
    """
    doc_id = (doc_id or "").lower()
    if "_" in doc_id:
        return doc_id.split("_", 1)[0] + "_"
    return doc_id or "(sin_id)"


def titulo_seccion(prefijo: str) -> str:
    """Returns the human-readable section title for a prefix."""
    if prefijo in PREFIX_TITLES:
        return PREFIX_TITLES[prefijo]
    # Auto-generated title for unknown prefixes
    nombre = prefijo.rstrip("_").upper()
    return f"📄 DOCUMENTOS DE {nombre}"


# =====================================================================
#  CONFIGURACIÓN DE ESTILOS PDF
# =====================================================================
def configurar_estilos():
    estilos = getSampleStyleSheet()

    estilos.add(ParagraphStyle(
        name="TituloPrincipal",
        parent=estilos["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#1a2234"),
        spaceAfter=30,
        alignment=TA_CENTER,
        fontName="Helvetica-Bold",
    ))
    estilos.add(ParagraphStyle(
        name="SubtituloSeccion",
        parent=estilos["Heading2"],
        fontSize=14,
        textColor=colors.HexColor("#3b82f6"),
        spaceAfter=15,
        spaceBefore=20,
        fontName="Helvetica-Bold",
    ))
    estilos.add(ParagraphStyle(
        name="TituloDocumento",
        parent=estilos["Heading3"],
        fontSize=12,
        textColor=colors.HexColor("#1a2234"),
        spaceAfter=10,
        spaceBefore=10,
        fontName="Helvetica-Bold",
        backColor=colors.HexColor("#e8ecf4"),
        borderWidth=1,
        borderColor=colors.HexColor("#3b82f6"),
        borderPadding=5,
    ))
    estilos.add(ParagraphStyle(
        name="TextoNormal",
        parent=estilos["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#2a3650"),
        spaceAfter=6,
        alignment=TA_JUSTIFY,
        fontName="Helvetica",
    ))
    estilos.add(ParagraphStyle(
        name="Metadata",
        parent=estilos["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#5a6478"),
        spaceAfter=4,
        fontName="Helvetica-Oblique",
    ))
    estilos.add(ParagraphStyle(
        name="InfoZona",
        parent=estilos["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#22c55e"),
        spaceAfter=8,
        fontName="Helvetica-Bold",
    ))
    estilos.add(ParagraphStyle(
        name="PiePagina",
        parent=estilos["Normal"],
        fontSize=8,
        textColor=colors.HexColor("#8b95a8"),
        alignment=TA_CENTER,
        fontName="Helvetica",
    ))
    return estilos


# =====================================================================
#  CLASE PARA GENERAR PDF
# =====================================================================
class ExportadorRAGPDF:
    def __init__(self, chroma_path, db_path, output_path):
        self.chroma_path = chroma_path
        self.db_path = db_path
        self.output_path = output_path
        self.chroma_client = None
        self.collection = None
        self.conn = None
        self.estilos = configurar_estilos()

    # ----------- Connections -----------

    def conectar(self):
        log.info("Connecting to ChromaDB...")
        self.chroma_client = chromadb.PersistentClient(path=self.chroma_path)
        self.collection = self.chroma_client.get_collection("sensores_madrid")
        log.info(f"  Collection: {self.collection.name}")
        log.info(f"  Total documents: {self.collection.count()}")

        if duckdb is not None and os.path.exists(self.db_path):
            log.info("Connecting to DuckDB (read-only)...")
            self.conn = duckdb.connect(self.db_path, read_only=True)
            log.info(f"  Database: {self.db_path}")

    def cerrar(self):
        if self.conn:
            self.conn.close()
        log.info("Connections closed.")

    # ----------- Document retrieval -----------

    def obtener_todos_documentos(self):
        """Pull every document from the collection (no limit)."""
        log.info("Loading every document from ChromaDB...")
        resultados = self.collection.get(
            include=["documents", "metadatas"],
            limit=None,
        )
        documentos = []
        for i, doc_id in enumerate(resultados["ids"]):
            documentos.append({
                "id": doc_id,
                "texto": resultados["documents"][i],
                "metadata": (resultados["metadatas"] or [{}])[i] or {},
            })
        log.info(f"  {len(documentos)} documents loaded")
        return documentos

    def agrupar_por_prefijo(self, documentos):
        """Group documents by the prefix detected from their ID."""
        grupos = defaultdict(list)
        for doc in documentos:
            grupos[detectar_prefijo(doc["id"])].append(doc)

        # Sort each group internally by ID for predictable output
        for prefijo in grupos:
            grupos[prefijo].sort(key=lambda d: d["id"])

        # Order the prefixes: known prefixes first (in PREFIX_TITLES order),
        # then any unknown prefixes alphabetically.
        prefijos_ordenados = []
        for p in PREFIX_TITLES:
            if p in grupos:
                prefijos_ordenados.append(p)
        for p in sorted(grupos.keys()):
            if p not in PREFIX_TITLES:
                prefijos_ordenados.append(p)

        log.info("Documents per prefix:")
        for p in prefijos_ordenados:
            log.info(f"  {p:<10s} → {len(grupos[p])} documents")

        return prefijos_ordenados, grupos

    # ----------- PDF pieces -----------

    def crear_encabezado(self):
        elementos = []
        elementos.append(Paragraph(
            "📊 DOCUMENTOS RAG - SISTEMA DE TRÁFICO MADRID",
            self.estilos["TituloPrincipal"],
        ))
        elementos.append(Spacer(1, 0.3 * cm))
        fecha = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        elementos.append(Paragraph(
            f"Generated on: {fecha} | Total documents: {self.collection.count()}",
            self.estilos["Metadata"],
        ))
        elementos.append(Spacer(1, 0.5 * cm))

        linea = Table([["-" * 80]], colWidths=[15 * cm])
        linea.setStyle(TableStyle([
            ("LINEBELOW", (0, 0), (-1, 0), 1, colors.HexColor("#3b82f6")),
        ]))
        elementos.append(linea)
        elementos.append(Spacer(1, 0.5 * cm))
        return elementos

    def crear_tabla_resumen(self, prefijos_ordenados, grupos):
        """Summary table — one row per detected prefix."""
        elementos = []
        elementos.append(Paragraph(
            "📋 RESUMEN DE DOCUMENTOS",
            self.estilos["SubtituloSeccion"],
        ))

        total = sum(len(grupos[p]) for p in prefijos_ordenados)
        datos = [["Prefix", "Section", "Count", "%"]]
        for p in prefijos_ordenados:
            n = len(grupos[p])
            pct = f"{n * 100 // max(total, 1)}%"
            seccion = titulo_seccion(p)
            # strip leading emoji for the table
            seccion_corto = seccion
            for emoji_prefix in ("🔍 ", "🗺️ ", "📊 ", "🚦 ", "📚 ", "🛣️ ", "🎉 ", "🌍 ", "📄 "):
                if seccion_corto.startswith(emoji_prefix):
                    seccion_corto = seccion_corto[len(emoji_prefix):]
                    break
            datos.append([p, seccion_corto, str(n), pct])
        datos.append(["TOTAL", "", str(total), "100%"])

        tabla = Table(datos, colWidths=[2.5 * cm, 9 * cm, 2 * cm, 1.5 * cm])
        tabla.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3b82f6")),
            ("TEXTCOLOR",  (0, 0), (-1, 0), colors.whitesmoke),
            ("ALIGN",      (0, 0), (-1, -1), "CENTER"),
            ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",   (0, 0), (-1, 0), 11),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
            ("BACKGROUND", (0, 1), (-1, -2), colors.HexColor("#e8ecf4")),
            ("TEXTCOLOR",  (0, 1), (-1, -2), colors.HexColor("#1a2234")),
            ("FONTNAME",   (0, 1), (-1, -2), "Helvetica"),
            ("FONTSIZE",   (0, 1), (-1, -2), 10),
            ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#1a2234")),
            ("TEXTCOLOR",  (0, -1), (-1, -1), colors.whitesmoke),
            ("FONTNAME",   (0, -1), (-1, -1), "Helvetica-Bold"),
            ("GRID",       (0, 0), (-1, -1), 1, colors.HexColor("#2a3650")),
        ]))
        elementos.append(tabla)
        elementos.append(Spacer(1, 1 * cm))
        return elementos

    def crear_seccion_documento(self, doc, numero, total):
        """Render one document. Full text, no truncation."""
        elementos = []

        elementos.append(Paragraph(
            f"📄 Document #{numero} / {total} - ID: {doc['id']}",
            self.estilos["TituloDocumento"],
        ))

        if doc["metadata"]:
            elementos.append(Paragraph("<b>Metadata</b>", self.estilos["Metadata"]))
            for clave, valor in doc["metadata"].items():
                if valor is not None and valor != "":
                    texto_meta = f"  • {clave}: {valor}"
                    texto_meta = (texto_meta.replace("&", "&amp;")
                                            .replace("<", "&lt;")
                                            .replace(">", "&gt;"))
                    elementos.append(Paragraph(texto_meta, self.estilos["Metadata"]))
            elementos.append(Spacer(1, 0.2 * cm))

        # Full text — no truncation. Long blocks get periodic
        # paragraph breaks so reportlab can wrap them safely.
        elementos.append(Paragraph("<b>Content:</b>", self.estilos["InfoZona"]))
        texto_completo = doc["texto"] or ""
        texto_escaped = (texto_completo.replace("&", "&amp;")
                                       .replace("<", "&lt;")
                                       .replace(">", "&gt;"))

        if len(texto_escaped) > 800:
            partes = texto_escaped.split(". ")
            buf = ""
            for i, parte in enumerate(partes):
                if not parte.strip():
                    continue
                buf += parte.strip()
                if not parte.strip().endswith("."):
                    buf += ". "
                else:
                    buf += " "
                if (i + 1) % 4 == 0:
                    buf += "<br/><br/>"
            elementos.append(Paragraph(buf, self.estilos["TextoNormal"]))
        else:
            elementos.append(Paragraph(texto_escaped, self.estilos["TextoNormal"]))

        elementos.append(Spacer(1, 0.5 * cm))
        return elementos

    # ----------- PDF assembly -----------

    def generar_pdf(self):
        log.info("Building PDF...")
        doc_template = SimpleDocTemplate(
            self.output_path,
            pagesize=A4,
            rightMargin=2 * cm, leftMargin=2 * cm,
            topMargin=2 * cm, bottomMargin=2 * cm,
        )

        elementos = []

        # 1) Header
        elementos.extend(self.crear_encabezado())

        # 2) Load + group every document
        documentos = self.obtener_todos_documentos()
        prefijos_ordenados, grupos = self.agrupar_por_prefijo(documentos)

        # 3) Summary table
        elementos.extend(self.crear_tabla_resumen(prefijos_ordenados, grupos))
        elementos.append(PageBreak())

        # 4) One section per detected prefix
        for prefijo in prefijos_ordenados:
            docs_grupo = grupos[prefijo]
            if not docs_grupo:
                continue

            elementos.append(Paragraph(
                titulo_seccion(prefijo),
                self.estilos["SubtituloSeccion"],
            ))
            elementos.append(Paragraph(
                f"({len(docs_grupo)} documents with prefix {prefijo!r})",
                self.estilos["Metadata"],
            ))
            elementos.append(Spacer(1, 0.5 * cm))

            for i, doc in enumerate(docs_grupo, 1):
                elementos.extend(self.crear_seccion_documento(doc, i, len(docs_grupo)))
                if i % 5 == 0 and i < len(docs_grupo):
                    elementos.append(PageBreak())

            elementos.append(PageBreak())

        # 5) Footer
        elementos.append(Spacer(1, 1 * cm))
        elementos.append(Paragraph("=" * 80, self.estilos["PiePagina"]))
        elementos.append(Paragraph(
            f"Generated: {datetime.now().strftime('%d/%m/%Y %H:%M')} | "
            f"Sistema Tráfico Madrid",
            self.estilos["PiePagina"],
        ))

        # 6) Build
        try:
            doc_template.build(elementos)
            log.info(f"PDF written to: {self.output_path}")
            if os.path.exists(self.output_path):
                tam_mb = os.path.getsize(self.output_path) / (1024 * 1024)
                log.info(f"  Size: {tam_mb:.2f} MB")
                log.info(f"  Documents: {len(documentos)}")
                log.info(f"  Prefixes:  {len(prefijos_ordenados)}")
            return self.output_path
        except Exception as e:
            log.error(f"Error writing PDF: {e}")
            raise


# =====================================================================
#  MAIN
# =====================================================================

def main():
    print("\n" + "=" * 80)
    print("  EXPORTADOR DE DOCUMENTOS RAG A PDF — AUTOMÁTICO")
    print("  Sistema de Tráfico Madrid")
    print("=" * 80 + "\n")

    os.makedirs(os.path.dirname(PDF_OUTPUT_PATH), exist_ok=True)

    if not os.path.exists(CHROMA_PATH):
        log.error(f"ChromaDB folder not found: {CHROMA_PATH}")
        sys.exit(1)

    exportador = ExportadorRAGPDF(CHROMA_PATH, DB_PATH, PDF_OUTPUT_PATH)

    try:
        exportador.conectar()
        ruta_pdf = exportador.generar_pdf()

        print("\n" + "=" * 80)
        print("  EXPORTACIÓN COMPLETADA")
        print("=" * 80)
        print(f"  PDF: {ruta_pdf}")
        if os.path.exists(ruta_pdf):
            print(f"  Size: {os.path.getsize(ruta_pdf) / (1024 * 1024):.2f} MB")
        print("=" * 80 + "\n")

    except Exception as e:
        log.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        exportador.cerrar()


if __name__ == "__main__":
    main()
