#!/usr/bin/env python3


import os
import sys
import logging
import json
from datetime import date, timedelta

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

import duckdb
import chromadb
from chromadb.config import Settings

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
DB_PATH = os.environ.get("DB_PATH", os.path.join(os.path.dirname(__file__), "data", "trafico_madrid.duckdb"))
CHROMA_PATH = os.environ.get("CHROMA_PATH", os.path.join(os.path.dirname(__file__), "data", "chroma_db"))

# Multilingual embedder so Spanish-only context docs (ctx_niebla_viento,
# ctx_lluvia, ctx_manifestaciones_eventos, ...) embed properly alongside
# English queries. Must match agent.py's RAG_EMBEDDING_MODEL — the model
# name is written into the collection's metadata so the agent can detect
# a mismatch at startup.
RAG_EMBEDDING_MODEL = os.environ.get(
    "RAG_EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"
)


def _build_rag_embedding_function():
    """Build the SentenceTransformer-backed chroma embedding function."""
    from chromadb.utils import embedding_functions
    try:
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=RAG_EMBEDDING_MODEL
        )
    except Exception as e:
        raise RuntimeError(
            f"Could not load RAG embedder {RAG_EMBEDDING_MODEL!r}: {e}. "
            f"Install with: pip install sentence-transformers"
        ) from e

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("setup_rag")



# =====================================================================
#  DOCUMENTOS DE RUTAS ACCESO → DESTINO
# =====================================================================

DOCUMENTOS_RUTAS = [
    {
        "id": "ruta_a1_destinos",
        "text": (
            "Ruta desde acceso norte (A-1) a Madrid: "
            "Plaza de Castilla: primera salida directa. "
            "Bernabéu/Castellana: A-1 → Castellana sur. "
            "Centro (Sol/Gran Vía): A-1 → Castellana → Colón → Gran Vía. "
            "Retiro: A-1 → M-30 Este → salida O'Donnell. "
            "Atocha: A-1 → M-30 Este → salida Atocha."
        ),
        "metadata": {"tipo": "ruta", "acceso_origen": "norte_a1"},
    },
    {
        "id": "ruta_a2_destinos",
        "text": (
            "Ruta desde acceso noreste (A-2) a Madrid: "
            "Bernabéu: salida Castellana Norte. "
            "Centro: A-2 → M-30 → Av. América → Alcalá → Sol. "
            "Retiro: A-2 → M-30 → O'Donnell/Ibiza. "
            "Atocha: A-2 → M-30 Sur → Méndez Álvaro. "
            "B. Salamanca: A-2 → Av. América → Diego de León."
        ),
        "metadata": {"tipo": "ruta", "acceso_origen": "noreste_a2"},
    },
    {
        "id": "ruta_a3_destinos",
        "text": (
            "Ruta desde acceso este (A-3) a Madrid: "
            "Retiro: A-3 → M-30 → Conde de Casal/Ibiza. "
            "Atocha: A-3 → M-30 Sur → Atocha directa. "
            "Centro: A-3 → M-30 → Atocha → Prado → Sol. "
            "B. Salamanca: A-3 → M-30 Norte → O'Donnell."
        ),
        "metadata": {"tipo": "ruta", "acceso_origen": "este_a3"},
    },
    {
        "id": "ruta_a4_destinos",
        "text": (
            "Ruta desde acceso sur (A-4) a Madrid: "
            "Atocha: A-4 → M-30 → Méndez Álvaro/Atocha. "
            "Centro: A-4 → M-30 → Atocha → Prado. "
            "Retiro: A-4 → M-30 Este → Pacífico/Ibiza."
        ),
        "metadata": {"tipo": "ruta", "acceso_origen": "sur_a4"},
    },
    {
        "id": "ruta_a5_destinos",
        "text": (
            "Ruta desde acceso oeste (A-5) a Madrid: "
            "Palacio Real: A-5 → Pº Extremadura → Puerta del Ángel. "
            "Moncloa: A-5 → M-30 Oeste → Moncloa. "
            "Gran Vía: A-5 → Princesa → Gran Vía."
        ),
        "metadata": {"tipo": "ruta", "acceso_origen": "oeste_a5"},
    },
    {
        "id": "ruta_a6_destinos",
        "text": (
            "Ruta desde acceso noroeste (A-6) a Madrid: "
            "Moncloa: acceso directo (A-6 termina en Moncloa). "
            "Ciudad Universitaria: salida directa. "
            "Centro: A-6 → Princesa → Plaza España → Gran Vía. "
            "Bernabéu: A-6 → M-30 Norte → Castellana."
        ),
        "metadata": {"tipo": "ruta", "acceso_origen": "noroeste_a6"},
    },
]


# =====================================================================
#  DOCUMENTOS DE EVENTOS RECURRENTES
# =====================================================================

DOCUMENTOS_EVENTOS = [
    {
        "id": "evento_partidos_bernabeu",
        "text": (
            "Partidos Real Madrid en Bernabéu: congestión zona Bernabéu y Castellana "
            "2-3h antes y 30-60min después. Azca también afectada. "
            "Champions martes/miércoles: menos impacto extra (coincide salida laboral)."
        ),
        "metadata": {"tipo": "evento", "subtipo": "deporte"},
    },
    {
        "id": "evento_operacion_salida",
        "text": (
            "Operaciones salida/retorno: Puentes viernes 15-21h todos los accesos, "
            "retorno dom/lun 17-22h. Más afectados: A-6 (sierra), A-3 (Levante), A-4 (sur). "
            "Navidad: salida 23dic, retorno 26dic y 7ene. "
            "Semana Santa: salida Jueves Santo mañana, retorno Domingo tarde. "
            "Agosto: salida última semana julio, retorno última semana agosto."
        ),
        "metadata": {"tipo": "evento", "subtipo": "operacion_salida"},
    },
    {
        "id": "evento_navidad_compras",
        "text": (
            "Navidad 1-23 dic: Sol, Gran Vía, B.Salamanca, Azca +15-25% tráfico. "
            "Peor: sábados y viernes tarde 16-20h. Alumbrado Gran Vía atrae más coches. "
            "24 y 31 dic: tráfico cae tras las 14h."
        ),
        "metadata": {"tipo": "evento", "subtipo": "navidad"},
    },
    {
        "id": "evento_septiembre",
        "text": (
            "Primer lunes septiembre: pico anual de tráfico, 8-9:30h. "
            "Más afectados: Ciudad Universitaria, Moncloa, Chamberí, B.Salamanca. "
            "Efecto dura 2 semanas."
        ),
        "metadata": {"tipo": "evento", "subtipo": "septiembre"},
    },
    {
        "id": "evento_agosto",
        "text": (
            "Agosto: Madrid se vacía, -30-50% en zonas interiores. "
            "Más afectadas: Azca (oficinas), Ciudad Universitaria, B.Salamanca. "
            "M-30 más estable. Accesos: más salida primera semana, más entrada última."
        ),
        "metadata": {"tipo": "evento", "subtipo": "agosto"},
    },
]



# =====================================================================
#  DOCUMENTOS DE CONTEXTO GEOGRÁFICO
# =====================================================================

DOCUMENTOS_GEOGRAFIA = [
    {
        "id": "geo_distritos",
        "text": (
            "Distritos y zonas tráfico Madrid: "
            "1-Centro: Sol, Gran Vía, Palacio Real, Lavapiés. "
            "2-Arganzuela: sur Atocha, Legazpi. 3-Retiro: Retiro, Menéndez Pelayo. "
            "4-Salamanca: Serrano, Goya. 5-Chamartín: Bernabéu, Plaza Castilla. "
            "6-Tetuán: Azca, Cuatro Torres. 7-Chamberí: Alonso Martínez. "
            "9-Moncloa: Moncloa, Ciudad Universitaria."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "distritos"},
    },
    {
        "id": "geo_ejes",
        "text": (
            "Ejes viales Madrid: Castellana-Prado-Recoletos norte-sur principal. "
            "Gran Vía este-oeste centro. Princesa: Moncloa-centro. "
            "Alcalá: Sol-Ventas-Cibeles. Bravo Murillo: Cuatro Caminos norte."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "ejes"},
    },
    {
        "id": "geo_hospitales",
        "text": (
            "Hospitales Madrid: La Paz (Plaza Castilla), Gregorio Marañón (Retiro), "
            "12 de Octubre (M-30 Sur), Clínico San Carlos (Moncloa), "
            "Ramón y Cajal (A-1 norte), La Princesa (B.Salamanca), "
            "Puerta de Hierro (A-6), Jiménez Díaz (Argüelles)."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "hospitales"},
    },
    {
        "id": "geo_universidades",
        "text": (
            "Universidades Madrid: UCM Ciudad Universitaria (tráfico L-V 8-9h lectivo), "
            "UPM Moncloa/CU, UAM Cantoblanco (A-1), UC3M Getafe(A-4)/Leganés(A-42), "
            "UNED Atocha. Exámenes ene-feb/may-jun: más tráfico matinal."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "universidades"},
    },
    {
        "id": "geo_estadios",
        "text": (
            "Estadios Madrid: Bernabéu (Castellana, 80k), Metropolitano (A-2 noreste), "
            "WiZink (B.Salamanca), IFEMA (A-2, ferias), Las Ventas (Ventas, abr-oct)."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "estadios"},
    },
]


# =====================================================================
#  DOCUMENTOS DE CONTEXTO EXTRA (histórico, meteo, regulación)
# =====================================================================

DOCUMENTOS_CONTEXTO_EXTRA = [
    {
        "id": "ctx_lluvia",
        "text": (
            "Lluvia en Madrid: +15-25% ocupación interior, -10-20% velocidad M-30. "
            "Hora punta se extiende 30-45min. Más afectadas: Gran Vía, M-30, A-3, A-4. "
            "Tormentas de verano (junio-septiembre): lluvias intensas breves que causan "
            "retenciones puntuales, especialmente en túneles de la M-30 y pasos inferiores. "
            "Lluvias persistentes de otoño (octubre-noviembre): efecto más prolongado."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "meteorologia"},
    },
    {
        "id": "ctx_covid",
        "text": (
            "COVID-19 tráfico Madrid: Ene-Feb 2020 normal. Mar-Jun 2020 -70-80%. "
            "Jul-Sep 2020 recuperación 60-70%. 2021: 85-90%. 2022+: normalización. "
            "2020 es atípico en comparativas."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "covid"},
    },
    {
        "id": "ctx_madrid_central",
        "text": (
            "Madrid Central/Madrid 360 desde nov 2018: restricción tráfico Distrito Centro "
            "(Sol, Gran Vía, Callao, Palacio Real, Lavapiés). Reducción intensidad significativa. "
            "Zona de Bajas Emisiones (ZBE): desde 2022, vehículos sin etiqueta DGT no pueden "
            "entrar dentro de la M-30. Los más contaminantes tienen restricciones adicionales "
            "en episodios de alta contaminación (protocolo anticontaminación)."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "regulacion"},
    },
    {
        "id": "ctx_m30_c30",
        "text": (
            "M-30 y C-30 (Calle 30) son la MISMA vía. "
            "Nombre oficial 'Calle 30' desde remodelación 2004-2007. "
            "Soterramiento: tramo sur (Manzanares), Av.América, junto al Retiro. "
            "Longitud total: ~32,5 km. Velocidad máxima: 70-90 km/h según tramo. "
            "Es la vía urbana con mayor volumen de tráfico de España."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "infraestructura"},
    },
    {
        "id": "ctx_semana_santa_detalle",
        "text": (
            "Semana Santa en Madrid: las fechas varían cada año (marzo o abril). "
            "Jueves Santo: festivo, operación salida desde las 7h. Accesos A-3 (Levante), "
            "A-4 (Andalucía) y A-6 (Galicia) con mayor saturación entre 8-14h. "
            "Viernes Santo: festivo, Madrid muy vacío, tráfico interior -40-50%. "
            "Sábado Santo: tráfico bajo todo el día. "
            "Domingo de Resurrección: operación retorno desde 16h, pico 18-22h en accesos. "
            "Procesiones centro (Miércoles-Viernes Santo): cortes en Sol, Gran Vía, "
            "Puerta de Alcalá. Tráfico interior desvíos significativos 17-23h."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "semana_santa"},
    },
    {
        "id": "ctx_puentes_festivos",
        "text": (
            "Puentes más importantes en Madrid y su efecto en el tráfico: "
            "Puente de la Constitución (6-8 diciembre): el puente más largo, "
            "operación salida 5dic desde 14h, retorno 8dic desde 16h. Todos los accesos saturados. "
            "Puente de mayo (1-2 mayo): Día del Trabajador + Comunidad de Madrid. "
            "Salida 30abr tarde, retorno 2may tarde. A-3 y A-4 muy afectados. "
            "Puente de San Isidro (15 mayo): si cae jueves o martes se hace puente. "
            "Menos operación salida que otros puentes (fiesta local, no nacional). "
            "Puente de octubre (12 octubre, Fiesta Nacional): salida 11oct tarde. "
            "Puente de noviembre (1 nov, Todos los Santos + 9 nov Almudena): "
            "si se juntan, uno de los puentes más largos del año."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "puentes"},
    },
    {
        "id": "ctx_san_isidro",
        "text": (
            "Fiestas de San Isidro (15 de mayo): festivo local de Madrid. "
            "Pradera de San Isidro (zona sur, Carabanchel): concentración masiva, "
            "afecta tráfico en A-42, sur de M-30 y Carabanchel. "
            "Verbenas y conciertos en Las Vistillas y alrededores del centro toda la semana. "
            "Corridas de toros en Las Ventas: 10 días con tráfico extra zona Ventas 17-20h. "
            "Centro de Madrid más concurrido de lo habitual entre 11-15 de mayo."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "fiestas_locales"},
    },
    {
        "id": "ctx_nieve_ola_calor",
        "text": (
            "Nieve en Madrid: evento infrecuente pero de alto impacto. "
            "La gran nevada Filomena (enero 2021) paralizó Madrid 5 días. "
            "Nevadas ligeras: M-30 y accesos norte (A-1, A-6) más afectados. "
            "Heladas matinales (dic-feb): ralentizan tráfico 7-9h, especialmente "
            "en pasos elevados de M-30 y accesos norte/noroeste. "
            "Olas de calor (julio-agosto): efecto menor en tráfico, Madrid ya vacío en agosto. "
            "Contaminación por calor: puede activar protocolo anticontaminación con restricciones "
            "a vehículos sin etiqueta en interior de M-30."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "meteorologia_extrema"},
    },
    {
        "id": "ctx_calendario_escolar",
        "text": (
            "Calendario escolar y tráfico en Madrid: "
            "Inicio curso (primera semana de septiembre): pico anual de congestión, "
            "especialmente zona Moncloa, Ciudad Universitaria, Chamberí, Salamanca. "
            "Fin de curso (última semana de junio): caída gradual, menos tráfico mañanas. "
            "Vacaciones escolares (Navidad, Semana Santa, verano): reducciones notables. "
            "Periodo de exámenes universitarios (enero-febrero, mayo-junio): "
            "más tráfico zona Ciudad Universitaria y campus universitarios. "
            "Días sin cole (jornadas de libre disposición): tráfico escolar desaparece "
            "pero el laboral se mantiene."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "calendario_escolar"},
    },
    {
        "id": "ctx_manifestaciones_eventos",
        "text": (
            "Manifestaciones y grandes eventos en Madrid: "
            "Manifestaciones frecuentes en Castellana (Colón→Cibeles o Cibeles→Atocha): "
            "cortan 2-4 carriles, desvían tráfico a calles paralelas. Normalmente sábados. "
            "Maratón de Madrid (abril): cortes masivos en todo el centro y M-30, 8-14h. "
            "Cabalgata de Reyes (5 enero): centro cortado 17-21h, afecta Castellana, "
            "Gran Vía, Sol, Alcalá. "
            "Manifestación del Orgullo (julio): Alcalá-Gran Vía-Sol, sábado tarde. "
            "Eventos IFEMA (ferias, congresos): picos tráfico A-2, zona Barajas/Hortaleza. "
            "Conciertos Bernabéu/Metropolitano/WiZink: mismos patrones que partidos."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "eventos_sociales"},
    },
    {
        "id": "ctx_obras_cortes",
        "text": (
            "Obras y cortes frecuentes en Madrid: "
            "M-30: obras de mantenimiento nocturnas frecuentes (23h-6h), "
            "cierre de túneles para limpieza/revisión 1-2 noches al mes. "
            "Gran Vía: peatonalizaciones parciales reducen capacidad de tráfico permanentemente. "
            "Castellana: obras de Metro/infraestructura pueden afectar carriles durante meses. "
            "Accesos: obras en autovías (ensanchamientos, nuevos enlaces) generan retenciones "
            "durante semanas/meses con carriles cortados."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "obras"},
    },
    {
        "id": "ctx_transporte_publico",
        "text": (
            "Relación transporte público-tráfico en Madrid: "
            "Huelga de Metro/autobuses: incremento inmediato del 20-40% en tráfico rodado, "
            "especialmente en M-30 y ejes principales (Castellana, Alcalá, Gran Vía). "
            "Huelga de Cercanías: más impacto en accesos (A-1, A-2, A-3, A-4) ya que los "
            "usuarios de cercanías se pasan al coche. "
            "Cierre de líneas de Metro por obras: efecto localizado pero significativo "
            "en la zona afectada. "
            "Noches de fin de semana (viernes/sábado): Metro hasta 1:30h-2h reduce tráfico nocturno."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "transporte_publico"},
    },
    {
        "id": "ctx_dias_especiales_comercio",
        "text": (
            "Días especiales de comercio y tráfico en Madrid: "
            "Black Friday (último viernes de noviembre): +15-20% tráfico zonas comerciales "
            "(Gran Vía, Salamanca, Azca, centros comerciales periféricos). "
            "Rebajas de enero y julio: primeros días con más tráfico en zonas comerciales. "
            "Domingos comerciales (8-10 al año): centros comerciales periféricos "
            "generan más tráfico de lo habitual en accesos y M-30. "
            "Víspera de Reyes (5 enero): compras de última hora, centro colapsado 10-14h."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "comercio"},
    },
    {
        "id": "ctx_nochevieja_ano_nuevo",
        "text": (
            "Nochevieja y Año Nuevo en Madrid: "
            "31 de diciembre: tráfico centro muy alto 10-14h (compras último momento). "
            "A partir de 15h el tráfico cae progresivamente. Noche: Sol cerrado al tráfico "
            "desde 20h para las campanadas (aforo 15.000 personas). "
            "Cortes en Gran Vía, Alcalá, Arenal, Carrera de San Jerónimo. "
            "1 de enero: Madrid prácticamente vacío, tráfico mínimo todo el día. "
            "2 de enero: laborable pero muchos hacen puente, tráfico al 50-60%."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "nochevieja"},
    },
    {
        "id": "ctx_reyes_magos",
        "text": (
            "Cabalgata y Día de Reyes en Madrid: "
            "5 de enero: Cabalgata de Reyes recorre Castellana → Cibeles → Alcalá → Sol. "
            "Cortes de tráfico masivos desde 16h en todo el eje Castellana-Centro. "
            "Zonas más afectadas: Cibeles, Bernabéu, Salamanca, Retiro, Sol, Gran Vía. "
            "M-30 satura como vía alternativa, especialmente tramos este y norte. "
            "6 de enero (Día de Reyes): festivo nacional, tráfico tipo domingo. "
            "Centros comerciales cerrados, tráfico muy bajo excepto zonas residenciales."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "reyes"},
    },
    {
        "id": "ctx_finde_largo_verano",
        "text": (
            "Fines de semana largos de verano y tráfico en Madrid: "
            "Última semana de junio/primera de julio: éxodo masivo vacacional. "
            "Viernes de julio: operaciones salida a partir de 14h, A-3 (playa), "
            "A-6 (norte/Galicia), A-4 (Andalucía) colapsados 15-21h. "
            "Domingos de julio/agosto: retornos escalonados 18-23h. "
            "15 de agosto (Asunción): festivo en pleno verano, Madrid al 20-30% de capacidad. "
            "Último fin de semana de agosto: mayor retorno del año, todos los accesos "
            "saturados domingo 16-22h. A-3 y A-4 con retenciones de 1-3 horas."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "verano"},
    },
    {
        "id": "ctx_niebla_viento",
        "text": (
            "Niebla y viento fuerte en Madrid: "
            "Niebla: frecuente en otoño/invierno, especialmente zona norte (A-1, A-6) "
            "y ribera del Manzanares (M-30 sur/suroeste). Reduce velocidad M-30 un 15-30%. "
            "Bancos de niebla matinales (7-10h): coinciden con hora punta, mayor impacto. "
            "Viento fuerte: alertas naranjas/rojas cierran M-30 túneles por seguridad. "
            "Caída de ramas/árboles en Castellana, Retiro, Casa de Campo: cortes puntuales. "
            "Contaminación por inversión térmica (invierno): puede activar protocolo "
            "anticontaminación con restricciones de tráfico interior M-30."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "meteorologia_niebla"},
    },
    {
        "id": "ctx_accidentes_m30",
        "text": (
            "Accidentes de tráfico en M-30 y su impacto: "
            "La M-30 es la vía con más accidentes de Madrid (~2.000/año). "
            "Un accidente en la M-30 puede bloquear el anillo 30-90 minutos. "
            "Tramos más conflictivos: nudos de enlace (Av. América, Méndez Álvaro, "
            "Puente de Ventas, Puerta de Hierro). "
            "Efecto dominó: un corte en M-30 desborda el tráfico hacia calles interiores, "
            "saturando Castellana, Alcalá, Gran Vía y ejes norte-sur. "
            "Túneles M-30 sur: accidentes con mayor impacto por falta de alternativas."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "accidentes"},
    },
    {
        "id": "ctx_teletrabajo",
        "text": (
            "Teletrabajo y cambio de patrones post-COVID en Madrid: "
            "Desde 2022: lunes y viernes son los días con más teletrabajo. "
            "Efecto: tráfico lunes y viernes un 10-15% menor que martes-jueves. "
            "Martes, miércoles y jueves son ahora los días más congestionados. "
            "Hora punta mañana se ha desplazado ligeramente: antes 8:00-9:00, "
            "ahora más distribuida 8:00-9:30 por horarios flexibles. "
            "Zonas de oficinas (Azca, Castellana norte, Campo de las Naciones): "
            "lunes y viernes notablemente más vacíos que pre-COVID."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "teletrabajo"},
    },
    {
        "id": "ctx_mudanzas_primer_mes",
        "text": (
            "Efectos de principio/fin de mes en tráfico de Madrid: "
            "Primeros días del mes: mudanzas, camiones de reparto extra en centro. "
            "Último día laborable del mes: tráfico ligeramente mayor por gestiones bancarias. "
            "Septiembre: cambios de colegio, mudanzas universitarias. "
            "Zona Ciudad Universitaria y Moncloa especialmente afectadas primera semana sept. "
            "Enero: incorporaciones laborales tras Navidad, primer lunes después de Reyes "
            "es consistentemente uno de los 5 días con más tráfico del año."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "efectos_mensuales"},
    },
    {
        "id": "ctx_mercados_rastro",
        "text": (
            "Mercados y Rastro en Madrid: "
            "El Rastro (domingos y festivos, 9-15h): zona Lavapiés/Embajadores, "
            "cierra al tráfico calles de Ribera de Curtidores y alrededores. "
            "Mercado de Motores (segundo fin de semana de cada mes): Paseo de las Delicias, "
            "zona Atocha/Arganzuela con tráfico extra. "
            "Mercadillos navideños (dic): Plaza Mayor, plaza de España, zona centro +tráfico. "
            "Mercado de San Miguel, San Antón: turismo constante que congestiona Sol y Chueca."
        ),
        "metadata": {"tipo": "contexto", "subtipo": "mercados"},
    },
]


# =====================================================================
#  FUNCIONES DINÁMICAS: SENSORES Y ZONAS (existentes)
# =====================================================================

def crear_documentos_sensores(conn):
    """Genera documentos para ChromaDB a partir de los sensores asignados a zonas."""
    documentos = []
    
    tiene_calles = False
    try:
        conn.execute("SELECT COUNT(*) FROM sensor_calles").fetchone()
        tiene_calles = True
    except Exception:
        pass
    
    sensores_zonas = conn.execute("""
        SELECT 
            sz.sensor_id, sz.zona_id, sz.sentido,
            z.zona_nombre, z.zona_tipo, z.comunidad_origen, z.descripcion AS zona_desc,
            u.nombre AS sensor_nombre, u.tipo_elem, u.distrito, u.latitud, u.longitud
        FROM sensores_zona sz
        JOIN zonas z ON sz.zona_id = z.zona_id
        JOIN ubicacion_sensores u ON sz.sensor_id = u.id
    """).fetchall()
    
    for row in sensores_zonas:
        (sensor_id, zona_id, sentido, zona_nombre, zona_tipo,
         comunidad_origen, zona_desc, sensor_nombre, tipo_elem, distrito,
         latitud, longitud) = row
        
        partes = [
            f"Sensor {sensor_id} ubicado en {sensor_nombre or 'ubicación desconocida'}.",
            f"Pertenece a la zona '{zona_nombre}' (ID: {zona_id}).",
            f"Zona de tipo '{zona_tipo}' de Madrid.",
        ]
        
        if zona_tipo == 'acceso' and comunidad_origen:
            partes.append(f"Acceso para llegar a Madrid desde: {comunidad_origen}.")
        if latitud and longitud:
            partes.append(f"Coordenadas: lat {latitud:.5f}, lon {longitud:.5f}.")
        if distrito:
            partes.append(f"Distrito {distrito}.")
        if tipo_elem:
            partes.append(f"Tipo sensor: {tipo_elem}.")
        if sentido:
            partes.append(f"Sentido: {sentido}.")
        
        calles_cercanas = []
        landmarks_cercanos = []
        if tiene_calles:
            try:
                calles = conn.execute("""
                    SELECT calle_nombre, es_landmark, distancia_m
                    FROM sensor_calles WHERE sensor_id = ?
                    ORDER BY es_landmark DESC, distancia_m ASC
                """, [sensor_id]).fetchall()
                for calle_nombre, es_landmark, dist in calles:
                    if es_landmark:
                        landmarks_cercanos.append(calle_nombre)
                    else:
                        calles_cercanas.append(calle_nombre)
            except Exception:
                pass
        
        if calles_cercanas:
            partes.append(f"Calles cercanas: {', '.join(calles_cercanas[:8])}.")
        if landmarks_cercanos:
            partes.append(f"Landmarks cercanos: {', '.join(landmarks_cercanos[:5])}.")
        
        texto = " ".join(partes)
        
        metadata = {
            "sensor_id": int(sensor_id),
            "zona_id": zona_id,
            "zona_tipo": zona_tipo,
            "tipo_elem": tipo_elem or "DESCONOCIDO",
            "sentido": sentido,
        }
        if comunidad_origen:
            metadata["comunidad_origen"] = comunidad_origen
        if latitud:
            metadata["latitud"] = float(latitud)
        if longitud:
            metadata["longitud"] = float(longitud)
        if distrito:
            metadata["distrito"] = int(distrito)
        if calles_cercanas:
            metadata["calles"] = ", ".join(calles_cercanas[:5])
        
        documentos.append({"id": f"sensor_{sensor_id}_{zona_id}", "text": texto, "metadata": metadata})
    
    return documentos


def crear_documentos_zonas(conn):
    """Genera documentos de descripción detallada de cada zona."""
    documentos = []
    
    zonas = conn.execute("""
        SELECT zona_id, zona_nombre, zona_tipo, descripcion, comunidad_origen FROM zonas
    """).fetchall()
    
    for zona_id, nombre, tipo, desc, comunidades in zonas:
        sensores = conn.execute("""
            SELECT sz.sensor_id, u.nombre
            FROM sensores_zona sz JOIN ubicacion_sensores u ON sz.sensor_id = u.id
            WHERE sz.zona_id = ?
            ORDER BY sz.score DESC
        """, [zona_id]).fetchall()
        
        sensor_names = [f"{s[1] or f'ID:{s[0]}'}" for s in sensores[:5]]
        
        texto = f"Zona '{nombre}' (ID: {zona_id}). Tipo: {tipo}. {desc} "
        texto += f"Tiene {len(sensores)} sensores, incluyendo: {', '.join(sensor_names)}."
        if comunidades:
            texto += f" Acceso desde: {comunidades}."
        
        metadata = {"zona_id": zona_id, "zona_tipo": tipo, "n_sensores": len(sensores)}
        if comunidades:
            metadata["comunidad_origen"] = comunidades
        
        documentos.append({"id": f"zona_{zona_id}", "text": texto, "metadata": metadata})
    
    return documentos


# =====================================================================
#  NUEVAS FUNCIONES DINÁMICAS
# =====================================================================

def crear_documentos_perfiles_estadisticos(conn):
    """Genera perfiles estadísticos REALES por zona (hora punta y valle)."""
    documentos = []
    anio_actual = date.today().year
    filtro_fechas = f"(fecha LIKE '{anio_actual - 1}%' OR fecha LIKE '{anio_actual}%')"
    
    zonas = conn.execute("SELECT zona_id, zona_nombre FROM zonas").fetchall()
    
    for zona_id, zona_nombre in zonas:
        sensor_ids = conn.execute(
            "SELECT sensor_id FROM sensores_zona WHERE zona_id = ?", [zona_id]
        ).fetchall()
        if not sensor_ids:
            continue
        
        ids_str = ','.join(str(s[0]) for s in sensor_ids)
        
        # Perfil HORA PUNTA por día
        try:
            perfil = conn.execute(f"""
                SELECT 
                    DAYNAME(CAST(SUBSTRING(fecha, 1, 10) AS DATE)) AS dia,
                    ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ocupacion), 1) AS med,
                    ROUND(PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY ocupacion), 1) AS p90,
                    ROUND(AVG(intensidad), 0) AS intens,
                    COUNT(*) AS n
                FROM trafico_historico
                WHERE id IN ({ids_str}) AND error = 'N' AND {filtro_fechas}
                AND (ocupacion > 0 OR intensidad > 0)
                AND (CAST(SUBSTRING(fecha,12,2) AS INTEGER) BETWEEN 7 AND 9
                     OR CAST(SUBSTRING(fecha,12,2) AS INTEGER) BETWEEN 17 AND 20)
                AND DAYOFWEEK(CAST(SUBSTRING(fecha,1,10) AS DATE)) BETWEEN 1 AND 5
                GROUP BY dia ORDER BY med DESC
            """).fetchall()
        except Exception:
            perfil = []
        
        # Mejor y peor hora laborable
        try:
            horas = conn.execute(f"""
                SELECT SUBSTRING(fecha,12,2) AS hora,
                    ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ocupacion), 1) AS med
                FROM trafico_historico
                WHERE id IN ({ids_str}) AND error='N' AND {filtro_fechas}
                AND (ocupacion > 0 OR intensidad > 0)
                AND DAYOFWEEK(CAST(SUBSTRING(fecha,1,10) AS DATE)) BETWEEN 1 AND 5
                AND SUBSTRING(fecha,12,2) BETWEEN '07' AND '21'
                GROUP BY SUBSTRING(fecha,12,2) ORDER BY med DESC
            """).fetchall()
        except Exception:
            horas = []
        
        texto = f"Perfil estadístico de '{zona_nombre}' ({zona_id}). "
        if perfil:
            texto += "Ocupación mediana EN HORA PUNTA laborable por día: "
            for dia, med, p90, intens, n in perfil:
                texto += f"{dia} {med}% (picos P90: {p90}%, ~{intens} veh/h). "
        if horas:
            texto += f"Hora con MÁS tráfico: {horas[0][0]}:00 ({horas[0][1]}%). "
            texto += f"Hora con MENOS tráfico: {horas[-1][0]}:00 ({horas[-1][1]}%). "
        
        documentos.append({
            "id": f"perfil_{zona_id}",
            "text": texto,
            "metadata": {"tipo": "perfil_estadistico", "zona_id": zona_id},
        })
    
    return documentos


def crear_documentos_umbrales_interpretados(conn):
    """Genera documentos con umbrales en lenguaje natural + info punta/valle."""
    documentos = []
    
    # Detectar schema (v11 con columnas extra o legacy)
    try:
        umbrales = conn.execute("""
            SELECT u.zona_id, z.zona_nombre, u.tipo_elem,
                   u.p25_ocupacion, u.p50_ocupacion, u.p75_ocupacion, u.p90_ocupacion,
                   u.mediana_punta, u.mediana_valle, u.p90_punta, u.intensidad_media_punta
            FROM umbrales_congestion u JOIN zonas z ON u.zona_id = z.zona_id
        """).fetchall()
        v11 = True
    except Exception:
        try:
            umbrales = conn.execute("""
                SELECT u.zona_id, z.zona_nombre, u.tipo_elem,
                       u.p25_ocupacion, u.p50_ocupacion, u.p75_ocupacion, u.p90_ocupacion,
                       NULL, NULL, NULL, NULL
                FROM umbrales_congestion u JOIN zonas z ON u.zona_id = z.zona_id
            """).fetchall()
            v11 = False
        except Exception:
            return documentos
    
    for row in umbrales:
        zona_id, nombre, tipo = row[0], row[1], row[2]
        p25, p50, p75, p90 = row[3], row[4], row[5], row[6]
        med_punta, med_valle, p90_punta, intens = row[7], row[8], row[9], row[10]
        
        texto = (
            f"Umbrales '{nombre}' ({zona_id}), sensores {tipo}: "
            f"FLUIDO <{p25:.0f}%. MODERADO {p25:.0f}-{p50:.0f}%. "
            f"DENSO {p50:.0f}-{p75:.0f}%. CONGESTIONADO {p75:.0f}-{p90:.0f}%. "
            f"SEVERO >{p90:.0f}%. "
        )
        if med_punta is not None:
            texto += (
                f"Hora punta real: mediana {med_punta:.0f}%, picos P90 {p90_punta:.0f}%"
            )
            if intens:
                texto += f", ~{intens:.0f} veh/h"
            texto += f". Hora valle: mediana {med_valle:.0f}%."
        
        documentos.append({
            "id": f"umbral_{zona_id}_{tipo}",
            "text": texto,
            "metadata": {"tipo": "umbral", "zona_id": zona_id, "tipo_elem": tipo},
        })
    
    return documentos


# =====================================================================
#  CONFIGURAR CHROMADB
# =====================================================================

def setup_chromadb(todos_documentos):
    """Configura ChromaDB y carga todos los documentos."""
    os.makedirs(CHROMA_PATH, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    
    try:
        client.delete_collection("sensores_madrid")
        log.info("Colección anterior eliminada.")
    except Exception:
        pass

    embedder = _build_rag_embedding_function()
    log.info(f"Usando embedder: {RAG_EMBEDDING_MODEL}")

    collection = client.create_collection(
        name="sensores_madrid",
        metadata={
            "description": "Sensores y zonas de tráfico de Madrid para RAG v2",
            # Recorded so agent.py can warn if it later opens the
            # collection with a different model.
            "embedding_model": RAG_EMBEDDING_MODEL,
        },
        embedding_function=embedder,
    )
    
    ids = [d["id"] for d in todos_documentos]
    texts = [d["text"] for d in todos_documentos]
    metadatas = [d["metadata"] for d in todos_documentos]
    
    batch_size = 100
    for i in range(0, len(todos_documentos), batch_size):
        end = min(i + batch_size, len(todos_documentos))
        collection.add(ids=ids[i:end], documents=texts[i:end], metadatas=metadatas[i:end])
        log.info(f"  Insertados {end}/{len(todos_documentos)} documentos...")
    
    log.info(f"\nChromaDB configurado en: {CHROMA_PATH}")
    log.info(f"  Total documentos: {collection.count()}")
    
    # Test
    log.info("\n--- Test de búsqueda RAG ---")
    for q in [
        "Vengo desde Bilbao, ¿qué acceso uso?",
        "Tráfico en hora punta Gran Vía",
        "Mejor hora para circular M-30",
        "Hospital La Paz zona tráfico",
        "¿Cómo se interpreta la ocupación?",
    ]:
        results = collection.query(query_texts=[q], n_results=3)
        top_ids = results['ids'][0]
        top_dists = results['distances'][0] if results.get('distances') else ['?'] * 3
        log.info(f"  Q: '{q}'")
        for j, (rid, dist) in enumerate(zip(top_ids, top_dists)):
            log.info(f"    {j+1}. {rid} (dist={dist:.3f})" if isinstance(dist, float) else f"    {j+1}. {rid}")
    
    return collection


# =====================================================================
#  MAIN
# =====================================================================

def main():
    log.info("=" * 60)
    log.info("  CONFIGURACIÓN DEL RAG CON CHROMADB (v2)")
    log.info("=" * 60)
    
    if not os.path.exists(DB_PATH):
        log.error(f"No se encuentra la base de datos: {DB_PATH}")
        sys.exit(1)
    
    conn = duckdb.connect(DB_PATH, read_only=True)
    
    try:
        conn.execute("SELECT COUNT(*) FROM zonas").fetchone()
        conn.execute("SELECT COUNT(*) FROM sensores_zona").fetchone()
    except Exception:
        log.error("Tablas 'zonas'/'sensores_zona' no existen. Ejecuta setup_zones.py primero.")
        conn.close()
        sys.exit(1)
    
    log.info("\nGenerando documentos...")
    docs_sensores = crear_documentos_sensores(conn)
    log.info(f"  Sensores: {len(docs_sensores)}")
    
    docs_zonas = crear_documentos_zonas(conn)
    log.info(f"  Zonas: {len(docs_zonas)}")
    
    docs_perfiles = crear_documentos_perfiles_estadisticos(conn)
    log.info(f"  Perfiles estadísticos: {len(docs_perfiles)}")
    
    docs_umbrales = crear_documentos_umbrales_interpretados(conn)
    log.info(f"  Umbrales interpretados: {len(docs_umbrales)}")
    
    conn.close()
    
    todos = (
        docs_sensores + docs_zonas + docs_perfiles + docs_umbrales
        + DOCUMENTOS_RUTAS + DOCUMENTOS_EVENTOS
        + DOCUMENTOS_GEOGRAFIA + DOCUMENTOS_CONTEXTO_EXTRA
    )
    
    n_estaticos = (len(DOCUMENTOS_RUTAS) + len(DOCUMENTOS_EVENTOS)
                   + len(DOCUMENTOS_GEOGRAFIA) + len(DOCUMENTOS_CONTEXTO_EXTRA))
    
    log.info(f"\n  Documentos estáticos: {n_estaticos}")
    log.info(f"  Documentos dinámicos: {len(docs_sensores)+len(docs_zonas)+len(docs_perfiles)+len(docs_umbrales)}")
    log.info(f"  TOTAL: {len(todos)}")
    
    log.info("\nConfigurando ChromaDB...")
    setup_chromadb(todos)
    log.info("\n¡RAG v2 configurado correctamente!")


if __name__ == "__main__":
    main()
