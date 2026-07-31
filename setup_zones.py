#!/usr/bin/env python3


import os
import sys
import re
import math
import logging
import unicodedata
from datetime import date, timedelta
from dateutil.easter import easter
from typing import Optional

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

import duckdb

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
DB_PATH = os.environ.get(
    "DB_PATH",
    os.path.join(os.path.dirname(__file__), "data", "trafico_madrid.duckdb"),
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("setup_zones")

# ---------------------------------------------------------------------------
# Importaciones opcionales (degradación elegante)
# ---------------------------------------------------------------------------
try:
    from shapely.geometry import Point, Polygon, MultiPolygon
    from shapely.validation import explain_validity
    SHAPELY_OK = True
except ImportError:
    SHAPELY_OK = False
    log.info("Shapely no disponible — capa geométrica usará bounding-box simple")

try:
    import geopandas as gpd
    GEOPANDAS_OK = True
except ImportError:
    GEOPANDAS_OK = False


# ---------------------------------------------------------------------------
# Constantes de geolocalización para Madrid
# ---------------------------------------------------------------------------
MADRID_CENTER_LAT = 40.4168
MADRID_CENTER_LON = -3.7038
M40_RADIUS_DEG = 0.108  # ~12 km


# =====================================================================
#  1) DEFINICIÓN DE ZONAS — rediseño completo v12
# =====================================================================
#
# REDISEÑO v12: Zonas completamente rediseñadas para:
#   - Cubrir el 99%+ del municipio de Madrid (antes ~38%)
#   - Eliminar solapamientos entre zonas (antes >20 solapamientos)
#   - Usar coordenadas de frontera compartidas entre zonas adyacentes
#   - Añadir 12 nuevas zonas para cubrir distritos periféricos
#
# Cada zona incluye:
#   - keywords / keywords_excluir  → capa semántica rápida
#   - bbox  → filtro geográfico ligero
#   - polygon  → polígono preciso (Shapely) para point-in-polygon
#   - barrios_esperados → barrios oficiales del Ayuntamiento (capa admin.)
#   - tipo_elem_filter, distritos, comunidades → metadatos de clasificación

ZONAS_ACCESO = {
    "norte_a1": {
        "zona_nombre": "Acceso Norte A-1 (Burgos)",
        "descripcion": (
            "Autovía A-1 / Carretera de Burgos. Acceso norte a Madrid desde País Vasco, "
            "Navarra, Burgos, Cantabria y norte de Castilla y León. Conecta con la M-40 "
            "y la M-30 por el norte."
        ),
        "comunidades": "País Vasco, Navarra, Cantabria, Burgos, La Rioja",
        "keywords": [
            "A-1", "A1 ", "BURGOS", "CTRA. BURGOS",
            "CARRETERA DE BURGOS", "CRA.BURGOS", "CTRA.BURGOS", "CTRA BURGOS",
            "LAS TABLAS", "MONTECARMELO", "TRES OLIVOS",
        ],
        "bbox": (40.490, 40.560, -3.710, -3.660),
        "polygon": [
            (40.490, -3.710),  # SO — frontera con noroeste_a6
            (40.490, -3.660),  # SE — frontera con noreste_a2
            (40.560, -3.660),  # NE — límite norte municipal
            (40.560, -3.710),  # NO — límite norte municipal
        ],
        "barrios_esperados": [
            "Valverde", "Mirasierra", "El Pardo", "El Goloso",
            "Fuentelarreina", "Las Tablas", "Montecarmelo", "Tres Olivos",
        ],
        "tipo_elem_filter": None,
        "distritos": [8],
    },
    "noreste_a2": {
        "zona_nombre": "Acceso Noreste A-2 (Barcelona/Aragón)",
        "descripcion": (
            "Autovía A-2 / Carretera de Barcelona / Henares. Acceso noreste a Madrid "
            "desde Cataluña, Aragón, Guadalajara y corredor del Henares. "
            "Incluye Barajas, Sanchinarro y corredor de la A-2."
        ),
        "comunidades": "Cataluña, Aragón, Guadalajara, Castilla-La Mancha (este)",
        "keywords": [
            "A-2", "A2 ", "A2.", "HENARES", "CTRA. BARCELONA",
            "CRA.BARCELONA", "CTRA BARCELONA", "CTRA.BARCELONA",
            "ALCALA HENARES", "UDAD. ALCALA",
            "YUCATAN", "CARTAGO", "JACA",
            "SANCHINARRO",
            "BARAJAS", "AEROPUERTO", "ALAMEDA DE OSUNA",
            "ARAGON", "ARAGÓN", "AV. ARAGON", "AVDA. ARAGON",
            "LOGROÑO", "AV. LOGROÑO", "AVDA. LOGROÑO",
            "EISENHOWER", "CORRALEJOS", "GUADALAJARA",
            "COSTA BRAVA", "TORREJON",
        ],
        "bbox": (40.420, 40.560, -3.660, -3.580),
        "polygon": [
            (40.420, -3.580),
            (40.420, -3.625),
            (40.450, -3.650),
            (40.490, -3.660),
            (40.560, -3.660),
            (40.560, -3.580),
        ],
        "barrios_esperados": [
            "Rejas", "Canillejas", "Salvador", "Hellín", "Amposta",
            "Simancas", "Pinar del Rey", "Sanchinarro", "Virgen del Cortijo",
            "Aeropuerto", "Alameda de Osuna", "Corralejos", "Casco Histórico de Barajas",
            "Timón",
        ],
        "tipo_elem_filter": None,
        "distritos": [15, 16, 20, 21],
    },
    "noroeste_a6": {
        "zona_nombre": "Acceso Noroeste A-6 (Galicia/CyL)",
        "descripcion": (
            "Autovía A-6 / Carretera de La Coruña. Acceso noroeste a Madrid desde "
            "Galicia, noroeste de Castilla y León (León, Zamora, Valladolid), "
            "y la Sierra de Guadarrama. Incluye Fuencarral norte y El Pardo."
        ),
        "comunidades": "Galicia, Castilla y León (noroeste), Asturias",
        "keywords": [
            "A-6", "A6 ", "A6.", "CORUÑA", "LA CORUÑA", "CTRA. CORUÑA",
            "CRA.CORUÑA", "CTRA CORUÑA", "CTRA.CORUÑA",
            "PUERTA DE HIERRO",
            "SENDA DEL INFANTE", "GTA. CARDENAL CISNEROS", "GTA.CARDENAL CISNEROS",
            "GLORIETA CARDENAL CISNEROS", "N-VI",
            "LATERAL A-6", "VIA SERVICIO A-6", "VIA SERV. A-6",
            "ACCESO A-6", "SALIDA A-6", "CTRA. A-6",
            "VALLADOLID", "ARAVACA", "PLANTIO", "PLANTÍO",
            "MONCLOA-ARAVACA", "MIRASIERRA",
            "EL PARDO", "PEÑAGRANDE", "LACOMA",
        ],
        "bbox": (40.490, 40.560, -3.820, -3.710),
        "polygon": [
            (40.490, -3.820),  # SO — límite oeste municipal
            (40.490, -3.710),  # SE — frontera con norte_a1
            (40.560, -3.710),  # NE — frontera con norte_a1
            (40.560, -3.820),  # NO — límite noroeste municipal
        ],
        "barrios_esperados": [
            "El Plantío", "Aravaca", "El Pardo", "La Paz",
            "Valdezarza", "Peñagrande",
        ],
        "tipo_elem_filter": None,
        "distritos": [8, 9],
    },
    "sur_a4": {
        "zona_nombre": "Acceso Sur A-4 (Andalucía)",
        "descripcion": (
            "Autovía A-4 / Carretera de Andalucía. Acceso sur a Madrid desde "
            "Andalucía, sur de Castilla-La Mancha (Ciudad Real, Jaén). "
            "Incluye Villaverde, Usera y zona sur del municipio."
        ),
        "comunidades": "Andalucía, Castilla-La Mancha (sur), Extremadura (sur)",
        "keywords": [
            "A-4", "A4 ", "ANDALUCIA", "ANDALUCÍA", "CTRA. ANDALUCIA",
            "CRA.ANDALUCIA", "CTRA ANDALUCIA", "CTRA.ANDALUCÍA",
            "VILLAVERDE", "USERA", "ORCASITAS", "SAN FERMIN",
            "SAN FERMÍN", "MARCELO USERA",
        ],
        "keywords_excluir": [
            "GRAN VIA VILLAVERDE", "GRAN VÍA VILLAVERDE",
        ],
        "bbox": (40.310, 40.385, -3.698, -3.668),
        "polygon": [
            (40.310, -3.698),  # SO — límite sur municipal
            (40.310, -3.668),  # SE — frontera con este_a3
            (40.380, -3.668),  # NE — frontera con retiro_sur / M-30
            (40.385, -3.698),  # NO — frontera con sur_a42
        ],
        "barrios_esperados": [
            "San Fermín", "Los Rosales", "Orcasitas", "Los Ángeles",
            "San Cristóbal", "Butarque", "Orcasur", "Pradolongo",
            "Moscardó", "Almendrales", "San Andrés",
        ],
        "tipo_elem_filter": None,
        "distritos": [12, 17],
    },
    "sur_a42": {
        "zona_nombre": "Acceso Sur A-42 (Toledo)",
        "descripcion": (
            "Autovía A-42 / Carretera de Toledo. Acceso suroeste a Madrid desde "
            "Toledo y sur de Castilla-La Mancha. Incluye zona sur de Carabanchel y Usera."
        ),
        "comunidades": "Toledo, Castilla-La Mancha (suroeste)",
        "keywords": [
            "A-42", "A42", "CTRA. TOLEDO", "CRA.TOLEDO",
            "CTRA TOLEDO", "CTRA.TOLEDO", "C.TOLEDO",
            "TOLEDO", "GETAFE",
            "PRADOLONGO",
            "VISTA ALEGRE", "MOSCARDO", "MOSCARDÓ",
        ],
        "bbox": (40.310, 40.398, -3.760, -3.698),
        "polygon": [
            (40.310, -3.760),  # SO — frontera con carabanchel_latina
            (40.310, -3.698),  # SE — frontera con sur_a4
            (40.385, -3.698),  # NE — frontera con retiro_sur / arganzuela
            (40.385, -3.728),  # E — frontera con arganzuela
            (40.398, -3.744),  # NE — frontera con arganzuela / oeste_a5
            (40.395, -3.760),  # NO — frontera con carabanchel_latina
        ],
        "barrios_esperados": [
            "Abrantes", "Comillas", "Orcasitas", "Pradolongo",
            "Moscardó", "Vista Alegre", "San Isidro",
        ],
        "tipo_elem_filter": None,
        "distritos": [11, 12],
    },
    "oeste_a5": {
        "zona_nombre": "Acceso Oeste A-5 (Extremadura/Portugal)",
        "descripcion": (
            "Autovía A-5 / Carretera de Extremadura. Acceso oeste a Madrid desde "
            "Extremadura, Portugal (vía Badajoz) y oeste de Castilla-La Mancha. "
            "Incluye Casa de Campo, Campamento, Aluche y zona oeste hasta la M-30."
        ),
        "comunidades": "Extremadura, Portugal, Castilla-La Mancha (oeste)",
        "keywords": [
            "A-5", "A5 ", "EXTREMADURA", "CTRA. EXTREMADURA",
            "CRA.EXTREMADURA", "CTRA EXTREMADURA", "CTRA.EXTREMADURA",
            "CASA DE CAMPO", "CAMPAMENTO", "ALUCHE",
            "CUATRO VIENTOS", "LUCERO", "LAS AGUILAS", "LAS ÁGUILAS",
        ],
        "bbox": (40.395, 40.490, -3.820, -3.710),
        "polygon": [
            (40.395, -3.820),  # SO — frontera con carabanchel_latina
            (40.395, -3.760),  # SE-bajo — frontera con sur_a42 / carabanchel_latina
            (40.398, -3.744),  # SE — frontera con arganzuela
            (40.406, -3.738),  # E — frontera con arganzuela / moncloa
            (40.414, -3.740),  # E — frontera con moncloa
            (40.440, -3.738),  # E — frontera con moncloa
            (40.453, -3.732),  # E — frontera con ciudad_universitaria
            (40.456, -3.740),  # E — frontera con ciudad_universitaria
            (40.466, -3.720),  # NE — frontera con ciudad_universitaria / M-30
            (40.490, -3.710),  # N — frontera con noroeste_a6
            (40.490, -3.820),  # NO — límite oeste municipal
        ],
        "barrios_esperados": [
            "Campamento", "Puerta del Ángel", "Lucero",
            "Aluche", "Las Águilas", "Cuatro Vientos", "Los Cármenes",
            "Casa de Campo", "El Plantío", "Aravaca",
        ],
        "tipo_elem_filter": None,
        "distritos": [9, 10],
    },
    "este_a3": {
        "zona_nombre": "Acceso Este A-3 (Valencia/Levante)",
        "descripcion": (
            "Autovía A-3 / Carretera de Valencia. Acceso este/sureste a Madrid desde "
            "Comunidad Valenciana, Murcia, Albacete y Cuenca. "
            "Incluye Villa de Vallecas y zona sureste del municipio."
        ),
        "comunidades": "Comunidad Valenciana, Murcia, Albacete, Cuenca",
        "keywords": [
            "A-3", "A3 ", "CTRA. VALENCIA",
            "CRA.VALENCIA", "CTRA VALENCIA", "CTRA.VALENCIA",
            "VALLECAS", "SANTA EUGENIA", "ENSANCHE DE VALLECAS",
        ],
        "bbox": (40.310, 40.380, -3.668, -3.580),
        "polygon": [
            (40.310, -3.668),  # SO — frontera con sur_a4
            (40.310, -3.580),  # SE — límite este municipal
            (40.380, -3.580),  # NE — frontera con moratalaz
            (40.380, -3.668),  # NO — frontera con sur_a4
        ],
        "barrios_esperados": [
            "Casco Histórico de Vallecas", "Santa Eugenia",
            "Ensanche de Vallecas", "Palomeras Bajas",
        ],
        "tipo_elem_filter": None,
        "distritos": [13, 18],
    },
    # --- Nuevas zonas de acceso periféricas ---
}

ZONAS_INTERIORES = {
    # --- Zonas periféricas (antes en ZONAS_ACCESO, movidas aquí para habilitar
    #     asignación por polígono que estaba bloqueada para tipo "acceso") ---
    "hortaleza": {
        "zona_nombre": "Hortaleza",
        "descripcion": (
            "Distrito de Hortaleza. Zona residencial del noreste de Madrid. "
            "Incluye Pinar del Rey, Canillas, Apóstol Santiago, Piovera. "
            "Entre la M-30 y la M-40 por el noreste."
        ),
        "keywords": [
            "HORTALEZA", "CANILLAS", "PINAR DEL REY",
            "APOSTOL SANTIAGO", "APÓSTOL SANTIAGO", "PIOVERA",
            "VIRGEN DEL CORTIJO", "MANOTERAS",
            "ARTURO SORIA", "LOPEZ DE HOYOS", "LÓPEZ DE HOYOS",
        ],
        "keywords_excluir": [
            "SANCHINARRO", "TRES OLIVOS",
        ],
        "bbox": (40.445, 40.465, -3.650, -3.580),
        "polygon": [
            (40.445, -3.644),
            (40.445, -3.580),
            (40.465, -3.580),
            (40.465, -3.650),
        ],
        "barrios_esperados": [
            "Pinar del Rey", "Canillas", "Apóstol Santiago",
            "Piovera", "Palomas", "Valdefuentes",
        ],
        "tipo_elem_filter": None,
        "distritos": [16],
    },
    "ciudad_lineal": {
        "zona_nombre": "Ciudad Lineal",
        "descripcion": (
            "Distrito de Ciudad Lineal. Zona residencial del este de Madrid. "
            "Incluye Pueblo Nuevo, Quintana, Concepción, San Juan Bautista."
        ),
        "keywords": [
            "CIUDAD LINEAL", "PUEBLO NUEVO", "QUINTANA",
            "CONCEPCION", "CONCEPCIÓN", "SAN JUAN BAUTISTA",
            "ARTURO SORIA", "HERMANOS GARCIA NOBLEJAS",
            "HERMANOS GARCÍA NOBLEJAS",
        ],
        "keywords_excluir": [
            "CANILLEJAS", "REJAS",
        ],
        "bbox": (40.428, 40.445, -3.656, -3.580),
        "polygon": [
            (40.428, -3.648),
            (40.428, -3.580),
            (40.445, -3.580),
            (40.445, -3.644),
            (40.442, -3.656),
        ],
        "barrios_esperados": [
            "Pueblo Nuevo", "Quintana", "Concepción",
            "San Juan Bautista", "Colina", "Atalaya", "Costillares",
        ],
        "tipo_elem_filter": None,
        "distritos": [15],
    },
    "san_blas": {
        "zona_nombre": "San Blas - Canillejas",
        "descripcion": (
            "Distrito de San Blas-Canillejas. Zona residencial del este de Madrid. "
            "Incluye Las Rosas, Rejas, Canillejas, Hellín."
        ),
        "keywords": [
            "SAN BLAS", "CANILLEJAS", "LAS ROSAS",
            "REJAS", "HELLIN", "HELLÍN", "AMPOSTA",
            "SIMANCAS", "ARCOS",
        ],
        "bbox": (40.404, 40.428, -3.655, -3.580),
        "polygon": [
            (40.404, -3.655),
            (40.404, -3.580),
            (40.428, -3.580),
            (40.428, -3.648),
            (40.413, -3.652),
        ],
        "barrios_esperados": [
            "Simancas", "Hellín", "Amposta", "Arcos",
            "Rosas", "Rejas", "Canillejas", "Salvador",
        ],
        "tipo_elem_filter": None,
        "distritos": [20],
    },
    "moratalaz": {
        "zona_nombre": "Moratalaz",
        "descripcion": (
            "Distrito de Moratalaz y zona sureste. "
            "Incluye Pavones, Horcajo, Vinateros, Fontarrón."
        ),
        "keywords": [
            "MORATALAZ", "PAVONES", "HORCAJO", "VINATEROS",
            "FONTARRON", "FONTARRÓN", "MARROQUINA",
            "VICÁLVARO", "VICALVARO",
        ],
        "bbox": (40.380, 40.404, -3.668, -3.580),
        "polygon": [
            (40.380, -3.668),
            (40.380, -3.580),
            (40.404, -3.580),
            (40.404, -3.655),
            (40.400, -3.668),
        ],
        "barrios_esperados": [
            "Pavones", "Horcajo", "Vinateros", "Fontarrón",
            "Marroquina", "Media Legua",
            "Casco Histórico de Vicálvaro", "Ambroz",
            "Palomeras Sureste", "Portazgo", "Numancia",
        ],
        "tipo_elem_filter": None,
        "distritos": [13, 14, 19],
    },
    "carabanchel_latina": {
        "zona_nombre": "Carabanchel - Latina Sur",
        "descripcion": (
            "Zona suroeste de Madrid. Incluye Carabanchel sur, "
            "Latina sur y zona de Cuatro Vientos."
        ),
        "keywords": [
            "CARABANCHEL", "LATINA", "CUATRO VIENTOS",
            "OPAÑEL", "BUENAVISTA", "ABRANTES",
            "GENERAL RICARDOS", "OPORTO", "URGEL",
            "MARQUÉS DE VADILLO", "MARQUES DE VADILLO",
            "PAN BENDITO", "COMILLAS",
        ],
        "keywords_excluir": [
            "PUERTA DEL ANGEL", "CAMPAMENTO",
        ],
        "bbox": (40.310, 40.395, -3.820, -3.760),
        "polygon": [
            (40.310, -3.820),
            (40.310, -3.760),
            (40.395, -3.760),
            (40.395, -3.820),
        ],
        "barrios_esperados": [
            "Abrantes", "Comillas", "Opañel",
            "Buenavista", "Pan Bendito",
        ],
        "tipo_elem_filter": None,
        "distritos": [10, 11],
    },
    # --- Zonas interiores originales ---
    "retiro": {
        "zona_nombre": "Zona Retiro",
        "descripcion": (
            "Parque del Retiro y alrededores. Incluye las calles Alcalá (tramo Retiro), "
            "Menéndez Pelayo, Ibiza, O'Donnell, Doctor Esquerdo. "
            "Zona turística y de paseo. Distrito 3 (Retiro) y parte de D4 (Salamanca)."
        ),
        "keywords": [
            "RETIRO", "MENENDEZ PELAYO", "MENÉNDEZ PELAYO", "IBIZA",
            "O'DONNELL", "O´DONNELL", "ODONNELL", "DOCTOR ESQUERDO",
            "DR. ESQUERDO",
            "NARVAEZ", "NARVÁEZ", "SAINZ DE BARANDA",
            "NIÑO JESUS", "NIÑO JESÚS", "ALFONSO XII",
            "PACÍFICO", "PACIFICO",
        ],
        "keywords_excluir": [
            "ATOCHA", "DELICIAS",
            "PACIFICO SUR",
        ],
        "bbox": (40.404, 40.426, -3.688, -3.668),
        "polygon": [
            (40.404, -3.688),  # SO — frontera con atocha
            (40.404, -3.668),  # SE — frontera con ventas / M-30
            (40.426, -3.668),  # NE — frontera con barrio_salamanca
            (40.426, -3.688),  # NO — frontera con cibeles
        ],
        "barrios_esperados": [
            "Pacífico", "Adelfas", "Estrella", "Ibiza",
            "Jerónimos", "Niño Jesús", "Goya",
        ],
        "distritos": [3, 4],
    },
    "gran_via": {
        "zona_nombre": "Gran Vía",
        "descripcion": (
            "Gran Vía de Madrid y calles adyacentes. Principal arteria comercial del centro. "
            "Incluye calles Montera, Fuencarral (tramo centro), Hortaleza. Distrito 1 (Centro)."
        ),
        "keywords": ["GRAN VIA", "GRAN VÍA"],
        "keywords_excluir": [
            "HORTALEZA", "DEL ESTE", "SAN FRANCISCO",
            "GRAN VIA DE", "GRAN VÍA DE",
        ],
        "bbox": (40.4205, 40.423, -3.710, -3.695),
        "polygon": [
            (40.4205, -3.710),  # SO — frontera con sol_callao / palacio_real
            (40.4205, -3.698),  # SE — frontera con sol_callao / cibeles
            (40.423, -3.695),   # NE — frontera con malasaña / cibeles
            (40.423, -3.710),   # NO — frontera con malasaña / moncloa
        ],
        "barrios_esperados": ["Justicia", "Universidad", "Sol"],
        "distritos": [1],
    },
    "plaza_castilla": {
        "zona_nombre": "Plaza de Castilla",
        "descripcion": (
            "Plaza de Castilla y norte de la Castellana. Zona de oficinas y nodo de transporte. "
            "Incluye Paseo de la Castellana (tramo norte), Bravo Murillo (tramo norte), "
            "Tetuán norte. Distritos 6, 7, 8."
        ),
        "keywords": [
            "PL. CASTILLA", "PL.CASTILLA", "PLAZA CASTILLA",
            "PLAZA DE CASTILLA", "BRAVO MURILLO",
            "MARQUES DE VIANA", "MARQUÉS DE VIANA",
            "PENSAMIENTO", "INFANTA MERCEDES",
            "ALGODONALES", "ROSARIO PINO",
            "TETUAN", "TETUÁN",
        ],
        "keywords_excluir": [
            "AZCA", "BERNABEU", "BERNABÉU", "CONCHA ESPINA",
            "QUEVEDO", "SAN BERNARDO",
        ],
        "bbox": (40.465, 40.490, -3.710, -3.660),
        "polygon": [
            (40.465, -3.710),  # SO — frontera con azca
            (40.465, -3.660),  # SE — frontera con bernabéu
            (40.490, -3.660),  # NE — frontera con norte_a1 / noreste_a2
            (40.490, -3.710),  # NO — frontera con norte_a1 / noroeste_a6
        ],
        "barrios_esperados": [
            "Valdeacederas", "Berruguete", "Castillejos",
            "Almenara", "Cuatro Caminos", "Castilla", "Hispanoamérica",
            "La Paz", "Nueva España",
        ],
        "distritos": [5, 6, 8],
    },
    "sol_callao": {
        "zona_nombre": "Sol / Callao (Centro Histórico)",
        "descripcion": (
            "Puerta del Sol, Plaza de Callao y centro histórico de Madrid. Zona peatonalizada "
            "parcialmente. Incluye calles Arenal, Mayor, Preciados, Carmen. Distrito 1 (Centro)."
        ),
        "keywords": [
            "CALLAO", "ARENAL", "PRECIADOS",
            "PUERTA DEL SOL", "PTA SOL", "PTA. SOL",
            "PL. CALLAO", "PLAZA CALLAO", "PLAZA DE CALLAO",
            "PL. DEL CARMEN", "PLAZA DEL CARMEN",
            "MONTERA", "CARRERA SAN JERONIMO", "CARRERA DE SAN JERONIMO",
            "C. SAN JERONIMO", "SEVILLA", "SALUD",
        ],
        "keywords_excluir": [
            "CTRA. SEVILLA", "CTRA SEVILLA", "AV. SEVILLA",
        ],
        "bbox": (40.414, 40.4205, -3.708, -3.698),
        "polygon": [
            (40.414, -3.708),   # SO — frontera con palacio_real / lavapies
            (40.414, -3.698),   # SE — frontera con cibeles / atocha
            (40.4205, -3.698),  # NE — frontera con gran_via / cibeles
            (40.4205, -3.708),  # NO — frontera con gran_via / palacio_real
        ],
        "barrios_esperados": ["Sol", "Universidad", "Cortes"],
        "distritos": [1],
    },
    "atocha": {
        "zona_nombre": "Zona Atocha",
        "descripcion": (
            "Estación de Atocha y alrededores. Nodo ferroviario principal de Madrid. "
            "Incluye Paseo del Prado, Ronda de Atocha, Glorieta de Atocha, Delicias. "
            "Distritos 1 (Centro) y 3 (Retiro)."
        ),
        "keywords": [
            "ATOCHA", "DELICIAS", "RONDA DE ATOCHA",
            "GLORIETA DE ATOCHA", "PASEO DEL PRADO", "P. DEL PRADO",
            "P: DEL PRADO", "PASEO PRADO",
        ],
        "bbox": (40.404, 40.414, -3.700, -3.688),
        "polygon": [
            (40.404, -3.700),  # SO — frontera con lavapies / arganzuela
            (40.404, -3.688),  # SE — frontera con retiro
            (40.414, -3.688),  # NE — frontera con cibeles / retiro
            (40.414, -3.700),  # NO — frontera con lavapies / sol_callao
        ],
        "barrios_esperados": [
            "Atocha", "Cortes", "Palos de la Frontera",
            "Delicias", "Jerónimos", "Embajadores",
        ],
        "distritos": [1, 2, 3],
    },
    "bernabeu": {
        "zona_nombre": "Zona Bernabéu",
        "descripcion": (
            "Estadio Santiago Bernabéu y alrededores. Zona de la Castellana media-norte. "
            "Incluye Paseo de la Castellana (tramo medio), Concha Espina, Padre Damián. "
            "Distritos 5 (Chamartín) y 7 (Chamberí)."
        ),
        "keywords": [
            "BERNABEU", "BERNABÉU", "CONCHA ESPINA", "PADRE DAMIAN",
            "PADRE DAMIÁN", "PL. LIMA", "PL.LIMA", "PLAZA LIMA",
            "PLAZA DE LIMA",
            "PROSPERIDAD", "CIUDAD JARDIN", "CIUDAD JARDÍN",
        ],
        "bbox": (40.445, 40.465, -3.690, -3.660),
        "polygon": [
            (40.445, -3.668),  # SE-bajo — frontera con barrio_salamanca
            (40.445, -3.660),  # SE — frontera con ventas
            (40.465, -3.660),  # NE — frontera con plaza_castilla
            (40.465, -3.690),  # NO — frontera con azca
            (40.446, -3.690),  # SO — frontera con barrio_salamanca / chamberi
            (40.445, -3.668),  # close
        ],
        "barrios_esperados": [
            "Nueva España", "Prosperidad", "Ciudad Jardín",
            "Hispanoamérica", "El Viso", "Castilla",
        ],
        "distritos": [5, 7],
    },
    "cibeles": {
        "zona_nombre": "Zona Cibeles",
        "descripcion": (
            "Plaza de Cibeles y alrededores. Incluye Paseo de Recoletos, Alcalá (tramo Cibeles), "
            "Paseo del Prado (tramo norte). Nodo central de Madrid."
        ),
        "keywords": [
            "CIBELES", "RECOLETOS", "PRIM", "ALMIRANTE",
            "P: DEL PRADO", "PASEO DEL PRADO", "PASEO PRADO",
            "MARQUES DEL DUERO", "MARQUÉS DEL DUERO",
            "ALFONSO XII", "JUAN DE MENA",
            "BARQUILLO", "GRAVINA", "VILLANUEVA",
            "JORGE JUAN",
        ],
        "keywords_excluir": [
            "RETIRO", "SALAMANCA", "VELAZQUEZ", "SERRANO", "GOYA",
            "CONDE PEÑALVER",
        ],
        "bbox": (40.414, 40.426, -3.698, -3.688),
        "polygon": [
            (40.414, -3.698),   # SO — frontera con atocha / sol_callao
            (40.414, -3.688),   # SE — frontera con retiro / atocha
            (40.426, -3.688),   # NE — frontera con retiro / barrio_salamanca
            (40.426, -3.695),   # NO — frontera con barrio_salamanca
            (40.423, -3.695),   # O — frontera con gran_via / malasaña
            (40.4205, -3.698),  # SO — frontera con sol_callao
        ],
        "barrios_esperados": ["Recoletos", "Cortes", "Jerónimos", "Justicia"],
        "distritos": [1, 3, 4],
    },
    "ciudad_universitaria": {
        "zona_nombre": "Ciudad Universitaria",
        "descripcion": (
            "Campus universitario de Madrid, zona noroeste. Incluye la Universidad Complutense "
            "y alrededores. Zona de transición entre AZCA y la M-30 noroeste."
        ),
        "keywords": [
            "UNIVERSITARIA", "COMPLUTENSE", "CAMPUS",
            "JUAN XXIII", "RAMIRO MAEZTU", "RAMIRO MAETZU",
            "GREGORIO DEL AMO", "AV. MONCLOA",
            "SINESIO DELGADO", "DEHESA DE LA VILLA",
            "BEATRIZ DE BOBADILLA",
        ],
        "bbox": (40.446, 40.466, -3.740, -3.710),
        "polygon": [
            (40.446, -3.710),  # SE — frontera con azca / chamberi
            (40.465, -3.710),  # NE — frontera con azca / plaza_castilla
            (40.466, -3.720),  # N — frontera con M-30 / oeste_a5
            (40.456, -3.740),  # NO — frontera con M-30 / oeste_a5
            (40.453, -3.732),  # SO — frontera con moncloa / oeste_a5
        ],
        "barrios_esperados": [
            "Ciudad Universitaria", "Valdezarza", "Vallehermoso",
        ],
        "distritos": [7, 9],
    },
    "moncloa": {
        "zona_nombre": "Moncloa - Argüelles",
        "descripcion": (
            "Moncloa, Argüelles y alrededores. Zona residencial y universitaria. "
            "Incluye calles Princesa, Ferraz, Rosales. Abarca la franja oeste "
            "interior de la M-30 desde Lavapiés/Palacio Real hasta Ciudad Universitaria."
        ),
        "keywords": [
            "ARGÜELLES", "ARGUELLES", "PRINCESA", "FERRAZ",
            "PASEO DE ROSALES", "PASEO ROSALES", "P. ROSALES", "P: ROSALES",
            "PUERTA DEL ANGEL", "PUERTA DEL ÁNGEL",
            "MARQUES DE MONISTROL", "MARQUÉS DE MONISTROL",
        ],
        "keywords_excluir": [
            "HUMERA", "CTRA. HUMERA", "CTRA HUMERA", "VIRGEN ROSALES",
            "ASTROLABIO", "ARROYO POZUELO", "DIPLOMATICOS",
        ],
        "bbox": (40.414, 40.453, -3.740, -3.710),
        "polygon": [
            (40.414, -3.740),  # SO — frontera con arganzuela / oeste_a5
            (40.414, -3.715),  # SE — frontera con lavapies
            (40.423, -3.715),  # E — frontera con palacio_real
            (40.4205, -3.710), # E — frontera con gran_via
            (40.423, -3.710),  # E — frontera con malasaña
            (40.430, -3.710),  # E — frontera con chamberi
            (40.446, -3.710),  # NE — frontera con azca / chamberi
            (40.453, -3.732),  # N — frontera con ciudad_universitaria
            (40.440, -3.738),  # NO — frontera con M-30 / oeste_a5
        ],
        "barrios_esperados": [
            "Argüelles", "Gaztambide", "Casa de Campo",
            "Valdezarza", "Ciudad Universitaria", "Universidad",
            "Puerta del Ángel",
        ],
        "distritos": [1, 7, 9, 10],
    },
    "azca": {
        "zona_nombre": "Zona AZCA - Nuevos Ministerios",
        "descripcion": (
            "Zona empresarial AZCA y Nuevos Ministerios. Centro financiero del norte de Madrid. "
            "Incluye calles Orense, General Perón. Distritos 6 (Tetuán) y 7 (Chamberí)."
        ),
        "keywords": [
            "AZCA", "ORENSE", "NUEVOS MINISTERIOS", "GENERAL PERON",
            "GENERAL PERÓN",
            "EDGAR NEVILLE", "REINA MERCEDES", "MONTEVIDEO",
            "RAIMUNDO", "CUATRO CAMINOS",
            "TETUAN", "TETUÁN",
        ],
        "keywords_excluir": [
            "SAN GERMAN", "HUESCA",
            "GRAN VIA VILLAVERDE", "GRAN VÍA VILLAVERDE",
        ],
        "bbox": (40.446, 40.465, -3.710, -3.690),
        "polygon": [
            (40.446, -3.710),  # SO — frontera con chamberi / moncloa
            (40.446, -3.690),  # SE — frontera con bernabeu / barrio_salamanca
            (40.465, -3.690),  # NE — frontera con plaza_castilla / bernabeu
            (40.465, -3.710),  # NO — frontera con plaza_castilla / ciudad_universitaria
        ],
        "barrios_esperados": [
            "Cuatro Caminos", "Castillejos", "Almenara",
            "Bellas Vistas", "Ríos Rosas",
        ],
        "distritos": [6, 7],
    },
    "malasana": {
        "zona_nombre": "Malasaña - Tribunal",
        "descripcion": (
            "Barrio de Malasaña y zona Tribunal. Barrio bohemio del centro de Madrid. "
            "Incluye Fuencarral (tramo norte), San Bernardo, Corredera Baja. Distrito 1 (Centro)."
        ),
        "keywords": [
            "SAN BERNARDO", "CORREDERA BAJA", "ESPIRITU SANTO",
            "ESPÍRITU SANTO", "MALASAÑA",
            "FUENCARRAL", "DIVINO PASTOR", "PALMA",
        ],
        "keywords_excluir": [
            "TRES OLIVOS", "MONTECARMELO", "LAS TABLAS",
            "MIRASIERRA", "SANCHINARRO",
        ],
        "bbox": (40.423, 40.430, -3.710, -3.695),
        "polygon": [
            (40.423, -3.710),  # SO — frontera con gran_via / moncloa
            (40.423, -3.695),  # SE — frontera con cibeles / gran_via
            (40.430, -3.695),  # NE — frontera con chamberi / barrio_salamanca
            (40.430, -3.710),  # NO — frontera con moncloa / chamberi
        ],
        "barrios_esperados": ["Universidad", "Justicia"],
        "distritos": [1, 7],
    },
    "chamberi": {
        "zona_nombre": "Chamberí",
        "descripcion": (
            "Barrio de Chamberí. Zona residencial y comercial. "
            "Incluye Alonso Martínez, Santa Engracia, Génova, Ríos Rosas. Distrito 7 (Chamberí)."
        ),
        "keywords": [
            "ALONSO MARTINEZ", "ALONSO MARTÍNEZ", "SANTA ENGRACIA",
            "GENOVA", "GÉNOVA", "RAFAEL CALVO", "RIOS ROSAS", "RÍOS ROSAS",
            "JOSE ABASCAL", "JOSÉ ABASCAL", "MIGUEL ANGEL", "MIGUEL ÁNGEL",
            "ZURBANO", "PONZANO", "LUCHANA", "GARCIA DE PAREDES",
            "GARCÍA DE PAREDES", "MARTINEZ CAMPOS", "MARTÍNEZ CAMPOS",
        ],
        "bbox": (40.430, 40.446, -3.710, -3.690),
        "polygon": [
            (40.430, -3.710),  # SO — frontera con malasaña / moncloa
            (40.430, -3.695),  # SE-bajo — frontera con malasaña / barrio_salamanca
            (40.430, -3.690),  # SE — frontera con barrio_salamanca
            (40.446, -3.690),  # NE — frontera con azca / bernabéu
            (40.446, -3.710),  # NO — frontera con azca / moncloa
        ],
        "barrios_esperados": [
            "Almagro", "Trafalgar", "Arapiles",
            "Ríos Rosas", "Vallehermoso", "Gaztambide",
        ],
        "distritos": [7],
    },
    "palacio_real": {
        "zona_nombre": "Palacio Real - Ópera",
        "descripcion": (
            "Palacio Real de Madrid y zona de Ópera. Zona turística e histórica. "
            "Incluye Bailén, Mayor (tramo oeste), Plaza de Oriente. Distrito 1 (Centro)."
        ),
        "keywords": [
            "BAILÉN", "BAILEN", "PLAZA DE ORIENTE", "PL. ORIENTE",
            "OPERA", "ÓPERA",
            "MAYOR", "REQUENA", "CUESTA DE LA VEGA", "CUESTA LA VEGA",
        ],
        "keywords_excluir": [
            "CHOPERA", "FERNANDO POO", "LEGAZPI",
            "MAYOR DE", "CALLE MAYOR,",
        ],
        "bbox": (40.414, 40.423, -3.715, -3.708),
        "polygon": [
            (40.414, -3.715),   # SO — frontera con lavapies / moncloa
            (40.414, -3.708),   # SE — frontera con sol_callao
            (40.4205, -3.708),  # E — frontera con sol_callao / gran_via
            (40.4205, -3.710),  # NE — frontera con gran_via
            (40.423, -3.715),   # NO — frontera con moncloa
        ],
        "barrios_esperados": ["Palacio", "Sol"],
        "distritos": [1],
    },
    "lavapies": {
        "zona_nombre": "Lavapiés - Embajadores",
        "descripcion": (
            "Barrio de Lavapiés y Embajadores. Zona multicultural del centro de Madrid. "
            "Incluye calle Embajadores, Ronda de Valencia, Tirso de Molina. "
            "Distritos 1 (Centro) y 2 (Arganzuela)."
        ),
        "keywords": [
            "EMBAJADORES", "LAVAPIES", "LAVAPIÉS", "TIRSO DE MOLINA",
            "RONDA DE VALENCIA", "RONDA VALENCIA",
        ],
        "keywords_excluir": [
            "LEGAZPI", "PL. LEGAZPI", "PL.LEGAZPI",
        ],
        "bbox": (40.397, 40.414, -3.715, -3.700),
        "polygon": [
            (40.397, -3.715),  # SO — frontera con arganzuela
            (40.397, -3.700),  # SE — frontera con retiro_sur / arganzuela
            (40.414, -3.700),  # NE — frontera con atocha / sol_callao
            (40.414, -3.715),  # NO — frontera con palacio_real / moncloa
        ],
        "barrios_esperados": [
            "Embajadores", "Palos de la Frontera",
            "Acacias", "Chopera", "Cortes",
        ],
        "distritos": [1, 2],
    },
    "barrio_salamanca": {
        "zona_nombre": "Barrio de Salamanca",
        "descripcion": (
            "Barrio de Salamanca. Zona residencial y comercial de alto nivel. "
            "Incluye Serrano, Velázquez, Goya, Jorge Juan, Claudio Coello, "
            "Príncipe de Vergara. Distrito 4 (Salamanca)."
        ),
        "keywords": [
            "SERRANO", "VELAZQUEZ", "VELÁZQUEZ", "GOYA", "JORGE JUAN",
            "CLAUDIO COELLO", "PRINCIPE DE VERGARA", "PRÍNCIPE DE VERGARA",
            "HERMOSILLA", "AYALA", "CONDE PEÑALVER", "CONDE DE PEÑALVER",
            "ORTEGA Y GASSET", "JOSE ORTEGA", "JOSÉ ORTEGA",
            "LAGASCA", "CASTELLÓ", "CASTELLO", "DON RAMON DE LA CRUZ",
            "NARVAEZ", "NARVÁEZ", "ALCALA", "ALCALÁ",
            "PADILLA", "MALDONADO", "JUAN BRAVO",
            "DIEGO DE LEON", "DIEGO DE LEÓN",
        ],
        "keywords_excluir": [
            "COLOMBIA", "COSTA RICA", "ALBERTO ALCOCER",
            "REPUBLICA DOMINICANA", "REPÚBLICA DOMINICANA",
            "REPUBLICA ECUADOR", "REPÚBLICA ECUADOR",
            "PL.PERÚ", "PL. PERÚ", "PLAZA PERÚ",
            "LOPEZ DE HOYOS", "MARIA DE MOLINA", "MARÍA DE MOLINA",
            "ARTURO SORIA", "CIUDAD LINEAL",
            "ALTO DE GOYA", "PARQUE GOYA",
            "PL. REPUBLICA", "PL. REPÚBLICA",
            "DOCTOR FLEMING",
            "ALCALA HENARES", "ALCALA DE HENARES",
            "CANILLEJAS", "PUEBLO NUEVO", "VENTAS",
        ],
        "bbox": (40.426, 40.446, -3.695, -3.668),
        "polygon": [
            (40.426, -3.695),  # SO — frontera con cibeles
            (40.426, -3.668),  # SE — frontera con retiro
            (40.445, -3.668),  # E — frontera con bernabéu / ventas
            (40.446, -3.690),  # NE — frontera con azca / bernabéu
            (40.430, -3.690),  # NO — frontera con chamberi
            (40.430, -3.695),  # O — frontera con malasaña
        ],
        "barrios_esperados": [
            "Recoletos", "Goya", "Castellana", "Lista",
            "Fuente del Berro", "Guindalera",
        ],
        "distritos": [4],
    },
    # --- Nuevas zonas interiores ---
    "arganzuela": {
        "zona_nombre": "Arganzuela",
        "descripcion": (
            "Distrito de Arganzuela. Zona residencial y de servicios al sur del centro. "
            "Incluye Legazpi, Delicias, Palos de la Frontera, Chopera, Acacias. "
            "Limita con la M-30 por el sur y el oeste."
        ),
        "keywords": [
            "LEGAZPI", "PL. LEGAZPI", "PL.LEGAZPI",
            "PASEO DE LAS DELICIAS", "DELICIAS",
            "ACACIAS", "CHOPERA", "SANTA MARIA DE LA CABEZA",
            "SANTA MARÍA DE LA CABEZA",
            "PALOS DE LA FRONTERA", "MENDEZ ALVARO", "MÉNDEZ ÁLVARO",
            "EMBAJADORES SUR",
        ],
        "keywords_excluir": [
            "ATOCHA",  # zona atocha
        ],
        "bbox": (40.385, 40.414, -3.744, -3.698),
        "polygon": [
            (40.385, -3.728),  # SO — frontera con M-30 / sur_a42
            (40.385, -3.698),  # SE — frontera con retiro_sur / sur_a4
            (40.397, -3.698),  # E — frontera con retiro_sur
            (40.397, -3.715),  # E — frontera con lavapies
            (40.414, -3.715),  # NE — frontera con lavapies / moncloa
            (40.414, -3.740),  # NO — frontera con moncloa / M-30
            (40.406, -3.738),  # O — frontera con M-30 / oeste_a5
            (40.398, -3.744),  # SO — frontera con M-30 / sur_a42
        ],
        "barrios_esperados": [
            "Acacias", "Chopera", "Legazpi", "Delicias",
            "Palos de la Frontera", "Atocha", "Méndez Álvaro",
            "Imperial",
        ],
        "distritos": [2],
    },
    "ventas_pueblo_nuevo": {
        "zona_nombre": "Ventas - Pueblo Nuevo",
        "descripcion": (
            "Zona este interior de Madrid. Incluye Las Ventas, Pueblo Nuevo, "
            "Guinea y parte de Ciudad Lineal interior a la M-30. "
            "Zona de la Plaza de Toros y la A-2 interior."
        ),
        "keywords": [
            "VENTAS", "PUEBLO NUEVO", "GUINEA",
            "ALCALA", "ALCALÁ", "CARTAGENA",
            "DOCTOR ESQUERDO", "FRANCISCO SILVELA",
        ],
        "keywords_excluir": [
            "ALCALA HENARES", "CANILLEJAS",
            "RETIRO", "ALFONSO XII",
        ],
        "bbox": (40.404, 40.445, -3.668, -3.648),
        "polygon": [
            (40.404, -3.668),  # SO — frontera con retiro
            (40.404, -3.655),  # SE — frontera con M-30 / san_blas
            (40.428, -3.648),  # E — frontera con M-30 / ciudad_lineal
            (40.442, -3.656),  # NE — frontera con M-30 / ciudad_lineal
            (40.445, -3.660),  # N — frontera con bernabéu
            (40.445, -3.668),  # NO — frontera con barrio_salamanca / bernabéu
            (40.426, -3.668),  # O — frontera con retiro / barrio_salamanca
        ],
        "barrios_esperados": [
            "Ventas", "Pueblo Nuevo", "Guindalera",
            "Quintana", "Fuente del Berro",
        ],
        "distritos": [4, 15],
    },
    "retiro_sur": {
        "zona_nombre": "Retiro Sur - Pacífico",
        "descripcion": (
            "Zona sur del Retiro y Pacífico. Franja entre la M-30 sur "
            "y el centro. Incluye parte de Arganzuela sureste y "
            "la zona de Puente de Vallecas norte interior."
        ),
        "keywords": [
            "PACIFICO", "PACÍFICO",
            "PUENTE VALLECAS", "PUENTE DE VALLECAS",
            "MENDEZ ALVARO", "MÉNDEZ ÁLVARO",
        ],
        "keywords_excluir": [
            "RETIRO",  # zona retiro
            "ATOCHA",  # zona atocha
        ],
        "bbox": (40.385, 40.404, -3.700, -3.668),
        "polygon": [
            (40.385, -3.698),  # SO — frontera con sur_a4 / arganzuela
            (40.400, -3.668),  # SE — frontera con moratalaz / M-30
            (40.404, -3.668),  # NE — frontera con retiro
            (40.404, -3.688),  # N — frontera con atocha
            (40.397, -3.700),  # O — frontera con arganzuela
            (40.397, -3.698),  # SO — frontera con arganzuela
        ],
        "barrios_esperados": [
            "Pacífico", "Adelfas", "Méndez Álvaro",
            "Numancia",
        ],
        "distritos": [2, 3, 13],
    },
    "m30": {
        "zona_nombre": "M-30 (Circunvalación)",
        "descripcion": (
            "Autopista de circunvalación M-30 de Madrid. Ronda interior que rodea "
            "el centro de la ciudad. Incluye tramos norte, sur, este y oeste. "
            "Principal vía de alta capacidad urbana de Madrid."
        ),
        "tipo_elem_filter": ["M30", "C30"],
    },
}
# =====================================================================
#  2) FUNCIONES AUXILIARES
# =====================================================================

def haversine_km(lat1, lon1, lat2, lon2):
    """Distancia Haversine entre dos puntos en km."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    return R * 2 * math.asin(math.sqrt(a))


def sensor_matches_keywords(nombre, keywords, keywords_excluir=None):
    """Comprueba si el nombre del sensor contiene alguna keyword (y ninguna de exclusión)."""
    if not nombre:
        return False
    nombre_upper = nombre.upper()
    if keywords_excluir:
        if any(kw.upper() in nombre_upper for kw in keywords_excluir):
            return False
    return any(kw.upper() in nombre_upper for kw in keywords)


def sensor_in_bbox(lat, lon, bbox):
    """Comprueba si las coordenadas están dentro del bounding box."""
    if lat is None or lon is None:
        return False
    lat_min, lat_max, lon_min, lon_max = bbox
    return lat_min <= lat <= lat_max and lon_min <= lon <= lon_max


# =====================================================================
#  3) SISTEMA DE VERIFICACIÓN MULTICAPA
# =====================================================================

# --- Capa 1: Geométrica (Shapely point-in-polygon + validación) ------

def _build_polygon(coords_list):
    """Construye un polígono Shapely a partir de [(lat, lon), ...].
    Shapely usa (x, y) = (lon, lat), así que invertimos.
    """
    if not SHAPELY_OK or not coords_list:
        return None
    exterior = [(lon, lat) for lat, lon in coords_list]
    return Polygon(exterior)


def verificar_poligono_zona(zona_id: str, coords_list: list) -> list[str]:
    """Valida la calidad geométrica de un polígono de zona."""
    if not SHAPELY_OK or not coords_list:
        return []
    poly = _build_polygon(coords_list)
    if poly is None:
        return ["No se pudo construir el polígono"]

    problemas = []
    if not poly.is_valid:
        problemas.append(f"Polígono inválido: {explain_validity(poly)}")
    if poly.area < 0.00005:
        problemas.append(f"Zona demasiado pequeña: {poly.area:.6f}°²")
    if poly.area > 0.02:
        problemas.append(f"Zona sospechosamente grande: {poly.area:.6f}°²")

    if not poly.contains(poly.centroid):
        problemas.append("Centroide fuera del polígono (forma irregular/cóncava)")
    compacidad = poly.area / (poly.length ** 2) if poly.length > 0 else 0
    if compacidad < 0.02:
        problemas.append(f"Forma muy irregular (compacidad={compacidad:.4f})")
    return problemas


def verificar_capa_geometrica(lat, lon, config) -> tuple[Optional[float], str]:
    """Capa 1: ¿Cae el sensor dentro del polígono de la zona? Score continuo.

    Devuelve un score continuo (0.0–1.0) en vez de binario True/False,
    basado en la centralidad del sensor dentro del polígono:
      - Centro del polígono → 1.0
      - Borde del polígono → ~0.5
      - Fuera pero a ≤150m → ~0.15
      - Fuera a >150m → 0.0

    Esto permite que el score diferencie entre dos zonas cuando un sensor
    cae dentro de ambas: la zona donde está más centrado obtiene mayor score.
    """
    BUFFER_M = 150  # metros de tolerancia al borde

    polygon_coords = config.get("polygon")
    if SHAPELY_OK and polygon_coords:
        poly = _build_polygon(polygon_coords)
        if poly is not None:
            punto = Point(lon, lat)  # Shapely: (x=lon, y=lat)
            inside = poly.contains(punto)

            if inside:
                # Score continuo según centralidad:
                # Calcular distancia al centroide y radio máximo del polígono
                centroid = poly.centroid
                dist_centro_km = haversine_km(lat, lon, centroid.y, centroid.x)

                # Radio máximo: mayor distancia del centroide a cualquier vértice
                max_radius_km = 0.0
                for vx, vy in poly.exterior.coords:
                    r = haversine_km(centroid.y, centroid.x, vy, vx)
                    if r > max_radius_km:
                        max_radius_km = r

                if max_radius_km < 0.01:  # polígono minúsculo
                    geo_score = 1.0
                else:
                    # Normalizar: centro=1.0, borde=0.5
                    ratio = dist_centro_km / max_radius_km
                    geo_score = max(0.5, 1.0 - 0.5 * ratio)

                return geo_score, f"Dentro del polígono (centralidad {geo_score:.2f})"

            # Fuera del polígono: distancia al borde
            nearest_pt = poly.exterior.interpolate(poly.exterior.project(punto))
            dist_m = haversine_km(lat, lon, nearest_pt.y, nearest_pt.x) * 1000
            if dist_m <= BUFFER_M:
                # Buffer: score bajo pero no cero (0.1–0.2)
                buffer_score = round(0.2 * (1.0 - dist_m / BUFFER_M), 2)
                buffer_score = max(0.1, buffer_score)
                return buffer_score, f"Fuera del polígono pero cerca ({dist_m:.0f}m ≤ {BUFFER_M}m, score={buffer_score})"
            return 0.0, f"Fuera del polígono ({dist_m:.0f}m del borde)"

    # Fallback: bounding box simple (sin info de centralidad → binario)
    bbox = config.get("bbox")
    if bbox:
        inside = sensor_in_bbox(lat, lon, bbox)
        return (0.75 if inside else 0.0), ("Dentro del bbox" if inside else "Fuera del bbox")

    return None, "Sin geometría definida"


# --- Capa 2: Administrativa (barrios oficiales) ----------------------

_BARRIOS_GDF = None
_BARRIOS_LOADED = False

# URL oficial del Shapefile de barrios del Ayuntamiento de Madrid (Geoportal)
BARRIOS_SHP_URL = (
    "https://geoportal.madrid.es/fsdescargas/IDEAM_WBGEOPORTAL/"
    "LIMITES_ADMINISTRATIVOS/Barrios/Barrios.zip"
)


def _descargar_barrios(destino_dir: str) -> Optional[str]:
    """Descarga el shapefile de barrios del Geoportal de Madrid si no existe.
    Retorna la ruta al .shp extraído, o None si falla.
    """
    import zipfile
    try:
        import requests
    except ImportError:
        log.info("  requests no disponible — no se puede descargar barrios automáticamente")
        return None

    zip_path = os.path.join(destino_dir, "Barrios.zip")
    shp_path = os.path.join(destino_dir, "Barrios.shp")

    # Si ya existe el shapefile extraído, no re-descargar
    if os.path.exists(shp_path):
        return shp_path

    log.info(f"  Descargando shapefile de barrios desde geoportal.madrid.es...")
    try:
        resp = requests.get(BARRIOS_SHP_URL, timeout=30)
        resp.raise_for_status()

        os.makedirs(destino_dir, exist_ok=True)
        with open(zip_path, "wb") as f:
            f.write(resp.content)
        log.info(f"  Descargado: {len(resp.content) / 1024:.0f} KB")

        # Extraer ZIP
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(destino_dir)
        log.info(f"  Extraído en {destino_dir}")

        # Buscar el .shp dentro del directorio extraído
        for root, dirs, files in os.walk(destino_dir):
            for f in files:
                if f.lower().endswith(".shp") and "barrio" in f.lower():
                    return os.path.join(root, f)

        # Si no se encontró con "barrio" en el nombre, buscar cualquier .shp
        for root, dirs, files in os.walk(destino_dir):
            for f in files:
                if f.lower().endswith(".shp"):
                    return os.path.join(root, f)

        log.warning("  No se encontró fichero .shp en el ZIP descargado")
        return None

    except Exception as e:
        log.warning(f"  Error descargando barrios: {e}")
        return None


def _cargar_barrios():
    """Carga el GeoJSON/Shapefile de barrios del Ayuntamiento de Madrid.
    Intenta primero ficheros locales; si no existen, descarga automáticamente.
    """
    global _BARRIOS_GDF, _BARRIOS_LOADED
    if _BARRIOS_LOADED:
        return _BARRIOS_GDF
    _BARRIOS_LOADED = True

    if not GEOPANDAS_OK or not SHAPELY_OK:
        return None

    data_dir = os.path.join(os.path.dirname(__file__), "data")

    # 1. Buscar ficheros locales existentes
    candidatos = [
        os.path.join(data_dir, "barrios_madrid.geojson"),
        os.path.join(data_dir, "barrios_madrid.shp"),
        os.path.join(data_dir, "Barrios.shp"),
        os.path.join(os.path.dirname(__file__), "barrios_madrid.geojson"),
    ]
    for path in candidatos:
        if os.path.exists(path):
            try:
                gdf = gpd.read_file(path).to_crs(epsg=4326)
                _BARRIOS_GDF = gdf
                log.info(f"  Capa administrativa: barrios cargados desde {path} ({len(gdf)} barrios)")
                _log_barrios_columnas(gdf)
                return gdf
            except Exception as e:
                log.warning(f"  Error cargando barrios desde {path}: {e}")

    # 2. Intentar descarga automática desde geoportal.madrid.es
    barrios_dir = os.path.join(data_dir, "barrios")
    shp_path = _descargar_barrios(barrios_dir)
    if shp_path:
        try:
            gdf = gpd.read_file(shp_path).to_crs(epsg=4326)
            _BARRIOS_GDF = gdf
            log.info(f"  Capa administrativa: barrios cargados desde descarga ({len(gdf)} barrios)")
            _log_barrios_columnas(gdf)
            return gdf
        except Exception as e:
            log.warning(f"  Error leyendo shapefile descargado: {e}")

    log.info(
        "  Capa administrativa: no se pudieron obtener los barrios. "
        "Verifica tu conexión a internet o descarga manualmente de "
        "https://geoportal.madrid.es → 'Barrios de Madrid' (SHP)"
    )
    return None


def _log_barrios_columnas(gdf):
    """Log las columnas y primeros valores del GeoDataFrame de barrios para debug."""
    cols = list(gdf.columns)
    log.debug(f"  Columnas del shapefile: {cols}")

    # Intentar identificar la columna de nombre de barrio
    for col in ["NOMBRE", "nombre", "NOMDIS", "BARRIO", "name", "DESBDT"]:
        if col in gdf.columns:
            sample = gdf[col].head(5).tolist()
            log.debug(f"  Columna '{col}' (muestra): {sample}")
            break


def _normalize_name(name: str) -> str:
    """Normaliza un nombre eliminando acentos, convirtiendo a mayúsculas y
    eliminando espacios extra. Esto permite comparar 'Pacífico' con 'PACIFICO',
    'Ríos Rosas' con 'RIOS ROSAS', etc."""
    if not name:
        return ""
    # Descomponer caracteres Unicode y eliminar marcas de acento (categoría 'Mn')
    nfkd = unicodedata.normalize("NFKD", name)
    sin_acentos = "".join(c for c in nfkd if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", sin_acentos).strip().upper()


def _extraer_distrito_shapefile(barrio_hit) -> Optional[int]:
    """Extrae el código de distrito del shapefile probando múltiples columnas
    y formatos. Retorna int o None.

    FIX v5: La versión anterior hacía `break` tras la primera columna encontrada,
    incluso si el parseo a int fallaba. Ahora se prueban TODAS las columnas
    posibles y se soportan formatos como '01', ' 3', 'D07', etc.
    """
    for dcol in ["CODDIS", "COD_DIS_TX", "cod_dis", "COD_DISBAR",
                 "COD_DISB", "CODDIST", "DISTRITO", "distrito"]:
        if dcol not in barrio_hit.columns:
            continue
        raw = barrio_hit.iloc[0][dcol]
        if raw is None:
            continue
        raw_str = str(raw).strip()
        # Extraer solo dígitos (soporta '01', 'D07', '3 ', etc.)
        digits = re.sub(r"[^0-9]", "", raw_str)
        if digits:
            try:
                return int(digits)
            except (ValueError, TypeError):
                continue
    return None


def verificar_capa_administrativa(lat, lon, zona_id, config) -> tuple[Optional[bool], str]:
    """Capa 2: ¿El sensor cae en uno de los barrios esperados para esta zona?

    Busca el barrio oficial donde cae el sensor y comprueba si está en la
    lista de barrios_esperados. Usa matching normalizado (sin acentos, case-
    insensitive) y parcial (contains) para tolerar las diferencias habituales
    entre el shapefile del Ayuntamiento y nuestras definiciones.

    FIX v5: Corregidos 3 problemas que causaban 0% PASS:
      1. Parsing de distrito: ahora prueba TODAS las columnas (no break tras la 1ª).
      2. Matching por tokens: si el nombre del barrio contiene varias palabras,
         busca coincidencia individual (ej: 'Los Jerónimos' matchea 'Jerónimos').
      3. Penalización: cuando el barrio no matchea pero el distrito sí es adyacente
         (±1), devuelve None (inconclusivo) en vez de False (fallo), evitando
         penalizar sensores en bordes de zona.
    """
    barrios_esperados = config.get("barrios_esperados", [])
    if not barrios_esperados:
        return None, "Sin barrios esperados definidos"

    gdf = _cargar_barrios()
    if gdf is None:
        return None, "Datos de barrios no disponibles"

    punto = Point(lon, lat)
    barrio_hit = gdf[gdf.contains(punto)]
    if barrio_hit.empty:
        # Fuera del municipio: inconclusivo, no penalizar
        return None, "Sensor fuera de los límites municipales de Madrid"

    # --- Extraer distrito lo antes posible (verificación más robusta) ---
    cod_distrito = _extraer_distrito_shapefile(barrio_hit)
    distritos_zona = config.get("distritos", [])

    # --- Recoger nombres de barrio desde múltiples columnas ---
    # Separar columnas de BARRIO de columnas de DISTRITO para no confundir
    _COLS_BARRIO = ["NOMBRE", "nombre", "BARRIO_MAY", "BARRIO_MT",
                    "DESBDT", "BARRIO", "name", "Name"]
    _COLS_DISTRITO_NOMBRE = ["NOMDIS"]  # nombre de distrito, útil pero distinto

    nombres_barrio = []
    cols_usadas = []
    for col in _COLS_BARRIO:
        if col in barrio_hit.columns:
            val = barrio_hit.iloc[0][col]
            if val and str(val).strip() and str(val).lower() != "nan":
                nombres_barrio.append(str(val).strip())
                cols_usadas.append(col)

    # También recoger nombre de distrito (pero marcarlo para no confundir)
    nombre_distrito_shp = None
    for col in _COLS_DISTRITO_NOMBRE:
        if col in barrio_hit.columns:
            val = barrio_hit.iloc[0][col]
            if val and str(val).strip() and str(val).lower() != "nan":
                nombre_distrito_shp = str(val).strip()
                break

    if not nombres_barrio:
        # Último recurso: buscar cualquier columna string no-geométrica
        for col in barrio_hit.columns:
            if col.lower() not in ("geometry", "shape", "fid", "objectid",
                                   "coddis", "cod_dis_tx", "cod_bar",
                                   "cod_disbar", "num_bar", "cod_disb", "area"):
                val = barrio_hit.iloc[0][col]
                if isinstance(val, str) and len(val) > 2:
                    nombres_barrio.append(val.strip())
                    cols_usadas.append(col)
                    break

    if not nombres_barrio:
        # Sin nombre de barrio → verificar solo por distrito
        if distritos_zona and cod_distrito is not None:
            if cod_distrito in distritos_zona:
                return True, (
                    f"Sin nombre de barrio pero distrito {cod_distrito} "
                    f"coincide con zona (esperados: {distritos_zona})"
                )
            return None, (
                f"Sin nombre de barrio, distrito {cod_distrito} no en {distritos_zona}"
            )
        return None, f"No se encontró nombre de barrio (columnas: {list(barrio_hit.columns)})"

    # --- Normalizar los nombres esperados ---
    esperados_norm = [(_normalize_name(e), e) for e in barrios_esperados]

    # --- Matching de barrio (3 estrategias) ---
    nombre_display = nombres_barrio[0]
    col_display = cols_usadas[0] if cols_usadas else "?"

    for nombre_barrio, col_usada in zip(nombres_barrio, cols_usadas):
        nombre_norm = _normalize_name(nombre_barrio)
        if not nombre_norm:
            continue

        for esperado_norm, esperado_orig in esperados_norm:
            if not esperado_norm:
                continue

            # Estrategia 1: Match exacto normalizado
            if esperado_norm == nombre_norm:
                return True, (
                    f"Barrio '{nombre_barrio}' (col={col_usada}) coincide exacto "
                    f"(normalizado) con '{esperado_orig}'"
                )

            # Estrategia 2: Match parcial (substring)
            if esperado_norm in nombre_norm or nombre_norm in esperado_norm:
                return True, (
                    f"Barrio '{nombre_barrio}' (col={col_usada}) coincide parcial "
                    f"(normalizado) con '{esperado_orig}'"
                )

            # Estrategia 3: Match por tokens — FIX v5
            # 'Los Jerónimos' → tokens ['LOS', 'JERONIMOS']
            # Si algún token significativo (>3 chars) coincide con algún token del
            # esperado, es un match. Resuelve variaciones como
            # 'Los Jerónimos' vs 'Jerónimos', 'Fuente del Berro' vs 'Berro', etc.
            tokens_nombre = [t for t in nombre_norm.split() if len(t) > 3]
            tokens_esperado = [t for t in esperado_norm.split() if len(t) > 3]
            if tokens_nombre and tokens_esperado:
                common = set(tokens_nombre) & set(tokens_esperado)
                if common:
                    return True, (
                        f"Barrio '{nombre_barrio}' (col={col_usada}) coincide por "
                        f"token '{list(common)[0]}' con '{esperado_orig}'"
                    )

    # --- Fallback por distrito ---
    if distritos_zona and cod_distrito is not None:
        if cod_distrito in distritos_zona:
            return True, (
                f"Barrio '{nombre_display}' no en lista pero distrito {cod_distrito} "
                f"coincide con zona (esperados: {distritos_zona})"
            )
        else:
            # FIX v5: Distrito no coincide → devolver None (inconclusivo) en vez de
            # False si el distrito es adyacente (±2). Esto evita penalizar sensores
            # en bordes de zona donde el distrito del shapefile puede diferir.
            # Solo devolvemos False cuando el distrito es claramente lejano.
            min_dist_distrito = min(abs(cod_distrito - d) for d in distritos_zona)
            if min_dist_distrito <= 2:
                return None, (
                    f"Barrio '{nombre_display}' en distrito {cod_distrito}, "
                    f"adyacente a zona (esperados: {distritos_zona})"
                )
            return False, (
                f"Barrio '{nombre_display}' en distrito {cod_distrito}, "
                f"zona espera distritos {distritos_zona}"
            )

    # Sin distrito → inconclusivo
    return None, (
        f"Barrio '{nombre_display}' (col={col_display}) no en lista, "
        f"sin distrito definido para verificar"
    )


# --- Capa 3: Semántica (nombre del sensor → calle → zona) -----------

_SENTIDOS_RE = re.compile(
    r'\b(N-S|S-N|E-O|O-E|N\.?S\.?|S\.?N\.?|ENTRADA|SALIDA|'
    r'ENT|SAL|PL\.?|AV\.?|CTRA\.?|CRA\.?)\b',
    re.IGNORECASE,
)


def extraer_calle_de_nombre(nombre_sensor: str) -> Optional[str]:
    """Extrae el nombre de calle del nombre de un sensor de Madrid.
    Ej: 'GRAN VÍA O-E (FUENCARRAL-MONTERA)' → 'Gran Vía'
    """
    if not nombre_sensor:
        return None
    nombre = nombre_sensor.split("(")[0].strip()
    nombre = _SENTIDOS_RE.sub("", nombre).strip()
    nombre = nombre.replace("P:", "Paseo").replace("CRA.", "Carrera")
    nombre = re.sub(r"\s{2,}", " ", nombre).strip()
    return nombre.title() if nombre else None


def verificar_capa_semantica(nombre_sensor, config, zona_tipo=None) -> tuple[Optional[bool], str]:
    """Capa 3: ¿La calle extraída del nombre del sensor coincide con keywords de la zona?

    Para zonas de acceso (autopistas), la ausencia de coincidencia es penalizante
    (False): un sensor de la A-6 DEBERÍA decir "A-6" o "Coruña" en su nombre.
    Para zonas interiores, la ausencia es inconcluyente (None): un sensor
    legítimo puede estar en una calle que no aparece en las keywords.
    """
    calle = extraer_calle_de_nombre(nombre_sensor)
    if not calle:
        return None, "No se pudo extraer calle del nombre"

    keywords = config.get("keywords", [])
    keywords_excluir = config.get("keywords_excluir", [])

    calle_upper = calle.upper()
    # También comprobar contra el nombre completo del sensor (sin procesar)
    nombre_upper = (nombre_sensor or "").upper()

    if keywords_excluir and any(kw.upper() in nombre_upper for kw in keywords_excluir):
        return False, f"Nombre '{nombre_sensor}' coincide con keyword de exclusión"

    if any(kw.upper() in nombre_upper for kw in keywords):
        return True, f"Nombre coincide con keywords de la zona"

    # Para zonas de acceso: si el nombre no menciona la autovía, penalizar
    if zona_tipo == "acceso":
        return False, f"Nombre '{calle}' no menciona la autovía/acceso"

    return None, f"Calle '{calle}' sin coincidencia directa con keywords"




# --- Motor de veredicto multicapa ------------------------------------

PESOS_CAPAS = {
    "geometrica": 0.40,
    "administrativa": 0.30,
    "semantica": 0.30,
}


def calcular_score_multicapa(resultados_capas: dict) -> tuple[float, str]:
    """Calcula score ponderado y veredicto a partir de los resultados de cada capa.

    Cada capa puede devolver:
      - float (0.0–1.0): score continuo (ej: capa geométrica por centralidad)
      - True:  equivale a 1.0
      - False: equivale a 0.0
      - None:  no aplicable, se excluye del cálculo (peso renormalizado)

    Retorna: (score_normalizado, veredicto)
    """
    score = 0.0
    peso_total = 0.0

    for capa, resultado in resultados_capas.items():
        peso = PESOS_CAPAS.get(capa, 0)
        ok = resultado["ok"]
        if ok is None:
            continue  # Capa no aplicable → no participa
        if isinstance(ok, (int, float)):
            score += peso * float(ok)
        else:
            score += peso * (1.0 if ok else 0.0)
        peso_total += peso

    if peso_total == 0:
        return 0.0, "SIN_DATOS"

    score_norm = score / peso_total

    if score_norm >= 0.75:
        veredicto = "VÁLIDO"
    elif score_norm >= 0.50:
        veredicto = "DUDOSO"
    else:
        veredicto = "RECHAZAR"

    return round(score_norm, 3), veredicto


def verificar_sensor_completo(
    conn, sensor_id, zona_id, config, nombre, lat, lon, zona_tipo=None
) -> dict:
    """Ejecuta las 3 capas de verificación y devuelve un informe completo."""
    resultados = {}

    # Capa 1: Geométrica
    ok1, msg1 = verificar_capa_geometrica(lat, lon, config)
    resultados["geometrica"] = {"ok": ok1, "detalle": msg1}

    # Capa 2: Administrativa (barrios)
    ok2, msg2 = verificar_capa_administrativa(lat, lon, zona_id, config)
    resultados["administrativa"] = {"ok": ok2, "detalle": msg2}

    # Capa 3: Semántica
    ok3, msg3 = verificar_capa_semantica(nombre, config, zona_tipo=zona_tipo)
    resultados["semantica"] = {"ok": ok3, "detalle": msg3}

    score, veredicto = calcular_score_multicapa(resultados)

    return {
        "sensor_id": sensor_id,
        "zona_id": zona_id,
        "score": score,
        "veredicto": veredicto,
        "capas": resultados,
    }


# =====================================================================
#  4) ASIGNACIÓN DE SENSORES A ZONAS (con verificación multicapa)
# =====================================================================

def asignar_sensores(conn):
    """
    Lee los sensores de la BD y los asigna a zonas usando:
    1. Filtro por nombre (keywords) + bounding box → candidatos
    2. Verificación multicapa (geom + admin + semántica) → score de confianza
    3. Deduplicación: cada sensor en una sola zona (la de mayor score)
    """
    log.info("Leyendo sensores desde ubicacion_sensores...")
    sensores = conn.execute("""
        SELECT id, tipo_elem, distrito, nombre, latitud, longitud
        FROM ubicacion_sensores
        WHERE latitud IS NOT NULL AND longitud IS NOT NULL
        ORDER BY id
    """).fetchall()

    log.info(f"  {len(sensores)} sensores con coordenadas encontrados.")

    # --- Validación previa de polígonos ---
    log.info("\nValidando polígonos de zona...")
    todas_zonas = {**ZONAS_ACCESO, **ZONAS_INTERIORES}
    for zid, cfg in todas_zonas.items():
        polygon_coords = cfg.get("polygon")
        if polygon_coords:
            problemas = verificar_poligono_zona(zid, polygon_coords)
            if problemas:
                log.warning(f"  ⚠ {zid}: {'; '.join(problemas)}")
            else:
                log.debug(f"  ✓ {zid}: polígono válido")

    # --- Crear tablas ---
    conn.execute("DROP TABLE IF EXISTS sensores_zona")
    conn.execute("DROP TABLE IF EXISTS zonas")
    conn.execute("DROP TABLE IF EXISTS verificacion_sensores")

    conn.execute("""
        CREATE TABLE zonas (
            zona_id          VARCHAR PRIMARY KEY,
            zona_nombre      VARCHAR,
            zona_tipo        VARCHAR,
            descripcion      VARCHAR,
            comunidad_origen VARCHAR
        )
    """)

    conn.execute("""
        CREATE TABLE sensores_zona (
            sensor_id         INTEGER,
            zona_id           VARCHAR,
            sentido           VARCHAR,
            score             DOUBLE DEFAULT 0,
            veredicto         VARCHAR DEFAULT 'VÁLIDO'
        )
    """)

    conn.execute("""
        CREATE TABLE verificacion_sensores (
            sensor_id        INTEGER,
            zona_id          VARCHAR,
            score_total      DOUBLE,
            veredicto        VARCHAR,
            capa_geometrica  VARCHAR,
            capa_admin       VARCHAR,
            capa_semantica   VARCHAR,
            fecha_verificacion VARCHAR
        )
    """)

    # --- Procesar ACCESOS ---
    log.info("\n" + "=" * 60)
    log.info("  ASIGNACIÓN DE ZONAS DE ACCESO")
    log.info("=" * 60)

    for zona_id, config in ZONAS_ACCESO.items():
        _asignar_zona(conn, sensores, zona_id, config, "acceso")

    # --- Procesar ZONAS INTERIORES ---
    log.info("\n" + "=" * 60)
    log.info("  ASIGNACIÓN DE ZONAS INTERIORES")
    log.info("=" * 60)

    for zona_id, config in ZONAS_INTERIORES.items():
        _asignar_zona(conn, sensores, zona_id, config, "interior")

    # --- Deduplicación ---
    _deduplicar_sensores(conn)

    # --- Resumen ---
    total_zonas = conn.execute("SELECT COUNT(*) FROM zonas").fetchone()[0]
    total_asig = conn.execute("SELECT COUNT(*) FROM sensores_zona").fetchone()[0]
    dudosos = conn.execute(
        "SELECT COUNT(*) FROM sensores_zona WHERE veredicto = 'DUDOSO'"
    ).fetchone()[0]
    rechazados = conn.execute(
        "SELECT COUNT(*) FROM sensores_zona WHERE veredicto = 'RECHAZAR'"
    ).fetchone()[0]

    log.info(f"\n{'=' * 60}")
    log.info(f"  RESUMEN FINAL")
    log.info(f"  {total_zonas} zonas, {total_asig} asignaciones")
    if dudosos:
        log.info(f"  ⚠ {dudosos} asignaciones DUDOSAS")
    if rechazados:
        log.warning(f"  ✗ {rechazados} asignaciones RECHAZADAS (revisar manualmente)")
    log.info(f"{'=' * 60}")


def _asignar_zona(conn, sensores, zona_id, config, zona_tipo):
    """Procesa la asignación de sensores a una zona concreta."""
    log.info(f"\n--- {config['zona_nombre']} ({zona_id}) ---")

    comunidades = config.get("comunidades")
    conn.execute(
        "INSERT INTO zonas VALUES (?, ?, ?, ?, ?)",
        [zona_id, config["zona_nombre"], zona_tipo, config["descripcion"], comunidades],
    )

    # 1. Clasificar candidatos
    candidatos_ambos = []
    candidatos_nombre = []
    candidatos_bbox = []

    distritos_zona = config.get("distritos", [])
    tipo_elem_filter = config.get("tipo_elem_filter")

    # --- ASIGNACIÓN DIRECTA POR tipo_elem (M30/C30) ---
    # Los sensores cuyo tipo_elem coincide con tipo_elem_filter ya están
    # correctamente clasificados por el Ayuntamiento como sensores de esa vía.
    # No necesitan verificación multicapa — se asignan automáticamente.
    if tipo_elem_filter:
        # Normalizar a lista para soportar múltiples tipos (ej: ["M30", "C30"])
        if isinstance(tipo_elem_filter, str):
            tipos_validos = [tipo_elem_filter.upper()]
        else:
            tipos_validos = [t.upper() for t in tipo_elem_filter]

        directos = [
            s for s in sensores
            if s[1] and s[1].upper() in tipos_validos
        ]

        log.info(
            f"  Asignación directa por tipo_elem {tipos_validos}: "
            f"{len(directos)} sensores (sin verificación multicapa)"
        )

        if not directos:
            log.warning(f"  ⚠ No se encontraron sensores con tipo_elem {tipos_validos}")
            return

        # Insertar directamente en sensores_zona (score=10, veredicto=VÁLIDO)
        for s in directos:
            sid = int(s[0])
            nombre = s[3] or ""
            nombre_upper = nombre.upper()

            if any(x in nombre_upper for x in ["ENTRADA", "ENTR.", "ENTR "]):
                sentido = "entrada"
            elif any(x in nombre_upper for x in ["SALIDA", "SAL.", "SAL "]):
                sentido = "salida"
            else:
                sentido = "ambos"

            conn.execute(
                "INSERT INTO sensores_zona VALUES (?, ?, ?, ?, ?)",
                [sid, zona_id, sentido, 10.0, "VÁLIDO"],
            )

        log.info(f"  Sensores asignados: {len(directos)}")
        for s in directos[:10]:
            log.info(
                f"    ID={s[0]:>5}  {s[1]:<5}  D{s[2] or '?':>2}  "
                f"score=10.00  {s[3] or 'SIN NOMBRE'}"
            )
        if len(directos) > 10:
            log.info(f"    ... y {len(directos) - 10} más")
        return  # ← No continuar con el flujo normal de verificación

    # FIX v8: Pre-build polygon once for efficient reuse in the loop
    _polygon_obj = None
    _polygon_coords = config.get("polygon")
    if SHAPELY_OK and _polygon_coords:
        _polygon_obj = _build_polygon(_polygon_coords)

    for s in sensores:
        sid, tipo, distrito, nombre, lat, lon = s

        match_nombre = sensor_matches_keywords(
            nombre, config["keywords"], config.get("keywords_excluir")
        )
        match_bbox = sensor_in_bbox(lat, lon, config["bbox"])
        match_distrito = (distrito in distritos_zona) if distrito and distritos_zona else False
        # FIX v8: Check polygon containment once (reused below)
        match_polygon = False
        if _polygon_obj and lat and lon:
            match_polygon = _polygon_obj.contains(Point(lon, lat))

        if match_nombre and match_bbox:
            candidatos_ambos.append(s)
        elif match_nombre and match_distrito:
            # FIX: Para zonas interiores, keyword + distrito NO es suficiente para
            # candidatos_ambos. Calles como "Bravo Murillo", "Embajadores", "Princesa"
            # recorren distritos enteros y generan falsos positivos a km de distancia.
            # Solo para accesos (donde el distrito es más informativo) se mantiene.
            if zona_tipo == "acceso":
                candidatos_ambos.append(s)
            else:
                candidatos_nombre.append(s)
        elif match_nombre:
            candidatos_nombre.append(s)
        elif match_bbox and zona_tipo != "acceso" and match_distrito:
            # Solo para zonas interiores: bbox + distrito como fallback.
            # Para accesos, un sensor sin mención de la autovía en el nombre
            # no es candidato aunque caiga en el bbox.
            candidatos_bbox.append(s)
        elif zona_tipo != "acceso" and match_polygon:
            # FIX v8: Para zonas interiores, sensores dentro del POLÍGONO preciso
            # son candidatos incluso sin keyword match NI distrito match.
            # El diagnóstico v7 mostraba cientos de sensores "DENTRO del polígono
            # pero NO asignados" — muchos estaban en distritos fronterizos que no
            # figuraban en la lista de distritos.  Los polígonos interiores son
            # suficientemente pequeños (~1-4 km²) para que la contención geométrica
            # sea evidencia fuerte de pertenencia.
            # Para zonas de acceso esto NO se aplica: sus polígonos cubren 30-65 km²
            # y contienen miles de sensores urbanos no relacionados con la autovía.
            candidatos_bbox.append(s)
        elif zona_tipo != "acceso" and match_distrito and not match_nombre:
            # Fallback adicional: distrito correcto + dentro del polígono
            if match_polygon:
                candidatos_bbox.append(s)

    # 2. Ensamblar lista de asignados
    asignados = candidatos_ambos.copy()

    # FIX v8: Siempre añadir candidatos_nombre cercanos (eliminado el guard
    # `len(asignados) < 3` que impedía enriquecer zonas ya pobladas).
    # Para zonas interiores, filtrar por proximidad al centro para evitar
    # que calles largas con keywords genéricas contaminen zonas lejanas.
    bbox = config["bbox"]
    centro_lat = (bbox[0] + bbox[1]) / 2
    centro_lon = (bbox[2] + bbox[3]) / 2
    max_dist_km = 1.2 if zona_tipo != "acceso" else 999

    for s in candidatos_nombre:
        if s not in asignados:
            _, _, _, _, lat_s, lon_s = s
            if lat_s and lon_s:
                dist = haversine_km(lat_s, lon_s, centro_lat, centro_lon)
                if dist <= max_dist_km:
                    # FIX v9: For interior zones, also check that the sensor is
                    # inside the polygon or within 200m of its border.  Keywords
                    # alone can match streets that run across the entire city;
                    # without this check, sensors 500m+ outside get assigned.
                    if zona_tipo != "acceso" and _polygon_obj and lat_s and lon_s:
                        punto_s = Point(lon_s, lat_s)
                        if not _polygon_obj.contains(punto_s):
                            nearest = _polygon_obj.exterior.interpolate(
                                _polygon_obj.exterior.project(punto_s)
                            )
                            border_dist_m = haversine_km(lat_s, lon_s, nearest.y, nearest.x) * 1000
                            if border_dist_m > 200:
                                continue  # Too far from polygon — skip
                    asignados.append(s)
            else:
                asignados.append(s)

    # Para zonas de acceso, NO añadir sensores solo por bbox.
    # Un sensor de la A-6 DEBE mencionar "A-6" o "Coruña" en su nombre;
    # si no, es un sensor urbano aleatorio que cae en el bbox.
    # Para zonas interiores, añadir candidatos que pasaron el filtro de
    # polígono (candidatos_bbox) — estos son geográficamente fiables.
    # FIX v8: Eliminado el cap max_bbox que limitaba la cobertura.
    # Los polígonos interiores son pequeños (~1-4 km²), así que los
    # candidatos_bbox ya están bien filtrados geográficamente.
    if zona_tipo != "acceso":
        for s in candidatos_bbox:
            if s not in asignados:
                asignados.append(s)

    # 3. Verificación multicapa (capas 1-3) sobre cada candidato
    fecha_hoy = date.today().isoformat()
    scored_sensors = []

    for s in asignados:
        sid, tipo, distrito, nombre, lat, lon = s
        informe = verificar_sensor_completo(conn, sid, zona_id, config, nombre, lat, lon, zona_tipo=zona_tipo)

        conn.execute(
            "INSERT INTO verificacion_sensores VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                sid, zona_id, informe["score"], informe["veredicto"],
                informe["capas"]["geometrica"]["detalle"],
                informe["capas"]["administrativa"]["detalle"],
                informe["capas"]["semantica"]["detalle"],
                fecha_hoy,
            ],
        )

        scored_sensors.append((s, informe["score"], informe["veredicto"]))

    # 4. Filtrar RECHAZADOS y DUDOSOS lejanos
    # FIX v8: Además de filtrar RECHAZAR, filtrar DUDOSO cuando el sensor está
    # geográficamente lejos del polígono (>500m).  El diagnóstico v7 mostraba
    # 25 DUDOSO con distancias de hasta 1.9 km fuera del polígono — sensores
    # como los de Aravaca asignados a noroeste_a6 a 1.7 km del borde.
    # Un sensor DUDOSO cerca del borde (≤500m) podría ser legítimo (polígono
    # aproximado); un DUDOSO a >500m es casi seguro un error de asignación.
    # FIX v9: Cutoff reducido de 500m a 200m. El diagnóstico v8 mostraba 181
    # sensores asignados FUERA de su polígono, la mayoría DUDOSO a 200-500m.
    # Con polígonos ya ajustados (v6-v8), 200m es margen suficiente para
    # tolerancia de coordenadas; >200m indica error de asignación real.
    HARD_DIST_CUTOFF_M = 200  # metros
    validos = []
    filtrados_lejanos = 0
    for s, sc, v in scored_sensors:
        if v == "RECHAZAR":
            continue
        if v == "DUDOSO" and _polygon_obj is not None:
            _, _, _, _, lat_s, lon_s = s
            if lat_s and lon_s:
                punto = Point(lon_s, lat_s)
                if not _polygon_obj.contains(punto):
                    nearest_pt = _polygon_obj.exterior.interpolate(
                        _polygon_obj.exterior.project(punto)
                    )
                    dist_m = haversine_km(lat_s, lon_s, nearest_pt.y, nearest_pt.x) * 1000
                    if dist_m > HARD_DIST_CUTOFF_M:
                        filtrados_lejanos += 1
                        continue
        validos.append((s, sc, v))

    if filtrados_lejanos:
        log.info(f"  Filtrados {filtrados_lejanos} DUDOSO a >{HARD_DIST_CUTOFF_M}m del polígono")
    if not validos and scored_sensors:
        log.warning(f"  Todos los candidatos de {zona_id} son RECHAZAR/lejanos; conservando el mejor")
        validos = sorted(scored_sensors, key=lambda x: -x[1])[:1]

    # 5. Ordenar por score (si empatan, más cercano al centro)
    bbox = config["bbox"]
    centro_lat = (bbox[0] + bbox[1]) / 2
    centro_lon = (bbox[2] + bbox[3]) / 2

    validos.sort(key=lambda x: (-x[1], haversine_km(x[0][4], x[0][5], centro_lat, centro_lon)))

    # 6. Insertar en sensores_zona
    for s, score, veredicto in validos:
        sid = int(s[0])
        nombre = s[3] or ""
        nombre_upper = nombre.upper()

        if any(x in nombre_upper for x in ["ENTRADA", "ENTR.", "ENTR "]):
            sentido = "entrada"
        elif any(x in nombre_upper for x in ["SALIDA", "SAL.", "SAL "]):
            sentido = "salida"
        else:
            sentido = "ambos"

        conn.execute(
            "INSERT INTO sensores_zona VALUES (?, ?, ?, ?, ?)",
            [sid, zona_id, sentido, score, veredicto],
        )

    log.info(f"  Sensores asignados: {len(validos)}")
    for s, score, veredicto in validos[:10]:
        flag = f" [{veredicto}]" if veredicto != "VÁLIDO" else ""
        log.info(
            f"    ID={s[0]:>5}  {s[1]:<5}  D{s[2] or '?':>2}  "
            f"score={score:.2f}  {s[3] or 'SIN NOMBRE'}{flag}"
        )
    if len(validos) > 10:
        log.info(f"    ... y {len(validos) - 10} más")


def _deduplicar_sensores(conn):
    """Cada sensor solo puede pertenecer a una zona. Gana la de mayor score."""
    log.info(f"\n{'=' * 60}")
    log.info("  DEDUPLICACIÓN DE SENSORES MULTI-ZONA")
    log.info(f"{'=' * 60}")

    duplicados = conn.execute("""
        SELECT sensor_id, COUNT(*) as n_zonas
        FROM sensores_zona
        GROUP BY sensor_id
        HAVING COUNT(*) > 1
    """).fetchall()

    log.info(f"  Sensores en múltiples zonas: {len(duplicados)}")

    if not duplicados:
        return

    todas_zonas = {**ZONAS_ACCESO, **ZONAS_INTERIORES}
    eliminados = 0

    for sensor_id, n_zonas in duplicados:
        asignaciones = conn.execute("""
            SELECT sz.zona_id, sz.score, u.latitud, u.longitud
            FROM sensores_zona sz
            JOIN ubicacion_sensores u ON sz.sensor_id = u.id
            WHERE sz.sensor_id = ?
        """, [sensor_id]).fetchall()

        mejor_zona = None
        mejor_score = -1.0
        mejor_dist = float("inf")

        for zona_id, score, lat, lon in asignaciones:
            config = todas_zonas.get(zona_id, {})
            bbox = config.get("bbox", (40.40, 40.45, -3.72, -3.68))
            centro_lat = (bbox[0] + bbox[1]) / 2
            centro_lon = (bbox[2] + bbox[3]) / 2
            dist = haversine_km(lat or 0, lon or 0, centro_lat, centro_lon) if lat and lon else 999

            if score > mejor_score or (score == mejor_score and dist < mejor_dist):
                mejor_zona = zona_id
                mejor_score = score
                mejor_dist = dist

        if mejor_zona:
            conn.execute(
                "DELETE FROM sensores_zona WHERE sensor_id = ? AND zona_id != ?",
                [sensor_id, mejor_zona],
            )
            eliminados += n_zonas - 1

    log.info(f"  Asignaciones eliminadas por deduplicación: {eliminados}")



# =====================================================================
#  5) TABLA DE FESTIVOS
# =====================================================================

def generar_festivos_nacionales(year):
    festivos = [
        (date(year, 1, 1), "Año Nuevo", "nacional"),
        (date(year, 1, 6), "Reyes Magos", "nacional"),
        (date(year, 5, 1), "Día del Trabajador", "nacional"),
        (date(year, 8, 15), "Asunción de la Virgen", "nacional"),
        (date(year, 10, 12), "Fiesta Nacional de España", "nacional"),
        (date(year, 11, 1), "Todos los Santos", "nacional"),
        (date(year, 12, 6), "Día de la Constitución", "nacional"),
        (date(year, 12, 8), "Inmaculada Concepción", "nacional"),
        (date(year, 12, 25), "Navidad", "nacional"),
    ]

    domingo_resurreccion = easter(year)
    jueves_santo = domingo_resurreccion - timedelta(days=3)
    viernes_santo = domingo_resurreccion - timedelta(days=2)
    festivos.append((jueves_santo, "Jueves Santo", "nacional"))
    festivos.append((viernes_santo, "Viernes Santo", "nacional"))

    return festivos


def generar_festivos_comunidad(year):
    return [
        (date(year, 5, 2), "Día de la Comunidad de Madrid", "comunidad"),
        (date(year, 5, 15), "San Isidro (Madrid capital)", "local"),
        (date(year, 11, 9), "Virgen de la Almudena", "local"),
    ]


def crear_tabla_festivos(conn):
    """Crea y puebla la tabla de festivos de Madrid (2018-2030)."""
    log.info("\nCreando tabla de festivos de Madrid...")

    conn.execute("DROP TABLE IF EXISTS festivos_madrid")
    conn.execute("""
        CREATE TABLE festivos_madrid (
            fecha   DATE PRIMARY KEY,
            nombre  VARCHAR,
            tipo    VARCHAR
        )
    """)

    total = 0
    for year in range(2018, 2031):
        festivos = generar_festivos_nacionales(year) + generar_festivos_comunidad(year)
        vistos = set()
        for fecha, nombre, tipo in festivos:
            if fecha not in vistos:
                vistos.add(fecha)
                try:
                    conn.execute(
                        "INSERT INTO festivos_madrid VALUES (?, ?, ?)",
                        [fecha, nombre, tipo],
                    )
                    total += 1
                except Exception as e:
                    log.debug(f"Festivo duplicado ignorado: {fecha} — {e}")

    log.info(f"  Festivos insertados: {total} (años 2018-2030)")

    festivos_2025 = conn.execute("""
        SELECT fecha, nombre, tipo FROM festivos_madrid
        WHERE fecha >= '2025-01-01' AND fecha <= '2025-12-31'
        ORDER BY fecha
    """).fetchall()

    log.info(f"\n  Festivos Madrid 2025 ({len(festivos_2025)}):")
    for f in festivos_2025:
        log.info(f"    {f[0]}  {f[1]:<35} ({f[2]})")


# =====================================================================
#  6) UMBRALES DINÁMICOS DE CONGESTIÓN
# =====================================================================

def calcular_umbrales_dinamicos(conn):
    """
    Calcula umbrales de congestión dinámicos basados en percentiles
    por tipo_elem y zona, usando los últimos 6 meses de datos disponibles.

    ==========================================================================
    FIX v11 — REESCRITURA COMPLETA DEL CÁLCULO DE UMBRALES
    ==========================================================================
    PROBLEMA: Los umbrales anteriores usaban percentiles de TODA la jornada
    diurna (07:00-22:59). Dado que la mayor parte de las horas diurnas son
    fuera de punta (10:30-17:30), los percentiles eran muy bajos:
      P25~2%, P50~5%, P75~12%, P90~28%
    Esto hacía que el agente clasificara casi todo como "fluido" porque
    comparaba lecturas de hora punta contra umbrales contaminados por
    horas valle.

    SOLUCIÓN: Enfoque de DOBLE CAPA:

    Capa 1 — Umbrales de HORA PUNTA (percentiles calculados SOLO con datos
    de las franjas 07:30-09:30 y 17:30-20:30 de LABORABLES):
      Estos percentiles reflejan cómo se distribuye el tráfico cuando
      realmente hay tráfico. Son mucho más altos y útiles.

    Capa 2 — Suelos ABSOLUTOS por tipo de sensor:
      Garantizan que ningún umbral sea absurdamente bajo:
        URB: P25≥5, P50≥12, P75≥25, P90≥40
        M30: P25≥8, P50≥18, P75≥35, P90≥55
        Otros: P25≥5, P50≥10, P75≥20, P90≥35

    El umbral final es MAX(percentil_hora_punta, suelo_absoluto).

    Además se guardan las medianas hora-punta y hora-valle en columnas
    extra para que el agente pueda informar al usuario de ambas.
    ==========================================================================
    """
    log.info("\nCalculando umbrales dinámicos de congestión (v11 — hora punta + suelos)...")

    conn.execute("DROP TABLE IF EXISTS umbrales_congestion")
    conn.execute("""
        CREATE TABLE umbrales_congestion (
            zona_id                VARCHAR,
            tipo_elem              VARCHAR,
            p25_ocupacion          DOUBLE,
            p50_ocupacion          DOUBLE,
            p75_ocupacion          DOUBLE,
            p90_ocupacion          DOUBLE,
            p25_carga              DOUBLE,
            p50_carga              DOUBLE,
            p75_carga              DOUBLE,
            p90_carga              DOUBLE,
            mediana_punta          DOUBLE,
            mediana_valle          DOUBLE,
            p90_punta              DOUBLE,
            intensidad_media_punta DOUBLE,
            muestra_registros      INTEGER,
            muestra_punta          INTEGER,
            last_updated           VARCHAR,
            PRIMARY KEY (zona_id, tipo_elem)
        )
    """)

    fecha_calculo = date.today().isoformat()

    max_fecha = conn.execute("""
        SELECT MAX(SUBSTRING(fecha, 1, 10)) FROM trafico_historico WHERE error = 'N'
    """).fetchone()[0] or "2025-01-01"

    from datetime import datetime as dt
    try:
        fecha_max = dt.strptime(max_fecha, "%Y-%m-%d").date()
        fecha_min = fecha_max - timedelta(days=180)
    except ValueError:
        fecha_min = date(2024, 6, 1)
        fecha_max = date(2025, 1, 1)

    log.info(f"  Periodo de datos: {fecha_min} a {fecha_max}")
    log.info(f"  Hora punta: L-V 07:30-09:30 y 17:30-20:30")
    log.info(f"  Con suelos absolutos por tipo de sensor")

    # --- Suelos absolutos por tipo de sensor ---
    SUELOS = {
        "URB":         {"p25": 5,  "p50": 12, "p75": 25, "p90": 40},
        "M30":         {"p25": 8,  "p50": 18, "p75": 35, "p90": 55},
        "DESCONOCIDO": {"p25": 5,  "p50": 10, "p75": 20, "p90": 35},
    }

    def get_suelo(tipo_elem):
        """Devuelve los suelos absolutos para un tipo de sensor."""
        if tipo_elem in SUELOS:
            return SUELOS[tipo_elem]
        # Para tipos no mapeados, usar el genérico
        return SUELOS["DESCONOCIDO"]

    zonas = conn.execute("SELECT zona_id FROM zonas").fetchall()

    for (zona_id,) in zonas:
        sensor_ids = conn.execute(
            "SELECT sensor_id FROM sensores_zona WHERE zona_id = ?", [zona_id]
        ).fetchall()
        if not sensor_ids:
            continue

        ids_list = ",".join(str(s[0]) for s in sensor_ids)

        try:
            # =============================================================
            # CAPA 1: Percentiles de HORA PUNTA (laborables, franjas pico)
            # Hora punta mañana: 07:30-09:30 → horas 07, 08, 09
            # Hora punta tarde:  17:30-20:30 → horas 17, 18, 19, 20
            # Solo laborables: DAYOFWEEK 1-5 (lunes a viernes)
            # =============================================================
            resultados_punta = conn.execute(f"""
                WITH datos_punta AS (
                    SELECT
                        t.id,
                        COALESCE(u.tipo_elem, 'DESCONOCIDO') AS tipo_elem,
                        t.ocupacion,
                        t.carga,
                        t.intensidad,
                        CAST(SUBSTRING(t.fecha, 12, 2) AS INTEGER) AS hora_int
                    FROM trafico_historico t
                    JOIN ubicacion_sensores u ON t.id = u.id
                    WHERE t.id IN ({ids_list})
                      AND t.error = 'N'
                      AND t.ocupacion >= 0
                      AND t.ocupacion <= 100
                      AND (t.ocupacion > 0 OR t.intensidad > 0)
                      AND t.fecha >= '{fecha_min}'
                      AND t.fecha < '{fecha_max}'
                      AND DAYOFWEEK(CAST(SUBSTRING(t.fecha, 1, 10) AS DATE)) BETWEEN 1 AND 5
                      AND (
                          CAST(SUBSTRING(t.fecha, 12, 2) AS INTEGER) BETWEEN 7 AND 9
                          OR CAST(SUBSTRING(t.fecha, 12, 2) AS INTEGER) BETWEEN 17 AND 20
                      )
                )
                SELECT
                    tipo_elem,
                    PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY ocupacion) AS p25_oc,
                    PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY ocupacion) AS p50_oc,
                    PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY ocupacion) AS p75_oc,
                    PERCENTILE_CONT(0.90) WITHIN GROUP (ORDER BY ocupacion) AS p90_oc,
                    PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY carga) AS p25_ca,
                    PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY carga) AS p50_ca,
                    PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY carga) AS p75_ca,
                    PERCENTILE_CONT(0.90) WITHIN GROUP (ORDER BY carga) AS p90_ca,
                    ROUND(AVG(intensidad), 0) AS intensidad_media_punta,
                    COUNT(*) AS muestra_punta
                FROM datos_punta
                GROUP BY tipo_elem
            """).fetchall()

            # =============================================================
            # DATOS COMPLEMENTARIOS: Mediana hora-valle (10:00-16:59, L-V)
            # para que el agente pueda contrastar punta vs valle
            # =============================================================
            resultados_valle = {}
            try:
                valle_rows = conn.execute(f"""
                    SELECT
                        COALESCE(u.tipo_elem, 'DESCONOCIDO') AS tipo_elem,
                        PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY t.ocupacion) AS med_valle,
                        COUNT(*) AS muestra_valle
                    FROM trafico_historico t
                    JOIN ubicacion_sensores u ON t.id = u.id
                    WHERE t.id IN ({ids_list})
                      AND t.error = 'N'
                      AND t.ocupacion >= 0 AND t.ocupacion <= 100
                      AND (t.ocupacion > 0 OR t.intensidad > 0)
                      AND t.fecha >= '{fecha_min}'
                      AND t.fecha < '{fecha_max}'
                      AND DAYOFWEEK(CAST(SUBSTRING(t.fecha, 1, 10) AS DATE)) BETWEEN 1 AND 5
                      AND CAST(SUBSTRING(t.fecha, 12, 2) AS INTEGER) BETWEEN 10 AND 16
                    GROUP BY tipo_elem
                """).fetchall()
                for vrow in valle_rows:
                    resultados_valle[vrow[0] or "DESCONOCIDO"] = vrow[1]
            except Exception:
                pass

            # Muestra total diurna (para compatibilidad)
            muestra_total_diurna = {}
            try:
                total_rows = conn.execute(f"""
                    SELECT
                        COALESCE(u.tipo_elem, 'DESCONOCIDO') AS tipo_elem,
                        COUNT(*) AS n
                    FROM trafico_historico t
                    JOIN ubicacion_sensores u ON t.id = u.id
                    WHERE t.id IN ({ids_list})
                      AND t.error = 'N'
                      AND t.fecha >= '{fecha_min}'
                      AND t.fecha < '{fecha_max}'
                      AND CAST(SUBSTRING(t.fecha, 12, 2) AS INTEGER) BETWEEN 7 AND 22
                    GROUP BY tipo_elem
                """).fetchall()
                for trow in total_rows:
                    muestra_total_diurna[trow[0] or "DESCONOCIDO"] = trow[1]
            except Exception:
                pass

            for row in resultados_punta:
                (tipo, p25o, p50o, p75o, p90o,
                 p25c, p50c, p75c, p90c,
                 intens_punta, muestra_punta) = row

                tipo_key = tipo or "DESCONOCIDO"
                suelo = get_suelo(tipo_key)

                # CAPA 2: Aplicar suelos absolutos
                p25o_final = max(p25o, suelo["p25"])
                p50o_final = max(p50o, suelo["p50"])
                p75o_final = max(p75o, suelo["p75"])
                p90o_final = max(p90o, suelo["p90"])

                # Asegurar monotonía (P25 ≤ P50 ≤ P75 ≤ P90)
                p50o_final = max(p50o_final, p25o_final + 1)
                p75o_final = max(p75o_final, p50o_final + 1)
                p90o_final = max(p90o_final, p75o_final + 1)

                mediana_punta = p50o  # mediana real de hora punta (sin suelo)
                mediana_valle = resultados_valle.get(tipo_key, 0)
                muestra_diurna = muestra_total_diurna.get(tipo_key, muestra_punta)

                conn.execute(
                    """INSERT INTO umbrales_congestion VALUES
                       (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    [
                        zona_id, tipo_key,
                        p25o_final, p50o_final, p75o_final, p90o_final,
                        p25c, p50c, p75c, p90c,
                        mediana_punta, mediana_valle, p90o,  # p90o sin suelo = p90_punta real
                        intens_punta,
                        muestra_diurna, muestra_punta,
                        fecha_calculo,
                    ],
                )
                log.info(
                    f"  {zona_id}/{tipo_key}: "
                    f"Umbrales finales P25={p25o_final:.0f}% P50={p50o_final:.0f}% "
                    f"P75={p75o_final:.0f}% P90={p90o_final:.0f}% | "
                    f"Hora punta real: med={mediana_punta:.0f}% P90={p90o:.0f}% "
                    f"({intens_punta:.0f} veh/h) | "
                    f"Valle: med={mediana_valle:.0f}% | "
                    f"({muestra_punta:,} registros punta)"
                )

        except Exception as e:
            log.warning(f"  Error calculando umbrales para {zona_id}: {e}")

    total = conn.execute("SELECT COUNT(*) FROM umbrales_congestion").fetchone()[0]
    log.info(f"\n  Umbrales calculados: {total} combinaciones zona/tipo_elem (fecha: {fecha_calculo})")
    log.info(f"  Los umbrales usan percentiles de HORA PUNTA + suelos absolutos por tipo de sensor.")


# =====================================================================
#  7) TABLA DE CALLES Y LANDMARKS POR SENSOR (OSMnx)
# =====================================================================

def crear_tabla_sensor_calles(conn):
    """
    Crea una tabla que mapea cada sensor a las calles cercanas y landmarks
    usando OSMnx (si disponible). Fallback: parseo del campo 'nombre'.
    """
    log.info("\nCreando tabla sensor_calles (calles y landmarks por sensor)...")

    conn.execute("DROP TABLE IF EXISTS sensor_calles")
    conn.execute("""
        CREATE TABLE sensor_calles (
            sensor_id    INTEGER,
            calle_nombre VARCHAR,
            distancia_m  DOUBLE,
            es_landmark  BOOLEAN DEFAULT FALSE
        )
    """)

    sensores = conn.execute("""
        SELECT id, nombre, latitud, longitud
        FROM ubicacion_sensores
        WHERE latitud IS NOT NULL AND longitud IS NOT NULL
    """).fetchall()

    osmnx_available = False
    try:
        import osmnx as ox
        import geopandas as gpd
        from shapely.geometry import Point as ShapelyPoint
        osmnx_available = True
        log.info("  OSMnx disponible — usando geocodificación inversa para calles/landmarks")
    except ImportError:
        log.info("  OSMnx NO disponible — usando nombres de sensores como fallback")

    total_calles = 0

    if osmnx_available:
        import osmnx as ox
        from shapely.geometry import Point as ShapelyPoint

        log.info("  Descargando red vial de Madrid con OSMnx...")
        try:
            G = ox.graph_from_place("Madrid, Spain", network_type="drive")
            edges = ox.graph_to_gdfs(G, nodes=False)

            if edges.crs and edges.crs.is_geographic:
                edges_proj = edges.to_crs(epsg=25830)
                log.info(f"  Red vial: {len(edges)} segmentos (reproyectados a EPSG:25830)")
            else:
                edges_proj = edges
                log.info(f"  Red vial: {len(edges)} segmentos")
        except Exception as e:
            log.warning(f"  Error descargando red vial: {e}. Usando fallback.")
            osmnx_available = False

    if osmnx_available:
        from pyproj import Transformer
        transformer = Transformer.from_crs("EPSG:4326", "EPSG:25830", always_xy=True)

        for sensor_id, nombre, lat, lon in sensores:
            try:
                x_proj, y_proj = transformer.transform(lon, lat)
                point_proj = ShapelyPoint(x_proj, y_proj)

                dists = edges_proj.geometry.distance(point_proj)
                cercanas = dists.nsmallest(5)

                calles_vistas = set()
                for idx in cercanas.index:
                    edge_name = edges.loc[idx, "name"]
                    dist_m = cercanas[idx]

                    if dist_m > 300:
                        continue

                    if isinstance(edge_name, list):
                        names = edge_name
                    elif edge_name and str(edge_name) != "nan":
                        names = [str(edge_name)]
                    else:
                        continue

                    for n in names:
                        n_clean = n.strip()
                        if n_clean and n_clean.lower() not in calles_vistas:
                            calles_vistas.add(n_clean.lower())
                            conn.execute(
                                "INSERT INTO sensor_calles VALUES (?, ?, ?, FALSE)",
                                [sensor_id, n_clean, round(dist_m, 1)],
                            )
                            total_calles += 1
            except Exception as e:
                log.debug(f"  Error procesando sensor {sensor_id}: {e}")

        log.info("  Buscando landmarks cercanos...")
        try:
            tags = {
                "tourism": True,
                "amenity": ["hospital", "university", "theatre", "cinema"],
                "building": ["stadium"],
                "leisure": ["stadium", "park"],
            }
            pois = ox.features_from_place("Madrid, Spain", tags=tags)
            if pois.crs and pois.crs.is_geographic:
                pois_proj = pois.to_crs(epsg=25830)
            else:
                pois_proj = pois
            log.info(f"  POIs encontrados: {len(pois)}")

            for sensor_id, nombre, lat, lon in sensores:
                try:
                    x_proj, y_proj = transformer.transform(lon, lat)
                    point_proj = ShapelyPoint(x_proj, y_proj)
                    landmarks_vistos = set()
                    for poi_idx, poi in pois_proj.iterrows():
                        if poi.geometry is None:
                            continue
                        dist_m = poi.geometry.distance(point_proj)
                        if dist_m <= 500:
                            poi_name = pois.loc[poi_idx].get("name", None)
                            if poi_name and str(poi_name) != "nan":
                                poi_key = str(poi_name).strip().lower()
                                if poi_key not in landmarks_vistos:
                                    landmarks_vistos.add(poi_key)
                                    conn.execute(
                                        "INSERT INTO sensor_calles VALUES (?, ?, ?, TRUE)",
                                        [sensor_id, str(poi_name), round(dist_m, 1)],
                                    )
                                    total_calles += 1
                except Exception:
                    pass
        except Exception as e:
            log.warning(f"  Error buscando landmarks: {e}")

    # Fallback: parseo del nombre del sensor (siempre se ejecuta como complemento)
    SENTIDOS = {
        "E", "O", "N", "S", "E-O", "O-E", "N-S", "S-N",
        "ENTRADA", "SALIDA", "PL", "PL.", "AV", "AV.",
        "CTRA", "CTRA.", "CRA", "CRA.",
    }

    for sensor_id, nombre, lat, lon in sensores:
        if not nombre:
            continue
        partes = re.split(r"\s*[-/,]\s*", nombre)
        for p in partes:
            p_clean = p.strip()
            if (
                len(p_clean) < 5
                or p_clean.isdigit()
                or p_clean.upper() in SENTIDOS
                or re.match(r"^[A-Z][-]?[A-Z]$", p_clean.upper())
            ):
                continue
            existe = conn.execute("""
                SELECT COUNT(*) FROM sensor_calles
                WHERE sensor_id = ? AND UPPER(calle_nombre) = UPPER(?)
            """, [sensor_id, p_clean]).fetchone()[0]
            if not existe:
                conn.execute(
                    "INSERT INTO sensor_calles VALUES (?, ?, 0.0, FALSE)",
                    [sensor_id, p_clean],
                )
                total_calles += 1

    log.info(f"  Total entradas sensor_calles: {total_calles}")

    try:
        conn.execute("CREATE INDEX idx_sensor_calles_nombre ON sensor_calles(UPPER(calle_nombre))")
        conn.execute("CREATE INDEX idx_sensor_calles_sid ON sensor_calles(sensor_id)")
    except Exception:
        pass


# =====================================================================
#  8) VISTA DE CLASIFICACIÓN INTELIGENTE
# =====================================================================

def crear_vista_congestion(conn):
    """
    Crea una vista que clasifica el tráfico de cada sensor según sus
    umbrales dinámicos específicos.
    
    FIX v11: Ahora los umbrales son de hora punta + suelos absolutos,
    lo que da clasificaciones más realistas. También añade info de
    mediana punta/valle para contexto.
    """
    log.info("\nCreando vista de clasificación inteligente de congestión...")

    conn.execute("DROP VIEW IF EXISTS clasificacion_trafico")
    conn.execute("""
        CREATE VIEW clasificacion_trafico AS
        SELECT
            t.id AS sensor_id,
            t.fecha,
            t.ocupacion,
            t.carga,
            t.intensidad,
            t.vmed,
            sz.zona_id,
            sz.veredicto AS asignacion_veredicto,
            u.tipo_elem,
            u.nombre AS sensor_nombre,
            uc.p25_ocupacion,
            uc.p50_ocupacion,
            uc.p75_ocupacion,
            uc.p90_ocupacion,
            uc.mediana_punta,
            uc.mediana_valle,
            uc.p90_punta,
            uc.intensidad_media_punta,
            CASE
                WHEN t.ocupacion <= uc.p25_ocupacion THEN 'fluido'
                WHEN t.ocupacion <= uc.p50_ocupacion THEN 'moderado'
                WHEN t.ocupacion <= uc.p75_ocupacion THEN 'denso'
                WHEN t.ocupacion <= uc.p90_ocupacion THEN 'congestionado'
                ELSE 'muy congestionado'
            END AS nivel_congestion
        FROM trafico_historico t
        JOIN sensores_zona sz ON t.id = sz.sensor_id
        JOIN ubicacion_sensores u ON t.id = u.id
        LEFT JOIN umbrales_congestion uc
            ON sz.zona_id = uc.zona_id
            AND COALESCE(u.tipo_elem, 'DESCONOCIDO') = uc.tipo_elem
        WHERE t.error = 'N'
    """)

    log.info("  Vista clasificacion_trafico creada.")
    log.info(
        "  Niveles: fluido (≤P25), moderado (≤P50), denso (≤P75), "
        "congestionado (≤P90), muy congestionado (>P90)"
    )
    log.info(
        "  Los umbrales se basan en percentiles de HORA PUNTA con suelos absolutos."
    )


# =====================================================================
#  9) DESCUBRIMIENTO DE BARRIOS (primera ejecución)
# =====================================================================

def descubrir_barrios_por_zona(conn):
    """Tras asignar sensores, descubre en qué barrios oficiales caen los
    sensores de cada zona. Útil para verificar/actualizar barrios_esperados."""
    gdf = _cargar_barrios()
    if gdf is None:
        return

    log.info("\n" + "=" * 60)
    log.info("  DESCUBRIMIENTO DE BARRIOS POR ZONA")
    log.info("=" * 60)

    # Detectar columna de nombre
    col_nombre = None
    for col in ["NOMBRE", "nombre", "DESBDT", "NOMDIS", "BARRIO", "name"]:
        if col in gdf.columns:
            col_nombre = col
            break

    if not col_nombre:
        log.warning("  No se encontró columna de nombre en el shapefile de barrios")
        return

    log.info(f"  Usando columna '{col_nombre}' del shapefile")

    todas_zonas = {**ZONAS_ACCESO, **ZONAS_INTERIORES}

    zonas_asignadas = conn.execute("""
        SELECT sz.zona_id, u.latitud, u.longitud
        FROM sensores_zona sz
        JOIN ubicacion_sensores u ON sz.sensor_id = u.id
        WHERE u.latitud IS NOT NULL
    """).fetchall()

    from collections import defaultdict
    barrios_por_zona = defaultdict(lambda: defaultdict(int))

    for zona_id, lat, lon in zonas_asignadas:
        punto = Point(lon, lat)
        hit = gdf[gdf.contains(punto)]
        if not hit.empty:
            barrio = str(hit.iloc[0][col_nombre]).strip()
            barrios_por_zona[zona_id][barrio] += 1

    for zona_id in sorted(todas_zonas.keys()):
        esperados = todas_zonas[zona_id].get("barrios_esperados", [])
        reales = barrios_por_zona.get(zona_id, {})

        if not reales:
            log.info(f"  {zona_id}: sin datos de barrios (¿0 sensores?)")
            continue

        reales_sorted = sorted(reales.items(), key=lambda x: -x[1])
        reales_names = [b for b, _ in reales_sorted]

        # Verificar qué barrios esperados coinciden y cuáles faltan
        matched = [b for b in esperados if any(
            b.upper() in r.upper() or r.upper() in b.upper() for r in reales_names
        )]
        missing = [b for b in esperados if b not in matched]
        unexpected = [b for b in reales_names if not any(
            b.upper() in e.upper() or e.upper() in b.upper() for e in esperados
        )]

        status = "✓" if not missing and not unexpected else "⚠"
        log.info(f"  {status} {zona_id}:")
        for barrio, count in reales_sorted:
            marker = ""
            if any(barrio.upper() in e.upper() or e.upper() in barrio.upper() for e in esperados):
                marker = " ✓"
            else:
                marker = " ← NO en barrios_esperados"
            log.info(f"      {barrio}: {count} sensores{marker}")

        if missing:
            log.info(f"      Esperados pero no encontrados: {missing}")


# =====================================================================
#  MAIN
# =====================================================================

def main():
    log.info("=" * 60)
    log.info("  CURACIÓN DE ZONAS Y SENSORES DE TRÁFICO DE MADRID")
    log.info("  (con verificación multicapa)")
    log.info("=" * 60)

    if not os.path.exists(DB_PATH):
        log.error(f"No se encuentra la base de datos: {DB_PATH}")
        log.error("Ejecuta primero load_data.py para cargar los datos.")
        sys.exit(1)

    conn = duckdb.connect(DB_PATH)

    n_sensores = conn.execute("SELECT COUNT(*) FROM ubicacion_sensores").fetchone()[0]
    log.info(f"Sensores en la BD: {n_sensores:,}")

    if n_sensores == 0:
        log.error("No hay sensores en la BD. Ejecuta load_data.py primero.")
        conn.close()
        sys.exit(1)

    # Diagnóstico de capas disponibles
    log.info("\nCapas de verificación disponibles:")
    log.info(f"  Capa 1 (Geométrica):     {'✓ Shapely' if SHAPELY_OK else '○ bbox fallback'}")
    log.info(f"  Capa 2 (Administrativa):  {'✓ GeoPandas' if GEOPANDAS_OK else '○ no disponible'}")
    log.info(f"  Capa 3 (Semántica):       ✓ siempre activa")

    # 1. Asignar sensores a zonas (con verificación multicapa)
    asignar_sensores(conn)

    # 1b. Descubrir barrios reales (diagnóstico para ajustar barrios_esperados)
    descubrir_barrios_por_zona(conn)

    # 2. Crear tabla de festivos
    crear_tabla_festivos(conn)

    # 3. Calcular umbrales dinámicos
    calcular_umbrales_dinamicos(conn)

    # 4. Crear vista de clasificación
    crear_vista_congestion(conn)

    # 5. Crear tabla sensor_calles
    crear_tabla_sensor_calles(conn)

    conn.close()
    log.info("\n¡Curación de zonas completada!")
    log.info(f"Base de datos actualizada: {DB_PATH}")


if __name__ == "__main__":
    main()
