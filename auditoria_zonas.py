#!/usr/bin/env python3
"""
=============================================================================
 AUDITORÍA COMPLETA DE setup_zones.py
 Ejecuta DESPUÉS de setup_zones.py. Genera un informe exhaustivo sobre:

 1. ZONAS: geometría, solapaciones, cobertura
 2. SENSORES: asignación correcta, huérfanos, duplicados
 3. KEYWORDS: falsos positivos/negativos, ambigüedades
 4. POLÍGONOS: calidad geométrica, comparación bbox vs polygon
 5. UMBRALES: coherencia estadística
 6. REPRESENTATIVOS: calidad de los sensores ancla
 7. MAPA DE CALOR: densidad de sensores por zona

 Pega la salida completa de vuelta para diagnóstico.
=============================================================================
"""

import os
import sys
import math
import json
from datetime import date
from collections import defaultdict

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

import duckdb

DB_PATH = os.environ.get(
    "DB_PATH",
    os.path.join(os.path.dirname(__file__), "data", "trafico_madrid.duckdb"),
)

# ---------------------------------------------------------------------------
# Importar definiciones de zonas directamente de setup_zones.py
# ---------------------------------------------------------------------------
try:
    from setup_zones import ZONAS_ACCESO, ZONAS_INTERIORES
    TODAS_ZONAS = {**ZONAS_ACCESO, **ZONAS_INTERIORES}
    print("✓ Definiciones de zonas importadas de setup_zones.py")
except ImportError:
    print("✗ No se pudo importar setup_zones.py — ejecuta este script desde el mismo directorio")
    sys.exit(1)

# Shapely opcional
try:
    from shapely.geometry import Point, Polygon, box
    from shapely.validation import explain_validity
    SHAPELY_OK = True
except ImportError:
    SHAPELY_OK = False
    print("⚠ Shapely no disponible — secciones de geometría limitadas")


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


def section(title):
    print(f"\n{'='*90}")
    print(f"  {title}")
    print(f"{'='*90}")


def subsection(title):
    print(f"\n  --- {title} ---")


# =====================================================================
#  CONEXIÓN
# =====================================================================
conn = duckdb.connect(DB_PATH, read_only=True)

# Verificar que setup_zones.py ya se ejecutó
try:
    conn.execute("SELECT COUNT(*) FROM sensores_zona").fetchone()
except Exception:
    print("✗ Tabla sensores_zona no existe. Ejecuta setup_zones.py primero.")
    sys.exit(1)


# =====================================================================
#  1. RESUMEN GENERAL
# =====================================================================
section("1. RESUMEN GENERAL")

n_sensores_total = conn.execute("SELECT COUNT(*) FROM ubicacion_sensores").fetchone()[0]
n_sensores_coords = conn.execute(
    "SELECT COUNT(*) FROM ubicacion_sensores WHERE latitud IS NOT NULL AND longitud IS NOT NULL"
).fetchone()[0]
n_zonas = conn.execute("SELECT COUNT(*) FROM zonas").fetchone()[0]
n_asignaciones = conn.execute("SELECT COUNT(*) FROM sensores_zona").fetchone()[0]
n_repr = conn.execute("SELECT COUNT(*) FROM sensores_zona WHERE es_representativo").fetchone()[0]
n_validos = conn.execute("SELECT COUNT(*) FROM sensores_zona WHERE veredicto = 'VÁLIDO'").fetchone()[0]
n_dudosos = conn.execute("SELECT COUNT(*) FROM sensores_zona WHERE veredicto = 'DUDOSO'").fetchone()[0]
n_rechazados = conn.execute("SELECT COUNT(*) FROM sensores_zona WHERE veredicto = 'RECHAZAR'").fetchone()[0]

print(f"  Sensores en BD:            {n_sensores_total}")
print(f"  Sensores con coordenadas:  {n_sensores_coords}")
print(f"  Zonas definidas (código):  {len(TODAS_ZONAS)}")
print(f"  Zonas en BD:               {n_zonas}")
print(f"  Asignaciones sensor→zona:  {n_asignaciones}")
print(f"  Sensores representativos:  {n_repr}")
print(f"  Veredictos: VÁLIDO={n_validos}, DUDOSO={n_dudosos}, RECHAZAR={n_rechazados}")
print(f"  Cobertura: {n_asignaciones}/{n_sensores_coords} = {100*n_asignaciones/n_sensores_coords:.1f}% de sensores asignados")


# =====================================================================
#  2. SENSORES HUÉRFANOS (con coordenadas pero sin zona)
# =====================================================================
section("2. SENSORES HUÉRFANOS (no asignados a ninguna zona)")

huerfanos = conn.execute("""
    SELECT u.id, u.tipo_elem, u.distrito, u.nombre, u.latitud, u.longitud
    FROM ubicacion_sensores u
    LEFT JOIN sensores_zona sz ON u.id = sz.sensor_id
    WHERE sz.sensor_id IS NULL
      AND u.latitud IS NOT NULL AND u.longitud IS NOT NULL
    ORDER BY u.distrito, u.id
""").fetchall()

print(f"  Total huérfanos: {len(huerfanos)} de {n_sensores_coords} ({100*len(huerfanos)/n_sensores_coords:.1f}%)")

# Agrupar por distrito
distritos_huerfanos = defaultdict(int)
for h in huerfanos:
    distritos_huerfanos[h[2] or 0] += 1

if distritos_huerfanos:
    print(f"  Por distrito:")
    for d in sorted(distritos_huerfanos.keys()):
        print(f"    D{d:>2}: {distritos_huerfanos[d]} huérfanos")

# Agrupar por tipo_elem
tipos_huerfanos = defaultdict(int)
for h in huerfanos:
    tipos_huerfanos[h[1] or "NULL"] += 1
if tipos_huerfanos:
    print(f"  Por tipo_elem: {dict(tipos_huerfanos)}")


# =====================================================================
#  3. SENSORES DUPLICADOS (en más de una zona)
# =====================================================================
section("3. SENSORES DUPLICADOS (en >1 zona)")

duplicados = conn.execute("""
    SELECT sensor_id, COUNT(*) as n, STRING_AGG(zona_id, ', ') as zonas
    FROM sensores_zona
    GROUP BY sensor_id
    HAVING COUNT(*) > 1
""").fetchall()

if duplicados:
    print(f"  ⚠ {len(duplicados)} sensores en múltiples zonas:")
    for sid, n, zonas in duplicados[:20]:
        print(f"    Sensor {sid}: {n} zonas → {zonas}")
else:
    print(f"  ✓ Ningún sensor duplicado en múltiples zonas")


# =====================================================================
#  4. DETALLE POR ZONA
# =====================================================================
section("4. DETALLE POR ZONA")

zonas_db = conn.execute("""
    SELECT z.zona_id, z.zona_nombre, z.zona_tipo,
           COUNT(sz.sensor_id) as n_sensores,
           SUM(CASE WHEN sz.es_representativo THEN 1 ELSE 0 END) as n_repr,
           SUM(CASE WHEN sz.veredicto = 'VÁLIDO' THEN 1 ELSE 0 END) as n_val,
           SUM(CASE WHEN sz.veredicto = 'DUDOSO' THEN 1 ELSE 0 END) as n_dud,
           SUM(CASE WHEN sz.veredicto = 'RECHAZAR' THEN 1 ELSE 0 END) as n_rech,
           AVG(sz.score) as avg_score,
           MIN(sz.score) as min_score
    FROM zonas z
    LEFT JOIN sensores_zona sz ON z.zona_id = sz.zona_id
    GROUP BY z.zona_id, z.zona_nombre, z.zona_tipo
    ORDER BY z.zona_tipo, z.zona_id
""").fetchall()

for zid, nombre, tipo, n_s, n_r, n_v, n_d, n_re, avg_sc, min_sc in zonas_db:
    flag = ""
    if n_s == 0:
        flag = " ✗ SIN SENSORES"
    elif n_s < 3:
        flag = " ⚠ POCOS SENSORES"
    elif n_d and n_d > n_s * 0.3:
        flag = " ⚠ >30% DUDOSOS"
    elif n_re:
        flag = f" ⚠ {n_re} RECHAZADOS"

    print(f"  {tipo:>8} | {zid:<25} | {n_s:>3} sens | {n_r:>2} repr | "
          f"V={n_v or 0} D={n_d or 0} R={n_re or 0} | "
          f"score={avg_sc or 0:.2f} (min={min_sc or 0:.2f}){flag}")


# =====================================================================
#  5. VERIFICACIÓN DE KEYWORDS — Falsos positivos potenciales
# =====================================================================
section("5. VERIFICACIÓN DE KEYWORDS — Posibles falsos positivos")

sensores_all = conn.execute("""
    SELECT id, tipo_elem, distrito, nombre, latitud, longitud
    FROM ubicacion_sensores
    WHERE latitud IS NOT NULL AND longitud IS NOT NULL AND nombre IS NOT NULL
""").fetchall()

print(f"\n  Analizando {len(sensores_all)} sensores contra {len(TODAS_ZONAS)} zonas...\n")

for zona_id, config in TODAS_ZONAS.items():
    keywords = config.get("keywords", [])
    keywords_excluir = config.get("keywords_excluir", [])
    bbox = config.get("bbox")

    # Sensores que matchean keywords
    kw_matches = []
    for sid, tipo, distrito, nombre, lat, lon in sensores_all:
        nombre_upper = nombre.upper()
        if keywords_excluir and any(kw.upper() in nombre_upper for kw in keywords_excluir):
            continue
        if any(kw.upper() in nombre_upper for kw in keywords):
            in_bbox = False
            if bbox:
                in_bbox = (bbox[0] <= lat <= bbox[1] and bbox[2] <= lon <= bbox[3])
            kw_matches.append((sid, tipo, distrito, nombre, lat, lon, in_bbox))

    # Sensores efectivamente asignados a esta zona
    asignados_ids = set(
        r[0] for r in conn.execute(
            "SELECT sensor_id FROM sensores_zona WHERE zona_id = ?", [zona_id]
        ).fetchall()
    )

    # Matchean keywords pero NO asignados (posibles falsos negativos o filtrados)
    kw_match_ids = set(m[0] for m in kw_matches)
    no_asignados = kw_match_ids - asignados_ids
    # Asignados pero NO matchean keywords (entraron por bbox solo — raro)
    asignados_sin_kw = asignados_ids - kw_match_ids

    in_bbox_count = sum(1 for m in kw_matches if m[6])
    out_bbox_count = len(kw_matches) - in_bbox_count

    issues = []
    if out_bbox_count > 0 and out_bbox_count > len(kw_matches) * 0.3:
        issues.append(f"{out_bbox_count} matches FUERA del bbox")
    if no_asignados:
        issues.append(f"{len(no_asignados)} match kw pero no asignados")
    if asignados_sin_kw:
        issues.append(f"{len(asignados_sin_kw)} asignados sin match kw")

    status = " | ".join(issues) if issues else "OK"
    marker = "⚠" if issues else "✓"

    print(f"  {marker} {zona_id:<25} kw_match={len(kw_matches):>3} "
          f"(bbox:{in_bbox_count}, fuera:{out_bbox_count}) "
          f"asignados={len(asignados_ids):>3} | {status}")

    # Detallar los sensores fuera de bbox que matchean keywords (top 5)
    if out_bbox_count > 0 and out_bbox_count <= 5:
        for sid, tipo, distrito, nombre, lat, lon, in_bbox in kw_matches:
            if not in_bbox:
                print(f"      fuera bbox: ID={sid:>5} D{distrito or '?':>2} "
                      f"({lat:.4f},{lon:.4f}) {nombre[:55]}")
    elif out_bbox_count > 5:
        shown = 0
        for sid, tipo, distrito, nombre, lat, lon, in_bbox in kw_matches:
            if not in_bbox:
                print(f"      fuera bbox: ID={sid:>5} D{distrito or '?':>2} "
                      f"({lat:.4f},{lon:.4f}) {nombre[:55]}")
                shown += 1
                if shown >= 3:
                    print(f"      ... y {out_bbox_count - 3} más fuera del bbox")
                    break


# =====================================================================
#  6. SOLAPACIÓN DE BBOXES ENTRE ZONAS
# =====================================================================
section("6. SOLAPACIÓN DE BBOXES ENTRE ZONAS")

zonas_list = list(TODAS_ZONAS.items())
solapaciones = []

for i in range(len(zonas_list)):
    zid1, cfg1 = zonas_list[i]
    bb1 = cfg1.get("bbox")
    if not bb1:
        continue
    for j in range(i + 1, len(zonas_list)):
        zid2, cfg2 = zonas_list[j]
        bb2 = cfg2.get("bbox")
        if not bb2:
            continue

        # Comprobar solapación de bboxes
        lat_overlap = bb1[0] < bb2[1] and bb2[0] < bb1[1]
        lon_overlap = bb1[2] < bb2[3] and bb2[2] < bb1[3]

        if lat_overlap and lon_overlap:
            # Calcular área de solapación
            olat_min = max(bb1[0], bb2[0])
            olat_max = min(bb1[1], bb2[1])
            olon_min = max(bb1[2], bb2[2])
            olon_max = min(bb1[3], bb2[3])
            overlap_area = (olat_max - olat_min) * (olon_max - olon_min)

            area1 = (bb1[1] - bb1[0]) * (bb1[3] - bb1[2])
            area2 = (bb2[1] - bb2[0]) * (bb2[3] - bb2[2])
            min_area = min(area1, area2)
            pct = (overlap_area / min_area * 100) if min_area > 0 else 0

            if pct > 5:  # Solo reportar solapaciones >5%
                solapaciones.append((zid1, zid2, pct, overlap_area))

if solapaciones:
    solapaciones.sort(key=lambda x: -x[2])
    print(f"  {len(solapaciones)} pares de zonas con bboxes solapados (>5%):\n")
    for zid1, zid2, pct, area in solapaciones:
        severity = "✗" if pct > 50 else "⚠" if pct > 20 else "ℹ"
        print(f"    {severity} {zid1:<25} ↔ {zid2:<25} solapamiento={pct:.0f}%")
else:
    print(f"  ✓ Sin solapaciones significativas entre bboxes")


# =====================================================================
#  7. CALIDAD DE POLÍGONOS vs BBOXES
# =====================================================================
section("7. CALIDAD DE POLÍGONOS")

if SHAPELY_OK:
    for zid, cfg in TODAS_ZONAS.items():
        polygon_coords = cfg.get("polygon", [])
        bbox = cfg.get("bbox")

        if not polygon_coords or not bbox:
            print(f"  ⚠ {zid}: sin polígono o bbox definido")
            continue

        # Construir Shapely polygon
        ring = [(lon, lat) for lat, lon in polygon_coords]
        poly = Polygon(ring)

        # Construir bbox como polígono
        bbox_poly = box(bbox[2], bbox[0], bbox[3], bbox[1])  # (minx, miny, maxx, maxy)

        # ¿Son idénticos? (polígono = rectángulo = bbox)
        diff = poly.symmetric_difference(bbox_poly)
        is_identical = diff.area < 1e-10

        # Validez geométrica
        valid = poly.is_valid
        area_deg = poly.area
        area_km2 = area_deg * (111.0 ** 2)  # aprox
        compacidad = poly.area / (poly.length ** 2) if poly.length > 0 else 0

        issues = []
        if is_identical:
            issues.append("RECTÁNGULO = BBOX (sin polígono real)")
        if not valid:
            issues.append(f"INVÁLIDO: {explain_validity(poly)}")
        if area_km2 < 0.05:
            issues.append(f"muy pequeño ({area_km2:.3f} km²)")
        if area_km2 > 50:
            issues.append(f"muy grande ({area_km2:.1f} km²)")
        if compacidad < 0.02:
            issues.append(f"forma irregular (compacidad={compacidad:.4f})")

        status = " | ".join(issues) if issues else "polígono personalizado ✓"
        marker = "⚠" if issues else "✓"
        print(f"  {marker} {zid:<25} {area_km2:>6.2f} km²  {status}")
else:
    print("  Shapely no disponible — omitiendo análisis de polígonos")


# =====================================================================
#  8. REPRESENTATIVOS — ¿Son buenos anclas?
# =====================================================================
section("8. CALIDAD DE SENSORES REPRESENTATIVOS")

representativos = conn.execute("""
    SELECT sz.zona_id, sz.sensor_id, sz.score, sz.veredicto,
           u.nombre, u.tipo_elem, u.distrito, u.latitud, u.longitud
    FROM sensores_zona sz
    JOIN ubicacion_sensores u ON sz.sensor_id = u.id
    WHERE sz.es_representativo = TRUE
    ORDER BY sz.zona_id, sz.score DESC
""").fetchall()

current_zona = None
for zid, sid, score, veredicto, nombre, tipo, distrito, lat, lon in representativos:
    if zid != current_zona:
        current_zona = zid
        print(f"\n  {zid}:")

    issues = []
    if veredicto != "VÁLIDO":
        issues.append(f"veredicto={veredicto}")
    if score < 0.8:
        issues.append(f"score bajo ({score:.2f})")
    if not nombre or nombre.startswith("PM"):
        issues.append("nombre no descriptivo")

    # Distancia al centro del bbox
    cfg = TODAS_ZONAS.get(zid, {})
    bbox = cfg.get("bbox")
    if bbox and lat and lon:
        clat = (bbox[0] + bbox[1]) / 2
        clon = (bbox[2] + bbox[3]) / 2
        dist = haversine_km(lat, lon, clat, clon)
        if dist > 3:
            issues.append(f"lejos del centro ({dist:.1f}km)")

    status = f" [{', '.join(issues)}]" if issues else ""
    print(f"    ★ ID={sid:>5} {tipo:<5} D{distrito or '?':>2} "
          f"score={score:.2f} {nombre or 'SIN NOMBRE'}{status}")


# =====================================================================
#  9. SENSORES FRONTERIZOS — cerca del borde de su zona
# =====================================================================
section("9. SENSORES EN BORDE DE ZONA (posibles mal asignados)")

if SHAPELY_OK:
    sensores_borde = []

    asignados_all = conn.execute("""
        SELECT sz.sensor_id, sz.zona_id, sz.veredicto, sz.score,
               u.latitud, u.longitud, u.nombre
        FROM sensores_zona sz
        JOIN ubicacion_sensores u ON sz.sensor_id = u.id
        WHERE u.latitud IS NOT NULL
    """).fetchall()

    for sid, zid, veredicto, score, lat, lon, nombre in asignados_all:
        cfg = TODAS_ZONAS.get(zid, {})
        polygon_coords = cfg.get("polygon", [])
        if not polygon_coords:
            continue

        ring = [(lo, la) for la, lo in polygon_coords]
        poly = Polygon(ring)
        punto = Point(lon, lat)

        if not poly.contains(punto):
            dist_deg = poly.exterior.distance(punto)
            dist_m = dist_deg * 111_000
            if dist_m > 50:  # Fuera de zona por >50m
                sensores_borde.append((sid, zid, dist_m, nombre, veredicto))

    if sensores_borde:
        sensores_borde.sort(key=lambda x: -x[2])
        print(f"  {len(sensores_borde)} sensores asignados pero FUERA del polígono de su zona:\n")
        for sid, zid, dist_m, nombre, veredicto in sensores_borde[:20]:
            flag = f" [{veredicto}]" if veredicto != "VÁLIDO" else ""
            print(f"    ID={sid:>5} en {zid:<20} {dist_m:>6.0f}m fuera | "
                  f"{(nombre or '')[:45]}{flag}")
        if len(sensores_borde) > 20:
            print(f"    ... y {len(sensores_borde) - 20} más")
    else:
        print(f"  ✓ Todos los sensores caen dentro del polígono de su zona")
else:
    print("  Shapely no disponible — omitiendo análisis de bordes")


# =====================================================================
#  10. UMBRALES DE CONGESTIÓN — Coherencia
# =====================================================================
section("10. UMBRALES DE CONGESTIÓN")

try:
    umbrales = conn.execute("""
        SELECT zona_id, tipo_elem, p25_ocupacion, p50_ocupacion,
               p75_ocupacion, p90_ocupacion, muestra_registros
        FROM umbrales_congestion
        ORDER BY zona_id, tipo_elem
    """).fetchall()

    zonas_sin_umbral = set(r[0] for r in conn.execute("SELECT zona_id FROM zonas").fetchall())

    for zid, tipo, p25, p50, p75, p90, muestra in umbrales:
        zonas_sin_umbral.discard(zid)
        issues = []

        # Percentiles deben ser monótonamente crecientes
        if not (p25 <= p50 <= p75 <= p90):
            issues.append("percentiles no monótonos")
        # Rangos sospechosos
        if p90 < 5:
            issues.append(f"P90={p90:.0f}% muy bajo")
        if p25 > 40:
            issues.append(f"P25={p25:.0f}% muy alto")
        if muestra < 1000:
            issues.append(f"muestra pequeña ({muestra})")
        # Rango muy comprimido
        if p90 - p25 < 3:
            issues.append(f"rango comprimido (P25={p25:.0f} P90={p90:.0f})")

        status = f" ⚠ {', '.join(issues)}" if issues else ""
        print(f"  {zid:<25} {tipo:<12} P25={p25:>4.0f} P50={p50:>4.0f} "
              f"P75={p75:>4.0f} P90={p90:>4.0f}  ({muestra:>7,} reg){status}")

    if zonas_sin_umbral:
        print(f"\n  ⚠ Zonas SIN umbrales calculados: {zonas_sin_umbral}")
except Exception as e:
    print(f"  Error leyendo umbrales: {e}")


# =====================================================================
#  11. VERIFICACIÓN TABLA verificacion_sensores
# =====================================================================
section("11. INFORMES DE VERIFICACIÓN MULTICAPA")

try:
    verif = conn.execute("""
        SELECT veredicto, COUNT(*) as n
        FROM verificacion_sensores
        GROUP BY veredicto
        ORDER BY veredicto
    """).fetchall()

    print(f"  Informes por veredicto:")
    for v, n in verif:
        print(f"    {v}: {n}")

    # Capas que más fallan
    subsection("Distribución de resultados por capa")

    for capa in ["capa_geometrica", "capa_admin", "capa_semantica", "capa_estadistica"]:
        resultados = conn.execute(f"""
            SELECT
                CASE
                    WHEN {capa} LIKE '%Dentro%' OR {capa} LIKE '%coincide con keywords%'
                         OR {capa} LIKE '%Correlación%0.[6-9]%' OR {capa} LIKE '%Correlación%1.%'
                    THEN 'PASS'
                    WHEN {capa} LIKE '%no disponible%' OR {capa} LIKE '%no encontrado%'
                         OR {capa} LIKE '%insuficientes%' OR {capa} LIKE '%no existe%'
                         OR {capa} LIKE '%Sin barrios%' OR {capa} LIKE '%Sin anclas%'
                         OR {capa} LIKE '%sin coincidencia%' OR {capa} LIKE '%No se pudo%'
                    THEN 'N/A'
                    ELSE 'FAIL'
                END as resultado,
                COUNT(*) as n
            FROM verificacion_sensores
            GROUP BY resultado
            ORDER BY resultado
        """).fetchall()

        dist = {r: n for r, n in resultados}
        total = sum(dist.values())
        print(f"    {capa:<22}: "
              f"PASS={dist.get('PASS', 0):>4} "
              f"FAIL={dist.get('FAIL', 0):>4} "
              f"N/A={dist.get('N/A', 0):>4} "
              f"(de {total})")

except Exception as e:
    print(f"  Tabla verificacion_sensores no disponible: {e}")


# =====================================================================
#  12. DISTRIBUCIÓN GEOGRÁFICA — Sensores por cuadrante
# =====================================================================
section("12. DISTRIBUCIÓN GEOGRÁFICA DE SENSORES")

# Dividir Madrid en cuadrantes N/S/E/O respecto al centro
CENTER_LAT, CENTER_LON = 40.4168, -3.7038

cuadrantes = {"N": 0, "S": 0, "E": 0, "O": 0, "Centro": 0}
cuadrantes_asignados = {"N": 0, "S": 0, "E": 0, "O": 0, "Centro": 0}

asignados_set = set(
    r[0] for r in conn.execute("SELECT sensor_id FROM sensores_zona").fetchall()
)

for sid, tipo, distrito, nombre, lat, lon in sensores_all:
    dlat = lat - CENTER_LAT
    dlon = lon - CENTER_LON

    if abs(dlat) < 0.01 and abs(dlon) < 0.01:
        cuad = "Centro"
    elif abs(dlat) > abs(dlon):
        cuad = "N" if dlat > 0 else "S"
    else:
        cuad = "E" if dlon > 0 else "O"

    cuadrantes[cuad] += 1
    if sid in asignados_set:
        cuadrantes_asignados[cuad] += 1

print(f"  {'Cuadrante':<12} {'Total':>8} {'Asignados':>10} {'Cobertura':>10}")
for cuad in ["N", "S", "E", "O", "Centro"]:
    total = cuadrantes[cuad]
    asig = cuadrantes_asignados[cuad]
    pct = (100 * asig / total) if total > 0 else 0
    flag = " ⚠" if pct < 5 and total > 50 else ""
    print(f"  {cuad:<12} {total:>8} {asig:>10} {pct:>9.1f}%{flag}")


# =====================================================================
#  13. TOP SENSORES SOSPECHOSOS
# =====================================================================
section("13. TOP SENSORES MÁS SOSPECHOSOS (score bajo + asignados)")

sospechosos = conn.execute("""
    SELECT sz.sensor_id, sz.zona_id, sz.score, sz.veredicto,
           u.nombre, u.tipo_elem, u.distrito
    FROM sensores_zona sz
    JOIN ubicacion_sensores u ON sz.sensor_id = u.id
    WHERE sz.score < 0.8
    ORDER BY sz.score ASC
    LIMIT 20
""").fetchall()

if sospechosos:
    for sid, zid, score, veredicto, nombre, tipo, distrito in sospechosos:
        print(f"  ID={sid:>5} en {zid:<20} score={score:.2f} [{veredicto}] "
              f"{tipo} D{distrito or '?':>2} {(nombre or '')[:45]}")
else:
    print(f"  ✓ Todos los sensores asignados tienen score ≥ 0.8")


# =====================================================================
#  14. ZONAS CON TODOS LOS SENSORES score=1.0 — ¿verificación real?
# =====================================================================
section("14. ZONAS DONDE TODOS LOS SENSORES TIENEN SCORE=1.00")

zonas_perfectas = conn.execute("""
    SELECT zona_id, COUNT(*) as n, MIN(score) as min_sc, MAX(score) as max_sc
    FROM sensores_zona
    GROUP BY zona_id
    HAVING MIN(score) = 1.0 AND MAX(score) = 1.0
    ORDER BY COUNT(*) DESC
""").fetchall()

if zonas_perfectas:
    print(f"  {len(zonas_perfectas)} zonas con score=1.00 en TODOS sus sensores:")
    print(f"  (Esto puede indicar que solo 1 capa verificó y las demás dieron N/A)\n")
    for zid, n, min_sc, max_sc in zonas_perfectas:
        print(f"    {zid:<25} ({n} sensores)")
else:
    print(f"  Ninguna zona tiene todos sus sensores con score=1.00")


# =====================================================================
#  15. COBERTURA DE DATOS DE TRÁFICO POR ZONA
# =====================================================================
section("15. COBERTURA DE DATOS DE TRÁFICO POR ZONA")

try:
    cobertura = conn.execute("""
        SELECT
            sz.zona_id,
            COUNT(DISTINCT sz.sensor_id) as n_sensores,
            COUNT(DISTINCT t.id) as sensores_con_datos,
            COUNT(t.id) as n_registros,
            MIN(SUBSTRING(t.fecha, 1, 10)) as fecha_min,
            MAX(SUBSTRING(t.fecha, 1, 10)) as fecha_max
        FROM sensores_zona sz
        LEFT JOIN trafico_historico t ON sz.sensor_id = t.id AND t.error = 'N'
        GROUP BY sz.zona_id
        ORDER BY n_registros DESC
    """).fetchall()

    print(f"  {'Zona':<25} {'Sensors':>7} {'ConDatos':>8} {'Registros':>12} {'Desde':>12} {'Hasta':>12}")
    for zid, n_s, n_d, n_r, f_min, f_max in cobertura:
        flag = " ⚠" if n_d < n_s * 0.5 else ""
        print(f"  {zid:<25} {n_s:>7} {n_d:>8} {n_r:>12,} {f_min or 'N/A':>12} {f_max or 'N/A':>12}{flag}")
except Exception as e:
    print(f"  Error: {e}")


# =====================================================================
#  16. SENSOR_CALLES — Cobertura
# =====================================================================
section("16. TABLA sensor_calles — Cobertura")

try:
    sc_total = conn.execute("SELECT COUNT(*) FROM sensor_calles").fetchone()[0]
    sc_sensores = conn.execute("SELECT COUNT(DISTINCT sensor_id) FROM sensor_calles").fetchone()[0]
    sc_landmarks = conn.execute("SELECT COUNT(*) FROM sensor_calles WHERE es_landmark").fetchone()[0]

    print(f"  Entradas totales:          {sc_total}")
    print(f"  Sensores con calles:       {sc_sensores} de {n_sensores_coords} ({100*sc_sensores/n_sensores_coords:.0f}%)")
    print(f"  Landmarks:                 {sc_landmarks}")

    # Sensores sin ninguna calle
    sin_calle = conn.execute("""
        SELECT COUNT(*) FROM ubicacion_sensores u
        WHERE u.latitud IS NOT NULL
          AND u.id NOT IN (SELECT DISTINCT sensor_id FROM sensor_calles)
    """).fetchone()[0]
    print(f"  Sensores sin calle alguna: {sin_calle}")
except Exception as e:
    print(f"  Tabla sensor_calles no disponible: {e}")


# =====================================================================
#  17. FESTIVOS — Verificación rápida
# =====================================================================
section("17. TABLA festivos_madrid")

try:
    n_fest = conn.execute("SELECT COUNT(*) FROM festivos_madrid").fetchone()[0]
    n_years = conn.execute("""
        SELECT COUNT(DISTINCT EXTRACT(YEAR FROM fecha)) FROM festivos_madrid
    """).fetchone()[0]
    print(f"  Total festivos: {n_fest} en {n_years} años")

    # Verificar que 2025 y 2026 tienen festivos
    for year in [2025, 2026]:
        n = conn.execute(f"""
            SELECT COUNT(*) FROM festivos_madrid
            WHERE fecha >= '{year}-01-01' AND fecha <= '{year}-12-31'
        """).fetchone()[0]
        flag = " ✓" if n >= 10 else " ⚠ pocos"
        print(f"  Festivos en {year}: {n}{flag}")
except Exception as e:
    print(f"  Error: {e}")


# =====================================================================
#  CIERRE
# =====================================================================
section("FIN DE AUDITORÍA")
conn.close()
print(f"  Auditoría completada. Revisa los ⚠ y ✗ arriba.")
print(f"  Para corregir zonas, edita las definiciones en setup_zones.py y re-ejecuta.\n")
