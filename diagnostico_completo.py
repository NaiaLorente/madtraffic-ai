#!/usr/bin/env python3
"""
=============================================================================
 DIAGNÓSTICO COMPLETO DE ZONAS Y SENSORES — v5
 Ejecuta este script tras ejecutar setup_zones.py (con los fixes v5).
 Copia TODA la salida y pégala en el chat para análisis.
=============================================================================
 USO:
   python diagnostico_completo.py > diagnostico_output.txt 2>&1
   (luego comparte diagnostico_output.txt)

 O simplemente:
   python diagnostico_completo.py
   (y copia toda la salida de la consola)
=============================================================================
"""

import os
import sys
import math
import re
import json
from collections import defaultdict, Counter
from datetime import date

# ---------------------------------------------------------------------------
# Configuración — ajustar si tu BD está en otro sitio
# ---------------------------------------------------------------------------
DB_PATH = os.environ.get(
    "DB_PATH",
    os.path.join(os.path.dirname(__file__), "data", "trafico_madrid.duckdb"),
)

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
try:
    import duckdb
except ImportError:
    print("ERROR: duckdb no instalado. pip install duckdb")
    sys.exit(1)

try:
    from shapely.geometry import Point, Polygon
    SHAPELY_OK = True
except ImportError:
    SHAPELY_OK = False

try:
    import geopandas as gpd
    GEOPANDAS_OK = True
except ImportError:
    GEOPANDAS_OK = False

# Importar definiciones de zonas
try:
    from setup_zones import (
        ZONAS_ACCESO, ZONAS_INTERIORES,
        haversine_km, sensor_matches_keywords, sensor_in_bbox,
    )
    ZONES_OK = True
except ImportError:
    print("ERROR: No se pudo importar setup_zones.py. Asegúrate de que está en el mismo directorio.")
    sys.exit(1)

TODAS_ZONAS = {**ZONAS_ACCESO, **ZONAS_INTERIORES}
SEP = "=" * 90

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_polygon(coords, holes=None):
    if not SHAPELY_OK or not coords:
        return None
    exterior = [(lon, lat) for lat, lon in coords]
    if holes:
        interior = [[(lon, lat) for lat, lon in ring] for ring in holes]
        return Polygon(exterior, interior)
    return Polygon(exterior)


def fmt(n, width=10):
    """Formatea un entero con separador de miles."""
    return f"{n:>{width},}"


def pct(a, b):
    """Porcentaje a/b como string."""
    if b == 0:
        return "N/A"
    return f"{a * 100 / b:.1f}%"


def print_section(num, titulo):
    print(f"\n{SEP}")
    print(f"  {num}. {titulo}")
    print(SEP)


# ===========================================================================
#  SECCIONES DEL DIAGNÓSTICO
# ===========================================================================

def seccion_1_resumen_bd(conn):
    print_section(1, "RESUMEN DE LA BASE DE DATOS")

    tablas = conn.execute("""
        SELECT table_name FROM information_schema.tables
        WHERE table_schema = 'main'
        ORDER BY table_name
    """).fetchall()
    print(f"  Tablas en BD: {[t[0] for t in tablas]}")

    for tabla in ["ubicacion_sensores", "trafico_historico", "zonas",
                  "sensores_zona", "verificacion_sensores",
                  "umbrales_congestion", "festivos_madrid", "sensor_calles"]:
        try:
            n = conn.execute(f"SELECT COUNT(*) FROM {tabla}").fetchone()[0]
            print(f"  {tabla:<30} {fmt(n)} filas")
        except Exception:
            print(f"  {tabla:<30} *** NO EXISTE ***")

    # Rango de fechas
    try:
        r = conn.execute("""
            SELECT MIN(fecha), MAX(fecha), COUNT(DISTINCT id)
            FROM trafico_historico WHERE error = 'N'
        """).fetchone()
        print(f"\n  Datos de tráfico: {r[0]} → {r[1]}, {r[2]} sensores distintos")
    except Exception as e:
        print(f"  Error consultando tráfico: {e}")

    # Sensores con coordenadas
    n_coords = conn.execute("""
        SELECT COUNT(*) FROM ubicacion_sensores
        WHERE latitud IS NOT NULL AND longitud IS NOT NULL
    """).fetchone()[0]
    n_total = conn.execute("SELECT COUNT(*) FROM ubicacion_sensores").fetchone()[0]
    print(f"  Sensores con coordenadas: {n_coords} / {n_total}")


def seccion_2_resumen_zonas(conn):
    print_section(2, "RESUMEN DE ZONAS DEFINIDAS vs BD")

    print(f"\n  {'Zona':<28} {'Tipo':<10} {'DefCode':<8} {'EnBD':<6} "
          f"{'Sensores':<10} {'Repr':<6} {'V':<5} {'D':<5} {'R':<5} {'ScoreMin':<10} {'ScoreMed':<10}")
    print("  " + "-" * 120)

    zonas_en_bd = set()
    try:
        rows = conn.execute("SELECT zona_id FROM zonas").fetchall()
        zonas_en_bd = {r[0] for r in rows}
    except Exception:
        pass

    for zona_id, cfg in TODAS_ZONAS.items():
        tipo = "acceso" if zona_id in ZONAS_ACCESO else "interior"
        en_bd = "✓" if zona_id in zonas_en_bd else "✗"

        try:
            stats = conn.execute("""
                SELECT
                    COUNT(*) as n,
                    SUM(CASE WHEN es_representativo THEN 1 ELSE 0 END) as repr,
                    SUM(CASE WHEN veredicto = 'VÁLIDO' THEN 1 ELSE 0 END) as v,
                    SUM(CASE WHEN veredicto = 'DUDOSO' THEN 1 ELSE 0 END) as d,
                    SUM(CASE WHEN veredicto = 'RECHAZAR' THEN 1 ELSE 0 END) as r,
                    MIN(score) as score_min,
                    AVG(score) as score_avg
                FROM sensores_zona WHERE zona_id = ?
            """, [zona_id]).fetchone()
            n, rep, v, d, r, smin, savg = stats
            flags = ""
            if d > 0 and d / max(n, 1) > 0.30:
                flags += " ⚠ >30%DUD"
            if n < 5:
                flags += " ⚠ POCOS"
            print(f"  {zona_id:<28} {tipo:<10} {'✓':<8} {en_bd:<6} "
                  f"{n:<10} {rep:<6} {v:<5} {d:<5} {r:<5} "
                  f"{smin or 0:<10.3f} {savg or 0:<10.3f}{flags}")
        except Exception:
            print(f"  {zona_id:<28} {tipo:<10} {'✓':<8} {en_bd:<6} "
                  f"{'?':<10} {'?':<6}")

    # Zonas en BD que no están en código
    extras = zonas_en_bd - set(TODAS_ZONAS.keys())
    if extras:
        print(f"\n  ⚠ Zonas en BD pero NO en código: {extras}")


def seccion_3_cobertura(conn):
    print_section(3, "COBERTURA DE SENSORES")

    n_total = conn.execute("""
        SELECT COUNT(*) FROM ubicacion_sensores
        WHERE latitud IS NOT NULL
    """).fetchone()[0]

    n_asignados = conn.execute("""
        SELECT COUNT(DISTINCT sensor_id) FROM sensores_zona
    """).fetchone()[0]

    n_huerfanos = n_total - n_asignados
    print(f"  Sensores totales con coordenadas: {n_total}")
    print(f"  Sensores asignados a alguna zona: {n_asignados} ({pct(n_asignados, n_total)})")
    print(f"  Sensores huérfanos:               {n_huerfanos} ({pct(n_huerfanos, n_total)})")

    # Huérfanos por distrito
    print(f"\n  Huérfanos por distrito:")
    huerfanos = conn.execute("""
        SELECT u.distrito, COUNT(*) as n
        FROM ubicacion_sensores u
        LEFT JOIN sensores_zona sz ON u.id = sz.sensor_id
        WHERE sz.sensor_id IS NULL AND u.latitud IS NOT NULL
        GROUP BY u.distrito
        ORDER BY u.distrito
    """).fetchall()
    for dist, n in huerfanos:
        print(f"    D{dist or '?':>2}: {n}")

    # Huérfanos por tipo_elem
    huerfanos_tipo = conn.execute("""
        SELECT u.tipo_elem, COUNT(*) as n
        FROM ubicacion_sensores u
        LEFT JOIN sensores_zona sz ON u.id = sz.sensor_id
        WHERE sz.sensor_id IS NULL AND u.latitud IS NOT NULL
        GROUP BY u.tipo_elem
    """).fetchall()
    print(f"  Huérfanos por tipo_elem: {dict(huerfanos_tipo)}")

    # Duplicados
    dupes = conn.execute("""
        SELECT sensor_id, COUNT(*) as n
        FROM sensores_zona GROUP BY sensor_id HAVING COUNT(*) > 1
    """).fetchall()
    if dupes:
        print(f"\n  ⚠ {len(dupes)} sensores en MÚLTIPLES zonas:")
        for sid, n in dupes[:20]:
            zonas = conn.execute(
                "SELECT zona_id, score FROM sensores_zona WHERE sensor_id = ?", [sid]
            ).fetchall()
            print(f"    ID={sid}: {zonas}")
    else:
        print(f"\n  ✓ Ningún sensor duplicado en múltiples zonas")


def seccion_4_verificacion_capas(conn):
    print_section(4, "RESULTADO DE VERIFICACIÓN MULTICAPA")

    try:
        total = conn.execute("SELECT COUNT(*) FROM verificacion_sensores").fetchone()[0]
        print(f"  Total informes de verificación: {total}")
    except Exception:
        print("  *** Tabla verificacion_sensores no existe ***")
        return

    # Distribución de veredictos
    veredictos = conn.execute("""
        SELECT veredicto, COUNT(*) FROM verificacion_sensores
        GROUP BY veredicto ORDER BY veredicto
    """).fetchall()
    print(f"\n  Veredictos globales:")
    for v, n in veredictos:
        print(f"    {v:<12}: {n}")

    # Resultados por capa
    print(f"\n  Resultados por capa (PASS / FAIL / N/A):")
    for capa in ["capa_geometrica", "capa_admin", "capa_semantica", "capa_estadistica"]:
        try:
            rows = conn.execute(f"""
                SELECT
                    SUM(CASE WHEN {capa} LIKE 'Dentro%' OR {capa} LIKE 'Barrio%coincide%'
                             OR {capa} LIKE '%no en lista pero distrito%coincide%'
                             OR {capa} LIKE '%coincide%' OR {capa} LIKE 'Nombre coincide%'
                             OR {capa} LIKE 'Correlación media%' AND CAST(
                                 SUBSTRING({capa} FROM POSITION('anclas: ' IN {capa}) + 8
                                 FOR POSITION(' ' IN SUBSTRING({capa} FROM POSITION('anclas: ' IN {capa}) + 8)) - 1)
                                 AS DOUBLE) >= 0.15
                             THEN 1 ELSE 0 END) as approx_pass,
                    COUNT(*) as total
                FROM verificacion_sensores
            """).fetchone()
        except Exception:
            pass

        # Método más robusto: contar por patrón de texto
        pass_count = 0
        fail_count = 0
        na_count = 0

        all_vals = conn.execute(f"SELECT {capa} FROM verificacion_sensores").fetchall()
        for (val,) in all_vals:
            if val is None:
                na_count += 1
            elif any(x in (val or "").lower() for x in [
                "dentro del polígono", "dentro del bbox",
                "coincide exacto", "coincide parcial", "coincide por token",
                "no en lista pero distrito", "nombre coincide",
                "sin nombre de barrio pero distrito",
            ]):
                pass_count += 1
            elif any(x in (val or "").lower() for x in [
                "no disponible", "sin barrios", "sin geometr",
                "no se pudo", "sin distrito", "insuficientes",
                "inconclusivo", "no accesible", "no existe",
                "sin datos", "borderline",
            ]):
                na_count += 1
            else:
                # Check correlación
                if "correlación media" in (val or "").lower():
                    try:
                        corr = float(val.split("anclas: ")[1].split(" ")[0])
                        if corr >= 0.15:
                            pass_count += 1
                        else:
                            fail_count += 1
                    except Exception:
                        fail_count += 1
                else:
                    fail_count += 1

        print(f"    {capa:<22}: PASS={pass_count:>4}  FAIL={fail_count:>4}  N/A={na_count:>4}  (total={len(all_vals)})")

    # Desglose capa_admin por tipo de resultado
    print(f"\n  Desglose CAPA ADMINISTRATIVA (top 15 mensajes):")
    admin_msgs = conn.execute("""
        SELECT capa_admin, COUNT(*) as n
        FROM verificacion_sensores
        GROUP BY capa_admin ORDER BY n DESC LIMIT 15
    """).fetchall()
    for msg, n in admin_msgs:
        short = (msg or "NULL")[:100]
        print(f"    [{n:>4}] {short}")

    # Desglose capa_estadistica
    print(f"\n  Desglose CAPA ESTADÍSTICA (top 10 mensajes):")
    stat_msgs = conn.execute("""
        SELECT capa_estadistica, COUNT(*) as n
        FROM verificacion_sensores
        GROUP BY capa_estadistica ORDER BY n DESC LIMIT 10
    """).fetchall()
    for msg, n in stat_msgs:
        short = (msg or "NULL")[:100]
        print(f"    [{n:>4}] {short}")


def seccion_5_poligonos(conn):
    print_section(5, "CALIDAD DE POLÍGONOS")

    for zona_id, cfg in TODAS_ZONAS.items():
        poly_coords = cfg.get("polygon")
        holes = cfg.get("polygon_holes")
        if not poly_coords:
            print(f"  ✗ {zona_id:<28} SIN POLÍGONO")
            continue

        if not SHAPELY_OK:
            print(f"  ? {zona_id:<28} Shapely no disponible")
            continue

        poly = build_polygon(poly_coords, holes)
        if poly is None:
            print(f"  ✗ {zona_id:<28} Error construyendo polígono")
            continue

        area_km2 = poly.area * (111.32 * 85.0)  # aprox a lat 40.4°
        n_puntos = len(poly_coords)

        # Detectar si es rectángulo (4 puntos + cierre)
        bbox = cfg.get("bbox")
        is_rect = False
        if bbox and n_puntos <= 5:
            lats = [p[0] for p in poly_coords[:4]]
            lons = [p[1] for p in poly_coords[:4]]
            lat_vals = sorted(set(round(l, 5) for l in lats))
            lon_vals = sorted(set(round(l, 5) for l in lons))
            if len(lat_vals) <= 2 and len(lon_vals) <= 2:
                is_rect = True

        status = "✓"
        notes = []
        if is_rect:
            status = "⚠"
            notes.append("RECTÁNGULO = BBOX")
        if not poly.is_valid:
            status = "✗"
            notes.append("INVÁLIDO")
        if area_km2 > 50:
            notes.append(f"muy grande ({area_km2:.1f} km²)")
        if holes:
            notes.append("anular (con agujero)")

        notes_str = "; ".join(notes) if notes else f"{n_puntos} puntos, {area_km2:.2f} km²"
        print(f"  {status} {zona_id:<28} {notes_str}")


def seccion_6_solapamiento():
    print_section(6, "SOLAPAMIENTO ENTRE ZONAS (polígono real, no bbox)")

    if not SHAPELY_OK:
        print("  Shapely no disponible — no se puede calcular")
        return

    zonas_poly = {}
    for zid, cfg in TODAS_ZONAS.items():
        poly_coords = cfg.get("polygon")
        if poly_coords:
            holes = cfg.get("polygon_holes")
            p = build_polygon(poly_coords, holes)
            if p and p.is_valid:
                zonas_poly[zid] = p

    pares = []
    zids = sorted(zonas_poly.keys())
    for i, z1 in enumerate(zids):
        for z2 in zids[i + 1:]:
            p1, p2 = zonas_poly[z1], zonas_poly[z2]
            if p1.intersects(p2):
                inter = p1.intersection(p2).area
                min_area = min(p1.area, p2.area)
                if min_area > 0:
                    overlap_pct = inter / min_area * 100
                    if overlap_pct > 3:
                        pares.append((z1, z2, overlap_pct))

    pares.sort(key=lambda x: -x[2])
    if pares:
        print(f"  {len(pares)} pares con solapamiento >3% (sobre polígono REAL):\n")
        for z1, z2, ov in pares:
            icon = "✗" if ov > 50 else ("⚠" if ov > 20 else "ℹ")
            print(f"    {icon} {z1:<28} ↔ {z2:<28} {ov:.0f}%")
    else:
        print("  ✓ Sin solapamiento significativo entre polígonos reales")


def seccion_7_sensores_fuera_poligono(conn):
    print_section(7, "SENSORES ASIGNADOS FUERA DE SU POLÍGONO")

    if not SHAPELY_OK:
        print("  Shapely no disponible")
        return

    sensores = conn.execute("""
        SELECT sz.sensor_id, sz.zona_id, sz.score, sz.veredicto,
               u.latitud, u.longitud, u.nombre, u.tipo_elem, u.distrito
        FROM sensores_zona sz
        JOIN ubicacion_sensores u ON sz.sensor_id = u.id
        WHERE u.latitud IS NOT NULL
    """).fetchall()

    fuera = []
    for sid, zid, score, veredicto, lat, lon, nombre, tipo, dist in sensores:
        cfg = TODAS_ZONAS.get(zid)
        if not cfg:
            continue
        poly_coords = cfg.get("polygon")
        if not poly_coords:
            continue
        holes = cfg.get("polygon_holes")
        poly = build_polygon(poly_coords, holes)
        if poly is None:
            continue

        pt = Point(lon, lat)
        if not poly.contains(pt):
            nearest = poly.exterior.interpolate(poly.exterior.project(pt))
            dist_m = haversine_km(lat, lon, nearest.y, nearest.x) * 1000
            fuera.append((sid, zid, dist_m, score, veredicto, nombre, tipo, dist))

    fuera.sort(key=lambda x: -x[2])
    print(f"  {len(fuera)} sensores asignados FUERA de su polígono:\n")
    if fuera:
        print(f"  {'ID':>6} {'Zona':<24} {'Dist(m)':>8} {'Score':>6} {'Vered':<8} {'Tipo':<5} {'D':>2} Nombre")
        print("  " + "-" * 110)
        for sid, zid, dist_m, sc, ver, nombre, tipo, d in fuera[:50]:
            short_name = (nombre or "")[:55]
            print(f"  {sid:>6} {zid:<24} {dist_m:>7.0f}m {sc:>6.2f} {ver:<8} {tipo or '?':<5} {d or 0:>2} {short_name}")
        if len(fuera) > 50:
            print(f"  ... y {len(fuera) - 50} más")


def seccion_8_keywords_vs_asignacion(conn):
    print_section(8, "KEYWORDS vs ASIGNACIÓN REAL")

    sensores = conn.execute("""
        SELECT id, nombre, latitud, longitud, tipo_elem, distrito
        FROM ubicacion_sensores
        WHERE latitud IS NOT NULL
    """).fetchall()

    print(f"\n  {'Zona':<28} {'KwMatch':>8} {'Asign':>6} {'KwNoAsign':>10} {'AsignNoKw':>10} {'Notas'}")
    print("  " + "-" * 100)

    for zona_id, cfg in TODAS_ZONAS.items():
        kws = cfg.get("keywords", [])
        kw_excl = cfg.get("keywords_excluir", [])
        tipo_filter = cfg.get("tipo_elem_filter")

        kw_matches = set()
        for sid, nombre, lat, lon, tipo, dist in sensores:
            if tipo_filter and (not tipo or tipo.upper() != tipo_filter.upper()):
                continue
            if sensor_matches_keywords(nombre, kws, kw_excl):
                kw_matches.add(sid)

        asignados = set()
        rows = conn.execute(
            "SELECT sensor_id FROM sensores_zona WHERE zona_id = ?", [zona_id]
        ).fetchall()
        asignados = {r[0] for r in rows}

        kw_no_asign = kw_matches - asignados
        asign_no_kw = asignados - kw_matches

        notas = []
        if len(kw_no_asign) > len(kw_matches) * 0.3 and len(kw_no_asign) > 5:
            notas.append(f"⚠ {len(kw_no_asign)} matchean kw pero no asignados")
        if len(asign_no_kw) > len(asignados) * 0.5 and len(asign_no_kw) > 5:
            notas.append(f"⚠ {len(asign_no_kw)} asignados sin kw match")

        notas_str = "; ".join(notas) if notas else "OK"
        print(f"  {zona_id:<28} {len(kw_matches):>8} {len(asignados):>6} "
              f"{len(kw_no_asign):>10} {len(asign_no_kw):>10} {notas_str}")


def seccion_9_representativos(conn):
    print_section(9, "SENSORES REPRESENTATIVOS POR ZONA")

    zonas = conn.execute("SELECT DISTINCT zona_id FROM sensores_zona ORDER BY zona_id").fetchall()

    for (zona_id,) in zonas:
        reprs = conn.execute("""
            SELECT sz.sensor_id, sz.score, u.nombre, u.tipo_elem, u.distrito,
                   u.latitud, u.longitud
            FROM sensores_zona sz
            JOIN ubicacion_sensores u ON sz.sensor_id = u.id
            WHERE sz.zona_id = ? AND sz.es_representativo = TRUE
            ORDER BY sz.score DESC
        """, [zona_id]).fetchall()

        cfg = TODAS_ZONAS.get(zona_id, {})
        bbox = cfg.get("bbox", (40.40, 40.45, -3.72, -3.68))
        centro_lat = (bbox[0] + bbox[1]) / 2
        centro_lon = (bbox[2] + bbox[3]) / 2

        print(f"\n  {zona_id} ({len(reprs)} representativos):")
        for sid, sc, nombre, tipo, dist, lat, lon in reprs:
            d_km = haversine_km(lat, lon, centro_lat, centro_lon) if lat and lon else -1
            flags = ""
            if d_km > 2.5:
                flags += f" [lejos: {d_km:.1f}km]"
            if not nombre or nombre.startswith("PM"):
                flags += " [nombre no descriptivo]"
            print(f"    ★ ID={sid:>5} {tipo or '?':<5} D{dist or 0:>2} "
                  f"score={sc:.2f} {(nombre or 'SIN NOMBRE')[:60]}{flags}")


def seccion_10_umbrales(conn):
    print_section(10, "UMBRALES DE CONGESTIÓN POR ZONA")

    try:
        rows = conn.execute("""
            SELECT zona_id, tipo_elem,
                   p25_ocupacion, p50_ocupacion, p75_ocupacion, p90_ocupacion,
                   muestra_registros
            FROM umbrales_congestion
            ORDER BY zona_id, tipo_elem
        """).fetchall()
    except Exception:
        print("  *** Tabla umbrales_congestion no existe ***")
        return

    print(f"\n  {'Zona':<28} {'Tipo':<6} {'P25':>5} {'P50':>5} {'P75':>5} {'P90':>5} {'Muestra':>12}")
    print("  " + "-" * 80)
    for zid, tipo, p25, p50, p75, p90, muestra in rows:
        flags = ""
        if p90 and p90 > 40:
            flags = " ⚠ P90 alto"
        if p50 and p50 == 0:
            flags = " ⚠ P50=0 (poco tráfico?)"
        print(f"  {zid:<28} {tipo or '?':<6} {p25 or 0:>5.0f} {p50 or 0:>5.0f} "
              f"{p75 or 0:>5.0f} {p90 or 0:>5.0f} {muestra or 0:>12,}{flags}")


def seccion_11_datos_trafico(conn):
    print_section(11, "COBERTURA DE DATOS DE TRÁFICO POR ZONA")

    try:
        rows = conn.execute("""
            SELECT
                sz.zona_id,
                COUNT(DISTINCT sz.sensor_id) as n_sensores,
                COUNT(DISTINCT CASE WHEN t.id IS NOT NULL THEN sz.sensor_id END) as con_datos,
                COUNT(t.id) as registros,
                MIN(t.fecha) as desde,
                MAX(t.fecha) as hasta
            FROM sensores_zona sz
            LEFT JOIN trafico_historico t ON sz.sensor_id = t.id AND t.error = 'N'
            GROUP BY sz.zona_id
            ORDER BY registros DESC
        """).fetchall()
    except Exception as e:
        print(f"  Error: {e}")
        return

    print(f"\n  {'Zona':<28} {'Sens':>5} {'ConDatos':>9} {'Registros':>14} {'Desde':<12} {'Hasta':<12}")
    print("  " + "-" * 90)
    for zid, ns, cd, reg, desde, hasta in rows:
        flags = ""
        if cd < ns * 0.8:
            flags = f" ⚠ {ns - cd} sensores sin datos"
        print(f"  {zid:<28} {ns:>5} {cd:>9} {reg:>14,} {str(desde or '?'):<12} {str(hasta or '?'):<12}{flags}")


def seccion_12_distribucion_geografica(conn):
    print_section(12, "DISTRIBUCIÓN GEOGRÁFICA")

    CENTRO_LAT, CENTRO_LON = 40.4168, -3.7038

    cuadrantes = {"N": 0, "S": 0, "E": 0, "O": 0, "Centro": 0}
    cuad_asig = {"N": 0, "S": 0, "E": 0, "O": 0, "Centro": 0}

    sensores = conn.execute("""
        SELECT u.id, u.latitud, u.longitud,
               CASE WHEN sz.sensor_id IS NOT NULL THEN 1 ELSE 0 END as asignado
        FROM ubicacion_sensores u
        LEFT JOIN sensores_zona sz ON u.id = sz.sensor_id
        WHERE u.latitud IS NOT NULL
    """).fetchall()

    for sid, lat, lon, asig in sensores:
        d = haversine_km(lat, lon, CENTRO_LAT, CENTRO_LON)
        if d < 1.0:
            q = "Centro"
        elif lat > CENTRO_LAT + 0.015:
            q = "N"
        elif lat < CENTRO_LAT - 0.015:
            q = "S"
        elif lon > CENTRO_LON + 0.015:
            q = "E"
        else:
            q = "O"
        cuadrantes[q] += 1
        if asig:
            cuad_asig[q] += 1

    print(f"\n  {'Cuadrante':<12} {'Total':>8} {'Asignados':>10} {'Cobertura':>10}")
    for q in ["N", "S", "E", "O", "Centro"]:
        print(f"  {q:<12} {cuadrantes[q]:>8} {cuad_asig[q]:>10} {pct(cuad_asig[q], cuadrantes[q]):>10}")


def seccion_13_sospechosos(conn):
    print_section(13, "TOP 25 SENSORES MÁS SOSPECHOSOS (score bajo + asignados)")

    rows = conn.execute("""
        SELECT sz.sensor_id, sz.zona_id, sz.score, sz.veredicto,
               u.nombre, u.tipo_elem, u.distrito, u.latitud, u.longitud
        FROM sensores_zona sz
        JOIN ubicacion_sensores u ON sz.sensor_id = u.id
        WHERE sz.score < 0.70
        ORDER BY sz.score ASC, sz.sensor_id
        LIMIT 25
    """).fetchall()

    if not rows:
        print("  ✓ Ningún sensor con score < 0.70")
        return

    for sid, zid, sc, ver, nombre, tipo, dist, lat, lon in rows:
        print(f"  ID={sid:>5} en {zid:<24} score={sc:.2f} [{ver}] "
              f"{tipo or '?'} D{dist or 0} ({lat:.4f},{lon:.4f}) "
              f"{(nombre or '')[:50]}")


def seccion_14_verificacion_cruzada(conn):
    print_section(14, "VERIFICACIÓN CRUZADA: SENSOR ↔ ZONA ↔ POLÍGONO ↔ DISTRITO")
    """
    Para cada zona, verifico:
    - ¿Los sensores asignados están en los distritos esperados?
    - ¿Los sensores asignados están dentro del polígono?
    - ¿Hay sensores dentro del polígono que NO están asignados?
    """

    sensores_all = conn.execute("""
        SELECT id, latitud, longitud, nombre, tipo_elem, distrito
        FROM ubicacion_sensores WHERE latitud IS NOT NULL
    """).fetchall()

    for zona_id, cfg in TODAS_ZONAS.items():
        distritos = cfg.get("distritos", [])
        poly_coords = cfg.get("polygon")
        holes = cfg.get("polygon_holes")
        tipo_filter = cfg.get("tipo_elem_filter")

        asignados = set(r[0] for r in conn.execute(
            "SELECT sensor_id FROM sensores_zona WHERE zona_id = ?", [zona_id]
        ).fetchall())

        problemas = []

        # Verificar distritos de los asignados
        if distritos:
            asig_wrong_dist = conn.execute(f"""
                SELECT sz.sensor_id, u.distrito, u.nombre
                FROM sensores_zona sz
                JOIN ubicacion_sensores u ON sz.sensor_id = u.id
                WHERE sz.zona_id = ? AND u.distrito IS NOT NULL
                  AND u.distrito NOT IN ({','.join(str(d) for d in distritos)})
            """, [zona_id]).fetchall()
            if asig_wrong_dist:
                problemas.append(
                    f"{len(asig_wrong_dist)} sensores en distrito incorrecto "
                    f"(esperados: {distritos})"
                )
                for sid, d, name in asig_wrong_dist[:3]:
                    problemas.append(f"  → ID={sid} D{d} {(name or '')[:40]}")

        # Sensores dentro del polígono que NO están asignados
        if SHAPELY_OK and poly_coords:
            poly = build_polygon(poly_coords, holes)
            if poly:
                dentro_no_asig = []
                for sid, lat, lon, nombre, tipo, dist in sensores_all:
                    if sid in asignados:
                        continue
                    if tipo_filter and (not tipo or tipo.upper() != tipo_filter.upper()):
                        continue
                    pt = Point(lon, lat)
                    if poly.contains(pt):
                        dentro_no_asig.append((sid, dist, nombre, tipo))

                if dentro_no_asig:
                    problemas.append(
                        f"{len(dentro_no_asig)} sensores DENTRO del polígono pero NO asignados"
                    )
                    for sid, d, name, tipo in dentro_no_asig[:3]:
                        problemas.append(f"  → ID={sid} D{d or '?'} {tipo or '?'} {(name or '')[:40]}")

        if problemas:
            print(f"\n  ⚠ {zona_id}:")
            for p in problemas:
                print(f"    {p}")
        else:
            print(f"  ✓ {zona_id}")


def seccion_15_barrios_shapefile(conn):
    print_section(15, "VERIFICACIÓN DE BARRIOS (shapefile)")

    if not GEOPANDAS_OK or not SHAPELY_OK:
        print("  GeoPandas/Shapely no disponible — omitiendo")
        return

    # Intentar cargar barrios
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    gdf = None
    for path in [
        os.path.join(data_dir, "barrios_madrid.geojson"),
        os.path.join(data_dir, "barrios_madrid.shp"),
        os.path.join(data_dir, "Barrios.shp"),
        os.path.join(data_dir, "barrios", "Barrios.shp"),
    ]:
        if os.path.exists(path):
            try:
                gdf = gpd.read_file(path).to_crs(epsg=4326)
                print(f"  Shapefile cargado: {path} ({len(gdf)} polígonos)")
                break
            except Exception as e:
                print(f"  Error cargando {path}: {e}")

    if gdf is None:
        print("  No se encontró shapefile de barrios")
        return

    # Mostrar columnas disponibles
    print(f"  Columnas: {list(gdf.columns)}")

    # Para cada zona, verificar qué barrios contiene
    sensores = conn.execute("""
        SELECT sz.zona_id, u.latitud, u.longitud
        FROM sensores_zona sz
        JOIN ubicacion_sensores u ON sz.sensor_id = u.id
        WHERE u.latitud IS NOT NULL
    """).fetchall()

    # Detectar columna nombre
    col_nombre = None
    for col in ["NOMBRE", "nombre", "BARRIO_MAY", "BARRIO_MT", "DESBDT"]:
        if col in gdf.columns:
            col_nombre = col
            break

    col_distrito = None
    for col in ["CODDIS", "COD_DIS_TX", "cod_dis"]:
        if col in gdf.columns:
            col_distrito = col
            break

    if not col_nombre:
        print("  No se encontró columna de nombre de barrio")
        return

    print(f"  Usando columna barrio='{col_nombre}', distrito='{col_distrito}'\n")

    barrios_por_zona = defaultdict(lambda: Counter())
    for zona_id, lat, lon in sensores:
        pt = Point(lon, lat)
        hit = gdf[gdf.contains(pt)]
        if not hit.empty:
            barrio = str(hit.iloc[0][col_nombre]).strip()
            dist = str(hit.iloc[0][col_distrito]).strip() if col_distrito else "?"
            barrios_por_zona[zona_id][f"D{dist}/{barrio}"] += 1

    for zona_id in sorted(TODAS_ZONAS.keys()):
        esperados = TODAS_ZONAS[zona_id].get("barrios_esperados", [])
        reales = barrios_por_zona.get(zona_id, Counter())
        if not reales:
            continue

        print(f"  {zona_id} (esperados: {esperados}):")
        for barrio, count in reales.most_common(10):
            matched = any(
                e.upper() in barrio.upper() or barrio.upper().split("/")[-1] in e.upper()
                for e in esperados
            ) if esperados else False
            mark = " ✓" if matched else " ← NO en esperados"
            print(f"    {barrio}: {count} sensores{mark}")


def seccion_16_sensor_calles(conn):
    print_section(16, "TABLA sensor_calles")

    try:
        total = conn.execute("SELECT COUNT(*) FROM sensor_calles").fetchone()[0]
        sensores_con = conn.execute("SELECT COUNT(DISTINCT sensor_id) FROM sensor_calles").fetchone()[0]
        landmarks = conn.execute("SELECT COUNT(*) FROM sensor_calles WHERE es_landmark").fetchone()[0]
        print(f"  Entradas totales: {total:,}")
        print(f"  Sensores con calles: {sensores_con}")
        print(f"  Landmarks: {landmarks:,}")
    except Exception:
        print("  *** Tabla sensor_calles no existe ***")


def seccion_17_festivos(conn):
    print_section(17, "TABLA festivos_madrid")

    try:
        total = conn.execute("SELECT COUNT(*) FROM festivos_madrid").fetchone()[0]
        por_anio = conn.execute("""
            SELECT EXTRACT(YEAR FROM fecha) as y, COUNT(*) as n
            FROM festivos_madrid GROUP BY y ORDER BY y
        """).fetchall()
        print(f"  Total festivos: {total}")
        for y, n in por_anio:
            flag = " ✓" if n >= 12 else " ⚠ pocos"
            print(f"    {int(y)}: {n}{flag}")
    except Exception:
        print("  *** Tabla festivos_madrid no existe ***")


def seccion_18_scores_por_zona(conn):
    print_section(18, "DISTRIBUCIÓN DE SCORES POR ZONA")

    rows = conn.execute("""
        SELECT zona_id,
            MIN(score) as min_s,
            PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY score) as p25,
            PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY score) as p50,
            PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY score) as p75,
            MAX(score) as max_s,
            COUNT(*) as n
        FROM sensores_zona
        GROUP BY zona_id
        ORDER BY MIN(score) ASC
    """).fetchall()

    print(f"\n  {'Zona':<28} {'N':>5} {'Min':>6} {'P25':>6} {'P50':>6} {'P75':>6} {'Max':>6}")
    print("  " + "-" * 75)
    for zid, mn, p25, p50, p75, mx, n in rows:
        flag = ""
        if mn < 0.50:
            flag = " ⚠"
        print(f"  {zid:<28} {n:>5} {mn:>6.3f} {p25:>6.3f} {p50:>6.3f} {p75:>6.3f} {mx:>6.3f}{flag}")


def seccion_19_zonas_todo_score_1(conn):
    print_section(19, "ZONAS DONDE TODOS LOS SENSORES TIENEN SCORE=1.00")

    rows = conn.execute("""
        SELECT zona_id, COUNT(*) as n
        FROM sensores_zona
        GROUP BY zona_id
        HAVING MIN(score) = 1.0
        ORDER BY n DESC
    """).fetchall()

    if rows:
        print(f"  {len(rows)} zonas con score=1.00 en TODOS sus sensores:")
        print("  (Puede indicar que solo 1 capa verificó y las demás dieron N/A)\n")
        for zid, n in rows:
            print(f"    {zid:<28} ({n} sensores)")
    else:
        print("  ✓ Ninguna zona con 100% score=1.00 (las capas están funcionando)")


def seccion_20_muestras_verificacion(conn):
    print_section(20, "MUESTRAS DE VERIFICACIÓN DETALLADA (5 por zona)")

    zonas = conn.execute("""
        SELECT DISTINCT zona_id FROM sensores_zona ORDER BY zona_id
    """).fetchall()

    for (zona_id,) in zonas:
        print(f"\n  --- {zona_id} ---")
        muestras = conn.execute("""
            SELECT v.sensor_id, v.score_total, v.veredicto,
                   v.capa_geometrica, v.capa_admin, v.capa_semantica, v.capa_estadistica,
                   u.nombre
            FROM verificacion_sensores v
            JOIN ubicacion_sensores u ON v.sensor_id = u.id
            WHERE v.zona_id = ?
            ORDER BY v.score_total ASC
            LIMIT 5
        """, [zona_id]).fetchall()

        for sid, sc, ver, geo, adm, sem, est, nombre in muestras:
            print(f"  ID={sid:>5} score={sc:.2f} [{ver}] {(nombre or '')[:45]}")
            print(f"    GEO: {(geo or 'NULL')[:70]}")
            print(f"    ADM: {(adm or 'NULL')[:70]}")
            print(f"    SEM: {(sem or 'NULL')[:70]}")
            print(f"    EST: {(est or 'NULL')[:70]}")


# ===========================================================================
#  MAIN
# ===========================================================================

def main():
    print(SEP)
    print("  DIAGNÓSTICO COMPLETO DE ZONAS Y SENSORES DE TRÁFICO DE MADRID")
    print(f"  Fecha: {date.today().isoformat()}")
    print(f"  BD: {DB_PATH}")
    print(f"  Shapely: {'✓' if SHAPELY_OK else '✗'}")
    print(f"  GeoPandas: {'✓' if GEOPANDAS_OK else '✗'}")
    print(f"  Zonas en código: {len(TODAS_ZONAS)} ({len(ZONAS_ACCESO)} acceso + {len(ZONAS_INTERIORES)} interior)")
    print(SEP)

    if not os.path.exists(DB_PATH):
        print(f"\nERROR: No se encuentra la base de datos: {DB_PATH}")
        print("Ejecuta primero load_data.py y luego setup_zones.py")
        sys.exit(1)

    conn = duckdb.connect(DB_PATH, read_only=True)

    try:
        seccion_1_resumen_bd(conn)
        seccion_2_resumen_zonas(conn)
        seccion_3_cobertura(conn)
        seccion_4_verificacion_capas(conn)
        seccion_5_poligonos(conn)
        seccion_6_solapamiento()
        seccion_7_sensores_fuera_poligono(conn)
        seccion_8_keywords_vs_asignacion(conn)
        seccion_9_representativos(conn)
        seccion_10_umbrales(conn)
        seccion_11_datos_trafico(conn)
        seccion_12_distribucion_geografica(conn)
        seccion_13_sospechosos(conn)
        seccion_14_verificacion_cruzada(conn)
        seccion_15_barrios_shapefile(conn)
        seccion_16_sensor_calles(conn)
        seccion_17_festivos(conn)
        seccion_18_scores_por_zona(conn)
        seccion_19_zonas_todo_score_1(conn)
        seccion_20_muestras_verificacion(conn)
    finally:
        conn.close()

    print(f"\n{SEP}")
    print("  FIN DEL DIAGNÓSTICO")
    print(f"  Copia TODA esta salida y compártela para análisis.")
    print(SEP)


if __name__ == "__main__":
    main()
