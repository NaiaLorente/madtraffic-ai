#!/usr/bin/env python3
"""
=============================================================================
 CARGA DE DATOS DE TRÁFICO DE MADRID EN DUCKDB
 Descarga el histórico de tráfico y ubicaciones de sensores desde
 datos.madrid.es y los almacena en una base de datos DuckDB.
 Periodo: Noviembre 2018 – Diciembre 2025
=============================================================================
"""

import os
import sys
import io
import csv
import zipfile
import time
import logging
import argparse
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import duckdb
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
DB_PATH = os.path.join(os.path.dirname(__file__), "data", "trafico_madrid.duckdb")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DOWNLOAD_DIR = os.path.join(DATA_DIR, "downloads")

MAX_WORKERS = 4          # Hilos paralelos de descarga
RETRY_ATTEMPTS = 3       # Reintentos por archivo
RETRY_DELAY = 5          # Segundos entre reintentos
CHUNK_SIZE = 1024 * 256  # 256 KB chunks para descarga

# Rango de fechas (incluido)
START_YEAR, START_MONTH = 2018, 11  # Noviembre 2018
END_YEAR, END_MONTH = 2025, 12     # Diciembre 2025

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("loader")


# =====================================================================
#  1) GENERACIÓN DE URLs DE DESCARGA
# =====================================================================

def generate_traffic_urls():
    """
    Genera las URLs de los ZIPs del histórico de tráfico.
    Patrón: https://datos.madrid.es/egob/catalogo/208627-{INDEX}-transporte-ptomedida-historico.zip
    Desde 2016, INDEX = 32 + (year - 2016) * 12 + (month - 1)
    """
    urls = []
    for year in range(START_YEAR, END_YEAR + 1):
        m_start = START_MONTH if year == START_YEAR else 1
        m_end = END_MONTH if year == END_YEAR else 12
        for month in range(m_start, m_end + 1):
            index = 32 + (year - 2016) * 12 + (month - 1)
            url = f"https://datos.madrid.es/egob/catalogo/208627-{index}-transporte-ptomedida-historico.zip"
            urls.append((year, month, url))
    return urls


def scrape_location_csv_urls():
    """
    Scrapea datos.gob.es para obtener todas las URLs CSV de ubicación de sensores.
    Fallback: genera URLs basadas en el patrón conocido.
    """
    log.info("Scrapeando URLs de ubicación de sensores desde datos.gob.es...")
    catalog_url = "https://datos.gob.es/es/catalogo/l01280796-trafico-ubicacion-de-los-puntos-de-medida-del-trafico1"
    csv_urls = []

    try:
        resp = requests.get(catalog_url, timeout=30)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # Buscar todos los enlaces que apuntan a CSV de intensidad-trafico
        for a_tag in soup.find_all("a", href=True):
            href = a_tag["href"]
            if "202468-" in href and href.endswith("-intensidad-trafico.csv"):
                full_url = href if href.startswith("http") else f"https://datos.madrid.es{href}"
                csv_urls.append(full_url)

        # También buscar en los textos de URLs dentro de la página
        for text_node in soup.find_all(string=True):
            txt = str(text_node).strip()
            if "202468-" in txt and "intensidad-trafico.csv" in txt:
                # Extraer URL
                import re
                found = re.findall(r'https?://datos\.madrid\.es/egob/catalogo/202468-\d+-intensidad-trafico\.csv', txt)
                csv_urls.extend(found)

        csv_urls = sorted(set(csv_urls))
        log.info(f"  Encontradas {len(csv_urls)} URLs de ubicación (CSV) por scraping.")

    except Exception as e:
        log.warning(f"  Error en scraping: {e}. Usando URLs conocidas (fallback).")

    if not csv_urls:
        csv_urls = _generate_location_csv_fallback()

    return csv_urls


def _generate_location_csv_fallback():
    """
    Genera URLs de ubicación basadas en patrones conocidos.
    Desde Nov 2018, las CSV usan el patrón 202468-{N}-intensidad-trafico.csv.
    Mapeamos los índices conocidos y extrapolamos.
    """
    log.info("  Generando URLs de ubicación con patrón fallback...")

    # Mapeo conocido: (year, month) -> csv_index
    # Extraído de datos.gob.es
    known_map = {
        (2018, 10): 22, (2018, 11): 25, (2018, 12): 28,
        (2019, 1): 31, (2019, 2): 34, (2019, 3): 37, (2019, 4): 40,
        (2019, 5): 43, (2019, 6): 46, (2019, 7): 49, (2019, 8): 52,
        (2019, 9): 55, (2019, 10): 58, (2019, 11): 61, (2019, 12): 64,
    }

    # Desde 2020, el patrón cambia ligeramente: cada mes ocupa 3 índices (csv, xlsx, zip)
    # pero el orden es CSV primero. Base para 2020.01 se calcula por continuidad.
    # 2020.01: csv=68 (64+4? No, let's compute: Feb2020 csv=71, so Jan2020 csv=68)
    # Patrón desde 2020: csv_index = 68 + (month_offset_from_jan2020) * 3
    # Pero hay irregularidades. Probamos: si el archivo no existe, saltamos.

    urls = []
    base_url = "https://datos.madrid.es/egob/catalogo/202468-{}-intensidad-trafico.csv"

    for (y, m), idx in known_map.items():
        if (y > START_YEAR or (y == START_YEAR and m >= START_MONTH)):
            urls.append(base_url.format(idx))

    # Desde 2020 en adelante, intentamos un rango amplio
    # Sabemos que 2020.02 csv=71, por lo que 2020.01 csv≈68
    # Patrón: cada mes +3 (csv, xlsx, zip por mes)
    # 2020.01=68, 2020.02=71, ..., 2020.12=68+11*3=101
    # 2021.01=104, ...
    # Pero esto puede tener irregularidades, así que generamos un rango amplio
    for idx in range(68, 310):
        urls.append(base_url.format(idx))

    return sorted(set(urls))


# =====================================================================
#  2) DESCARGA DE ARCHIVOS
# =====================================================================

def download_file(url, dest_path, session):
    """Descarga un archivo con reintentos."""
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            resp = session.get(url, stream=True, timeout=60)
            if resp.status_code == 404:
                return False  # No existe, no reintentar
            resp.raise_for_status()

            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            with open(dest_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                    f.write(chunk)
            return True

        except Exception as e:
            if attempt < RETRY_ATTEMPTS:
                log.debug(f"  Reintento {attempt}/{RETRY_ATTEMPTS} para {url}: {e}")
                time.sleep(RETRY_DELAY)
            else:
                log.warning(f"  Fallo descarga {url}: {e}")
                return False


def download_all_traffic(traffic_urls):
    """Descarga todos los ZIPs de tráfico en paralelo."""
    traffic_dir = os.path.join(DOWNLOAD_DIR, "trafico")
    os.makedirs(traffic_dir, exist_ok=True)

    tasks = []
    session = requests.Session()
    session.headers.update({"User-Agent": "MadridTraficoLoader/1.0"})

    total = len(traffic_urls)
    downloaded = 0
    skipped = 0
    failed = 0

    log.info(f"Descargando {total} archivos de histórico de tráfico...")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        future_map = {}
        for year, month, url in traffic_urls:
            filename = f"trafico_{year}_{month:02d}.zip"
            dest = os.path.join(traffic_dir, filename)

            if os.path.exists(dest) and os.path.getsize(dest) > 1000:
                skipped += 1
                continue

            future = pool.submit(download_file, url, dest, session)
            future_map[future] = (year, month, filename)

        for future in as_completed(future_map):
            year, month, filename = future_map[future]
            success = future.result()
            if success:
                downloaded += 1
                log.info(f"  ✓ {filename} ({downloaded + skipped}/{total})")
            else:
                failed += 1
                log.warning(f"  ✗ {filename} falló")

    log.info(f"Tráfico: {downloaded} descargados, {skipped} ya existían, {failed} fallidos")
    return traffic_dir


def download_location_csvs(csv_urls):
    """Descarga los CSV de ubicación de sensores."""
    location_dir = os.path.join(DOWNLOAD_DIR, "ubicaciones")
    os.makedirs(location_dir, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "MadridTraficoLoader/1.0"})

    downloaded = 0
    failed = 0
    skipped = 0
    total = len(csv_urls)

    log.info(f"Descargando hasta {total} archivos de ubicación de sensores...")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        future_map = {}
        for url in csv_urls:
            # Extraer el índice del nombre
            fname = url.split("/")[-1]
            dest = os.path.join(location_dir, fname)

            if os.path.exists(dest) and os.path.getsize(dest) > 100:
                skipped += 1
                continue

            future = pool.submit(download_file, url, dest, session)
            future_map[future] = fname

        for future in as_completed(future_map):
            fname = future_map[future]
            success = future.result()
            if success:
                downloaded += 1
                if downloaded % 10 == 0:
                    log.info(f"  Ubicaciones: {downloaded} descargados...")
            else:
                failed += 1

    log.info(f"Ubicaciones: {downloaded} descargados, {skipped} ya existían, {failed} no encontrados/fallidos")
    return location_dir


# =====================================================================
#  3) CARGA EN DUCKDB
# =====================================================================

def init_duckdb(db_path):
    """Inicializa la base de datos DuckDB con el esquema."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = duckdb.connect(db_path)

    # Configuración para manejar datasets grandes
    conn.execute("SET preserve_insertion_order=false")
    conn.execute("SET threads=4")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS trafico_historico (
            id              INTEGER,
            fecha           VARCHAR,
            tipo_elem       VARCHAR,
            intensidad      INTEGER,
            ocupacion       INTEGER,
            carga           INTEGER,
            vmed            INTEGER,
            error           VARCHAR,
            periodo_integracion INTEGER,
            archivo_origen  VARCHAR
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS ubicacion_sensores (
            tipo_elem   VARCHAR,
            distrito    INTEGER,
            id          INTEGER,
            cod_cent    VARCHAR,
            nombre      VARCHAR,
            utm_x       DOUBLE,
            utm_y       DOUBLE,
            longitud    DOUBLE,
            latitud     DOUBLE
        )
    """)

    # Vista con JOIN (no materializada, DuckDB la resuelve al vuelo)
    conn.execute("DROP TABLE IF EXISTS trafico_completo")  # limpiar si existía tabla física anterior
    conn.execute("DROP VIEW IF EXISTS trafico_completo")
    conn.execute("""
        CREATE VIEW trafico_completo AS
        SELECT
            t.id,
            t.fecha,
            t.tipo_elem,
            t.intensidad,
            t.ocupacion,
            t.carga,
            t.vmed,
            t.error,
            t.periodo_integracion,
            u.distrito,
            u.cod_cent,
            u.nombre,
            u.utm_x,
            u.utm_y,
            u.longitud,
            u.latitud
        FROM trafico_historico t
        LEFT JOIN ubicacion_sensores u ON t.id = u.id
    """)

    return conn


def load_traffic_zips(conn, traffic_dir):
    """
    Carga los archivos ZIP de tráfico directamente en DuckDB.
    Cada ZIP contiene un CSV con separador ';'.
    """
    zip_files = sorted([f for f in os.listdir(traffic_dir) if f.endswith(".zip")])
    total = len(zip_files)

    if total == 0:
        log.warning("No se encontraron ZIPs de tráfico para cargar.")
        return

    # Verificar si ya hay datos cargados
    existing = conn.execute("SELECT COUNT(*) FROM trafico_historico").fetchone()[0]
    if existing > 0:
        log.info(f"Ya hay {existing:,} registros en trafico_historico. Limpiando para recarga...")
        conn.execute("DELETE FROM trafico_historico")

    log.info(f"Cargando {total} archivos ZIP de tráfico en DuckDB...")

    loaded = 0
    total_rows = 0

    for i, zf_name in enumerate(zip_files, 1):
        zf_path = os.path.join(traffic_dir, zf_name)
        try:
            with zipfile.ZipFile(zf_path, "r") as zf:
                # Buscar el CSV dentro del ZIP
                csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
                if not csv_names:
                    log.warning(f"  {zf_name}: no contiene CSV, saltando.")
                    continue

                csv_name = csv_names[0]

                # Extraer temporalmente para carga rápida con DuckDB
                tmp_csv = os.path.join(traffic_dir, "_tmp_traffic.csv")
                with zf.open(csv_name) as src, open(tmp_csv, "wb") as dst:
                    dst.write(src.read())

                # Detectar si tiene cabecera con comillas o sin ellas
                with open(tmp_csv, "r", encoding="utf-8", errors="replace") as f:
                    first_line = f.readline().strip()

                # Cargar con DuckDB read_csv
                try:
                    count_before = conn.execute("SELECT COUNT(*) FROM trafico_historico").fetchone()[0]

                    conn.execute(f"""
                        INSERT INTO trafico_historico
                        SELECT
                            TRY_CAST(id AS INTEGER),
                            fecha,
                            tipo_elem,
                            COALESCE(TRY_CAST(intensidad AS INTEGER), 0),
                            COALESCE(TRY_CAST(ocupacion AS INTEGER), 0),
                            COALESCE(TRY_CAST(carga AS INTEGER), 0),
                            COALESCE(TRY_CAST(vmed AS INTEGER), 0),
                            error,
                            COALESCE(TRY_CAST(periodo_integracion AS INTEGER), 0),
                            '{zf_name}'
                        FROM read_csv(
                            '{tmp_csv}',
                            sep=';',
                            header=true,
                            ignore_errors=true,
                            null_padding=true,
                            all_varchar=true
                        )
                    """)

                    count_after = conn.execute("SELECT COUNT(*) FROM trafico_historico").fetchone()[0]
                    rows_added = count_after - count_before
                    total_rows += rows_added
                    loaded += 1

                    if i % 5 == 0 or i == total:
                        log.info(f"  [{i}/{total}] {zf_name}: +{rows_added:,} filas (total: {total_rows:,})")

                except Exception as e:
                    log.warning(f"  Error cargando {zf_name}: {e}")

                finally:
                    if os.path.exists(tmp_csv):
                        os.remove(tmp_csv)

        except zipfile.BadZipFile:
            log.warning(f"  {zf_name}: archivo ZIP corrupto, saltando.")
        except Exception as e:
            log.warning(f"  {zf_name}: error inesperado: {e}")

    log.info(f"Tráfico cargado: {loaded}/{total} archivos, {total_rows:,} filas totales.")

    # Limpieza de NULLs residuales (<NA>)
    log.info("Limpiando valores NULL en columnas numéricas...")
    for col in ["intensidad", "ocupacion", "carga", "vmed"]:
        nulls = conn.execute(f"SELECT COUNT(*) FROM trafico_historico WHERE {col} IS NULL").fetchone()[0]
        if nulls > 0:
            conn.execute(f"UPDATE trafico_historico SET {col} = 0 WHERE {col} IS NULL")
            log.info(f"  {col}: {nulls:,} NULLs → 0")


def load_location_csvs(conn, location_dir):
    """
    Carga los CSV de ubicación de sensores en DuckDB.
    Usa DISTINCT por id para evitar duplicados.
    """
    csv_files = sorted([f for f in os.listdir(location_dir) if f.endswith(".csv")])
    total = len(csv_files)

    if total == 0:
        log.warning("No se encontraron CSVs de ubicación para cargar.")
        return

    # Tabla temporal para acumular todos los datos
    conn.execute("CREATE TEMPORARY TABLE IF NOT EXISTS ubicacion_tmp AS SELECT * FROM ubicacion_sensores LIMIT 0")

    log.info(f"Cargando {total} archivos CSV de ubicación en DuckDB...")
    loaded = 0

    for i, csv_name in enumerate(csv_files, 1):
        csv_path = os.path.join(location_dir, csv_name)
        try:
            # Intentar detectar el separador
            with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
                first_line = f.readline().strip().lower()

            sep = ";" if ";" in first_line else ","

            conn.execute(f"""
                INSERT INTO ubicacion_tmp
                SELECT
                    tipo_elem,
                    TRY_CAST(distrito AS INTEGER),
                    TRY_CAST(id AS INTEGER),
                    TRY_CAST(cod_cent AS VARCHAR),
                    nombre,
                    TRY_CAST(utm_x AS DOUBLE),
                    TRY_CAST(utm_y AS DOUBLE),
                    TRY_CAST(longitud AS DOUBLE),
                    TRY_CAST(latitud AS DOUBLE)
                FROM read_csv(
                    '{csv_path}',
                    sep='{sep}',
                    header=true,
                    ignore_errors=true,
                    columns={{
                        'tipo_elem': 'VARCHAR',
                        'distrito': 'VARCHAR',
                        'id': 'VARCHAR',
                        'cod_cent': 'VARCHAR',
                        'nombre': 'VARCHAR',
                        'utm_x': 'VARCHAR',
                        'utm_y': 'VARCHAR',
                        'longitud': 'VARCHAR',
                        'latitud': 'VARCHAR'
                    }}
                )
            """)
            loaded += 1

        except Exception as e:
            log.debug(f"  Error cargando {csv_name}: {e}")

    # Deduplicar: quedarnos con un registro por sensor (el más reciente / último cargado)
    conn.execute("DELETE FROM ubicacion_sensores")
    conn.execute("""
        INSERT INTO ubicacion_sensores
        SELECT DISTINCT ON (id)
            tipo_elem, distrito, id, cod_cent, nombre,
            utm_x, utm_y, longitud, latitud
        FROM ubicacion_tmp
        WHERE id IS NOT NULL
        ORDER BY id
    """)

    sensor_count = conn.execute("SELECT COUNT(*) FROM ubicacion_sensores").fetchone()[0]
    log.info(f"Ubicaciones cargadas: {loaded}/{total} archivos, {sensor_count:,} sensores únicos.")

    conn.execute("DROP TABLE IF EXISTS ubicacion_tmp")


def create_joined_table(conn):
    """
    Verifica que la vista trafico_completo funciona correctamente.
    La vista ya fue creada en init_duckdb como VIEW (no materializada).
    DuckDB resuelve el JOIN al vuelo en cada consulta — es rapidísimo.
    """
    log.info("Verificando vista trafico_completo (JOIN por id)...")

    # Verificar que la vista funciona con una consulta ligera
    sample = conn.execute("SELECT COUNT(*) FROM trafico_historico").fetchone()[0]
    sensores = conn.execute("SELECT COUNT(*) FROM ubicacion_sensores").fetchone()[0]

    # Contar cuántos sensores del histórico tienen match en ubicaciones
    matched = conn.execute("""
        SELECT COUNT(DISTINCT t.id)
        FROM trafico_historico t
        INNER JOIN ubicacion_sensores u ON t.id = u.id
    """).fetchone()[0]
    total_sensors_traffic = conn.execute("SELECT COUNT(DISTINCT id) FROM trafico_historico").fetchone()[0]

    log.info(f"  Registros de tráfico:       {sample:,}")
    log.info(f"  Sensores en ubicaciones:     {sensores:,}")
    log.info(f"  Sensores en tráfico:         {total_sensors_traffic:,}")
    log.info(f"  Sensores con ubicación:      {matched:,} ({matched*100//max(total_sensors_traffic,1)}%)")
    log.info(f"  Vista trafico_completo lista (JOIN se ejecuta al vuelo)")
    log.info("¡Base de datos lista!")


def show_summary(conn):
    """Muestra un resumen de los datos cargados (consultas ligeras)."""
    print("\n" + "=" * 60)
    print("  RESUMEN DE LA BASE DE DATOS")
    print("=" * 60)

    # COUNT(*) es barato en DuckDB (metadata scan)
    total_trafico = conn.execute("SELECT COUNT(*) FROM trafico_historico").fetchone()[0]
    total_completo = conn.execute("SELECT COUNT(*) FROM trafico_completo").fetchone()[0]

    # Sensores únicos: consultar la tabla pequeña de ubicaciones (5K filas)
    ubicaciones = conn.execute("SELECT COUNT(*) FROM ubicacion_sensores").fetchone()[0]

    # Sensores distintos en tráfico: usamos la tabla pequeña de ubicaciones como proxy
    # (evitamos COUNT(DISTINCT id) sobre 1.000M de filas que causa OOM)
    sensores_con_match = conn.execute("""
        SELECT COUNT(*) FROM ubicacion_sensores u
        WHERE EXISTS (SELECT 1 FROM trafico_historico t WHERE t.id = u.id LIMIT 1)
    """).fetchone()[0]

    print(f"  Registros en trafico_historico:  {total_trafico:>15,}")
    print(f"  Registros en trafico_completo:   {total_completo:>15,}")
    print(f"  Sensores en ubicacion_sensores:  {ubicaciones:>15,}")
    print(f"  Sensores con tráfico+ubicación:  {sensores_con_match:>15,}")

    try:
        # MIN/MAX son eficientes con columnas ordenadas
        min_fecha = conn.execute("SELECT MIN(fecha) FROM trafico_historico WHERE fecha IS NOT NULL").fetchone()[0]
        max_fecha = conn.execute("SELECT MAX(fecha) FROM trafico_historico WHERE fecha IS NOT NULL").fetchone()[0]
        print(f"  Rango de fechas:                 {min_fecha} → {max_fecha}")
    except Exception:
        pass

    try:
        distritos = conn.execute("SELECT COUNT(DISTINCT distrito) FROM ubicacion_sensores WHERE distrito IS NOT NULL").fetchone()[0]
        print(f"  Distritos con datos:             {distritos}")
    except Exception:
        pass

    # Tamaño del archivo DuckDB
    if os.path.exists(DB_PATH):
        size_gb = os.path.getsize(DB_PATH) / (1024 ** 3)
        print(f"\n  Tamaño de la base de datos:      {size_gb:.2f} GB")

    print("=" * 60)
    print(f"  Base de datos: {DB_PATH}")
    print(f"  Ejecuta 'python server.py' para visualizar los datos.")
    print("=" * 60 + "\n")


# =====================================================================
#  MAIN
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Carga datos de tráfico de Madrid en DuckDB")
    parser.add_argument("--skip-download", action="store_true",
                        help="Omitir descarga, solo cargar archivos existentes")
    parser.add_argument("--skip-traffic", action="store_true",
                        help="Omitir descarga/carga de histórico de tráfico")
    parser.add_argument("--skip-locations", action="store_true",
                        help="Omitir descarga/carga de ubicaciones")
    parser.add_argument("--db", default=DB_PATH,
                        help=f"Ruta de la base de datos DuckDB (default: {DB_PATH})")
    parser.add_argument("--fix-nulls", action="store_true",
                        help="Solo limpiar valores NULL/<NA> en columnas numéricas")
    args = parser.parse_args()

    db_path = args.db

    if args.fix_nulls:
        log.info("=" * 60)
        log.info("  LIMPIEZA DE VALORES NULL / <NA>")
        log.info("=" * 60)
        conn = duckdb.connect(db_path)
        for col in ["intensidad", "ocupacion", "carga", "vmed"]:
            nulls = conn.execute(f"SELECT COUNT(*) FROM trafico_historico WHERE {col} IS NULL").fetchone()[0]
            if nulls > 0:
                conn.execute(f"UPDATE trafico_historico SET {col} = 0 WHERE {col} IS NULL")
                log.info(f"  {col}: {nulls:,} NULLs → 0")
            else:
                log.info(f"  {col}: sin NULLs ✓")
        conn.close()
        log.info("Limpieza completada.")
        return

    start_time = time.time()

    log.info("=" * 60)
    log.info("  CARGA DE DATOS DE TRÁFICO DE MADRID")
    log.info(f"  Periodo: {START_MONTH:02d}/{START_YEAR} - {END_MONTH:02d}/{END_YEAR}")
    log.info(f"  Base de datos: {db_path}")
    log.info("=" * 60)

    # --- Paso 1: Generar URLs ---
    traffic_urls = generate_traffic_urls()
    log.info(f"URLs de tráfico generadas: {len(traffic_urls)}")

    # --- Paso 2: Descargar archivos ---
    traffic_dir = os.path.join(DOWNLOAD_DIR, "trafico")
    location_dir = os.path.join(DOWNLOAD_DIR, "ubicaciones")

    if not args.skip_download:
        if not args.skip_traffic:
            traffic_dir = download_all_traffic(traffic_urls)

        if not args.skip_locations:
            location_csv_urls = scrape_location_csv_urls()
            location_dir = download_location_csvs(location_csv_urls)
    else:
        log.info("Descarga omitida (--skip-download)")

    # --- Paso 3: Cargar en DuckDB ---
    log.info(f"\nConectando a DuckDB: {db_path}")
    conn = init_duckdb(db_path)

    if not args.skip_traffic:
        load_traffic_zips(conn, traffic_dir)

    if not args.skip_locations:
        load_location_csvs(conn, location_dir)

    # --- Paso 4: Crear tabla con JOIN ---
    create_joined_table(conn)

    # --- Paso 5: Resumen ---
    show_summary(conn)

    elapsed = time.time() - start_time
    log.info(f"Proceso completado en {elapsed / 60:.1f} minutos.")

    conn.close()


if __name__ == "__main__":
    main()
