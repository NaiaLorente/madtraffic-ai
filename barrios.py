import geopandas as gpd, os
from shapely.geometry import Point
import duckdb

gdf = None
for root, dirs, files in os.walk(os.path.join('data','barrios')):
    for f in files:
        if f.endswith('.shp'):
            gdf = gpd.read_file(os.path.join(root, f)).to_crs(epsg=4326)
            break

conn = duckdb.connect(os.path.join('data','trafico_madrid.duckdb'), read_only=True)

# Sensores de gran_via (zona bien definida, D1)
sensores = conn.execute("""
    SELECT sz.sensor_id, u.latitud, u.longitud, u.nombre, u.distrito
    FROM sensores_zona sz JOIN ubicacion_sensores u ON sz.sensor_id = u.id
    WHERE sz.zona_id = 'gran_via' LIMIT 5
""").fetchall()

print("=== GRAN VIA sensores vs barrios shapefile ===")
for sid, lat, lon, nombre, dist in sensores:
    punto = Point(lon, lat)
    hit = gdf[gdf.contains(punto)]
    if not hit.empty:
        barrio = hit.iloc[0]['NOMBRE']
        coddis = hit.iloc[0]['CODDIS']
        print(f"  ID={sid} D{dist} barrio='{barrio}' CODDIS='{coddis}' | {nombre[:60]}")
    else:
        print(f"  ID={sid} D{dist} SIN BARRIO | {nombre[:60]}")

# Lo mismo para cibeles (que SÍ pasa)
sensores2 = conn.execute("""
    SELECT sz.sensor_id, u.latitud, u.longitud, u.nombre, u.distrito
    FROM sensores_zona sz JOIN ubicacion_sensores u ON sz.sensor_id = u.id
    WHERE sz.zona_id = 'cibeles' LIMIT 5
""").fetchall()

print("\n=== CIBELES sensores vs barrios shapefile ===")
for sid, lat, lon, nombre, dist in sensores2:
    punto = Point(lon, lat)
    hit = gdf[gdf.contains(punto)]
    if not hit.empty:
        barrio = hit.iloc[0]['NOMBRE']
        coddis = hit.iloc[0]['CODDIS']
        print(f"  ID={sid} D{dist} barrio='{barrio}' CODDIS='{coddis}' | {nombre[:60]}")

# También checar un sensor que FALLA en admin
print("\n=== VERIFICACION directa ===")
print(f"Columnas shapefile: {list(gdf.columns)}")
print(f"CODDIS values type: {type(gdf.iloc[0]['CODDIS'])}")
print(f"CODDIS sample: {gdf['CODDIS'].unique()[:10]}")

conn.close()