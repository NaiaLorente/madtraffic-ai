#!/usr/bin/env python3
"""
Diagnóstico v2: Verifica zonas con keywords/bboxes corregidos.
Ejecutar:  python diagnostico_zonas.py
"""

import os
import duckdb
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

DB_PATH = os.environ.get(
    "DB_PATH",
    os.path.join(os.path.dirname(__file__), "data", "trafico_madrid.duckdb"),
)

ZONAS = {
    "norte_a1": {
        "keywords": ["A-1", "A1 ", "BURGOS", "CTRA. BURGOS", "CARRETERA DE BURGOS",
                      "CRA.BURGOS", "CTRA.BURGOS", "CTRA BURGOS"],
        "bbox": (40.46, 40.58, -3.72, -3.62),
    },
    "noreste_a2 [CORREGIDO]": {
        "keywords": ["A-2", "A2 ", "HENARES", "CTRA. BARCELONA",
                      "CRA.BARCELONA", "CTRA BARCELONA", "CTRA.BARCELONA"],
        "bbox": (40.42, 40.50, -3.65, -3.56),
    },
    "noroeste_a6 [CORREGIDO]": {
        "keywords": ["A-6", "A6 ", "CORUÑA", "LA CORUÑA", "CTRA. CORUÑA",
                      "CRA.CORUÑA", "CTRA CORUÑA", "CTRA.CORUÑA", "PUERTA DE HIERRO"],
        "bbox": (40.43, 40.48, -3.76, -3.72),
    },
    "sur_a4 [CORREGIDO]": {
        "keywords": ["A-4", "A4 ", "ANDALUCIA", "ANDALUCÍA", "CTRA. ANDALUCIA",
                      "CRA.ANDALUCIA", "CTRA ANDALUCIA", "CTRA.ANDALUCÍA"],
        "bbox": (40.30, 40.41, -3.71, -3.62),
    },
    "sur_a42 [CORREGIDO]": {
        "keywords": ["A-42", "A42", "CTRA. TOLEDO", "CRA.TOLEDO",
                      "CTRA TOLEDO", "CTRA.TOLEDO", "C.TOLEDO"],
        "bbox": (40.33, 40.40, -3.75, -3.70),
    },
    "oeste_a5 [CORREGIDO]": {
        "keywords": ["A-5", "A5 ", "EXTREMADURA", "CTRA. EXTREMADURA",
                      "CRA.EXTREMADURA", "CTRA EXTREMADURA", "CTRA.EXTREMADURA"],
        "bbox": (40.38, 40.44, -3.82, -3.72),
    },
    "este_a3 [CORREGIDO]": {
        "keywords": ["A-3", "A3 ", "CTRA. VALENCIA",
                      "CRA.VALENCIA", "CTRA VALENCIA", "CTRA.VALENCIA"],
        "bbox": (40.37, 40.42, -3.66, -3.60),
    },
    "lavapies [CORREGIDO]": {
        "keywords": ["EMBAJADORES", "LAVAPIES", "LAVAPIÉS", "TIRSO DE MOLINA"],
        "bbox": (40.395, 40.413, -3.710, -3.690),
    },
    "cibeles [CORREGIDO]": {
        "keywords": ["CIBELES", "RECOLETOS"],
        "keywords_excluir": ["RETIRO", "SALAMANCA", "VELAZQUEZ", "SERRANO", "GOYA"],
        "bbox": (40.415, 40.426, -3.696, -3.688),
    },
}


def main():
    conn = duckdb.connect(DB_PATH, read_only=True)
    sensores = conn.execute("""
        SELECT id, tipo_elem, distrito, nombre, latitud, longitud
        FROM ubicacion_sensores
        WHERE latitud IS NOT NULL AND longitud IS NOT NULL
    """).fetchall()

    print(f"Total sensores con coordenadas: {len(sensores)}\n")

    for zona_id, config in ZONAS.items():
        keywords = config["keywords"]
        keywords_excluir = config.get("keywords_excluir", [])
        bbox = config["bbox"]

        matches = []
        for sid, tipo, distrito, nombre, lat, lon in sensores:
            if not nombre:
                continue
            nombre_upper = nombre.upper()
            if keywords_excluir and any(kw.upper() in nombre_upper for kw in keywords_excluir):
                continue
            if any(kw.upper() in nombre_upper for kw in keywords):
                in_bbox = (bbox[0] <= lat <= bbox[1] and bbox[2] <= lon <= bbox[3])
                matches.append((sid, tipo, distrito, nombre, lat, lon, in_bbox))

        in_bbox_count = sum(1 for m in matches if m[6])
        out_bbox_count = len(matches) - in_bbox_count

        print(f"{'='*90}")
        print(f"  {zona_id}: {len(matches)} sensores, {in_bbox_count} EN bbox, {out_bbox_count} FUERA")

        if out_bbox_count > 0 and out_bbox_count <= 5:
            print(f"  Sensores fuera:")
            for sid, tipo, distrito, nombre, lat, lon, in_bbox in matches:
                if not in_bbox:
                    print(f"    ID={sid:>5} D{distrito or '?':>2} ({lat:.4f}, {lon:.4f}) {nombre[:65]}")
        elif out_bbox_count > 5:
            print(f"  Primeros 5 sensores fuera (de {out_bbox_count}):")
            n = 0
            for sid, tipo, distrito, nombre, lat, lon, in_bbox in matches:
                if not in_bbox:
                    print(f"    ID={sid:>5} D{distrito or '?':>2} ({lat:.4f}, {lon:.4f}) {nombre[:65]}")
                    n += 1
                    if n >= 5:
                        break

    print(f"\n{'='*90}")
    conn.close()


if __name__ == "__main__":
    main()
