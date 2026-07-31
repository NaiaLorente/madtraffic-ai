#!/usr/bin/env python3
"""
generar_barrios.py
==================
Carga el shapefile oficial de barrios de Madrid (data/barrios/BARRIOS.shp)
que descarga setup_zones.py y exporta el GeoDataFrame completo a:
  - barrios_madrid.csv
  - barrios_madrid.xlsx
  - barrios_madrid.pdf

Uso:
    python generar_barrios.py
"""

import os
import sys
import pandas as pd

try:
    import geopandas as gpd
except ImportError:
    print("ERROR: pip install geopandas")
    sys.exit(1)

try:
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import (
        SimpleDocTemplate, Table, TableStyle,
        Paragraph, Spacer, HRFlowable, PageBreak
    )
    from reportlab.lib.enums import TA_CENTER
except ImportError:
    print("ERROR: pip install reportlab")
    sys.exit(1)

# ── Rutas ──────────────────────────────────────────────────────────────
HERE     = os.path.dirname(os.path.abspath(__file__))
SHP_PATH = os.path.join(HERE, "data", "barrios", "BARRIOS.shp")
OUT      = HERE

# ── Colores PDF ────────────────────────────────────────────────────────
C_HDR    = colors.HexColor("#1a3a5c")
C_HDR2   = colors.HexColor("#2e6da4")
C_STRIP1 = colors.HexColor("#d6eaf8")
C_STRIP2 = colors.white
C_WHITE  = colors.white


# ── 1. Cargar shapefile ────────────────────────────────────────────────
def cargar_gdf(shp_path: str) -> gpd.GeoDataFrame:
    if not os.path.exists(shp_path):
        print(f"ERROR: No se encuentra el shapefile en:\n  {shp_path}")
        print("\nEjecuta primero setup_zones.py para que lo descargue,")
        print("o descárgalo manualmente desde https://geoportal.madrid.es")
        sys.exit(1)

    print(f"Cargando shapefile: {shp_path}")
    gdf = gpd.read_file(shp_path).to_crs(epsg=4326)
    print(f"  -> {len(gdf)} barrios | CRS: {gdf.crs}")
    print(f"  -> Columnas: {list(gdf.columns)}")
    return gdf


# ── 2. Construir DataFrame enriquecido ─────────────────────────────────
def construir_df(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    df = gdf.drop(columns=gdf.geometry.name).copy()

    # Area en km2 (proyectar a UTM)
    gdf_utm = gdf.to_crs(epsg=32630)
    df["area_km2"] = (gdf_utm.geometry.area / 1e6).round(4)

    # Centroide en WGS84
    centroides = gdf.geometry.centroid
    df["centroide_lat"] = centroides.y.round(6)
    df["centroide_lon"] = centroides.x.round(6)

    # Bbox de cada barrio
    bounds = gdf.geometry.bounds
    df["bbox_min_lat"] = bounds["miny"].round(6)
    df["bbox_max_lat"] = bounds["maxy"].round(6)
    df["bbox_min_lon"] = bounds["minx"].round(6)
    df["bbox_max_lon"] = bounds["maxx"].round(6)

    # Ordenar por codigo de barrio si existe
    for col in ["CODBAR", "codbar", "COD_BAR", "CODBARRIO"]:
        if col in df.columns:
            df = df.sort_values(col).reset_index(drop=True)
            break

    return df


# ── 3. CSV ─────────────────────────────────────────────────────────────
def generar_csv(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  CSV  -> {path}")


# ── 4. Excel ───────────────────────────────────────────────────────────
def generar_excel(df: pd.DataFrame, path: str):
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Barrios", index=True, index_label="idx")
        ws = writer.sheets["Barrios"]

        thin   = Side(style="thin", color="CCCCCC")
        border = Border(left=thin, right=thin, top=thin, bottom=thin)

        for cell in ws[1]:
            cell.fill      = PatternFill("solid", fgColor="1A3A5C")
            cell.font      = Font(bold=True, color="FFFFFF", size=9)
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border    = border
        ws.row_dimensions[1].height = 30

        for row_idx in range(2, len(df) + 2):
            bg = "D6EAF8" if row_idx % 2 == 0 else "FFFFFF"
            fill = PatternFill("solid", fgColor=bg)
            for col_idx in range(1, len(df.columns) + 2):
                c = ws.cell(row=row_idx, column=col_idx)
                c.fill      = fill
                c.font      = Font(size=8)
                c.alignment = Alignment(vertical="center")
                c.border    = border
            ws.row_dimensions[row_idx].height = 15

        for col_idx, col_name in enumerate(["idx"] + list(df.columns), 1):
            max_len = max(len(str(col_name)), 8)
            ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 2, 30)

        ws.freeze_panes = "B2"

    print(f"  Excel -> {path}")


# ── 5. PDF ─────────────────────────────────────────────────────────────
def generar_pdf(df: pd.DataFrame, gdf: gpd.GeoDataFrame, path: str):
    doc = SimpleDocTemplate(
        path,
        pagesize=landscape(A4),
        leftMargin=1.2*cm, rightMargin=1.2*cm,
        topMargin=1.8*cm, bottomMargin=1.8*cm,
    )

    s_title = ParagraphStyle("t", fontSize=16, fontName="Helvetica-Bold",
                              textColor=C_HDR, alignment=TA_CENTER, spaceAfter=4)
    s_sub   = ParagraphStyle("s", fontSize=9, fontName="Helvetica",
                              textColor=colors.HexColor("#666666"), alignment=TA_CENTER, spaceAfter=12)
    s_h2    = ParagraphStyle("h2", fontSize=11, fontName="Helvetica-Bold",
                              textColor=C_HDR2, spaceBefore=10, spaceAfter=4)
    s_sm    = ParagraphStyle("sm",  fontSize=6.5, fontName="Helvetica",      leading=8)
    s_smb   = ParagraphStyle("smb", fontSize=6.5, fontName="Helvetica-Bold", leading=8)

    story = []

    story.append(Paragraph("Barrios de Madrid - GeoDataFrame oficial", s_title))
    story.append(Paragraph(
        f"Fuente: data/barrios/BARRIOS.shp  |  {len(gdf)} barrios  |  CRS: EPSG:4326",
        s_sub
    ))
    story.append(HRFlowable(width="100%", thickness=2, color=C_HDR))
    story.append(Spacer(1, 0.4*cm))

    col_nombre   = next((c for c in ["NOMBRE","nombre","DESBDT","BARRIO","name"] if c in df.columns), None)
    col_distrito = next((c for c in ["CODDIS","coddis","COD_DIS","DISTRITO"] if c in df.columns), None)
    col_codbar   = next((c for c in ["CODBAR","codbar","COD_BAR"] if c in df.columns), None)

    # Tabla principal (columnas del shapefile + coordenadas, sin bbox)
    story.append(Paragraph("Tabla completa del GeoDataFrame", s_h2))

    cols_pdf = []
    for c in [col_codbar, col_distrito, col_nombre]:
        if c and c not in cols_pdf:
            cols_pdf.append(c)
    skip = {"bbox_min_lat","bbox_max_lat","bbox_min_lon","bbox_max_lon"}
    for c in df.columns:
        if c not in cols_pdf and c not in skip:
            cols_pdf.append(c)

    def col_width(c):
        if c in ("centroide_lat","centroide_lon"): return 2.8*cm
        if c == "area_km2": return 2*cm
        if col_nombre and c == col_nombre: return 5.5*cm
        if col_distrito and c == col_distrito: return 1.8*cm
        if col_codbar and c == col_codbar: return 2*cm
        return 2.5*cm

    widths     = [col_width(c) for c in cols_pdf]
    header_row = [Paragraph(f"<b>{c}</b>", s_smb) for c in cols_pdf]
    data       = [header_row]
    for _, row in df[cols_pdf].iterrows():
        data.append([Paragraph(str(v) if pd.notna(v) else "-", s_sm) for v in row])

    tbl = Table(data, colWidths=widths, repeatRows=1)
    ts  = TableStyle([
        ("BACKGROUND",   (0,0), (-1,0), C_HDR),
        ("TEXTCOLOR",    (0,0), (-1,0), C_WHITE),
        ("GRID",         (0,0), (-1,-1), 0.3, colors.HexColor("#BBBBBB")),
        ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
        ("LEFTPADDING",  (0,0), (-1,-1), 3),
        ("RIGHTPADDING", (0,0), (-1,-1), 3),
        ("TOPPADDING",   (0,0), (-1,-1), 2),
        ("BOTTOMPADDING",(0,0), (-1,-1), 2),
    ])
    for i in range(1, len(data)):
        bg = C_STRIP1 if i % 2 == 0 else C_STRIP2
        ts.add("BACKGROUND", (0,i), (-1,i), bg)
    tbl.setStyle(ts)
    story.append(tbl)

    # Tabla bbox + coordenadas
    story.append(PageBreak())
    story.append(Paragraph("Coordenadas y Bounding Box por Barrio", s_h2))

    bbox_cols = [col_codbar, col_nombre, "centroide_lat", "centroide_lon",
                 "bbox_min_lat", "bbox_max_lat", "bbox_min_lon", "bbox_max_lon", "area_km2"]
    bbox_cols = [c for c in bbox_cols if c and c in df.columns]
    bbox_widths = []
    for c in bbox_cols:
        if col_nombre and c == col_nombre: bbox_widths.append(5.5*cm)
        elif c == col_codbar: bbox_widths.append(2*cm)
        else: bbox_widths.append(3*cm)

    bbox_data = [[Paragraph(f"<b>{c}</b>", s_smb) for c in bbox_cols]]
    for _, row in df[bbox_cols].iterrows():
        bbox_data.append([Paragraph(str(v) if pd.notna(v) else "-", s_sm) for v in row])

    bbox_tbl = Table(bbox_data, colWidths=bbox_widths, repeatRows=1)
    ts2 = TableStyle([
        ("BACKGROUND",   (0,0), (-1,0), C_HDR2),
        ("TEXTCOLOR",    (0,0), (-1,0), C_WHITE),
        ("GRID",         (0,0), (-1,-1), 0.3, colors.HexColor("#BBBBBB")),
        ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
        ("LEFTPADDING",  (0,0), (-1,-1), 3),
        ("RIGHTPADDING", (0,0), (-1,-1), 3),
        ("TOPPADDING",   (0,0), (-1,-1), 2),
        ("BOTTOMPADDING",(0,0), (-1,-1), 2),
    ])
    for i in range(1, len(bbox_data)):
        bg = colors.HexColor("#EBF5FB") if i % 2 == 0 else C_WHITE
        ts2.add("BACKGROUND", (0,i), (-1,i), bg)
    bbox_tbl.setStyle(ts2)
    story.append(bbox_tbl)

    doc.build(story)
    print(f"  PDF  -> {path}")


# ── Main ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    gdf = cargar_gdf(SHP_PATH)
    df  = construir_df(gdf)

    print(f"\nColumnas en el GeoDataFrame ({len(df.columns)} total):")
    for c in df.columns:
        sample = df[c].iloc[0]
        print(f"  {c}: {df[c].dtype}  (ej: {sample})")

    print("\nGenerando archivos...")
    generar_csv(df,       os.path.join(OUT, "barrios_madrid.csv"))
    generar_excel(df,     os.path.join(OUT, "barrios_madrid.xlsx"))
    generar_pdf(df, gdf,  os.path.join(OUT, "barrios_madrid.pdf"))
    print("\nListo! Archivos guardados en:", OUT)
