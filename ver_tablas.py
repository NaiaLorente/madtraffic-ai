import duckdb
import pandas as pd
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet

DB_PATH = "data/trafico_madrid.duckdb"
OUTPUT_PDF = "reporte_trafico_madrid.pdf"

con = duckdb.connect(DB_PATH)

tables = con.execute("SHOW TABLES").fetchall()
table_names = [t[0] for t in tables]

styles = getSampleStyleSheet()

doc = SimpleDocTemplate(
    OUTPUT_PDF,
    pagesize=landscape(A4)
)

elements = []

elements.append(Paragraph("Reporte Trafico Madrid", styles['Title']))
elements.append(Spacer(1, 20))

MAX_ROWS = 100
ROWS_PER_BLOCK = 25

for table_name in table_names:
    elements.append(Paragraph(f"Tabla: {table_name}", styles['Heading2']))
    elements.append(Spacer(1, 10))

    # 🔥 CASO ESPECIAL: sensor_calles (LIMITADO)
    if table_name == "sensor_calles":
        df = con.execute(f"SELECT * FROM {table_name} LIMIT 200").fetchdf()

        if df.empty:
            elements.append(Paragraph("Tabla vacía", styles['Normal']))
        else:
            columns = df.columns.tolist()

            for i in range(0, len(df), ROWS_PER_BLOCK):
                chunk = df.iloc[i:i+ROWS_PER_BLOCK]
                data = [columns] + chunk.values.tolist()

                table = Table(data, repeatRows=1)

                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('FONTSIZE', (0, 0), (-1, -1), 6),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('GRID', (0, 0), (-1, -1), 0.25, colors.black),
                ]))

                elements.append(table)
                elements.append(Spacer(1, 15))

    else:
        # 🔒 Otras tablas limitadas
        df = con.execute(f"SELECT * FROM {table_name} LIMIT {MAX_ROWS}").fetchdf()

        if df.empty:
            elements.append(Paragraph("Tabla vacía", styles['Normal']))
        else:
            columns = df.columns.tolist()

            for i in range(0, len(df), ROWS_PER_BLOCK):
                chunk = df.iloc[i:i+ROWS_PER_BLOCK]
                data = [columns] + chunk.values.tolist()

                table = Table(data, repeatRows=1)

                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('FONTSIZE', (0, 0), (-1, -1), 6),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('GRID', (0, 0), (-1, -1), 0.25, colors.black),
                ]))

                elements.append(table)
                elements.append(Spacer(1, 15))

    elements.append(PageBreak())

con.close()

doc.build(elements)

print(f"PDF generado: {OUTPUT_PDF}")