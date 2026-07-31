#!/usr/bin/env python3
import os
import logging
import uuid
import signal
from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional
import uvicorn
import requests
from datetime import datetime

from agent import (
    AgenteTrafico,
    OPENROUTER_API_KEY,
    set_request_llm_override,
    reset_request_llm_override,
    has_usable_llm_key,
)

# ---------------------------------------------------------------------------
# Route helpers (Nominatim geocoding + OSRM routing — both free, no API key)
# ---------------------------------------------------------------------------

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OSRM_URL = "https://router.project-osrm.org/route/v1/driving"


def _decode_polyline(encoded: str) -> list:
    result = []
    index = lat = lng = 0
    while index < len(encoded):
        for attr in range(2):
            shift = res = 0
            while True:
                b = ord(encoded[index]) - 63
                index += 1
                res |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            val = ~(res >> 1) if (res & 1) else (res >> 1)
            if attr == 0:
                lat += val
            else:
                lng += val
        result.append([lat / 1e5, lng / 1e5])
    return result

def _geocode(place: str) -> tuple | None:
    try:
        resp = requests.get(NOMINATIM_URL, params={
            "q": place, "format": "json", "limit": 1,
        }, headers={"User-Agent": "TraficoMadridTFG/1.0"}, timeout=10)
        data = resp.json()
        if data:
            return float(data[0]["lat"]), float(data[0]["lon"])
    except Exception as e:
        log.warning(f"Geocoding error for '{place}': {e}")
    return None


def fetch_route(origin_name: str, dest_name: str) -> dict | None:
    origin = _geocode(origin_name)
    dest = _geocode(dest_name)
    if not origin or not dest:
        log.warning(f"Could not geocode: origin={origin_name}→{origin}, dest={dest_name}→{dest}")
        return None
    try:
        coords_str = f"{origin[1]},{origin[0]};{dest[1]},{dest[0]}"
        resp = requests.get(
            f"{OSRM_URL}/{coords_str}",
            params={"overview": "full", "geometries": "polyline"},
            headers={"User-Agent": "TraficoMadridTFG/1.0"},
            timeout=15,
        )
        data = resp.json()
        if data.get("code") != "Ok" or not data.get("routes"):
            return None
        route = data["routes"][0]
        decoded = _decode_polyline(route["geometry"])
        duration_min = round(route["duration"] / 60, 1)
        distance_km = round(route["distance"] / 1000, 1)
        return {
            "coords": [[lat, lon] for lat, lon in decoded],
            "origin": list(origin),
            "destination": list(dest),
            "origin_name": origin_name,
            "dest_name": dest_name,
            "duration_min": duration_min,
            "distance_km": distance_km,
        }
    except Exception as e:
        log.warning(f"OSRM route error: {e}")
        return None

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("app")

agente: AgenteTrafico = None

MAX_HISTORIAL_TURNOS = 20  
MAX_SESIONES = 500  
sesiones: dict = {}       # {session_id: [messages]}
sesiones_meta: dict = {}  # {session_id: {title, timestamp, count, last_active}}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agente
    log.info("Initializing traffic agent...")
    agente = AgenteTrafico()
    log.info("Agent ready. Server started.")
    yield
    log.info("Closing agent...")
    agente.cerrar()


app = FastAPI(
    title="Tráfico Madrid — Sistema de Consulta Inteligente",
    description="TFG: Sistema de consulta de tráfico de Madrid basado en datos históricos y LLM",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory="static"), name="static")


# =====================================================================
#  MODELS
# =====================================================================

class ConsultaRequest(BaseModel):
    pregunta: str
    session_id: Optional[str] = None
    modo: str = "basico"


class ConsultaResponse(BaseModel):
    respuesta: str
    entidades: dict = {}
    sql: str = ""
    datos: list = []
    sensores_usados: list = []
    coordenadas: list = []
    zona_acceso: dict | None = None
    zona_destino: dict | None = None
    tipo_dia: str = ""
    festivo_info: str | None = None
    error: str | None = None
    session_id: str = ""
    chart_config: dict | None = None
    route_data: dict | None = None


# =====================================================================
#  ENDPOINTS API
# =====================================================================

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "message": "Sistema de tráfico de Madrid operativo",
        "byok_required": not bool(OPENROUTER_API_KEY),
    }


@app.post("/shutdown")
async def shutdown():
    log.info("🛑 Power-off signal received from the web interface.")
    os.kill(os.getpid(), signal.SIGINT)
    return {"status": "shutting down"}


@app.post("/consulta", response_model=ConsultaResponse)
async def consulta(req: ConsultaRequest, request: Request):
    if not req.pregunta or len(req.pregunta.strip()) < 3:
        raise HTTPException(status_code=400, detail="The question is too short.")

    if len(req.pregunta) > 1000:
        raise HTTPException(status_code=400, detail="La pregunta es demasiado larga (máx 1000 caracteres).")

    # BYOK: a browser can supply its own OpenRouter/xAI key via headers so
    # this deployment never needs a server-side key. Scoped to this request
    # only (ContextVar) — always reset in `finally`, even on error.
    override_token = set_request_llm_override(
        api_key=request.headers.get("X-LLM-Api-Key"),
        provider=request.headers.get("X-LLM-Provider", "openrouter"),
        model=request.headers.get("X-LLM-Model"),
    )
    try:
        if not has_usable_llm_key():
            raise HTTPException(
                status_code=400,
                detail="No LLM API key configured. Add your OpenRouter, xAI, or Groq key in Settings 🔑 to use the assistant.",
            )

        session_id = req.session_id
        if not session_id or session_id not in sesiones:
            session_id = str(uuid.uuid4())
            sesiones[session_id] = []

        if len(sesiones) > MAX_SESIONES:
            keys_to_remove = list(sesiones.keys())[:len(sesiones) - MAX_SESIONES]
            for k in keys_to_remove:
                del sesiones[k]

        historial = sesiones[session_id]
        resultado = agente.consultar(req.pregunta, historial=historial, modo=req.modo)

        historial.append({"role": "user", "content": req.pregunta})
        historial.append({"role": "assistant", "content": resultado["respuesta"]})

        if len(historial) > MAX_HISTORIAL_TURNOS * 2:
            sesiones[session_id] = historial[-(MAX_HISTORIAL_TURNOS * 2):]

        resultado["session_id"] = session_id

        # ── Record / update session metadata ──────────────────────────────
        now_iso = datetime.now().isoformat()
        if session_id not in sesiones_meta:
            sesiones_meta[session_id] = {
                "title": req.pregunta[:70],
                "timestamp": now_iso,
                "last_active": now_iso,
                "count": 0,
            }
        sesiones_meta[session_id]["count"] += 1
        sesiones_meta[session_id]["last_active"] = now_iso

        # If it's a navigation query, fetch the route
        entidades = resultado.get("entidades", {})
        if entidades.get("tipo_consulta") == "ruta_navegacion":
            orig = entidades.get("origen_navegacion")
            dest = entidades.get("destino_navegacion")
            if orig and dest:
                route = fetch_route(orig, dest)
                if route:
                    resultado["route_data"] = route

        return ConsultaResponse(**resultado)
    finally:
        reset_request_llm_override(override_token)


@app.get("/zonas")
async def zonas():
    return agente.listar_zonas()


@app.get("/sensores")
async def sensores():
    return agente.listar_sensores()


@app.get("/sesiones")
async def listar_sesiones_endpoint():
    """Return metadata for all stored sessions, newest first."""
    result = []
    for sid, meta in sesiones_meta.items():
        if sid in sesiones and sesiones[sid]:
            result.append({"session_id": sid, **meta})
    result.sort(key=lambda x: x.get("last_active", ""), reverse=True)
    return result[:50]


@app.get("/sesion/{session_id}")
async def obtener_sesion(session_id: str):
    """Return the full message list for a stored session."""
    if session_id not in sesiones:
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "session_id": session_id,
        "historial": sesiones[session_id],
        "meta": sesiones_meta.get(session_id, {}),
    }


@app.delete("/sesion/{session_id}")
async def eliminar_sesion(session_id: str):
    """Delete a stored session."""
    sesiones.pop(session_id, None)
    sesiones_meta.pop(session_id, None)
    return {"status": "deleted", "session_id": session_id}


@app.get("/zona_detalle/{zona_id}")
async def zona_detalle(zona_id: str):
    """Returns real historical traffic stats for a zone from DuckDB."""
    try:
        conn = agente.conn

        # 1) Yearly occupancy stats (daytime only: 07-21h)
        yearly = conn.execute("""
            SELECT
                CAST(SUBSTRING(t.fecha, 1, 4) AS INTEGER) AS anio,
                ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY t.ocupacion), 1) AS mediana_ocupacion,
                ROUND(PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY t.ocupacion), 1) AS p90_ocupacion,
                ROUND(AVG(t.intensidad), 0) AS intensidad_media,
                ROUND(AVG(CASE WHEN t.vmed > 0 THEN t.vmed END), 0) AS vmed_media,
                COUNT(*) AS mediciones
            FROM trafico_historico t
            JOIN sensores_zona sz ON t.id = sz.sensor_id
            WHERE sz.zona_id = ?
              AND t.error = 'N'
              AND (t.ocupacion > 0 OR t.intensidad > 0)
              AND CAST(SUBSTRING(t.fecha, 12, 2) AS INTEGER) BETWEEN 7 AND 21
            GROUP BY anio
            HAVING COUNT(*) > 100
            ORDER BY anio
        """, [zona_id]).fetchall()

        yearly_data = []
        for r in yearly:
            yearly_data.append({
                "anio": r[0], "mediana_ocupacion": r[1], "p90_ocupacion": r[2],
                "intensidad_media": r[3], "vmed_media": r[4], "mediciones": r[5]
            })

        # 2) Best and worst hour per year (daytime, workdays only)
        hours_by_year = conn.execute("""
            SELECT
                CAST(SUBSTRING(t.fecha, 1, 4) AS INTEGER) AS anio,
                SUBSTRING(t.fecha, 12, 2) AS hora,
                ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY t.ocupacion), 1) AS med_ocup
            FROM trafico_historico t
            JOIN sensores_zona sz ON t.id = sz.sensor_id
            WHERE sz.zona_id = ?
              AND t.error = 'N'
              AND (t.ocupacion > 0 OR t.intensidad > 0)
              AND CAST(SUBSTRING(t.fecha, 12, 2) AS INTEGER) BETWEEN 6 AND 23
              AND DAYOFWEEK(CAST(SUBSTRING(t.fecha, 1, 10) AS DATE)) BETWEEN 1 AND 5
            GROUP BY anio, hora
            HAVING COUNT(*) > 50
            ORDER BY anio, hora
        """, [zona_id]).fetchall()

        # Process: find best/worst hour per year
        year_hours = {}
        for r in hours_by_year:
            anio, hora, med = r[0], r[1], r[2]
            if anio not in year_hours:
                year_hours[anio] = []
            year_hours[anio].append({"hora": hora, "med": med})

        peak_valley = {}
        for anio, entries in year_hours.items():
            if not entries:
                continue
            best = min(entries, key=lambda x: x["med"])
            worst = max(entries, key=lambda x: x["med"])
            peak_valley[anio] = {
                "least_traffic": f"{best['hora']}:00",
                "least_occupancy": best["med"],
                "most_traffic": f"{worst['hora']}:00",
                "most_occupancy": worst["med"]
            }

        # 3) Zone info + thresholds
        zona_info = conn.execute("""
            SELECT zona_nombre, descripcion, zona_tipo FROM zonas WHERE zona_id = ?
        """, [zona_id]).fetchone()

        umbrales = conn.execute("""
            SELECT tipo_elem, p50_ocupacion, p90_ocupacion, mediana_punta, p90_punta, intensidad_media_punta
            FROM umbrales_congestion WHERE zona_id = ?
        """, [zona_id]).fetchone()

        return {
            "zona_id": zona_id,
            "zona_nombre": zona_info[0] if zona_info else zona_id,
            "descripcion": zona_info[1] if zona_info else "",
            "zona_tipo": zona_info[2] if zona_info else "",
            "yearly": yearly_data,
            "peak_valley": peak_valley,
            "umbrales": {
                "p50": umbrales[1] if umbrales else None,
                "p90": umbrales[2] if umbrales else None,
                "med_punta": umbrales[3] if umbrales else None,
                "p90_punta": umbrales[4] if umbrales else None,
                "intens_punta": umbrales[5] if umbrales else None,
            } if umbrales else {}
        }
    except Exception as e:
        log.error(f"Error en zona_detalle: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =====================================================================
#  INTERFAZ HTML
# =====================================================================

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es">
<head>
    <link rel="icon" href="static/logo_inverted.png">
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MadTraffic AI | Intelligence Dashboard</title>
    
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">

    <style>
        :root {
            --bg-deep: #060913;
            --bg-surface: #0f1423;
            --bg-card: rgba(20, 26, 43, 0.6);
            --accent-primary: #4f46e5;
            --accent-secondary: #8b5cf6;
            --accent-gradient: linear-gradient(135deg, var(--accent-primary), var(--accent-secondary));
            --accent-glow: rgba(139, 92, 246, 0.25);
            --text-main: #f8fafc;
            --text-dim: #94a3b8;
            --border: rgba(255, 255, 255, 0.08);
            --border-light: rgba(255, 255, 255, 0.15);
            --success: #10b981;
            --danger: #ef4444;
            --warning: #f59e0b;
            --info: #3b82f6;
            --radius-xl: 24px;
            --radius-lg: 16px;
            --radius-md: 12px;
            --radius-sm: 8px;
            --shadow-subtle: 0 4px 20px rgba(0, 0, 0, 0.2);
            --shadow-glow: 0 0 20px var(--accent-glow);
        }

        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        body {
            font-family: 'Plus Jakarta Sans', sans-serif;
            background: var(--bg-deep);
            color: var(--text-main);
            overflow: hidden;
            height: 100vh;
            background-image: 
                radial-gradient(circle at 15% 50%, rgba(79, 70, 229, 0.1) 0%, transparent 40%),
                radial-gradient(circle at 85% 30%, rgba(139, 92, 246, 0.1) 0%, transparent 40%);
        }

        /* --- DASHBOARD LAYOUT --- */
        .app-wrapper {
            display: grid;
            grid-template-columns: 400px minmax(0, 1fr) 360px;
            grid-template-rows: 76px 1fr;
            height: 100vh;
            width: 100vw;
            max-width: 100vw;
            overflow: hidden;
        }

        /* --- HEADER --- */
        header {
            grid-column: 1 / -1;
            background: rgba(6, 9, 19, 0.7);
            backdrop-filter: blur(16px);
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0 24px;
            border-bottom: 1px solid var(--border);
            z-index: 10;
            box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
            min-width: 0;
            overflow: hidden;
        }

.logo-area { 
    display: flex; 
    align-items: center; 
    gap: 16px; 
}

.logo-area img { 
    height: 64px; /* Tamaño optimizado: ni muy pequeño, ni gigante */
    width: auto;
    filter: drop-shadow(0 0 12px var(--accent-primary));
    padding: 5px 0;
}

.logo-area h1 { 
    font-size: 24px; /* Ajustamos el texto para que armonice con los 64px del logo */
    font-weight: 800; 
    letter-spacing: -0.5px; 
}

        .status-bar { display: flex; gap: 12px; font-size: 13px; align-items: center; font-weight: 500; flex-shrink: 1; min-width: 0; overflow: hidden; flex-wrap: nowrap; }
        .status-item { display: flex; align-items: center; gap: 8px; color: var(--text-dim); }
        .dot { width: 8px; height: 8px; background: var(--success); border-radius: 50%; box-shadow: 0 0 12px var(--success); }

        /* --- SIDEBARS --- */
        .sidebar {
            position: relative;
            background: rgba(15, 20, 35, 0.6);
            backdrop-filter: blur(20px);
            display: flex;
            flex-direction: column;
            overflow: hidden;
            border-right: 1px solid var(--border);
            z-index: 5;
            min-width: 0;
        }
        .sidebar-resizer {
            position: absolute;
            top: 0;
            right: 0;
            width: 8px; /* Área para hacer clic */
            height: 100%;
            cursor: col-resize;
            z-index: 50;
            background: transparent; /* Es invisible por defecto */
            transition: background 0.2s;
        }
        
        /* Se vuelve de color azul/violeta suave al pasar el ratón o arrastrar para dar feedback visual */
        .sidebar-resizer:hover, .sidebar-resizer.is-resizing {
            background: rgba(139, 92, 246, 0.3); 
        }
        
        .sidebar.right {
            border-right: none;
            border-left: 1px solid var(--border);
        }

        .scroll-container {
            flex: 1;
            overflow-y: auto;
            padding: 24px;
            scroll-behavior: smooth;
        }
        
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 10px; }
        ::-webkit-scrollbar-thumb:hover { background: rgba(255,255,255,0.2); }

        /* --- CHAT INTERFACE --- */
        .chat-container { display: flex; flex-direction: column; flex: 1; min-height: 0; min-width: 0; overflow: hidden; }
        .chat-history { flex: 1; min-height: 0; overflow-y: auto; overflow-x: hidden; padding: 24px; display: flex; flex-direction: column; gap: 20px; background: rgba(18, 23, 40); }
        
        .bubble {
            max-width: 88%;
            padding: 14px 18px;
            font-size: 14.5px;
            line-height: 1.6;
            position: relative;
            animation: messageSlideIn 0.3s cubic-bezier(0.2, 0.8, 0.2, 1) forwards;
            opacity: 0;
            transform: translateY(10px);
            min-width: 0;
            word-break: break-word;
            overflow-wrap: break-word;
        }
        
        @keyframes messageSlideIn { to { opacity: 1; transform: translateY(0); } }

        .bubble-user {
            align-self: flex-end;
            background: var(--accent-gradient);
            color: white;
            border-radius: var(--radius-lg) var(--radius-lg) 4px var(--radius-lg);
            box-shadow: var(--shadow-subtle);
        }

        .bubble-bot {
            align-self: flex-start;
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-left: 3px solid var(--accent-secondary);
            border-radius: var(--radius-lg) var(--radius-lg) var(--radius-lg) 4px;
            color: var(--text-main);
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        }

        .typing-indicator { display: flex; align-items: center; gap: 4px; padding: 10px 14px; }
        .typing-dot {
            width: 6px; height: 6px; background: var(--text-dim); border-radius: 50%;
            animation: typingBounce 1.4s infinite ease-in-out both;
        }
        .typing-dot:nth-child(1) { animation-delay: -0.32s; }
        .typing-dot:nth-child(2) { animation-delay: -0.16s; }
        
        @keyframes typingBounce {
            0%, 80%, 100% { transform: scale(0); opacity: 0.5; }
            40% { transform: scale(1); opacity: 1; }
        }

        /* --- INPUT AREA --- */
        .input-area { padding: 24px; border-top: 1px solid var(--border); background: rgba(6, 9, 19, 0.4); }
        .input-wrapper {
            background: rgba(255, 255, 255, 0.03); border: 1px solid var(--border);
            border-radius: var(--radius-lg); padding: 12px; display: flex; flex-direction: column; gap: 12px;
            transition: all 0.3s ease;
        }
        .input-wrapper:focus-within {
            border-color: var(--accent-secondary);
            box-shadow: 0 0 15px rgba(139, 92, 246, 0.15);
            background: rgba(255, 255, 255, 0.05);
        }
        textarea {
            background: transparent; border: none; color: white; resize: none;
            padding: 4px 8px; font-family: inherit; font-size: 14.5px; outline: none; line-height: 1.5;
        }
        textarea::placeholder { color: #64748b; }
        .input-actions { display: flex; align-items: center; gap: 8px; padding: 0 4px; position: relative; }
        
        select {
            background: rgba(255,255,255,0.05); border: 1px solid var(--border); color: var(--text-main);
            font-size: 12px; padding: 6px 12px; border-radius: var(--radius-sm); outline: none;
            cursor: pointer; font-family: inherit; transition: 0.2s;
        }
        select:hover { background: rgba(255,255,255,0.1); }
        select option { background: var(--bg-surface); }

        /* --- MAP & MAIN --- */
        main { display: flex; flex-direction: column; background: var(--bg-deep); position: relative; z-index: 1; min-width: 0; overflow: hidden; }
        #map { flex: 1; }

        /* --- ZONES LIST --- */
        .zone-card {
            background: var(--bg-card);
            border: 1px solid var(--border);
            padding: 16px;
            border-radius: var(--radius-md);
            margin-bottom: 12px;
            cursor: pointer;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            display: flex;
            align-items: flex-start;
            gap: 14px;
            flex-wrap: wrap; 
        }
        .zone-card:hover {
            border-color: var(--accent-secondary);
            background: rgba(255, 255, 255, 0.05);
            transform: translateY(-2px);
            box-shadow: var(--shadow-subtle);
        }
        .zone-num {
            width: 28px; height: 28px; border-radius: 8px; display: flex; align-items: center;
            justify-content: center; font-size: 12px; font-weight: 800; color: white;
            flex-shrink: 0; box-shadow: 0 2px 8px rgba(0,0,0,0.2);
        }

        /* --- BUTTONS --- */
        .btn-primary {
            background: var(--accent-gradient); color: white; border: none; padding: 8px 18px;
            border-radius: var(--radius-sm); font-weight: 600; font-size: 13px; cursor: pointer;
            transition: all 0.3s ease; display: flex; align-items: center; justify-content: center; gap: 6px;
        }
        .btn-primary:hover { transform: translateY(-1px); box-shadow: var(--shadow-glow); filter: brightness(1.1); }
        .btn-primary:disabled { opacity: 0.7; cursor: not-allowed; transform: none; box-shadow: none; }
        
        .btn-danger {
            background: rgba(239, 68, 68, 0.1); color: var(--danger); border: 1px solid rgba(239, 68, 68, 0.3);
            padding: 6px 14px; border-radius: var(--radius-sm); font-weight: 600; font-size: 12px;
            cursor: pointer; transition: all 0.2s;
        }
        .btn-danger:hover { background: var(--danger); color: white; box-shadow: 0 0 15px rgba(239, 68, 68, 0.3); }

        .btn-outline {
            background: rgba(255,255,255,0.03); border: 1px solid var(--border-light); color: var(--text-dim);
            padding: 8px 14px; border-radius: var(--radius-sm); font-size: 12px; cursor: pointer; transition: 0.2s;
            width: 100%; margin-top: 10px;
        }
        .btn-outline:hover { background: rgba(255,255,255,0.1); color: white; border-color: white; }

        /* ── VOICE INPUT ──────────────────────────────────────────────── */
        .btn-mic {
            background: rgba(255,255,255,0.04);
            border: 1px solid var(--border);
            color: var(--text-dim);
            width: 34px; height: 34px;
            border-radius: 50%;
            cursor: pointer;
            display: flex; align-items: center; justify-content: center;
            transition: all 0.3s ease;
            flex-shrink: 0;
            padding: 0;
        }
        .btn-mic:hover { background: rgba(139,92,246,0.15); border-color: var(--accent-secondary); color: var(--accent-secondary); }
        .btn-mic.recording {
            background: rgba(239,68,68,0.15);
            border-color: var(--danger);
            color: var(--danger);
            animation: micPulse 1.1s ease-in-out infinite;
        }
        @keyframes micPulse {
            0%, 100% { box-shadow: 0 0 0 0 rgba(239,68,68,0.45); }
            50%       { box-shadow: 0 0 0 7px rgba(239,68,68,0); }
        }
        .voice-bars {
            display: none; align-items: flex-end; gap: 2px; height: 18px;
        }
        .voice-bars.active { display: flex; }
        .voice-bar {
            width: 3px; background: var(--danger); border-radius: 2px;
            animation: voiceWave 0.55s ease-in-out infinite alternate;
        }
        .voice-bar:nth-child(1) { animation-delay: 0s;    animation-duration: 0.50s; }
        .voice-bar:nth-child(2) { animation-delay: 0.10s; animation-duration: 0.60s; }
        .voice-bar:nth-child(3) { animation-delay: 0.05s; animation-duration: 0.45s; }
        .voice-bar:nth-child(4) { animation-delay: 0.15s; animation-duration: 0.65s; }
        .voice-bar:nth-child(5) { animation-delay: 0.03s; animation-duration: 0.52s; }
        @keyframes voiceWave {
            from { height: 4px;  opacity: 0.45; }
            to   { height: 17px; opacity: 1; }
        }
        .voice-status {
            font-size: 11px; font-weight: 600; color: var(--danger);
            opacity: 0; transition: opacity 0.25s; white-space: nowrap;
        }
        .voice-status.visible { opacity: 1; }

        /* --- ANALYTICS PANEL (BOTTOM OVERLAY) --- */
        .analytics-overlay {
            position: absolute; bottom: 24px; left: 24px; right: 24px;
            max-height: 420px; min-height: 300px;
            background: rgba(10, 15, 28, 0.93); backdrop-filter: blur(24px); border-radius: var(--radius-lg);
            border: 1px solid var(--border-light); box-shadow: 0 10px 40px rgba(0,0,0,0.5);
            display: none; z-index: 1000; padding: 18px 22px 14px;
            animation: slideUp 0.4s cubic-bezier(0.2, 0.8, 0.2, 1);
            overflow: hidden;
        }
        .chart-header {
            display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 10px;
        }
        .chart-title-block { display: flex; flex-direction: column; gap: 2px; }
        .chart-subtitle {
            font-size: 11px; color: var(--text-dim); font-weight: 500; letter-spacing: 0.3px;
        }
        .chart-controls { display: flex; align-items: center; gap: 8px; }
        .chart-type-btn {
            background: rgba(255,255,255,0.04); border: 1px solid var(--border); color: var(--text-dim);
            padding: 4px 10px; border-radius: 6px; font-size: 11px; font-weight: 600;
            cursor: pointer; font-family: inherit; transition: all 0.2s;
        }
        .chart-type-btn.active {
            background: rgba(139, 92, 246, 0.2); border-color: var(--accent-secondary);
            color: var(--accent-secondary);
        }
        .chart-type-btn:hover:not(.active) { background: rgba(255,255,255,0.08); color: white; }
        @keyframes slideUp { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }

        .welcome-screen { display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100%; text-align: center; color: var(--text-dim); padding: 20px; }
        .welcome-icon { margin-bottom: 16px; display: flex; align-items: center; justify-content: center; }

        /* --- INSTANT DASHBOARD STYLES --- */
        .zone-header-wrapper { display: flex; gap: 14px; width: 100%; align-items: flex-start; }
        
        .zone-dashboard {
            width: 100%;
            display: none;
            margin-top: 14px;
            padding-top: 14px;
            border-top: 1px solid rgba(255, 255, 255, 0.08);
            animation: fadeIn 0.2s ease-in-out;
        }
        
        .instant-stats-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            margin-bottom: 10px;
        }

        .instant-stat-box {
            padding: 12px;
            border-radius: var(--radius-sm);
            border: 1px solid transparent;
            display: flex;
            flex-direction: column;
            gap: 4px;
        }

        .instant-stat-lbl {
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            font-weight: 700;
        }

        .instant-stat-val {
            font-size: 15px;
            font-weight: 800;
            color: white;
            font-family: 'JetBrains Mono', monospace;
        }

        /* --- HISTORY PANEL --- */
        .history-overlay {
            position: fixed;
            inset: 0;
            background: rgba(0,0,0,0.45);
            backdrop-filter: blur(4px);
            z-index: 200;
            display: none;
            opacity: 0;
            transition: opacity 0.25s ease;
        }
        .history-overlay.open {
            display: block;
            opacity: 1;
        }
        .history-panel {
            position: fixed;
            left: 0; top: 0; bottom: 0;
            width: 340px;
            background: rgba(10, 14, 26, 0.97);
            backdrop-filter: blur(24px);
            border-right: 1px solid var(--border-light);
            box-shadow: 4px 0 40px rgba(0,0,0,0.5);
            z-index: 210;
            display: flex;
            flex-direction: column;
            transform: translateX(-100%);
            transition: transform 0.3s cubic-bezier(0.4,0,0.2,1);
        }
        .history-panel.open { transform: translateX(0); }
        .history-panel-header {
            padding: 20px 20px 14px;
            border-bottom: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-shrink: 0;
        }
        .history-panel-header h3 {
            font-size: 13px;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: var(--text-dim);
            margin: 0;
        }
        .history-close-btn {
            background: none;
            border: none;
            color: var(--text-dim);
            font-size: 20px;
            cursor: pointer;
            line-height: 1;
            transition: color 0.2s;
            padding: 2px 6px;
        }
        .history-close-btn:hover { color: var(--danger); }
        .history-list {
            flex: 1;
            overflow-y: auto;
            padding: 12px;
            display: flex;
            flex-direction: column;
            gap: 6px;
        }
        .history-item {
            padding: 12px 14px;
            background: rgba(255,255,255,0.03);
            border: 1px solid var(--border);
            border-radius: var(--radius-md);
            cursor: pointer;
            transition: all 0.2s;
            position: relative;
        }
        .history-item:hover {
            background: rgba(139, 92, 246, 0.1);
            border-color: rgba(139, 92, 246, 0.4);
            transform: translateX(3px);
        }
        .history-item.active {
            border-color: var(--accent-secondary);
            background: rgba(139, 92, 246, 0.12);
        }
        .history-item-title {
            font-size: 13px;
            font-weight: 600;
            color: var(--text-main);
            margin-bottom: 5px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            padding-right: 24px;
        }
        .history-item-meta {
            font-size: 11px;
            color: var(--text-dim);
            display: flex;
            gap: 10px;
            align-items: center;
        }
        .history-item-count {
            background: rgba(139,92,246,0.15);
            color: var(--accent-secondary);
            padding: 1px 6px;
            border-radius: 10px;
            font-size: 10px;
            font-weight: 700;
        }
        .history-item-del {
            position: absolute;
            right: 10px;
            top: 50%;
            transform: translateY(-50%);
            background: none;
            border: none;
            color: rgba(255,255,255,0.2);
            font-size: 14px;
            cursor: pointer;
            padding: 4px;
            border-radius: 4px;
            transition: all 0.2s;
            display: none;
        }
        .history-item:hover .history-item-del { display: block; }
        .history-item-del:hover { color: var(--danger); background: rgba(239,68,68,0.1); }
        .history-empty {
            color: var(--text-dim);
            font-size: 13px;
            text-align: center;
            padding: 40px 20px;
            line-height: 1.6;
        }
        .btn-history {
            background: rgba(255,255,255,0.05);
            border: 1px solid var(--border);
            color: var(--text-dim);
            padding: 5px 12px;
            border-radius: var(--radius-sm);
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            font-family: inherit;
            transition: all 0.2s;
            display: flex;
            align-items: center;
            gap: 5px;
        }
        .btn-history:hover { background: rgba(255,255,255,0.1); color: white; border-color: white; }
        .history-footer {
            padding: 12px;
            border-top: 1px solid var(--border);
            flex-shrink: 0;
        }
        .btn-clear-history {
            width: 100%;
            background: rgba(239,68,68,0.06);
            border: 1px solid rgba(239,68,68,0.2);
            color: rgba(239,68,68,0.7);
            padding: 8px;
            border-radius: var(--radius-sm);
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            font-family: inherit;
            transition: all 0.2s;
        }
        .btn-clear-history:hover { background: rgba(239,68,68,0.15); color: var(--danger); border-color: var(--danger); }

        /* --- HISTORY BUTTON IN CHAT HEADER --- */
        .clickable-logo {
            cursor: pointer;
            transition: transform 0.2s ease, filter 0.2s ease;
        }
        .clickable-logo:hover {
            transform: scale(1.05);
            filter: drop-shadow(0 0 20px var(--accent-primary));
        }

        .modal-overlay {
            display: none; /* Hidden by default */
            position: fixed;
            top: 0; left: 0; width: 100%; height: 100%;
            background: rgba(0, 0, 0, 0.6);
            backdrop-filter: blur(8px);
            z-index: 9999;
            align-items: center;
            justify-content: center;
            opacity: 0;
            transition: opacity 0.3s ease;
        }

        .modal-content {
            background: var(--bg-surface);
            border: 1px solid var(--border-light);
            border-radius: var(--radius-lg);
            width: 95%; /* Más ancho para que quepa todo */
            max-width: 1000px; /* Aumentado de 700px a 1000px */
            max-height: 85vh;
            display: flex; /* Divide el contenido en columnas */
            overflow: hidden; /* Mantiene los bordes redondeados limpios */
            box-shadow: 0 20px 50px rgba(0,0,0,0.6);
            transform: translateY(20px);
            transition: transform 0.3s ease;
        }
        @keyframes pulseLogo {
            0% { transform: scale(1); filter: drop-shadow(0 0 15px var(--accent-primary)); }
            100% { transform: scale(1.05); filter: drop-shadow(0 0 35px var(--accent-primary)); }
        }
        .modal-right-pane {
            flex: 1;
            padding: 30px 40px;
            overflow-y: auto; /* La tabla hace scroll aquí si es muy larga */
        }

        /* PANEL IZQUIERDO: EL ESCAPARATE DE TU LOGO */
        .modal-left-pane {
            flex: 0 0 380px;
            position: relative; /* Necesario para los efectos de fondo */
            background: linear-gradient(135deg, #080c16 0%, #111827 100%);
            border-right: 1px solid var(--border-light);
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 40px;
            overflow: hidden; /* Evita que los halos de luz se salgan */
            z-index: 1;
        }
        .modal-left-pane::before {
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0; bottom: 0;
            background-image: 
                linear-gradient(rgba(255, 255, 255, 0.03) 1px, transparent 1px),
                linear-gradient(90deg, rgba(255, 255, 255, 0.03) 1px, transparent 1px);
            background-size: 20px 20px;
            z-index: -2;
        }
        .modal-left-pane::after {
            content: '';
            position: absolute;
            width: 300px;
            height: 300px;
            /* Usa tu color azul/accent principal aquí */
            background: radial-gradient(circle, rgba(59, 130, 246, 0.15) 0%, rgba(0,0,0,0) 70%);
            top: 45%;
            left: 50%;
            transform: translate(-50%, -50%);
            border-radius: 50%;
            z-index: -1;
            animation: pulseOrb 4s infinite alternate ease-in-out;
        }
        @keyframes pulseOrb {
            0% { transform: translate(-50%, -50%) scale(0.8); opacity: 0.5; }
            100% { transform: translate(-50%, -50%) scale(1.3); opacity: 1; }
        }

        .modal-left-pane img {
            width: 100%;
            max-width: 280px;
            z-index: 2;
        }
       
        .epic-title {
            margin-top: 35px; 
            color: #ffffff; 
            font-size: 32px; 
            text-align: center; 
            letter-spacing: -1px;
            text-shadow: 0 0 20px rgba(255,255,255,0.2);
            z-index: 2;
        }
        
        .epic-subtitle {
            color: var(--accent-secondary); 
            text-align: center; 
            font-size: 13px; 
            text-transform: uppercase; 
            letter-spacing: 4px; 
            font-weight: 800; 
            margin-top: 10px;
            text-shadow: 0 0 10px var(--accent-secondary); /* Brillo en el subtítulo */
            z-index: 2;
        }
        
        .modal-overlay.active {
            display: flex;
            opacity: 1;
        }
        .modal-overlay.active .modal-content {
            transform: translateY(0);
        }

        .modal-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 20px;
            padding-bottom: 15px;
            border-bottom: 1px solid var(--border);
        }

        .modal-header h2 {
            margin: 0;
            color: var(--text-main);
            font-size: 20px;
        }

        .close-btn {
            background: none;
            border: none;
            color: var(--text-dim);
            font-size: 24px;
            cursor: pointer;
            transition: color 0.2s ease;
        }
        .close-btn:hover { color: var(--danger); }

        .data-table {
            width: 100%;
            border-collapse: collapse;
        }
        .data-table th, .data-table td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid var(--border);
            font-size: 14px;
        }
        
        /* --- BOTÓN HOW IT WORKS (HEADER) --- */
        .btn-how-it-works {
            background: rgba(59, 130, 246, 0.1); /* Fondo semi-transparente */
            color: var(--accent-primary, #3b82f6);
            border: 1px solid rgba(59, 130, 246, 0.4);
            padding: 8px 16px;
            border-radius: 20px;
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            gap: 6px;
            letter-spacing: 0.5px;
        }

        .btn-how-it-works:hover {
            background: rgba(59, 130, 246, 0.2);
            border-color: var(--accent-primary, #3b82f6);
            box-shadow: 0 0 15px rgba(59, 130, 246, 0.4); /* Brillo al hacer hover */
            transform: translateY(-1px);
        }
        
        .data-table th { color: var(--accent-secondary); font-weight: 600; }
        .data-table td:first-child { font-family: 'JetBrains Mono', monospace; color: var(--text-main); }
        .data-table td:last-child { color: var(--text-dim); }
        
        /* --- ESTILOS PARA EL MARKDOWN DEL LLM --- */
        .bubble-bot h3 {
            margin-top: 15px;
            margin-bottom: 10px;
            color: var(--accent-secondary); /* Usa tu color morado */
            font-size: 1.1em;
            font-weight: 700;
        }
        .bubble-bot p {
            margin-bottom: 10px;
        }
        .bubble-bot p:last-child {
            margin-bottom: 0;
        }
        .bubble-bot strong {
            color: white; /* Negritas bien blancas para que destaquen */
            font-weight: 700;
        }
        .bubble-bot ul, .bubble-bot ol {
            margin-left: 20px;
            margin-bottom: 10px;
        }
        .bubble-bot li {
            margin-bottom: 4px;
        }
        .bubble-bot table {
            border-collapse: collapse;
            width: 100%;
            max-width: 100%;
            margin: 15px 0;
            font-size: 0.9em;
            border-radius: var(--radius-sm);
            overflow: hidden;
            display: block;
            overflow-x: auto;
        }
        .bubble-bot th, .bubble-bot td {
            border: 1px solid var(--border);
            padding: 8px 12px;
            text-align: left;
        }
        .bubble-bot th {
            background-color: rgba(255, 255, 255, 0.05);
            color: var(--accent-secondary);
            font-weight: 600;
        }
        .bubble-bot td {
            background-color: rgba(0, 0, 0, 0.2);
        }
        
   .mascot-mini-video {
    width: 60px !important;    
    height: 60px !important;   
    display: block !important; 
    /* --- CAMBIA ESTE VALOR --- */
    margin-right: 40px;        /* Antes estaba en 12px */
    background: transparent;
    flex-shrink: 0;            
    object-fit: contain;       
    
    transform: scale(1.4);         
    transform-origin: center left; 
}
/* Evita que el contenedor oculte el vídeo */
.processing-title {
    display: flex;
    align-items: center;
    color: var(--accent-secondary);
    font-weight: 700;
    font-size: 1.1em;
    
    
    /* --- AÑADE ESTA LÍNEA --- */
}
.example-item {
    padding: 12px 16px;
    background: rgba(255,255,255,0.03);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    cursor: pointer;
    transition: all 0.2s;
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 13.5px;
}
.example-item:hover {
    background: rgba(139, 92, 246, 0.1);
    border-color: var(--accent-secondary);
    transform: translateX(4px);
}
.example-tag {
    font-size: 10px;
    font-weight: 800;
    text-transform: uppercase;
    padding: 2px 6px;
    border-radius: 4px;
    min-width: 60px;
    text-align: center;
}
.example-tag.good { background: rgba(16, 185, 129, 0.15); color: #10b981; }
        /* ── LOADING EXPERIENCE CARD ─────────────────────────────────── */
        .loading-card {
            align-self: stretch;
            width: 100%;
            max-width: 100%;
            min-width: 0;
            max-height: 320px;
            display: flex;
            flex-direction: column;
            background: linear-gradient(135deg, rgba(10,14,28,0.97) 0%, rgba(15,20,40,0.97) 100%);
            border: 1px solid rgba(139,92,246,0.25);
            border-radius: 18px;
            overflow: hidden;
            margin-bottom: 16px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.4), 0 0 0 1px rgba(139,92,246,0.1);
            animation: fadeIn 0.4s ease;
            box-sizing: border-box;
            flex-shrink: 0;
        }
        /* top accent bar */
        .loading-card::before {
            content: '';
            display: block;
            height: 3px;
            background: linear-gradient(90deg, #4f46e5, #8b5cf6, #10b981, #8b5cf6, #4f46e5);
            background-size: 300% 100%;
            animation: shimmerBar 3s linear infinite;
        }
        @keyframes shimmerBar {
            0%   { background-position: 0%   50%; }
            100% { background-position: 300% 50%; }
        }
        .loading-top {
            display: flex;
            align-items: center;
            gap: 16px;
            padding: 16px 20px 12px;
            border-bottom: 1px solid rgba(255,255,255,0.05);
        }
        .loading-radar-wrap {
            flex-shrink: 0;
            width: 56px; height: 56px;
            position: relative;
        }
        .loading-radar-wrap canvas { display: block; }
        .loading-title-block { flex: 1; min-width: 0; }
        .loading-title-text {
            font-size: 13px; font-weight: 800;
            color: #e2e8f0; letter-spacing: 0.3px;
            margin-bottom: 3px;
        }
        .loading-subtitle-text {
            font-size: 11px; color: #64748b; font-weight: 500;
        }
        .loading-timer {
            font-family: 'JetBrains Mono', monospace;
            font-size: 22px; font-weight: 700;
            color: #8b5cf6;
            letter-spacing: 2px;
            text-shadow: 0 0 20px rgba(139,92,246,0.4);
            flex-shrink: 0;
        }
        /* fact panel */
        .loading-fact-panel {
            padding: 14px 20px;
            border-bottom: 1px solid rgba(255,255,255,0.04);
            position: relative;
            flex-shrink: 0;
        }
        .loading-fact-label {
            font-size: 9px; font-weight: 800; letter-spacing: 1.5px;
            text-transform: uppercase; color: #4f46e5;
            margin-bottom: 6px;
            display: flex; align-items: center; gap: 6px;
        }
        .loading-fact-label::after {
            content: '';
            flex: 1; height: 1px;
            background: linear-gradient(90deg, rgba(79,70,229,0.4), transparent);
        }
        .loading-fact-text {
            font-size: 13px; line-height: 1.6; color: #cbd5e1;
            transition: opacity 0.5s ease, transform 0.5s ease;
        }
        .loading-fact-text.fading { opacity: 0; transform: translateY(6px); }
        .loading-fact-bar-wrap {
            margin-top: 10px;
            height: 2px; background: rgba(255,255,255,0.06); border-radius: 2px; overflow: hidden;
        }
        .loading-fact-bar {
            height: 100%; background: linear-gradient(90deg, #4f46e5, #8b5cf6);
            border-radius: 2px;
            transition: width 0.1s linear;
        }
        /* steps row */
        .loading-steps {
            padding: 10px 20px 14px;
            display: flex; flex-direction: column; gap: 5px;
            max-height: 90px;
            overflow-y: auto;
            overflow-x: hidden;
        }
        .lstep {
            display: flex; align-items: center; gap: 8px;
            font-size: 11.5px; color: #475569;
            animation: fadeIn 0.3s ease;
        }
        .lstep.active { color: #94a3b8; }
        .lstep.done   { color: #10b981; }
        .lstep-icon {
            width: 14px; height: 14px; flex-shrink: 0;
            display: flex; align-items: center; justify-content: center;
        }
        .lstep-spinner {
            width: 11px; height: 11px;
            border: 1.5px solid rgba(255,255,255,0.15);
            border-top-color: #8b5cf6;
            border-radius: 50%;
            animation: spin 0.9s linear infinite;
        }
        .loading-close-btn {
            position: absolute; top: 12px; right: 14px;
            background: none; border: none; color: #334155;
            cursor: pointer; font-size: 14px; line-height: 1;
            transition: color 0.2s;
        }
        .loading-close-btn:hover { color: #ef4444; }

        /* legacy – kept for any code that still emits spinner-mini */
        .spinner-mini {
            width: 12px; height: 12px;
            border: 2px solid rgba(255,255,255,0.15);
            border-top-color: var(--accent-primary);
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(4px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        @keyframes fadeIn { from { opacity: 0; transform: translateY(-5px); } to { opacity: 1; transform: translateY(0); } }

        .custom-tooltip {
            background: rgba(10, 15, 28, 0.95); border: 1px solid var(--border-light); color: white;
            border-radius: var(--radius-sm); backdrop-filter: blur(8px); padding: 10px 14px;
            font-family: 'Plus Jakarta Sans', sans-serif; font-size: 13px; box-shadow: 0 4px 15px rgba(0,0,0,0.3);
        }
        .leaflet-tooltip-top:before { border-top-color: rgba(10, 15, 28, 0.95); }
        .leaflet-tooltip-bottom:before { border-bottom-color: rgba(10, 15, 28, 0.95); }
        .leaflet-control-zoom a { background: var(--bg-surface) !important; color: white !important; border-color: var(--border) !important; }
        .leaflet-control-zoom a:hover { background: var(--bg-card) !important; }
        .example-item {
            display: flex; align-items: center; gap: 10px; padding: 10px 14px;
            border-radius: 10px; font-size: 13.5px; line-height: 1.4; transition: all 0.2s;
        }
        .example-good { background: rgba(16,185,129,0.04); border: 1px solid rgba(16,185,129,0.12); cursor: pointer; }
        .example-good:hover { background: rgba(16,185,129,0.1); border-color: rgba(16,185,129,0.3); transform: translateX(4px); }
        .example-bad { background: rgba(239,68,68,0.04); border: 1px solid rgba(239,68,68,0.1); }
        .example-tag {
            font-size: 10px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.5px;
            padding: 3px 8px; border-radius: 6px; flex-shrink: 0;
        }
        .example-tag.good { background: rgba(16,185,129,0.15); color: #10b981; }
        .example-tag.bad { background: rgba(239,68,68,0.15); color: #ef4444; }

        /* --- EXAMPLE CATEGORY TABS --- */
        .ex-tab {
            background: rgba(255,255,255,0.04);
            border: 1px solid var(--border);
            color: var(--text-dim);
            padding: 7px 14px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            font-family: inherit;
            transition: all 0.2s ease;
            white-space: nowrap;
        }
        .ex-tab:hover {
            background: rgba(139, 92, 246, 0.1);
            border-color: rgba(139, 92, 246, 0.3);
            color: #c4b5fd;
        }
        .ex-tab.active {
            background: rgba(139, 92, 246, 0.15);
            border-color: var(--accent-secondary);
            color: var(--accent-secondary);
            box-shadow: 0 0 12px rgba(139, 92, 246, 0.15);
        }
        .ex-cat {
            animation: fadeIn 0.25s ease-in-out;
        }
    </style>
</head>
<body>
    <div id="dataDictionary" class="modal-overlay" onclick="closeOnOutsideClick(event)">
        <div class="modal-content">
            
            <div class="modal-left-pane">
                 <img src="/static/logoMad.png" alt="MadTraffic AI Logo" onerror="this.style.display='none'">
                 
                 <h2 class="epic-title">
                    MadTraffic 
                    <span style="background: var(--accent-gradient); -webkit-background-clip: text; -webkit-text-fill-color: transparent; filter: drop-shadow(0 0 12px var(--accent-primary));">
                        AI
                    </span>
                 </h2>
                 
                 <p class="epic-subtitle">
                    Urban Intelligence
                 </p>
            </div>

            <div class="modal-right-pane">
                <div class="modal-header">
                    <h2>Database Schema & Definitions</h2>
                    <button class="close-btn" onclick="closeDataDictionary()">&times;</button>
                </div>
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>Column Name</th>
                            <th>Definition / Meaning (English)</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr><td>fecha</td><td>Timestamp of the traffic reading (Date and Time).</td></tr>
                        <tr><td>ocupacion</td><td><b>Occupancy (0 - 100):</b> Percentage of time the sensor area is occupied. <br><span style="color: var(--accent-secondary);"><b>0</b> = Completely empty | <b>100</b> = Total gridlock.</span></td></tr>
                        <tr><td>carga</td><td><b>Load (0 - 100):</b> A calculated index representing road congestion severity. <br><span style="color: var(--accent-secondary);"><b>0</b> = Free-flowing | <b>100</b> = Completely blocked.</span></td></tr>
                        <tr><td>intensidad</td><td><b>Intensity:</b> Total number of vehicles passing the sensor per hour. <br><span style="color: var(--accent-secondary);"><b>0</b> = No vehicles passing.</span></td></tr>
                        <tr><td>vmed</td><td><b>Average Speed (km/h):</b> Average vehicle speed. <br><span style="color: var(--accent-secondary);"><b>0</b> = Standstill / stopped traffic.</span></td></tr>
                        <tr><td>zona_id</td><td>Identifier for the urban area or district (e.g., m30, lavapies).</td></tr>
                        <tr><td>asignacion / veredicto</td><td>Data quality flags (e.g., 'VÁLIDO' for valid data).</td></tr>
                        <tr><td>tipo_elem</td><td>Type of road or infrastructure element (e.g., M30, URB).</td></tr>
                        <tr><td>sensor_nombre</td><td>Unique alphanumeric code identifying the specific traffic sensor.</td></tr>
                        <tr><td>p25, p50, p75, p90</td><td><b>Percentiles:</b> Statistical distribution of occupancy over a period.</td></tr>
                    </tbody>
                </table>

                <div style="margin-top:28px; padding-top:20px; border-top:1px solid var(--border);">
                    <h2 style="color:var(--text-main); font-size:18px; margin-bottom:16px; display:flex; align-items:center; gap:8px;">
                        <span style="display:inline-flex;align-items:center;justify-content:center;width:28px;height:28px;border-radius:8px;background:rgba(139,92,246,0.15);font-size:14px;">🚦</span>
                        Understanding Occupancy — A Beginner's Guide
                    </h2>

                    <!-- WHAT IS OCCUPANCY -->
                    <p style="color:var(--text-dim); font-size:14px; line-height:1.7; margin-bottom:16px;">
                        <b style="color:white;">Occupancy</b> is the primary metric used to measure traffic congestion. It represents the <b style="color:white;">percentage of time</b> a small inductive loop sensor embedded in the road surface detects a vehicle passing over it, measured in 15-minute intervals. The scale is technically <b style="color:white;">0% to 100%</b>.
                    </p>

                    <!-- WHY NOT 100% -->
                    <div style="padding:14px 16px; background:rgba(59,130,246,0.06); border:1px solid rgba(59,130,246,0.15); border-radius:10px; font-size:13px; color:var(--text-dim); line-height:1.7; margin-bottom:20px;">
                        <b style="color:var(--info);">💡 Why does it never reach 100%?</b><br>
                        The sensor loop is only ~2 meters long. It registers "occupied" only while a vehicle's metal chassis is physically above it. Even in bumper-to-bumper gridlock, there are tiny gaps between cars, time between axles, and moments when the queue briefly moves. In practice, <b style="color:white;">values above 30–40% already indicate extreme congestion</b>, and readings above 50% are exceptionally rare. A road at 100% occupancy would mean a vehicle is literally parked on the sensor non-stop for the entire 15-minute window.
                    </div>

                    <!-- DYNAMIC THRESHOLDS -->
                    <h3 style="color:var(--accent-secondary); font-size:15px; margin-bottom:12px; font-weight:700;">How the System Judges Congestion — Dynamic Thresholds</h3>
                    <p style="color:var(--text-dim); font-size:13.5px; line-height:1.7; margin-bottom:14px;">
                        This system does <b style="color:white;">NOT</b> use fixed percentages to decide if traffic is heavy or light. Instead, it calculates <b style="color:white;">dynamic thresholds per zone</b> from real historical data. Each zone and road type has its own definition of "normal" and "congested", because what's heavy for a quiet residential street is light for the M-30 highway.
                    </p>

                    <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:16px;">
                        <div style="padding:14px; border-radius:12px; background:rgba(255,255,255,0.02); border:1px solid var(--border);">
                            <div style="font-size:11px;text-transform:uppercase;letter-spacing:0.8px;font-weight:800;color:var(--accent-secondary);margin-bottom:8px;">Step 1 — Rush Hour Percentiles</div>
                            <div style="font-size:12.5px;color:var(--text-dim);line-height:1.6;">
                                Thresholds are computed using <b style="color:white;">only peak-hour data</b> (Mon–Fri, 7:30–9:30 and 17:30–20:30) from the last 6 months. This avoids diluting the numbers with quiet off-peak hours where every zone looks empty.
                            </div>
                        </div>
                        <div style="padding:14px; border-radius:12px; background:rgba(255,255,255,0.02); border:1px solid var(--border);">
                            <div style="font-size:11px;text-transform:uppercase;letter-spacing:0.8px;font-weight:800;color:var(--accent-secondary);margin-bottom:8px;">Step 2 — Absolute Floors</div>
                            <div style="font-size:12.5px;color:var(--text-dim);line-height:1.6;">
                                To prevent zones with sparse data from getting absurdly low thresholds, minimum floors are enforced by road type. This guarantees sensible baselines even for zones with few sensors.
                            </div>
                        </div>
                    </div>

                    <!-- ROAD TYPE COMPARISON -->
                    <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:16px;">
                        <div style="padding:14px; border-radius:12px; background:rgba(59,130,246,0.06); border:1px solid rgba(59,130,246,0.15);">
                            <div style="font-size:11px;text-transform:uppercase;letter-spacing:0.8px;font-weight:800;color:var(--info);margin-bottom:6px;">🛣️ M-30 Highway</div>
                            <div style="font-size:12px;color:var(--text-dim);line-height:1.5;">
                                Floor thresholds: P25 ≥ 8%, P50 ≥ 18%, P75 ≥ 35%, P90 ≥ 55%.<br>
                                <span style="font-size:11px;color:rgba(148,163,184,0.6);">Highways carry more sustained flow, so higher occupancy is "normal".</span>
                            </div>
                        </div>
                        <div style="padding:14px; border-radius:12px; background:rgba(16,185,129,0.06); border:1px solid rgba(16,185,129,0.15);">
                            <div style="font-size:11px;text-transform:uppercase;letter-spacing:0.8px;font-weight:800;color:#10b981;margin-bottom:6px;">🏙️ Urban Roads</div>
                            <div style="font-size:12px;color:var(--text-dim);line-height:1.5;">
                                Floor thresholds: P25 ≥ 5%, P50 ≥ 12%, P75 ≥ 25%, P90 ≥ 40%.<br>
                                <span style="font-size:11px;color:rgba(148,163,184,0.6);">City streets have traffic lights and intersections, so lower values can already mean delays.</span>
                            </div>
                        </div>
                    </div>

                    <!-- WHAT THE PERCENTILES MEAN -->
                    <div style="padding:14px 16px; background:rgba(255,255,255,0.02); border:1px solid var(--border); border-radius:10px; font-size:13px; color:var(--text-dim); line-height:1.7; margin-bottom:12px;">
                        <b style="color:white;">How to read the percentiles:</b><br>
                        <b style="color:var(--accent-secondary);">P25</b> = 25% of rush-hour readings are below this → the "quiet side of busy"<br>
                        <b style="color:var(--accent-secondary);">P50</b> (median) = the typical rush-hour level → what you'd expect on a normal weekday<br>
                        <b style="color:var(--accent-secondary);">P75</b> = 75% of readings are below this → a bad day<br>
                        <b style="color:var(--accent-secondary);">P90</b> = only 10% of readings exceed this → a really bad day, near the worst it gets<br><br>
                        When the AI says traffic is "heavy", it means the occupancy is <b style="color:white;">above the P75 threshold for that specific zone</b>. When it says "congested", it's above P90. This is why the same 15% occupancy can be "moderate" on the M-30 but "heavy" on an urban street — each zone is judged against its own history.
                    </div>
                </div>
                <div class="how-it-works-section" style="margin-top: 24px; padding-top: 20px; border-top: 1px solid var(--border-light);">
    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 12px;">
        <span style="font-size: 18px;">📊</span>
        <h3 style="color: var(--text-main); font-size: 15px; font-weight: 700; margin: 0; text-transform: uppercase; letter-spacing: 0.5px;">Data Provenance</h3>
    </div>
    <p style="font-size: 13.5px; color: var(--text-dim); line-height: 1.6; margin-bottom: 12px;">
        All traffic insights analyzed by this platform are sourced directly from the 
        <a href="https://datos.madrid.es/" target="_blank" style="color: var(--accent-secondary); text-decoration: none; font-weight: 600; transition: color 0.2s;" onmouseover="this.style.color='var(--text-main)'" onmouseout="this.style.color='var(--accent-secondary)'">Ayuntamiento de Madrid Open Data Portal</a>.
    </p>
    <p style="font-size: 13px; color: var(--text-dim); line-height: 1.6; margin-bottom: 8px;">
        The analytical pipeline works with historical datasets logged by the city's extensive <strong>Traffic Sensor Network</strong> (induction loops embedded under the asphalt), tracking millions of records across three core metrics:
    </p>
    <ul style="font-size: 13px; color: var(--text-dim); line-height: 1.6; margin-left: 20px; display: flex; flex-direction: column; gap: 4px;">
        <li><strong>Intensity:</strong> The total hourly volume of vehicles passing through a specific checkpoint.</li>
        <li><strong>Occupancy:</strong> The percentage of time a vehicle stands over the loop sensor (the primary proxy for congestion levels).</li>
        <li><strong>Average Speed:</strong> The mean driving speed in km/h, primarily mapped across main ring-roads and M-30 tunnels.</li>
    </ul>
</div>
            </div>

        </div>
    </div>

    <!-- EXAMPLES GUIDE MODAL -->
    <div id="apiKeySettings" class="modal-overlay" onclick="if(event.target.id==='apiKeySettings')closeApiKeySettings()">
        <div class="modal-content" style="max-width:480px; flex-direction:column; max-height:88vh;">
            <div style="padding:28px 32px; overflow-y:auto;">
                <div class="modal-header">
                    <h2 style="display:flex;align-items:center;gap:10px;">
                        <span style="display:inline-flex;align-items:center;justify-content:center;width:32px;height:32px;border-radius:10px;background:var(--accent-gradient);font-size:16px;">🔑</span>
                        Your API Key
                    </h2>
                    <button class="close-btn" onclick="closeApiKeySettings()">&times;</button>
                </div>

                <p style="color:var(--text-dim);font-size:13px;line-height:1.6;margin-bottom:18px;">
                    This deployment may not ship with a shared API key. Bring your own <b style="color:white;">OpenRouter</b>, <b style="color:white;">xAI</b>, or <b style="color:white;">Groq</b> key to chat — it is stored only in your browser's <code>localStorage</code> and sent directly with each request. It is never saved or logged on the server.
                </p>

                <div style="display:flex;flex-direction:column;gap:14px;">
                    <div>
                        <label style="font-size:12px;font-weight:600;color:var(--text-dim);display:block;margin-bottom:6px;">Provider</label>
                        <select id="byokProvider" style="width:100%;padding:9px 10px;border-radius:var(--radius-sm);background:rgba(255,255,255,0.05);border:1px solid var(--border);color:white;font-family:inherit;font-size:13px;">
                            <option value="openrouter">OpenRouter (openrouter.ai/keys)</option>
                            <option value="xai">xAI / Grok (console.x.ai)</option>
                            <option value="groq">Groq (console.groq.com/keys)</option>
                        </select>
                    </div>
                    <div>
                        <label style="font-size:12px;font-weight:600;color:var(--text-dim);display:block;margin-bottom:6px;">API Key</label>
                        <input type="password" id="byokApiKey" placeholder="sk-or-v1-… / xai-… / gsk_…" autocomplete="off" style="width:100%;padding:9px 10px;border-radius:var(--radius-sm);background:rgba(255,255,255,0.05);border:1px solid var(--border);color:white;font-family:inherit;font-size:13px;box-sizing:border-box;">
                    </div>
                    <div>
                        <label style="font-size:12px;font-weight:600;color:var(--text-dim);display:block;margin-bottom:6px;">Model <span style="font-weight:400;">(optional override)</span></label>
                        <input type="text" id="byokModel" placeholder="e.g. deepseek/deepseek-v3.2, grok-4-fast, llama-3.3-70b-versatile" autocomplete="off" style="width:100%;padding:9px 10px;border-radius:var(--radius-sm);background:rgba(255,255,255,0.05);border:1px solid var(--border);color:white;font-family:inherit;font-size:13px;box-sizing:border-box;">
                    </div>
                    <div style="display:flex;gap:8px;margin-top:6px;">
                        <button class="btn-primary" style="flex:1;" onclick="saveApiKeySettings()">Save</button>
                        <button class="btn-outline" style="flex:1;margin-top:0;" onclick="clearApiKeySettings()">Clear</button>
                    </div>
                    <div id="byokStatus" style="font-size:12px;color:var(--text-dim);line-height:1.5;"></div>
                </div>
            </div>
        </div>
    </div>

    <div id="examplesGuide" class="modal-overlay" onclick="if(event.target.id==='examplesGuide')closeExamplesGuide()">
        <div class="modal-content" style="max-width:860px; flex-direction:column; max-height:88vh;">
            <div style="padding:28px 32px; overflow-y:auto;">
                <div class="modal-header">
                    <h2 style="display:flex;align-items:center;gap:10px;">
                        <span style="display:inline-flex;align-items:center;justify-content:center;width:32px;height:32px;border-radius:10px;background:var(--accent-gradient);font-size:16px;">💬</span>
                        What Can I Ask?
                    </h2>
                    <button class="close-btn" onclick="closeExamplesGuide()">&times;</button>
                </div>

                <p style="color:var(--text-dim);font-size:13px;line-height:1.6;margin-bottom:20px;">
                    Click any question below to paste it into the chat. I analyze <b style="color:white;">historical traffic data</b> from Madrid's sensor network — not real-time feeds.
                </p>

                <!-- CATEGORY TABS -->
                <div style="display:flex;gap:6px;margin-bottom:20px;flex-wrap:wrap;" id="exCatTabs">
                    <button class="ex-tab active" onclick="showExCat('routes')">🛣️ Routes</button>
                    <button class="ex-tab" onclick="showExCat('gps')">🗺️ Routes GPS</button>
                    <button class="ex-tab" onclick="showExCat('compare')">📊 Compare</button>
                    <button class="ex-tab" onclick="showExCat('zones')">🏟️ Zones</button>
                    <button class="ex-tab" onclick="showExCat('holidays')">📅 Holidays</button>
                    <button class="ex-tab" onclick="showExCat('factors')">🌦️ Weather & Factors</button>
                    <button class="ex-tab" onclick="showExCat('places')">📍 Places & Streets</button>
                    <button class="ex-tab" onclick="showExCat('nope')" style="background:rgba(239,68,68,0.08);border-color:rgba(239,68,68,0.25);color:#f87171;">🚫 Out of Scope</button>
                </div>

                <!-- ═══════ ROUTES ═══════ -->
                <div class="ex-cat" id="ex-routes">
                    <div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
                        <span style="font-size:20px;">🛣️</span>
                        <div>
                            <h3 style="color:var(--accent-secondary);font-size:15px;font-weight:700;margin:0;">Routes & Best Times</h3>
                            <span style="font-size:11px;color:var(--text-dim);">Optimal times, access highways, commute planning</span>
                        </div>
                    </div>
                    <div style="display:flex;flex-direction:column;gap:8px;">
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Timing</span>
                            <span>What's the best time to drive from A1 to Gran Vía on a Monday?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Access</span>
                            <span>I'm coming from Barcelona, which hours should I avoid on the A2?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Route</span>
                            <span>Best time to enter Madrid from Valencia on a Friday afternoon?</span>
                        </div>
                       
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Weekend</span>
                            <span>When is the least traffic to leave Madrid on a Friday evening?</span>
                        </div>
                    </div>
                </div>

                <!-- ═══════ ROUTES GPS ═══════ -->
                <div class="ex-cat" id="ex-gps" style="display:none;">
                    <div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
                        <span style="font-size:20px;">🗺️</span>
                        <div>
                            <h3 style="color:var(--accent-secondary);font-size:15px;font-weight:700;margin:0;">Routes GPS</h3>
                            <span style="font-size:11px;color:var(--text-dim);">Get driving routes between locations displayed on the map</span>
                        </div>
                    </div>
                    <div style="display:flex;flex-direction:column;gap:8px;">
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Route</span>
                            <span>I want to go from Atocha to the airport</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Route</span>
                            <span>How can I go from Plaza de Cibeles to Casa de Campo?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Route</span>
                            <span>Show the route from Chamartín station to Retiro Park</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Route</span>
                            <span>I need to go from Gran Vía to Hospital La Paz, show me the way</span>
                        </div>
                    </div>
                </div>

                <!-- ═══════ COMPARE ═══════ -->
                <div class="ex-cat" id="ex-compare" style="display:none;">
                    <div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
                        <span style="font-size:20px;">📊</span>
                        <div>
                            <h3 style="color:var(--accent-secondary);font-size:15px;font-weight:700;margin:0;">Compare & Analyze</h3>
                            <span style="font-size:11px;color:var(--text-dim);">Side-by-side comparisons between zones, days, time slots, or years</span>
                        </div>
                    </div>
                    <div style="display:flex;flex-direction:column;gap:8px;">
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Zones</span>
                            <span>Compare traffic in M30 vs Gran Vía on weekdays</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Days</span>
                            <span>Is Monday or Friday worse for traffic on the A4?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Trends</span>
                            <span>How has traffic changed in the A1 between 2020 and 2024?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Time</span>
                            <span>Compare morning vs afternoon traffic near Atocha</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Ranking</span>
                            <span>Which access route has the most traffic on weekdays?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Seasonal</span>
                            <span>How does summer traffic compare to winter on the M30?</span>
                        </div>
                    </div>
                </div>

                <!-- ═══════ ZONES ═══════ -->
                <div class="ex-cat" id="ex-zones" style="display:none;">
                    <div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
                        <span style="font-size:20px;">🏟️</span>
                        <div>
                            <h3 style="color:var(--accent-secondary);font-size:15px;font-weight:700;margin:0;">Zones & Events</h3>
                            <span style="font-size:11px;color:var(--text-dim);">Traffic status in specific neighborhoods, stadiums, and event areas</span>
                        </div>
                    </div>
                    <div style="display:flex;flex-direction:column;gap:8px;">
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Events</span>
                            <span>How does traffic change near the Bernabéu on match days?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Zone</span>
                            <span>Which hours have the least traffic in Lavapiés?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Status</span>
                            <span>How congested is the area around Sol on a Saturday?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Sensors</span>
                            <span>Show me the most congested sensors in the M30 zone</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Area</span>
                            <span>Analyze traffic patterns in Chamberí on weekdays</span>
                        </div>
                    </div>
                </div>

                <!-- ═══════ HOLIDAYS ═══════ -->
                <div class="ex-cat" id="ex-holidays" style="display:none;">
                    <div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
                        <span style="font-size:20px;">📅</span>
                        <div>
                            <h3 style="color:var(--accent-secondary);font-size:15px;font-weight:700;margin:0;">Holidays & Calendar</h3>
                            <span style="font-size:11px;color:var(--text-dim);">Festivos, puentes, seasonal events, and their traffic impact</span>
                        </div>
                    </div>
                    <div style="display:flex;flex-direction:column;gap:8px;">
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Xmas</span>
                            <span>How does Christmas week affect traffic on the A2?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Festivo</span>
                            <span>What can you tell me about the holiday Reyes Magos?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Easter</span>
                            <span>How does Semana Santa affect traffic in Madrid?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Local</span>
                            <span>How does San Isidro affect traffic?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Bridge</span>
                            <span>How does the Puente de Diciembre affect the access routes?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">NYE</span>
                            <span>What happens with traffic on New Year's Eve in Madrid?</span>
                        </div>
                    </div>
                </div>

                <!-- ═══════ WEATHER & FACTORS ═══════ -->
                <div class="ex-cat" id="ex-factors" style="display:none;">
                    <div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
                        <span style="font-size:20px;">🌦️</span>
                        <div>
                            <h3 style="color:var(--accent-secondary);font-size:15px;font-weight:700;margin:0;">Weather & External Factors</h3>
                            <span style="font-size:11px;color:var(--text-dim);">Rain, fog, strikes, telework, COVID, and other factors that affect traffic</span>
                        </div>
                    </div>
                    <div style="display:flex;flex-direction:column;gap:8px;">
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Rain</span>
                            <span>How does the rain affect traffic in Madrid?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Fog</span>
                            <span>How does fog affect traffic on the access highways?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Snow</span>
                            <span>What happened with traffic during the Filomena snowstorm?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Strike</span>
                            <span>What happens when there are transport strikes in Madrid?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Remote</span>
                            <span>How does remote working affect Madrid traffic patterns?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">COVID</span>
                            <span>How did COVID change traffic patterns in Madrid?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Protest</span>
                            <span>How do protests and demonstrations affect Madrid traffic?</span>
                        </div>
                    </div>
                </div>

                <!-- ═══════ PLACES & STREETS ═══════ -->
                <div class="ex-cat" id="ex-places" style="display:none;">
                    <div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
                        <span style="font-size:20px;">📍</span>
                        <div>
                            <h3 style="color:var(--accent-secondary);font-size:15px;font-weight:700;margin:0;">Places, Streets & Landmarks</h3>
                            <span style="font-size:11px;color:var(--text-dim);">Locate specific parks, streets, hospitals, and landmarks within our sensor network</span>
                        </div>
                    </div>
                    <div style="display:flex;flex-direction:column;gap:8px;">
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Area</span>
                            <span>Where is Isla de Chamartín?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Street</span>
                            <span>Where is the street Calle 30?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Landmark</span>
                            <span>What traffic zone is near Hospital La Paz?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Market</span>
                            <span>How does El Rastro market affect traffic on Sundays?</span>
                        </div>
                        <div class="example-item example-good" onclick="useExample(this)">
                            <span class="example-tag good">Road</span>
                            <span>Tell me about the M-30 ring road and its tunnels</span>
                        </div>
                    </div>
                </div>

                <!-- ═══════ OUT OF SCOPE ═══════ -->
                <div class="ex-cat" id="ex-nope" style="display:none;">
                    <div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
                        <span style="font-size:20px;">🚫</span>
                        <div>
                            <h3 style="color:#ef4444;font-size:15px;font-weight:700;margin:0;">Outside My Scope</h3>
                            <span style="font-size:11px;color:var(--text-dim);">These types of questions I can't help with</span>
                        </div>
                    </div>
                    <div style="display:flex;flex-direction:column;gap:8px;">
                        <div class="example-item example-bad">
                            <span class="example-tag bad">Live</span>
                            <span>What's the traffic like right now? <em style="color:var(--text-dim);font-size:12px;">— I use historical data, not real-time</em></span>
                        </div>
                        <div class="example-item example-bad">
                            <span class="example-tag bad">Nav</span>
                            <span>Give me turn-by-turn directions to the airport <em style="color:var(--text-dim);font-size:12px;">— I'm not a GPS navigator</em></span>
                        </div>
                        <div class="example-item example-bad">
                            <span class="example-tag bad">Weather</span>
                            <span>What's the weather forecast for Madrid? <em style="color:var(--text-dim);font-size:12px;">— I know how weather affects traffic, not forecasts</em></span>
                        </div>
                        <div class="example-item example-bad">
                            <span class="example-tag bad">Transit</span>
                            <span>Which Metro line goes to the airport? <em style="color:var(--text-dim);font-size:12px;">— I only cover road traffic, not public transport</em></span>
                        </div>
                        <div class="example-item example-bad">
                            <span class="example-tag bad">Other</span>
                            <span>Best restaurants near Retiro? <em style="color:var(--text-dim);font-size:12px;">— I specialize in traffic analysis only</em></span>
                        </div>
                    </div>
                </div>

                <!-- TIP -->
                <div style="margin-top:20px; padding:12px 16px; background:rgba(59,130,246,0.06); border:1px solid rgba(59,130,246,0.15); border-radius:10px; font-size:13px; color:var(--text-dim); line-height:1.6;">
                    <b style="color:var(--info);">💡 Tip:</b> The more specific your question (zone, day of week, time range), the better my analysis will be. Click any example to paste it directly into the chat. You can ask in <b style="color:white;">English or Spanish</b>.
                </div>
            </div>
        </div>
    </div>

    <!-- HISTORY PANEL -->
    <div class="history-overlay" id="historyOverlay" onclick="closeHistory()"></div>
    <div class="history-panel" id="historyPanel">
        <div class="history-panel-header">
            <h3>💬 Chat History</h3>
            <button class="history-close-btn" onclick="closeHistory()">✕</button>
        </div>
        <div class="history-list" id="historyList">
            <div class="history-empty">No past chats yet.<br>Start a conversation to see it here.</div>
        </div>
        <div class="history-footer">
            <button class="btn-clear-history" onclick="clearAllHistory()">🗑 Clear All History</button>
        </div>
    </div>

    <div class="app-wrapper">
        <header>
            <div class="logo-area">
                <img src="/static/logoMad.png" alt="Logo" class="clickable-logo" onclick="openDataDictionary()" onerror="this.style.display='none'">
                <h1>MadTraffic <span style="background: var(--accent-gradient); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">AI</span></h1>
            </div>
            <div class="status-bar">
                <div class="status-item"><div class="dot"></div> Engine Active</div>
                <div class="status-item"><b>LLM:</b> deepseek-v3.2</div>
                <div class="status-item"><b>API:</b> REST/FastAPI</div>
                <button class="btn-how-it-works" style="margin-left: 12px;" onclick="openDataDictionary()">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"></path><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>
                    How does it work?
                </button>
                <button class="btn-how-it-works" id="btnApiKey" style="margin-left: 8px;" onclick="openApiKeySettings()" title="Use your own OpenRouter, xAI, or Groq API key">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 2l-9.6 9.6"></path><circle cx="7.5" cy="16.5" r="4.5"></circle><path d="M15.5 7.5l2 2"></path><path d="M18 5l2 2"></path></svg>
                    <span id="apiKeyBtnLabel">API Key</span>
                </button>
                <button class="btn-danger" style="margin-left: 8px;" onclick="shutdownApp()">Power Off</button>
            </div>

        </header>

        <aside class="sidebar">
        <div class="sidebar-resizer" id="chatResizer"></div>
            <div class="chat-container">
                <div style="padding:16px 24px 12px;border-bottom:1px solid var(--border);display:flex;justify-content:space-between;align-items:center;">
    
    <div style="display: flex; gap: 8px;">
        <button onclick="openExamplesGuide()" style="background:rgba(139,92,246,0.1); border:1px solid rgba(139,92,246,0.3); color:#a78bfa; padding:5px 12px; border-radius:var(--radius-sm); font-size:12px; font-weight:600; cursor:pointer; font-family:inherit; transition:all 0.2s; display:flex; align-items:center; gap:5px;" onmouseover="this.style.background='rgba(139,92,246,0.2)';this.style.borderColor='#a78bfa'" onmouseout="this.style.background='rgba(139,92,246,0.1)';this.style.borderColor='rgba(139,92,246,0.3)'">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"></path><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>
            What can I ask?
        </button>

        <button class="btn-history" onclick="openHistory()" title="Browse past conversations">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg>
            History
        </button>

        <button onclick="newChat()" style="background:rgba(255,255,255,0.05);border:1px solid var(--border);color:var(--text-dim);padding:5px 12px;border-radius:var(--radius-sm);font-size:12px;font-weight:600;cursor:pointer;font-family:inherit;transition:all 0.2s;display:flex;align-items:center;gap:5px;" onmouseover="this.style.background='rgba(255,255,255,0.1)';this.style.borderColor='white';this.style.color='white'" onmouseout="this.style.background='rgba(255,255,255,0.05)';this.style.borderColor='var(--border)';this.style.color='var(--text-dim)'">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="5" x2="12" y2="19"></line><line x1="5" y1="12" x2="19" y2="12"></line></svg>
            New Chat
        </button>
    </div>
</div>
                <div class="chat-history" id="chatHistory">
                    <div class="welcome-screen">
                        <div class="welcome-icon">
                            <video autoplay loop muted playsinline
                                   style="width:160px;height:160px;object-fit:contain;mix-blend-mode:lighten;margin-top:20px;"
                                <source src="/static/videoAnimation.mp4" type="video/mp4">
                            </video>
                        </div>
                        <h2 style="color:white; margin-bottom:12px; font-weight:700;">Welcome, Researcher</h2>
                        <p style="font-size:14px; line-height: 1.5; margin-bottom: 24px;">
                            Ask me about Madrid traffic patterns, historical sensor data, or holiday impacts.
                        </p>
                        <div style="display:flex; flex-direction:column; gap:8px; width: 100%;">
                            <button class="btn-outline" style="margin-top:0;" onclick="fillExample(1)">A1 to Gran Vía morning commute</button>
                            <button class="btn-outline" style="margin-top:0;" onclick="fillExample(2)">Saturday traffic near Bernabéu</button>
                        </div>
                    </div>
                </div>
                <div class="input-area">
                    <div class="input-wrapper">
                        <textarea id="pregunta" rows="2" placeholder="Describe a traffic scenario... or press 🎤" onkeydown="handleEnter(event)"></textarea>
                        <div class="input-actions">
                            <select id="modo">
                                <option value="basico">Basic Summary</option>
                                <option value="avanzado">Deep Analytics</option>
                            </select>
                            <button class="btn-mic" id="btnMic" onclick="toggleVoice()" title="Voice input">
                                <svg id="micIcon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"></path><path d="M19 10v2a7 7 0 0 1-14 0v-2"></path><line x1="12" y1="19" x2="12" y2="23"></line><line x1="8" y1="23" x2="16" y2="23"></line></svg>
                            </button>
                            <button class="btn-primary" id="btnEnviar" onclick="enviarConsulta()">
                                Run Query
                                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="22" y1="2" x2="11" y2="13"></line><polygon points="22 2 15 22 11 13 2 9 22 2"></polygon></svg>
                            </button>
                            <!-- Voice feedback: absolutely positioned so it never affects button layout -->
                            <div class="voice-bars" id="voiceBars" style="position:absolute;bottom:52px;left:16px;">
                                <div class="voice-bar"></div><div class="voice-bar"></div>
                                <div class="voice-bar"></div><div class="voice-bar"></div>
                                <div class="voice-bar"></div>
                            </div>
                            <span class="voice-status" id="voiceStatus" style="position:absolute;bottom:52px;left:62px;">Listening…</span>
                        </div>
                    </div>
                </div>
            </div>
        </aside>

        <main>
            <div id="map"></div>
            
            <div class="analytics-overlay" id="analyticsOverlay">
                <div class="chart-header">
                    <div class="chart-title-block">
                        <h3 id="chartTitle" style="font-size:14px; font-weight:800; text-transform:uppercase; letter-spacing:0.8px; color:white; margin:0;">Data Visualization</h3>
                        <span class="chart-subtitle" id="chartSubtitle"></span>
                    </div>
                    <div class="chart-controls">
                        <button class="chart-type-btn active" id="btnBar" onclick="switchChartType('bar')">⬛ Bar</button>
                        <button class="chart-type-btn" id="btnLine" onclick="switchChartType('line')">📈 Line</button>
                        <button onclick="document.getElementById('analyticsOverlay').style.display='none'" style="background:rgba(255,255,255,0.08); border:1px solid var(--border); color:var(--text-dim); width:26px; height:26px; border-radius:50%; cursor:pointer; display:flex; align-items:center; justify-content:center; font-size:13px; transition:0.2s; flex-shrink:0;" onmouseover="this.style.background='rgba(239,68,68,0.2)';this.style.color='#ef4444'" onmouseout="this.style.background='rgba(255,255,255,0.08)';this.style.color='var(--text-dim)'">✕</button>
                    </div>
                </div>
                <div style="height:230px; position:relative; flex-shrink:0;">
                    <canvas id="mainChart"></canvas>
                </div>
            </div>
        </main>

        <aside class="sidebar right">
            <div style="padding: 24px 24px 16px; border-bottom:1px solid var(--border);">
                <h3 style="font-size:13px; font-weight: 700; color:var(--text-dim); text-transform:uppercase; letter-spacing: 1px;">Network Sectors</h3>
            </div>
            <div class="scroll-container" id="zonasContainer">
                </div>
        </aside>
    </div>

    <script>
    // --- MODAL FUNCTIONS ---
        // --- Bring-your-own-key (BYOK) settings ---------------------------
        function openApiKeySettings() {
            document.getElementById('byokProvider').value = localStorage.getItem('byok_provider') || 'openrouter';
            document.getElementById('byokApiKey').value = localStorage.getItem('byok_api_key') || '';
            document.getElementById('byokModel').value = localStorage.getItem('byok_model') || '';
            refreshByokStatus();
            document.getElementById('apiKeySettings').classList.add('active');
        }

        function closeApiKeySettings() {
            document.getElementById('apiKeySettings').classList.remove('active');
        }

        function saveApiKeySettings() {
            const key = document.getElementById('byokApiKey').value.trim();
            if (!key) { clearApiKeySettings(false); closeApiKeySettings(); return; }
            localStorage.setItem('byok_api_key', key);
            localStorage.setItem('byok_provider', document.getElementById('byokProvider').value);
            localStorage.setItem('byok_model', document.getElementById('byokModel').value.trim());
            refreshByokStatus();
            closeApiKeySettings();
        }

        function clearApiKeySettings(closeModal = true) {
            localStorage.removeItem('byok_api_key');
            localStorage.removeItem('byok_provider');
            localStorage.removeItem('byok_model');
            document.getElementById('byokApiKey').value = '';
            refreshByokStatus();
            if (closeModal) closeApiKeySettings();
        }

        function refreshByokStatus() {
            const hasKey = !!localStorage.getItem('byok_api_key');
            const label = document.getElementById('apiKeyBtnLabel');
            const status = document.getElementById('byokStatus');
            if (label) label.textContent = hasKey ? 'Your Key ✓' : 'API Key';
            if (status) {
                status.textContent = hasKey
                    ? `Using your own ${localStorage.getItem('byok_provider') || 'openrouter'} key, stored only in this browser.`
                    : (window.__byokRequired
                        ? 'This deployment has no shared key — add yours above to chat.'
                        : 'Optional: add your own key to use your own model/quota instead of the shared one.');
            }
        }

        function byokHeaders() {
            const key = localStorage.getItem('byok_api_key');
            if (!key) return {};
            return {
                'X-LLM-Api-Key': key,
                'X-LLM-Provider': localStorage.getItem('byok_provider') || 'openrouter',
                'X-LLM-Model': localStorage.getItem('byok_model') || '',
            };
        }

        async function initByok() {
            try {
                const resp = await fetch('/health');
                const data = await resp.json();
                window.__byokRequired = !!data.byok_required;
            } catch (e) {
                window.__byokRequired = false;
            }
            refreshByokStatus();
            if (window.__byokRequired && !localStorage.getItem('byok_api_key')) {
                openApiKeySettings();
            }
        }

        function openDataDictionary() {
            const modal = document.getElementById('dataDictionary');
            modal.classList.add('active');
        }

        function closeDataDictionary() {
            const modal = document.getElementById('dataDictionary');
            modal.classList.remove('active');
        }

        function closeOnOutsideClick(event) {
            // Closes the modal if you click the dark background outside the box
            if (event.target.id === 'dataDictionary') {
                closeDataDictionary();
            }
        }

        function openExamplesGuide() {
            document.getElementById('examplesGuide').classList.add('active');
        }
        function closeExamplesGuide() {
            document.getElementById('examplesGuide').classList.remove('active');
        }
        function showExCat(cat) {
            // Hide all categories
            document.querySelectorAll('.ex-cat').forEach(el => el.style.display = 'none');
            // Deactivate all tabs
            document.querySelectorAll('.ex-tab').forEach(el => el.classList.remove('active'));
            // Show selected category
            const target = document.getElementById('ex-' + cat);
            if (target) target.style.display = 'block';
            // Activate clicked tab
            event.target.classList.add('active');
        }
        function useExample(el) {
            const spans = el.querySelectorAll('span');
            // Get the second span (the actual question text, not the tag)
            const text = spans.length > 1 ? spans[1].childNodes[0].textContent.trim() : '';
            if (text) {
                document.getElementById('pregunta').value = text;
                closeExamplesGuide();
                document.getElementById('pregunta').focus();
            }
        }
        let map, markersLayer, highlightLayer, routeLayer, mainChart;
        let allMarkers = []; 
        let currentHue = 220; 
        let currentSessionId = null;
        
        const zonaColors = {
            'norte_a1': '#ef4444', 'noreste_a2': '#10b981', 'noroeste_a6': '#3b82f6',
            'sur_a4': '#f97316', 'sur_a42': '#a855f7', 'oeste_a5': '#0ea5e9',
            'este_a3': '#ec4899', 'm30': '#22c55e', 'gran_via': '#eab308'
        };

        function getZonaColor(zona_id) {
            if (!zona_id) return '#64748b';
            if (zonaColors[zona_id]) return zonaColors[zona_id]; 
            currentHue = (currentHue + 137.5) % 360;
            zonaColors[zona_id] = `hsl(${currentHue}, 85%, 60%)`; 
            return zonaColors[zona_id];
        }

        function initMap() {
            map = L.map('map', { zoomControl: false }).setView([40.4168, -3.7038], 12);
            L.control.zoom({ position: 'bottomright' }).addTo(map);
            
            L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
                attribution: '&copy; CARTO'
            }).addTo(map);

            markersLayer = L.layerGroup().addTo(map);
            highlightLayer = L.layerGroup().addTo(map);
            routeLayer = L.layerGroup().addTo(map);

            fetch('/sensores').then(r => r.json()).then(data => {
                data.forEach(s => {
                    let marker = L.circleMarker([s.lat, s.lon], {
                        radius: 4.5, fillColor: getZonaColor(s.zona_id), color: '#1e293b',
                        weight: 1.5, fillOpacity: 0.85, zona_id: s.zona_id 
                    });

                    marker.bindTooltip(`
                        <div>
                            <strong style="color:${getZonaColor(s.zona_id)}; font-size: 14px; letter-spacing:0.5px;">${s.zona_id.toUpperCase()}</strong><br>
                            <div style="margin-top: 6px; padding-top: 6px; border-top: 1px solid rgba(255,255,255,0.1);">
                                <span style="color:#94a3b8">Lat:</span> ${s.lat.toFixed(4)}<br>
                                <span style="color:#94a3b8">Lon:</span> ${s.lon.toFixed(4)}
                            </div>
                        </div>
                    `, { direction: 'top', className: 'custom-tooltip' });

                    marker.addTo(markersLayer);
                    allMarkers.push(marker);
                });
            });
        }
        
        // --- NEW: Generate Instant Valuable Analytics based on ID ---
        // --- Zone detail cache ---
        const zoneDetailCache = {};

        async function fetchZoneDetail(zona_id) {
            if (zoneDetailCache[zona_id]) return zoneDetailCache[zona_id];
            try {
                const resp = await fetch(`/zona_detalle/${zona_id}`);
                const data = await resp.json();
                zoneDetailCache[zona_id] = data;
                return data;
            } catch(e) {
                console.error('Error fetching zone detail:', e);
                return null;
            }
        }

        function renderZoneDashboard(data, zona_nombre) {
            if (!data || !data.yearly || data.yearly.length === 0) {
                return `<div style="color:var(--text-dim);font-size:13px;padding:8px 0;">No historical data available.</div>`;
            }

            const pv = data.peak_valley || {};

            // Find most common peak/off-peak hours (mode)
            const quietCounts = {};
            const busyCounts = {};
            for (const [anio, info] of Object.entries(pv)) {
                if (info.least_traffic) quietCounts[info.least_traffic] = (quietCounts[info.least_traffic] || 0) + 1;
                if (info.most_traffic) busyCounts[info.most_traffic] = (busyCounts[info.most_traffic] || 0) + 1;
            }
            const modeQuiet = Object.entries(quietCounts).sort((a,b) => b[1]-a[1])[0];
            const modeBusy = Object.entries(busyCounts).sort((a,b) => b[1]-a[1])[0];
            const totalYears = Object.keys(pv).length;

            // Peak / off-peak summary
            let peakHtml = '';
            if (modeQuiet || modeBusy) {
                peakHtml = `<div style="display:flex;gap:8px;margin-bottom:14px;">`;
                if (modeQuiet) {
                    peakHtml += `
                    <div style="flex:1;padding:10px;border-radius:10px;background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.2);">
                        <div style="font-size:9px;text-transform:uppercase;letter-spacing:0.5px;color:#10b981;font-weight:700;margin-bottom:4px;">Least Traffic</div>
                        <div style="font-size:18px;font-weight:800;color:#10b981;font-family:'JetBrains Mono',monospace;">${modeQuiet[0]}</div>
                    </div>`;
                }
                if (modeBusy) {
                    peakHtml += `
                    <div style="flex:1;padding:10px;border-radius:10px;background:rgba(239,68,68,0.08);border:1px solid rgba(239,68,68,0.2);">
                        <div style="font-size:9px;text-transform:uppercase;letter-spacing:0.5px;color:#ef4444;font-weight:700;margin-bottom:4px;">Most Traffic</div>
                        <div style="font-size:18px;font-weight:800;color:#ef4444;font-family:'JetBrains Mono',monospace;">${modeBusy[0]}</div>
                    </div>`;
                }
                peakHtml += `</div>
                <div style="font-size:10px;color:rgba(148,163,184,0.5);margin-bottom:14px;line-height:1.3;">
                    Consistent across ${totalYears > 1 ? totalYears + ' years' : 'all years'} of workday data (Mon–Fri, 06–23h).
                </div>`;
            }

            // Horizontal range-bar chart: each bar shows Med→P90 range
            // Use a fixed scale so zones are comparable (cap at 60%)
            const absMax = Math.max(15, ...data.yearly.map(y => y.p90_ocupacion || 0)) * 1.1;

            let chartHtml = `
            <div style="font-size:10px;text-transform:uppercase;letter-spacing:0.8px;font-weight:700;color:var(--text-dim);margin-bottom:8px;">Sensor Occupancy by Year</div>
            <div style="display:flex;flex-direction:column;gap:5px;margin-bottom:8px;">`;

            for (const y of data.yearly) {
                const med = y.mediana_ocupacion || 0;
                const p90 = y.p90_ocupacion || 0;
                const medPct = (med / absMax) * 100;
                const p90Pct = (p90 / absMax) * 100;
                const barColor = med < 5 ? '#10b981' : med < 15 ? '#f59e0b' : '#ef4444';

                chartHtml += `
                <div style="display:flex;align-items:center;gap:6px;">
                    <span style="width:30px;font-size:11px;font-weight:700;font-family:'JetBrains Mono',monospace;color:var(--text-dim);text-align:right;flex-shrink:0;">${y.anio}</span>
                    <div style="flex:1;position:relative;height:14px;background:rgba(255,255,255,0.03);border-radius:4px;overflow:hidden;">
                        <div style="position:absolute;left:0;top:0;height:100%;width:${Math.max(p90Pct,1)}%;background:${barColor};opacity:0.2;border-radius:4px;"></div>
                        <div style="position:absolute;left:0;top:0;height:100%;width:${Math.max(medPct,1)}%;background:${barColor};opacity:0.85;border-radius:4px;"></div>
                        <div style="position:absolute;left:${p90Pct}%;top:1px;bottom:1px;width:2px;background:white;opacity:0.35;border-radius:1px;"></div>
                    </div>
                    <div style="width:68px;text-align:right;flex-shrink:0;line-height:1.2;">
                        <span style="font-size:12px;font-weight:800;font-family:'JetBrains Mono',monospace;color:${barColor};">${med}%</span>
                        <span style="font-size:9px;color:rgba(148,163,184,0.5);font-family:'JetBrains Mono',monospace;"> / ${p90}%</span>
                    </div>
                </div>`;
            }
            chartHtml += `</div>`;

            // Legend explaining the chart
            let legendHtml = `
            <div style="padding:8px 10px;background:rgba(255,255,255,0.02);border-radius:8px;border:1px solid rgba(255,255,255,0.05);margin-bottom:12px;font-size:10px;line-height:1.5;color:rgba(148,163,184,0.6);">
                <div style="display:flex;align-items:center;gap:6px;margin-bottom:4px;">
                    <div style="width:18px;height:8px;border-radius:2px;background:#f59e0b;opacity:0.85;flex-shrink:0;"></div>
                    <span><b style="color:#cbd5e1;">Solid bar</b> = Typical occupancy (median — half of all readings are below this value)</span>
                </div>
                <div style="display:flex;align-items:center;gap:6px;margin-bottom:4px;">
                    <div style="width:18px;height:8px;border-radius:2px;background:#f59e0b;opacity:0.2;flex-shrink:0;"></div>
                    <span><b style="color:#cbd5e1;">Faded extension</b> = Worst-case congestion (P90 — only 10% of readings exceed this)</span>
                </div>
                <div style="margin-top:4px;">
                    Color: <span style="color:#10b981;">■</span> light &lt;5%&nbsp; <span style="color:#f59e0b;">■</span> moderate 5–15%&nbsp; <span style="color:#ef4444;">■</span> heavy &gt;15%
                </div>
            </div>`;

            const deepBtn = `<button class="btn-outline" onclick="event.stopPropagation(); askAboutZone('${zona_nombre}')">✨ Deep Analysis via LLM</button>`;

            return peakHtml + chartHtml + legendHtml + deepBtn;
        }

        async function cargarZonas() {
            const resp = await fetch('/zonas');
            const zonas = await resp.json();
            const container = document.getElementById('zonasContainer');
            
            container.innerHTML = zonas.map((z, i) => `
                <div class="zone-card" id="zone-card-${z.zona_id}" onclick="focusZone('${z.zona_id}', '${z.zona_nombre}')" ondblclick="resetMap()">
                    <div class="zone-header-wrapper">
                        <div class="zone-num" style="background:${getZonaColor(z.zona_id)}">${i+1}</div>
                        <div style="flex:1">
                            <div style="font-size:14px; font-weight:700; color:white;">${z.zona_nombre}</div>
                            <div style="font-size:12px; color:var(--text-dim); margin-top:2px;">${z.n_sensores} Active Nodes</div>
                        </div>
                    </div>
                    <div class="zone-dashboard" id="dash-${z.zona_id}">
                        <div style="display:flex;align-items:center;justify-content:center;padding:16px 0;">
                            <div class="typing-indicator">
                                <div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div>
                            </div>
                        </div>
                    </div>
                </div>
            `).join('');
        }

        async function focusZone(id, name) {
            // Visual reset
            document.querySelectorAll('.zone-card').forEach(card => {
                card.style.borderColor = 'var(--border)';
                card.style.background = 'var(--bg-card)';
                let dash = card.querySelector('.zone-dashboard');
                if(dash) dash.style.display = 'none';
            });
            
            const activeCard = document.getElementById(`zone-card-${id}`);
            const dashboard = document.getElementById(`dash-${id}`);
            
            if (activeCard && dashboard) {
                activeCard.style.borderColor = getZonaColor(id);
                activeCard.style.background = 'rgba(255,255,255,0.08)';
                dashboard.style.display = 'block';

                // Fetch real data if not already loaded
                if (!zoneDetailCache[id]) {
                    const data = await fetchZoneDetail(id);
                    if (data) {
                        dashboard.innerHTML = renderZoneDashboard(data, name);
                    } else {
                        dashboard.innerHTML = '<div style="color:var(--text-dim);font-size:13px;padding:8px 0;">Failed to load data.</div>';
                    }
                } else {
                    dashboard.innerHTML = renderZoneDashboard(zoneDetailCache[id], name);
                }
            }

            // Map focus logic
            let bounds = [];
            allMarkers.forEach(m => {
                if (m.options.zona_id === id) {
                    m.setStyle({ radius: 8, weight: 2, fillOpacity: 1, opacity: 1, color: '#fff' });
                    m.bringToFront();
                    bounds.push(m.getLatLng());
                } else {
                    m.setStyle({ radius: 3, weight: 0.5, fillOpacity: 0.1, opacity: 0.15, color: '#1e293b' });
                }
            });

            if (bounds.length > 0) {
                map.flyToBounds(L.latLngBounds(bounds), { padding: [80, 80], duration: 1.2, easeLinearity: 0.25 });
            }
        }

        function resetMap() {
            map.flyTo([40.4168, -3.7038], 12, { duration: 1 });
            allMarkers.forEach(m => {
                m.setStyle({ radius: 4.5, weight: 1.5, fillOpacity: 0.85, opacity: 1, color: '#1e293b' });
            });
            document.querySelectorAll('.zone-card').forEach(card => {
                card.style.borderColor = 'var(--border)';
                card.style.background = 'var(--bg-card)';
                let dash = card.querySelector('.zone-dashboard');
                if(dash) dash.style.display = 'none';
            });
        }

        async function shutdownApp() {
            if (confirm("🛑 Are you sure you want to shut down the backend server?")) {
                document.body.innerHTML = `
                    <div style="display:flex; flex-direction:column; height:100vh; align-items:center; justify-content:center; background:var(--bg-deep); color:white;">
                        <div style="width: 60px; height: 60px; background: rgba(239, 68, 68, 0.2); border-radius: 50%; display: flex; align-items: center; justify-content: center; margin-bottom: 20px;">
                            <div style="width: 20px; height: 20px; background: var(--danger); border-radius: 50%;"></div>
                        </div>
                        <h1 style="margin-bottom:12px; font-weight: 800;">System Offline</h1>
                        <p style="color:var(--text-dim); font-size: 16px;">The backend has been safely terminated.</p>
                    </div>`;
                try { await fetch('/shutdown', { method: 'POST' }); } catch(e) {}
            }
        }

        function askAboutZone(zona_nombre) {
            document.getElementById('pregunta').value = `Analyze the historical traffic patterns, bottlenecks, and characteristics for ${zona_nombre}.`;
            enviarConsulta();
        }

        function handleEnter(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                enviarConsulta();
            }
        }

        function showLoading() {
            const history = document.getElementById('chatHistory');
            const id = 'loading-' + Date.now();
            history.innerHTML += `
                <div class="bubble bubble-bot" id="${id}" style="padding: 12px 18px;">
                    <div class="typing-indicator">
                        <div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div>
                    </div>
                </div>`;
            history.scrollTop = history.scrollHeight;
            return id;
        }

        function generateDynamicSteps(pregunta) {
            const q = pregunta.toLowerCase();
            const steps = [];

            // --- Detect entities from the question ---
            // Zones / places
            const zones = [];
            const zonePatterns = [
                [/\bgran\s*v[ií]a\b/, 'Gran Vía'], [/\bbernab[eé]u\b/, 'Bernabéu'],
                [/\bretiro\b/, 'Retiro'], [/\batocha\b/, 'Atocha'], [/\bsol\b/, 'Sol'],
                [/\bcallao\b/, 'Callao'], [/\bcibeles\b/, 'Cibeles'], [/\bazca\b/, 'Azca'],
                [/\bmoncloa\b/, 'Moncloa'], [/\bchamber[ií]\b/, 'Chamberí'],
                [/\bmalasa[ñn]a\b/, 'Malasaña'], [/\blavapiés\b/, 'Lavapiés'],
                [/\bplaza\s*de\s*castilla\b/, 'Plaza de Castilla'],
                [/\bm[\s-]*30\b/, 'M-30'], [/\bc[\s-]*30\b/, 'M-30'],
                [/\ba[\s-]*[1-6]\b/i, q.match(/a[\s-]*([1-6])/i) ? 'A-' + q.match(/a[\s-]*([1-6])/i)[1] : 'access road'],
                [/\ba[\s-]*42\b/i, 'A-42'],
            ];
            zonePatterns.forEach(([pat, name]) => { if (pat.test(q) && !zones.includes(name)) zones.push(name); });

            // Origin cities
            const cities = [];
            const cityPatterns = [
                [/\bbilbao\b/, 'Bilbao'], [/\bbarcelona\b/, 'Barcelona'], [/\bvalencia\b/, 'Valencia'],
                [/\bsevilla\b|seville\b/, 'Sevilla'], [/\bzaragoza\b/, 'Zaragoza'],
                [/\btoledo\b/, 'Toledo'], [/\bburgos\b/, 'Burgos'],
            ];
            cityPatterns.forEach(([pat, name]) => { if (pat.test(q)) cities.push(name); });

            // Time references
            const days = [];
            const dayPatterns = [
                [/\blunes\b|\bmonday\b/, 'Monday'], [/\bmartes\b|\btuesday\b/, 'Tuesday'],
                [/\bmi[eé]rcoles\b|\bwednesday\b/, 'Wednesday'], [/\bjueves\b|\bthursday\b/, 'Thursday'],
                [/\bviernes\b|\bfriday\b/, 'Friday'], [/\bs[aá]bado\b|\bsaturday\b/, 'Saturday'],
                [/\bdomingo\b|\bsunday\b/, 'Sunday'],
            ];
            dayPatterns.forEach(([pat, name]) => { if (pat.test(q)) days.push(name); });

            const hasTimeSlot = /\bmañana\b|\bmorning\b|\btarde\b|\bafternoon\b|\bevening\b|\bnoche\b|\bnight\b/.test(q);
            const hasHour = /\b\d{1,2}[:.]\d{2}\b|\b\d{1,2}\s*(?:am|pm|h)\b/.test(q);
            const hasDate = /\b\d{1,2}[\s/\-]\w+|\b\d{4}\b/.test(q);
            const isComparative = /\bcompar\b|\bvs\b|\bversus\b|\bfrente\b|\bdiferencia\b|\bdifference\b|\bevolu\b|\btrend\b/.test(q);
            const isHoliday = /\bfestiv\b|\bholiday\b|\bpuente\b|\blong\s*weekend\b|\bsemana\s*santa\b|\beaster\b|\bnavidad\b|\bchristmas\b/.test(q);
            const isOptimalTime = /\bmejor\s*hora\b|\bbest\s*time\b|\bmenos\s*tr[aá]fico\b|\bleast\s*traffic\b|\boptim\b|\bcuándo\b|\bwhen\b/.test(q);
            const isRoute = cities.length > 0 || /\bruta\b|\broute\b|\bdesde\b|\bfrom\b.*\bto\b|\bhasta\b/.test(q);

            // --- Step 1: Always start with understanding the query ---
            if (isComparative) {
                steps.push('Parsing comparison parameters...');
            } else if (isRoute) {
                steps.push('Identifying route ' + (cities.length ? 'from ' + cities[0] : '') + ' to Madrid...');
            } else if (isHoliday) {
                steps.push('Checking Madrid holiday calendar...');
            } else if (isOptimalTime) {
                steps.push('Analyzing optimal time window...');
            } else {
                steps.push('Understanding your traffic query...');
            }

            // --- Step 2: Zone/sensor resolution ---
            if (zones.length >= 2) {
                steps.push('Locating sensors in ' + zones[0] + ' and ' + zones[1] + '...');
            } else if (zones.length === 1) {
                steps.push('Locating sensors near ' + zones[0] + '...');
            } else if (isRoute && cities.length) {
                const highway = cities[0] === 'Bilbao' ? 'A-1' : cities[0] === 'Barcelona' ? 'A-2' :
                    cities[0] === 'Valencia' ? 'A-3' : cities[0] === 'Sevilla' ? 'A-4' : 'access highway';
                steps.push('Mapping ' + highway + ' access sensors...');
            } else {
                steps.push('Resolving relevant traffic zones...');
            }

            // --- Step 3: Data query ---
            if (isComparative && days.length >= 2) {
                steps.push('Querying ' + days[0] + ' vs ' + days[1] + ' datasets...');
            } else if (isComparative && hasDate) {
                steps.push('Fetching multi-year historical data...');
            } else if (days.length === 1 && hasTimeSlot) {
                steps.push('Pulling ' + days[0] + ' traffic records...');
            } else if (hasHour) {
                steps.push('Fetching hourly occupancy data...');
            } else if (isHoliday) {
                steps.push('Comparing holiday vs regular-day patterns...');
            } else {
                steps.push('Querying historical traffic records...');
            }

            // --- Step 4: Final synthesis ---
            if (isComparative) {
                steps.push('Building comparison analysis...');
            } else if (isOptimalTime) {
                steps.push('Computing lowest-traffic windows...');
            } else if (isRoute) {
                steps.push('Generating route recommendation...');
            } else {
                steps.push('Synthesizing traffic insights...');
            }

            return steps;
        }

        async function enviarConsulta() {
    const preguntaInput = document.getElementById('pregunta');
    const pregunta = preguntaInput.value.trim();
    if (!pregunta) return;

    const history = document.getElementById('chatHistory');
    const btn = document.getElementById('btnEnviar');
    
    // 1. Limpiar bienvenida sin borrar todo el DOM si es posible
    const welcome = history.querySelector('.welcome-screen');
    if (welcome) welcome.remove();

    // 2. Añadir burbuja de usuario de forma limpia
    history.insertAdjacentHTML('beforeend', `<div class="bubble bubble-user">${pregunta}</div>`);
    preguntaInput.value = '';
    btn.disabled = true;
    history.scrollTop = history.scrollHeight;

    // 3. Build the rich loading card
    const MADRID_FACTS = [
        { icon: '🚗', text: 'Madrid has over <b>3,700 active traffic sensors</b> installed across the city — one of the densest sensor networks in Europe.' },
        { icon: '🛣️', text: 'The <b>M-30 ring road</b> handles more than 170,000 vehicles per day, making it one of the busiest urban roads in Europe.' },
        { icon: '⏰', text: 'Madrid\'s rush hour peaks between <b>08:00–09:30</b> in the morning and <b>18:30–20:00</b> in the evening on workdays.' },
        { icon: '🎉', text: 'On the eve of a public holiday, outbound traffic on Madrid\'s access roads can increase by up to <b>60%</b> compared to a normal day.' },
        { icon: '⚽', text: 'On Real Madrid match days, traffic around the <b>Bernabéu</b> surges by more than <b>200%</b> compared to a regular Saturday evening.' },
        { icon: '🌧️', text: 'Rainy days increase road accident rates in Madrid by up to <b>25%</b> — and also extend average journey times by 15–20 minutes.' },
        { icon: '🏙️', text: 'Madrid\'s <b>ZBE (Zona de Bajas Emisiones)</b> — the low-emission zone in the city centre — has reduced central traffic volume by around <b>12%</b> since its launch in 2021.' },
        { icon: '📊', text: 'The sensor network generates over <b>50 million vehicle readings per month</b>. This system processes data going back to 2013.' },
        { icon: '🌞', text: '<b>June</b> is historically the busiest traffic month in Madrid — the last push before the summer exodus begins.' },
        { icon: '🚇', text: 'Madrid\'s Metro network carries about <b>700,000 passengers per day</b>, which helps keep an estimated 400,000+ car trips off the road each weekday.' },
        { icon: '🛤️', text: 'The <b>A-6 (La Coruña)</b> is consistently the most congested access road into Madrid, averaging over 100,000 vehicles/day near the city.' },
        { icon: '🕳️', text: 'The <b>M-30 tunnel system (Calle 30)</b> stretches over <b>40 km underground</b> — the longest urban tunnel network in Spain.' },
        { icon: '🏖️', text: 'During <b>Semana Santa</b>, outbound traffic on the A-4 (towards Andalucía) can <b>triple</b> compared to a normal Thursday–Friday.' },
        { icon: '🕐', text: 'The average commute time in Madrid is around <b>47 minutes</b> each way — one of the longest in Spain.' },
        { icon: '🔵', text: 'A road <b>occupancy above 15%</b> typically signals heavy congestion. At 5–15% traffic is moderate. Below 5% is free-flow — the green zone.' },
        { icon: '📡', text: 'Each inductive-loop sensor in Madrid measures <b>occupancy, intensity, and mean speed</b> every 15 minutes — around 96 readings per sensor per day.' },
        { icon: '🗓️', text: 'Madrid has <b>13 official public holidays</b> per year — 8 national + 2 regional + 3 local. Each one shows a distinct traffic signature in the data.' },
        { icon: '🚕', text: 'Madrid has about <b>16,000 licensed taxis</b> and over 10,000 VTC vehicles (Uber, Cabify) — together they contribute to roughly 8% of total vehicle flow.' },
    ];

    const stepsId  = 'steps-' + Date.now();
    const steps    = generateDynamicSteps(pregunta);
    let   factIdx  = Math.floor(Math.random() * MADRID_FACTS.length);
    let   elapsed  = 0;
    let   factSec  = 0;
    const FACT_INTERVAL = 14; // seconds per fact

    const cardHTML = `
    <div class="loading-card" id="${stepsId}" style="position:relative;">
      <button class="loading-close-btn" onclick="document.getElementById('${stepsId}').remove()">✕</button>
      <div class="loading-top">
        <div class="loading-radar-wrap">
          <canvas id="radar-${stepsId}" width="56" height="56"></canvas>
        </div>
        <div class="loading-title-block">
          <div class="loading-title-text">⚙ Analyzing Madrid Traffic Data</div>
          <div class="loading-subtitle-text" id="lsub-${stepsId}">Initializing pipeline…</div>
        </div>
        <div class="loading-timer" id="ltimer-${stepsId}">0:00</div>
      </div>
      <div class="loading-fact-panel">
        <div class="loading-fact-label">💡 Did You Know?</div>
        <div class="loading-fact-text" id="lfact-${stepsId}">${MADRID_FACTS[factIdx].icon} ${MADRID_FACTS[factIdx].text}</div>
        <div class="loading-fact-bar-wrap">
          <div class="loading-fact-bar" id="lfbar-${stepsId}" style="width:0%"></div>
        </div>
      </div>
      <div class="loading-steps" id="lsteps-${stepsId}">
        <div class="lstep active">
          <div class="lstep-icon"><div class="lstep-spinner"></div></div>
          <span>${steps[0]}</span>
        </div>
      </div>
    </div>`;

    history.insertAdjacentHTML('beforeend', cardHTML);
    // Defer scroll by one paint so the browser has laid out the card before measuring scrollHeight
    requestAnimationFrame(() => { history.scrollTop = history.scrollHeight; });

    // ── Radar canvas animation ──────────────────────────────────────────
    const radarCanvas = document.getElementById(`radar-${stepsId}`);
    let radarAngle = 0, radarRAF = null;
    if (radarCanvas) {
        const rc = radarCanvas.getContext('2d');
        const cx = 28, cy = 28, R = 24;
        function drawRadar() {
            rc.clearRect(0, 0, 56, 56);
            // rings
            [R, R*0.65, R*0.33].forEach(r => {
                rc.beginPath(); rc.arc(cx, cy, r, 0, Math.PI*2);
                rc.strokeStyle = 'rgba(139,92,246,0.18)'; rc.lineWidth = 1; rc.stroke();
            });
            // cross-hairs
            rc.strokeStyle = 'rgba(139,92,246,0.12)'; rc.lineWidth = 1;
            rc.beginPath(); rc.moveTo(cx-R, cy); rc.lineTo(cx+R, cy); rc.stroke();
            rc.beginPath(); rc.moveTo(cx, cy-R); rc.lineTo(cx, cy+R); rc.stroke();
            // sweep gradient
            const sweep = rc.createConicalGradient ? null : null; // not universal
            const sweepEnd   = radarAngle;
            const sweepStart = radarAngle - 1.3;
            const grad = rc.createLinearGradient(cx, cy, cx + R*Math.cos(sweepEnd), cy + R*Math.sin(sweepEnd));
            grad.addColorStop(0, 'rgba(139,92,246,0)');
            grad.addColorStop(1, 'rgba(139,92,246,0.55)');
            rc.beginPath();
            rc.moveTo(cx, cy);
            rc.arc(cx, cy, R, sweepStart, sweepEnd);
            rc.closePath();
            rc.fillStyle = grad;
            rc.fill();
            // sweep line
            rc.beginPath();
            rc.moveTo(cx, cy);
            rc.lineTo(cx + R*Math.cos(radarAngle), cy + R*Math.sin(radarAngle));
            rc.strokeStyle = 'rgba(139,92,246,0.9)'; rc.lineWidth = 1.5; rc.stroke();
            // blip dots (fixed positions that "light up" as line sweeps over them)
            const blips = [{a:0.8,r:0.55},{a:2.1,r:0.75},{a:3.6,r:0.45},{a:5.0,r:0.65},{a:4.2,r:0.3}];
            blips.forEach(b => {
                const diff = ((radarAngle - b.a) % (Math.PI*2) + Math.PI*2) % (Math.PI*2);
                const fade = diff < 1.5 ? Math.max(0, 1 - diff/1.5) : 0;
                if (fade > 0.05) {
                    rc.beginPath();
                    rc.arc(cx + b.r*R*Math.cos(b.a), cy + b.r*R*Math.sin(b.a), 2.5, 0, Math.PI*2);
                    rc.fillStyle = `rgba(16,185,129,${fade})`;
                    rc.fill();
                }
            });
            radarAngle = (radarAngle + 0.04) % (Math.PI*2);
            radarRAF = requestAnimationFrame(drawRadar);
        }
        drawRadar();
    }

    // ── Master tick: timer + facts + steps ─────────────────────────────
    let currentStep   = 0;
    let stepTick      = 0;
    const STEP_TICKS  = 12; // advance step every ~2.4s (200ms * 12)

    const masterInterval = setInterval(() => {
        elapsed += 0.2;
        factSec  += 0.2;
        stepTick++;

        // Timer display
        const timerEl = document.getElementById(`ltimer-${stepsId}`);
        if (timerEl) {
            const m = Math.floor(elapsed / 60);
            const s = Math.floor(elapsed % 60);
            timerEl.textContent = `${m}:${String(s).padStart(2,'0')}`;
            // Pulse red after 3 min
            if (elapsed > 180) timerEl.style.color = '#ef4444';
            else if (elapsed > 90) timerEl.style.color = '#f59e0b';
        }

        // Fact progress bar
        const pct = (factSec / FACT_INTERVAL) * 100;
        const fbar = document.getElementById(`lfbar-${stepsId}`);
        if (fbar) fbar.style.width = Math.min(pct, 100) + '%';

        // Rotate fact
        if (factSec >= FACT_INTERVAL) {
            factSec = 0;
            const factEl = document.getElementById(`lfact-${stepsId}`);
            if (factEl) {
                factEl.classList.add('fading');
                setTimeout(() => {
                    factIdx = (factIdx + 1) % MADRID_FACTS.length;
                    factEl.innerHTML = MADRID_FACTS[factIdx].icon + ' ' + MADRID_FACTS[factIdx].text;
                    factEl.classList.remove('fading');
                    const fb = document.getElementById(`lfbar-${stepsId}`);
                    if (fb) fb.style.width = '0%';
                }, 500);
            }
        }

        // Advance steps
        if (stepTick % STEP_TICKS === 0) {
            currentStep++;
            if (currentStep < steps.length) {
                const stepsDiv = document.getElementById(`lsteps-${stepsId}`);
                if (stepsDiv) {
                    // Mark previous done
                    const prev = stepsDiv.querySelector('.lstep.active');
                    if (prev) { prev.className = 'lstep done'; prev.querySelector('.lstep-icon').innerHTML = '✓'; }
                    stepsDiv.insertAdjacentHTML('beforeend', `
                        <div class="lstep active">
                            <div class="lstep-icon"><div class="lstep-spinner"></div></div>
                            <span>${steps[currentStep]}</span>
                        </div>`);
                    // Scroll steps list to bottom so latest step is always visible
                    stepsDiv.scrollTop = stepsDiv.scrollHeight;
                }
            }
        }

        // Always keep the chat scrolled to show the loading card
        history.scrollTop = history.scrollHeight;

        // Update subtitle with a rotating message
        const subEl = document.getElementById(`lsub-${stepsId}`);
        if (subEl) {
            const msgs = [
                'Querying sensor database…',
                'Running LLM pipeline…',
                'Cross-referencing historical data…',
                'Generating SQL query…',
                'Ranking results by relevance…',
                'Applying traffic models…',
                'Enriching with RAG context…',
                'Computing congestion patterns…',
            ];
            subEl.textContent = msgs[Math.floor(elapsed / 6) % msgs.length];
        }
    }, 200);

    await new Promise(resolve => setTimeout(resolve, 50));

    try {
        const resp = await fetch('/consulta', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', ...byokHeaders() },
            body: JSON.stringify({ pregunta, modo: document.getElementById('modo').value, session_id: currentSessionId })
        });

        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || 'Server error');
        if (data.session_id) currentSessionId = data.session_id;

        clearInterval(masterInterval);
        if (radarRAF) cancelAnimationFrame(radarRAF);
        
        // Eliminamos el bloque de carga ANTES de poner la respuesta
        const stepsDiv = document.getElementById(stepsId);
        if (stepsDiv) stepsDiv.remove();

        const formattedRes = marked.parse(data.respuesta || '');
        history.insertAdjacentHTML('beforeend', `<div class="bubble bubble-bot">${formattedRes}</div>`);
        history.scrollTop = history.scrollHeight;

        if (data.datos && data.datos.length > 0 && data.chart_config) {
            showMainAnalytics(data.datos, data.chart_config);
        }
        if (data.coordenadas && data.coordenadas.length > 0) {
            updateMapHighlights(data.coordenadas);
        }
        if (data.route_data) {
            drawRoute(data.route_data);
        }

    } catch (e) {
        clearInterval(masterInterval);
        if (radarRAF) cancelAnimationFrame(radarRAF);
        document.getElementById(stepsId)?.remove();
        history.insertAdjacentHTML('beforeend', `<div class="bubble bubble-bot" style="border-left-color: var(--danger);"><strong style="color:var(--danger)">Error:</strong> ${e.message}</div>`);
        if (/api key/i.test(e.message)) openApiKeySettings();
    } finally {
        btn.disabled = false;
        preguntaInput.focus();
    }
}

        // --- Shared chart state for type-switching ---
        let lastChartData = null;
        let lastChartConfig = null;

        function switchChartType(type) {
            document.querySelectorAll('.chart-type-btn').forEach(b => b.classList.remove('active'));
            document.getElementById(type === 'bar' ? 'btnBar' : 'btnLine').classList.add('active');
            if (lastChartData && lastChartConfig) {
                lastChartConfig = { ...lastChartConfig, chart_type: type };
                showMainAnalytics(lastChartData, lastChartConfig);
            }
        }

        function showMainAnalytics(datos, config) {
            lastChartData = datos;
            lastChartConfig = config;

            const overlay = document.getElementById('analyticsOverlay');
            overlay.style.display = 'block';

            // Robust canvas reuse: rely on Chart.js's internal registry instead
            // of our `mainChart` variable. If the previous Chart construction
            // threw (e.g. axis-config mismatch on doughnut), `mainChart` is
            // undefined but Chart.js still has the canvas marked as in use.
            // Chart.getChart(canvas) returns whatever instance Chart.js
            // currently has bound to the canvas, which we can then destroy.
            const canvasEl = document.getElementById('mainChart');
            const existingChart = (typeof Chart !== 'undefined' && Chart.getChart)
                ? Chart.getChart(canvasEl)
                : null;
            if (existingChart) {
                try { existingChart.destroy(); } catch (e) { /* ignore */ }
            }
            if (mainChart) {
                try { mainChart.destroy(); } catch (e) { /* ignore */ }
            }
            mainChart = null;
            const ctx = canvasEl.getContext('2d');

            const xKey = config.x_key;
            const yKey = config.y_key;
            const chartType = config.chart_type || 'bar';

            // ── Friendly human-readable labels for axes ──────────────────────
            const AXIS_LABELS = {
                hora: 'Time of Day', hour: 'Time of Day',
                mediana_ocupacion: 'Occupancy % (Median)', p50_ocupacion: 'Occupancy % (Median)',
                p90_ocupacion: 'Occupancy % (P90)',
                intensidad_media: 'Vehicles / Hour', intensidad: 'Vehicles / Hour',
                mediciones: 'Readings', n: 'Readings',
                anio: 'Year', mes: 'Month', dia_semana: 'Day of Week',
                franja_horaria: 'Time Slot', zona_id: 'Zone', zona_nombre: 'Zone',
                id: 'Sensor ID', vmed_media: 'Avg Speed (km/h)',
                media_vmed: 'Avg Speed (km/h)', media_carga: 'Road Load',
            };
            const toLabel = k => AXIS_LABELS[k] || (k||'').replace(/_/g,' ').replace(/\b\w/g, l=>l.toUpperCase());
            const yLabel  = toLabel(yKey);
            const xLabel  = toLabel(xKey);
            const ySuffix = config.y_suffix
                || (yKey && /ocupacion|ocupaci/i.test(yKey) ? '%'
                   : yKey && /vmed/i.test(yKey) ? ' km/h' : '');

            // ── Metric descriptions shown in the legend footer ───────────────
            const METRIC_DESC = {
                mediana_ocupacion : 'Median lane occupancy — the "typical" congestion level (50th percentile). Half of all sensor readings fell below this value.',
                p90_ocupacion     : 'P90 peak occupancy — congestion level exceeded only 10% of the time. Represents near-worst-case conditions.',
                intensidad_media  : 'Average number of vehicles per hour counted by sensors.',
                intensidad        : 'Vehicle count per hour at the sensor.',
                vmed_media        : 'Average measured speed of vehicles passing the sensor.',
                media_vmed        : 'Average measured speed of vehicles passing the sensor.',
                media_carga       : 'Road load — composite congestion index (occupancy × intensity).',
            };
            const metricDesc = METRIC_DESC[yKey] || null;

            // ── Day / hour / time classification ────────────────────────────
            const DAY_ORDER = {
                Monday:0, Tuesday:1, Wednesday:2, Thursday:3, Friday:4, Saturday:5, Sunday:6,
                Lunes:0, Martes:1, 'Miércoles':2, Jueves:3, Viernes:4, 'Sábado':5, Domingo:6,
                lunes:0, martes:1, miércoles:2, miercoles:2, jueves:3, viernes:4, sábado:5, sabado:5, domingo:6,
            };
            const isHourKey   = /^hora$|^hour$/i.test(xKey||'');
            const isDayKey    = /dia_semana|dayname|day_of_week/i.test(xKey||'');
            const isTimeKey   = /hora|hour|fecha|date|mes|month|anio|year/i.test(xKey||'');
            // Time-based → sort chronologically; categorical → sort by value descending
            const isSortByTime = isHourKey || isDayKey || isTimeKey;

            function parseHour(v) {
                const s = String(v??'').trim();
                const cm = s.match(/^(\d{1,2}):/); if (cm) return parseInt(cm[1],10);
                const digits = s.replace(/\D/g,''); if (!digits) return NaN;
                const n = parseInt(digits,10);
                return digits.length === 4 ? Math.floor(n/100) : n;
            }

            // Deduplicate by xKey (merge rows with same x by averaging y)
            const xMap = new Map();
            datos.forEach(d => {
                const k = String(d[xKey]??'');
                if (!xMap.has(k)) { xMap.set(k, { raw: d[xKey], ySum: 0, yCount: 0, row: d }); }
                const e = xMap.get(k);
                const yv = parseFloat(d[yKey]);
                if (!isNaN(yv)) { e.ySum += yv; e.yCount++; }
            });
            const deduped = [...xMap.values()].map(e => ({
                ...e.row,
                [xKey]: e.raw,
                [yKey]: e.yCount > 0 ? e.ySum / e.yCount : null,
            }));

            // Sort
            const sorted = [...deduped].sort((a,b) => {
                const va = a[xKey], vb = b[xKey];
                if (isDayKey) {
                    const oa = DAY_ORDER[va]??DAY_ORDER[String(va||'').toLowerCase()]??99;
                    const ob = DAY_ORDER[vb]??DAY_ORDER[String(vb||'').toLowerCase()]??99;
                    return oa - ob;
                }
                if (isHourKey) {
                    const na = parseHour(va), nb = parseHour(vb);
                    if (!isNaN(na) && !isNaN(nb)) return na - nb;
                }
                if (isTimeKey) {
                    const na = parseFloat(String(va??'').replace(/[^0-9.]/g,'')),
                          nb = parseFloat(String(vb??'').replace(/[^0-9.]/g,''));
                    if (!isNaN(na) && !isNaN(nb)) return na - nb;
                    return String(va??'').localeCompare(String(vb??''));
                }
                // Categorical → highest value first
                return (b[yKey]??0) - (a[yKey]??0);
            });

            // Format x labels
            const fmtX = v => {
                if (!isHourKey) return String(v??'');
                const h = parseHour(v);
                return isNaN(h) ? String(v??'') : String(h).padStart(2,'0')+':00';
            };

            const labels   = sorted.map(d => fmtX(d[xKey]));
            const yValues  = sorted.map(d => d[yKey] != null ? +d[yKey] : null);
            const yMax     = Math.max(...yValues.filter(v=>v!=null));
            const yMin     = Math.min(...yValues.filter(v=>v!=null));

            // ── Traffic-aware bar colours ────────────────────────────────────
            // For occupancy metrics: green (<5%) → amber (5-15%) → red (>15%)
            // For speed: inverted (higher speed = green)
            // For everything else: purple gradient by relative value
            const isOccupancy = /ocupacion|ocupaci/i.test(yKey||'');
            const isSpeed     = /vmed/i.test(yKey||'');

            function barColor(val, alpha=0.82) {
                if (val == null) return `rgba(100,116,139,${alpha})`;
                if (isOccupancy) {
                    if (val < 5)  return `rgba(16,185,129,${alpha})`;   // green – light
                    if (val < 15) return `rgba(245,158,11,${alpha})`;   // amber – moderate
                    return              `rgba(239,68,68,${alpha})`;     // red – heavy
                }
                if (isSpeed) {
                    // fast = green, slow = red
                    const ratio = yMax > yMin ? (val - yMin)/(yMax - yMin) : 0.5;
                    const r = Math.round(239 - ratio*223), g = Math.round(68 + ratio*117), b = Math.round(68);
                    return `rgba(${r},${g},${b},${alpha})`;
                }
                // Generic: light purple → vivid purple by intensity
                const ratio = yMax > yMin ? (val - yMin)/(yMax - yMin) : 0.5;
                const r = Math.round(79  + ratio*60),
                      g = Math.round(70  - ratio*22),
                      bv= Math.round(229 - ratio*83);
                return `rgba(${r},${g},${bv},${alpha})`;
            }

            // ── Build the single dataset ─────────────────────────────────────
            const isLine = chartType === 'line';

            // Area gradient for line charts
            const areaGrad = ctx.createLinearGradient(0, 0, 0, 240);
            areaGrad.addColorStop(0, 'rgba(139,92,246,0.35)');
            areaGrad.addColorStop(1, 'rgba(79,70,229,0.0)');

            const barColors       = yValues.map(v => barColor(v, 0.82));
            const barColorsHover  = yValues.map(v => barColor(v, 1.0));

            const datasets = [{
                label: yLabel,
                data: yValues,
                backgroundColor: isLine ? areaGrad : barColors,
                hoverBackgroundColor: isLine ? undefined : barColorsHover,
                borderColor: isLine ? '#8b5cf6' : barColors.map(c=>c.replace(/[\d.]+\)$/,'1)')),
                borderWidth: isLine ? 2.5 : 0,
                borderRadius: isLine ? 0 : 7,
                borderSkipped: false,
                fill: isLine,
                tension: 0.42,
                pointRadius: isLine ? 4 : 0,
                pointHoverRadius: isLine ? 7 : 0,
                pointBackgroundColor: '#8b5cf6',
                pointBorderColor: '#fff',
                pointBorderWidth: 2,
            }];

            // ── Optional P90 reference line (when yKey is median occupancy) ──
            const hasP90 = yKey === 'mediana_ocupacion' && sorted.some(d => d.p90_ocupacion != null);
            if (hasP90) {
                datasets.push({
                    label: 'P90 — near-worst-case',
                    data: sorted.map(d => d.p90_ocupacion ?? null),
                    backgroundColor: 'transparent',
                    borderColor: 'rgba(245,158,11,0.75)',
                    borderWidth: 2,
                    borderDash: [5, 4],
                    fill: false,
                    tension: 0.42,
                    pointRadius: 3,
                    pointHoverRadius: 6,
                    pointBackgroundColor: '#f59e0b',
                    pointBorderColor: '#fff',
                    pointBorderWidth: 1.5,
                    type: 'line',
                    spanGaps: true,
                });
            }

            // ── Subtitle & sort annotation ───────────────────────────────────
            const sortNote = isSortByTime ? 'ordered chronologically' : 'ordered by highest value';
            const subtitleText = `${sorted.length} data points · ${sortNote}`;

            // ── Update DOM header ────────────────────────────────────────────
            document.getElementById('chartTitle').innerText = config.title || 'Traffic Analytics';
            document.getElementById('chartSubtitle').innerText = subtitleText;

            // ── Legend footer: colour key + metric description ───────────────
            const existingFooter = document.getElementById('chartLegendFooter');
            if (existingFooter) existingFooter.remove();

            let legendHTML = '';
            if (isOccupancy && !isLine) {
                legendHTML += `
                <div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap;">
                    <span style="font-size:10px;color:#64748b;font-weight:700;text-transform:uppercase;letter-spacing:.5px;">Traffic Level:</span>
                    <span style="display:inline-flex;align-items:center;gap:4px;font-size:10px;color:#94a3b8;">
                        <span style="width:10px;height:10px;border-radius:3px;background:#10b981;display:inline-block;"></span> Light &lt;5%
                    </span>
                    <span style="display:inline-flex;align-items:center;gap:4px;font-size:10px;color:#94a3b8;">
                        <span style="width:10px;height:10px;border-radius:3px;background:#f59e0b;display:inline-block;"></span> Moderate 5–15%
                    </span>
                    <span style="display:inline-flex;align-items:center;gap:4px;font-size:10px;color:#94a3b8;">
                        <span style="width:10px;height:10px;border-radius:3px;background:#ef4444;display:inline-block;"></span> Heavy &gt;15%
                    </span>
                    ${hasP90 ? `<span style="display:inline-flex;align-items:center;gap:4px;font-size:10px;color:#94a3b8;">
                        <span style="width:14px;height:2px;background:#f59e0b;border-top:2px dashed #f59e0b;display:inline-block;"></span> P90 worst-case
                    </span>` : ''}
                </div>`;
            } else if (isSpeed && !isLine) {
                legendHTML += `
                <div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap;">
                    <span style="font-size:10px;color:#64748b;font-weight:700;text-transform:uppercase;letter-spacing:.5px;">Speed:</span>
                    <span style="display:inline-flex;align-items:center;gap:4px;font-size:10px;color:#94a3b8;">
                        <span style="width:10px;height:10px;border-radius:3px;background:#10b981;display:inline-block;"></span> Fast (free-flow)
                    </span>
                    <span style="display:inline-flex;align-items:center;gap:4px;font-size:10px;color:#94a3b8;">
                        <span style="width:10px;height:10px;border-radius:3px;background:#ef4444;display:inline-block;"></span> Slow (congested)
                    </span>
                </div>`;
            }
            if (metricDesc) {
                legendHTML += `<div style="margin-top:5px;font-size:10px;color:#64748b;line-height:1.5;">
                    <b style="color:#94a3b8;">${yLabel}:</b> ${metricDesc}
                </div>`;
            }
            if (legendHTML) {
                const footer = document.createElement('div');
                footer.id = 'chartLegendFooter';
                footer.style.cssText = 'margin-top:8px;padding:8px 10px;background:rgba(255,255,255,0.015);border:1px solid rgba(255,255,255,0.05);border-radius:8px;';
                footer.innerHTML = legendHTML;
                document.getElementById('analyticsOverlay').appendChild(footer);
            }

            // ── Keep toggle buttons in sync ──────────────────────────────────
            document.querySelectorAll('.chart-type-btn').forEach(b => b.classList.remove('active'));
            document.getElementById(isLine ? 'btnLine' : 'btnBar').classList.add('active');

            // ── Render chart ─────────────────────────────────────────────────
            // Radial chart types (doughnut, pie, polarArea, radar) don't use
            // Cartesian scales. Passing { scales: { x, y } } to them triggers
            // "Cannot read properties of undefined (reading 'axis')" because
            // Chart.js tries to initialise an x/y axis on a radial chart that
            // doesn't have them. We build the options object conditionally:
            // radial → no `scales` key at all; everything else → include it.
            const isRadial = ['doughnut', 'pie', 'polarArea', 'radar'].includes(chartType);
            mainChart = new Chart(ctx, {
                type: chartType,
                data: { labels, datasets },
                options: {
                    maintainAspectRatio: false,
                    animation: { duration: 500, easing: 'easeOutQuart' },
                    interaction: { mode: 'index', intersect: false },
                    plugins: {
                        legend: {
                            display: datasets.length > 1,
                            position: 'top',
                            align: 'end',
                            labels: {
                                color: '#94a3b8',
                                font: { family: "'Plus Jakarta Sans', sans-serif", size: 11, weight: '600' },
                                padding: 16, boxWidth: 12, boxHeight: 12,
                                usePointStyle: true, pointStyle: 'rectRounded',
                            }
                        },
                        tooltip: {
                            backgroundColor: 'rgba(6,9,19,0.97)',
                            titleFont: { family: "'Plus Jakarta Sans', sans-serif", size: 12, weight: '700' },
                            bodyFont:  { family: "'Plus Jakarta Sans', sans-serif", size: 12 },
                            padding: 14, cornerRadius: 12,
                            borderColor: 'rgba(139,92,246,0.45)', borderWidth: 1, boxPadding: 5,
                            callbacks: {
                                title: items => `${xLabel}: ${items[0].label}${config.x_suffix||''}`,
                                label: item => {
                                    const val = item.parsed.y;
                                    const fmt = val != null ? Number(val).toFixed(1) + ySuffix : '—';
                                    // Emoji traffic indicator for occupancy
                                    let icon = '';
                                    if (isOccupancy && val != null) {
                                        icon = val < 5 ? ' 🟢' : val < 15 ? ' 🟡' : ' 🔴';
                                    }
                                    return `  ${item.dataset.label}: ${fmt}${icon}`;
                                },
                                afterBody: () => []
                            }
                        }
                    },
                    ...(isRadial ? {} : {
                        scales: {
                            y: {
                                beginAtZero: true,
                                title: {
                                    display: true,
                                    text: yLabel + (ySuffix ? ` (${ySuffix.trim()})` : ''),
                                    color: '#64748b',
                                    font: { family: "'Plus Jakarta Sans', sans-serif", size: 10, weight: '600' },
                                    padding: { bottom: 6 }
                                },
                                grid: { color: 'rgba(255,255,255,0.05)', borderDash: [3,3] },
                                ticks: {
                                    color: '#64748b',
                                    font: { family: "'JetBrains Mono', monospace", size: 9 },
                                    callback: val => val + ySuffix,
                                    maxTicksLimit: 6,
                                },
                                border: { color: 'transparent' }
                            },
                            x: {
                                title: {
                                    display: true, text: xLabel,
                                    color: '#64748b',
                                    font: { family: "'Plus Jakarta Sans', sans-serif", size: 10, weight: '600' },
                                    padding: { top: 6 }
                                },
                                grid: { display: false },
                                ticks: {
                                    color: '#94a3b8',
                                    font: { family: "'Plus Jakarta Sans', sans-serif", size: 10 },
                                    maxRotation: 40, autoSkip: true, maxTicksLimit: 24,
                                },
                                border: { color: 'transparent' }
                            }
                        }
                    })
                }
            });
        }

        function updateMapHighlights(coords) {
            highlightLayer.clearLayers();
            const bounds = [];
            coords.forEach(c => {
                bounds.push([c.lat, c.lon]);
                L.circleMarker([c.lat, c.lon], { radius: 12, fillColor: 'transparent', color: '#8b5cf6', weight: 2, opacity: 0.5, dashArray: '4, 4' }).addTo(highlightLayer);
                L.circleMarker([c.lat, c.lon], { radius: 6, fillColor: '#8b5cf6', color: '#fff', weight: 2, fillOpacity: 1 }).addTo(highlightLayer);
            });
            if(bounds.length > 0) map.flyToBounds(bounds, { padding: [120, 120], maxZoom: 15, duration: 1.5 });
        }

        function drawRoute(routeData) {
            routeLayer.clearLayers();
            if (!routeData || !routeData.coords || routeData.coords.length < 2) return;

            // Layer 1: dark border/casing
            L.polyline(routeData.coords, {
                color: '#0f1423', weight: 10, opacity: 0.8, lineCap: 'round', lineJoin: 'round'
            }).addTo(routeLayer);

            // Layer 2: bright outer glow
            L.polyline(routeData.coords, {
                color: '#38bdf8', weight: 7, opacity: 0.5, lineCap: 'round', lineJoin: 'round'
            }).addTo(routeLayer);

            // Layer 3: crisp main line
            L.polyline(routeData.coords, {
                color: '#38bdf8', weight: 5, opacity: 1, lineCap: 'round', lineJoin: 'round'
            }).addTo(routeLayer);

            // Origin marker
            const originIcon = L.divIcon({
                className: '',
                html: `<div style="
                    width:28px;height:28px;border-radius:50%;
                    background:#10b981;border:3px solid #fff;
                    box-shadow:0 0 10px rgba(16,185,129,0.6),0 2px 8px rgba(0,0,0,0.4);
                    display:flex;align-items:center;justify-content:center;
                "><svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="3"><circle cx="12" cy="12" r="4"/></svg></div>`,
                iconSize: [28, 28],
                iconAnchor: [14, 14],
            });
            L.marker(routeData.origin, {icon: originIcon})
             .bindTooltip(`<strong style="color:#10b981">Origin</strong><br>${routeData.origin_name}`, {direction:'top', offset:[0,-16]})
             .addTo(routeLayer);

            // Destination marker
            const destIcon = L.divIcon({
                className: '',
                html: `<div style="
                    width:28px;height:28px;border-radius:50%;
                    background:#ef4444;border:3px solid #fff;
                    box-shadow:0 0 10px rgba(239,68,68,0.6),0 2px 8px rgba(0,0,0,0.4);
                    display:flex;align-items:center;justify-content:center;
                "><svg width="12" height="12" viewBox="0 0 24 24" fill="#fff"><path d="M12 2C8.13 2 5 5.13 5 9c0 5.25 7 13 7 13s7-7.75 7-13c0-3.87-3.13-7-7-7z"/></svg></div>`,
                iconSize: [28, 28],
                iconAnchor: [14, 14],
            });
            L.marker(routeData.destination, {icon: destIcon})
             .bindTooltip(`<strong style="color:#ef4444">Destination</strong><br>${routeData.dest_name}<br><span style="color:#38bdf8;font-weight:600">${routeData.distance_km} km · ${routeData.duration_min} min</span>`, {direction:'top', offset:[0,-16]})
             .addTo(routeLayer);

            // Fit map to route
            const bounds = L.latLngBounds(routeData.coords);
            map.flyToBounds(bounds, { padding: [80, 80], maxZoom: 14, duration: 1.5 });
        }

        function fillExample(n) {
            const texts = ["I'm coming from A1 to Gran Vía on a Monday morning, what's the best time?", "How does traffic look near the Bernabéu on match days compared to Saturdays?"];
            document.getElementById('pregunta').value = texts[n-1];
            document.getElementById('pregunta').focus();
        }

        function newChat() {
            currentSessionId = null;
            const history = document.getElementById('chatHistory');
            history.innerHTML = `
                <div class="welcome-screen">
                    <div class="welcome-icon">
                        <video autoplay loop muted playsinline
                               style="width:160px;height:160px;object-fit:contain;mix-blend-mode:lighten;margin-top:20px;"
                            <source src="/static/videoAnimation.mp4" type="video/mp4">
                        </video>
                    </div>
                    <h2 style="color:white; margin-bottom:12px; font-weight:700;">Welcome, Researcher</h2>
                    <p style="font-size:14px; line-height: 1.5; margin-bottom: 24px;">
                        Ask me about Madrid traffic patterns, historical sensor data, or holiday impacts.
                    </p>
                    <div style="display:flex; flex-direction:column; gap:8px; width: 100%;">
                        <button class="btn-outline" style="margin-top:0;" onclick="fillExample(1)">A1 to Gran Vía morning commute</button>
                        <button class="btn-outline" style="margin-top:0;" onclick="fillExample(2)">Saturday traffic near Bernabéu</button>
                    </div>
                </div>`;
            document.getElementById('analyticsOverlay').style.display = 'none';
            highlightLayer.clearLayers();
            routeLayer.clearLayers();
            // Force video autoplay after innerHTML injection
            const vid = history.querySelector('video');
            if (vid) vid.play().catch(() => {});
            document.getElementById('pregunta').focus();
        }

        // --- LÓGICA PARA REDIMENSIONAR EL CHAT ---
        const chatResizer = document.getElementById('chatResizer');
        const appWrapper = document.querySelector('.app-wrapper');
        let isResizingChat = false;

        chatResizer.addEventListener('mousedown', (e) => {
            isResizingChat = true;
            chatResizer.classList.add('is-resizing');
            document.body.style.cursor = 'col-resize';
            // Evitamos que el texto se seleccione por accidente mientras arrastras
            document.body.style.userSelect = 'none'; 
        });

        document.addEventListener('mousemove', (e) => {
            if (!isResizingChat) return;
            
            // Calculamos el nuevo ancho basado en la posición X del ratón
            let newWidth = e.clientX;
            
            // Establecemos unos límites: mínimo 300px, máximo 900px
            if (newWidth < 280) newWidth = 280;
            if (newWidth > 700) newWidth = 700;
            
            // Actualizamos la columna del grid en vivo (Chat, Mapa, Panel Derecho)
            appWrapper.style.gridTemplateColumns = `${newWidth}px minmax(0, 1fr) 360px`;
            
            // IMPORTANTE: Le decimos a Leaflet que su contenedor ha cambiado de tamaño
            // para que no se deforme el mapa
            if (map) {
                map.invalidateSize();
            }
        });

        document.addEventListener('mouseup', () => {
            if (isResizingChat) {
                isResizingChat = false;
                chatResizer.classList.remove('is-resizing');
                document.body.style.cursor = '';
                document.body.style.userSelect = '';
            }
        });
        
        // ── CHAT HISTORY PANEL ─────────────────────────────────────────
        function _fmtRelTime(isoStr) {
            if (!isoStr) return '';
            const d = new Date(isoStr);
            const now = new Date();
            const diff = Math.floor((now - d) / 1000);
            if (diff < 60) return 'just now';
            if (diff < 3600) return Math.floor(diff / 60) + 'm ago';
            if (diff < 86400) return Math.floor(diff / 3600) + 'h ago';
            if (diff < 604800) return Math.floor(diff / 86400) + 'd ago';
            return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
        }

        async function openHistory() {
            document.getElementById('historyPanel').classList.add('open');
            document.getElementById('historyOverlay').classList.add('open');
            await refreshHistoryList();
        }

        function closeHistory() {
            document.getElementById('historyPanel').classList.remove('open');
            document.getElementById('historyOverlay').classList.remove('open');
        }

        async function refreshHistoryList() {
            const list = document.getElementById('historyList');
            try {
                const resp = await fetch('/sesiones');
                const sessions = await resp.json();
                if (!sessions.length) {
                    list.innerHTML = '<div class="history-empty">No past chats yet.<br>Start a conversation to see it here.</div>';
                    return;
                }
                list.innerHTML = sessions.map(s => `
                    <div class="history-item ${s.session_id === currentSessionId ? 'active' : ''}"
                         id="hitem-${s.session_id}"
                         onclick="loadSession('${s.session_id}')">
                        <div class="history-item-title">${escapeHtml(s.title || 'Untitled chat')}</div>
                        <div class="history-item-meta">
                            <span>${_fmtRelTime(s.last_active)}</span>
                            <span class="history-item-count">${s.count || 0} msg${s.count !== 1 ? 's' : ''}</span>
                        </div>
                        <button class="history-item-del" title="Delete"
                                onclick="event.stopPropagation(); deleteSession('${s.session_id}')">✕</button>
                    </div>
                `).join('');
            } catch(e) {
                list.innerHTML = '<div class="history-empty">Could not load history.</div>';
            }
        }

        function escapeHtml(str) {
            return str.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
        }

        async function loadSession(sessionId) {
            closeHistory();
            const history = document.getElementById('chatHistory');
            try {
                const resp = await fetch(`/sesion/${sessionId}`);
                if (!resp.ok) { alert('Session not found.'); return; }
                const data = await resp.json();
                const messages = data.historial || [];

                currentSessionId = sessionId;
                history.innerHTML = '';

                for (const msg of messages) {
                    if (msg.role === 'user') {
                        history.insertAdjacentHTML('beforeend',
                            `<div class="bubble bubble-user">${escapeHtml(msg.content)}</div>`);
                    } else if (msg.role === 'assistant') {
                        const formatted = marked.parse(msg.content || '');
                        history.insertAdjacentHTML('beforeend',
                            `<div class="bubble bubble-bot">${formatted}</div>`);
                    }
                }
                history.scrollTop = history.scrollHeight;
                document.getElementById('analyticsOverlay').style.display = 'none';
                highlightLayer.clearLayers();
                routeLayer.clearLayers();
            } catch(e) {
                console.error('loadSession error:', e);
            }
        }

        async function deleteSession(sessionId) {
            await fetch(`/sesion/${sessionId}`, { method: 'DELETE' });
            if (sessionId === currentSessionId) {
                currentSessionId = null;
            }
            await refreshHistoryList();
        }

        async function clearAllHistory() {
            if (!confirm('Delete all chat history? This cannot be undone.')) return;
            try {
                const resp = await fetch('/sesiones');
                const sessions = await resp.json();
                await Promise.all(sessions.map(s => fetch(`/sesion/${s.session_id}`, { method: 'DELETE' })));
            } catch(e) { /* ignore */ }
            currentSessionId = null;
            await refreshHistoryList();
        }
        // ──────────────────────────────────────────────────────────────

        window.onload = () => { initMap(); cargarZonas(); initByok(); };

        // ── CITY PULSE — ECG canvas ────────────────────────────────────
        function initCityPulse() {
            const canvas = document.getElementById('pulseCanvas');
            if (!canvas) return;
            const ctx = canvas.getContext('2d');
            const W = canvas.width, H = canvas.height;
            // ECG-style path: flat, spike, flat
            const ecgSegment = [0,0,0,0,0,0,0,0,0.15,0.3,0.15,0,-0.1,-0.05,0,0,0.8,1,-1,0.3,0.1,0,0,0,0,0,0,0,0,0];
            const SEG = ecgSegment.length;
            let offset = 0;
            const points = new Array(W).fill(0);
            // hour-of-day traffic intensity curve (0=midnight, 23=11pm)
            const trafficCurve = [0.08,0.06,0.05,0.05,0.07,0.15,0.38,0.72,0.92,0.85,0.75,0.78,
                                  0.80,0.76,0.72,0.80,0.95,1.00,0.88,0.70,0.55,0.40,0.25,0.13];
            const hour = new Date().getHours();
            const intensity = trafficCurve[hour];

            function tick() {
                // shift left
                for (let i = 0; i < W - 1; i++) points[i] = points[i+1];
                const ecgVal = ecgSegment[offset % SEG];
                // add small noise
                const noise = (Math.random() - 0.5) * 0.06;
                points[W-1] = ecgVal * intensity + noise;
                offset++;

                ctx.clearRect(0, 0, W, H);

                // faint grid lines
                ctx.strokeStyle = 'rgba(255,255,255,0.04)';
                ctx.lineWidth = 0.5;
                for (let y = 0; y <= H; y += H/3) {
                    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
                }

                // glow trail (wider, faint)
                ctx.beginPath();
                const mid = H * 0.5;
                const amp = H * 0.42;
                for (let x = 0; x < W; x++) {
                    const y = mid - points[x] * amp;
                    x === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
                }
                ctx.strokeStyle = 'rgba(16,185,129,0.18)';
                ctx.lineWidth = 4;
                ctx.stroke();

                // sharp line on top
                ctx.beginPath();
                for (let x = 0; x < W; x++) {
                    const y = mid - points[x] * amp;
                    x === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
                }
                const grad = ctx.createLinearGradient(0, 0, W, 0);
                grad.addColorStop(0, 'rgba(16,185,129,0)');
                grad.addColorStop(0.6, 'rgba(16,185,129,0.7)');
                grad.addColorStop(1, '#10b981');
                ctx.strokeStyle = grad;
                ctx.lineWidth = 1.5;
                ctx.stroke();

                // bright tip dot
                const tipY = mid - points[W-1] * amp;
                ctx.beginPath();
                ctx.arc(W-1, tipY, 2.2, 0, Math.PI*2);
                ctx.fillStyle = '#10b981';
                ctx.shadowBlur = 8;
                ctx.shadowColor = '#10b981';
                ctx.fill();
                ctx.shadowBlur = 0;
            }
            setInterval(tick, 38); // ~26 fps — smooth but cheap
        }

        // ── VOICE INPUT — Web Speech API ──────────────────────────────
        let recognition = null;
        let isRecording = false;

        function toggleVoice() {
            if (!('webkitSpeechRecognition' in window || 'SpeechRecognition' in window)) {
                alert('Your browser does not support voice input.\nTry Chrome or Edge.');
                return;
            }
            if (isRecording) { stopVoice(); return; }
            startVoice();
        }

        function startVoice() {
            const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
            recognition = new SR();
            recognition.lang = 'en-US';
            recognition.interimResults = true;
            recognition.maxAlternatives = 1;
            recognition.continuous = false;

            recognition.onstart = () => {
                isRecording = true;
                document.getElementById('btnMic').classList.add('recording');
                document.getElementById('voiceBars').classList.add('active');
                document.getElementById('voiceStatus').classList.add('visible');
            };

            recognition.onresult = (e) => {
                let transcript = '';
                for (let i = e.resultIndex; i < e.results.length; i++) {
                    transcript += e.results[i][0].transcript;
                }
                document.getElementById('pregunta').value = transcript;
                // auto-submit when final
                if (e.results[e.results.length - 1].isFinal) {
                    stopVoice();
                    setTimeout(() => enviarConsulta(), 350);
                }
            };

            recognition.onerror = (e) => {
                console.warn('Speech error:', e.error);
                stopVoice();
                if (e.error === 'not-allowed') {
                    document.getElementById('voiceStatus').textContent = 'Mic blocked';
                    document.getElementById('voiceStatus').classList.add('visible');
                    setTimeout(() => {
                        document.getElementById('voiceStatus').classList.remove('visible');
                        document.getElementById('voiceStatus').textContent = 'Listening…';
                    }, 2500);
                }
            };

            recognition.onend = () => { stopVoice(); };
            recognition.start();
        }

        function stopVoice() {
            isRecording = false;
            if (recognition) { try { recognition.stop(); } catch(e){} recognition = null; }
            document.getElementById('btnMic').classList.remove('recording');
            document.getElementById('voiceBars').classList.remove('active');
            document.getElementById('voiceStatus').classList.remove('visible');
        }
        // ──────────────────────────────────────────────────────────────

    </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_TEMPLATE


# =====================================================================
#  MAIN
# =====================================================================

if __name__ == "__main__":
    print(f"\n{'='*60}")
    print("  🚗 TRÁFICO MADRID — Sistema de Consulta Inteligente")
    print(f"  Servidor: http://localhost:{PORT}")
    print(f"{'='*60}\n")
    
    uvicorn.run(
        "app:app",
        host=HOST,
        port=PORT,
        reload=False,
        log_level="info",
    )