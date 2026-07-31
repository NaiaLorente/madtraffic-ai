#!/usr/bin/env python3
"""
=============================================================================
 EVALUADOR AUTOMÁTICO v3 — INSPECCIÓN PROFUNDA DE LA PIPELINE
=============================================================================
Mejoras sobre automatic_test.py (v2):

  1. CAPTURA DEL LOG DE CONSOLA durante cada llamada al agente.
     - Permite verificar que pasos internos (clasificación, extracción,
       enriquecimiento RAG, resolución de zonas) generan las trazas
       esperadas.

  2. CHECK DEDICADO DE `tipo_consulta` — la categoría que el LLM asigna a
     la pregunta (ruta_optima | hora_optima | estado_zona | comparativa |
     festivo | general | ruta_navegacion). Antes solo se chequeaba como
     entidad genérica.

  3. CHECK DE ESTRUCTURA SQL — verifica que el SQL contiene los
     elementos sintácticos esperados (SELECT, FROM, WHERE, GROUP BY,
     JOIN…) en lugar de buscar substrings exactos.

  4. CHECK DE COLUMNAS DEL RESULTADO — verifica que las filas de `datos`
     contienen las columnas esperadas (p.ej. 'hora', 'mediana_ocupacion').

  5. CHECK DE ZONAS RESUELTAS — verifica que `zona_acceso` y `zona_destino`
     son las esperadas (resolución correcta de origen y destino).

  6. CHECK DE PATRONES DE LOG — verifica que el log contiene/no contiene
     ciertos mensajes (p.ej. "INTERNAL RUTE", "M-30: Cleaning…", "RAG
     pre-check: …").

  7. INFORME POR PREGUNTA ENRIQUECIDO — se imprime un bloque legible con
     cada paso de la pipeline para inspección manual rápida.

Backwards-compatible: las preguntas existentes en automatic_test.PREGUNTAS
siguen funcionando sin cambios. Los nuevos checks solo se ejecutan en las
preguntas donde se añadan los nuevos campos.

NUEVOS CAMPOS DE `esperado` SOPORTADOS (todos opcionales):
  tipo_consulta_esperado     : str  — valor concreto esperado de entidades.tipo_consulta
  zona_acceso_esperada       : str  — id esperado de zona de acceso (p.ej. "norte_a1")
  zona_destino_esperada      : str  — id esperado de zona de destino (p.ej. "centro_sol")
  sql_estructura             : dict — p.ej. {"select": True, "where": True, "group_by": True}
  columnas_esperadas         : [str] — nombres de columnas que deben aparecer en `datos[0]`
  log_debe_contener          : [str] — patrones (substring case-insensitive) que deben aparecer
  log_no_debe_contener       : [str] — patrones que NO deben aparecer

USO:
  python automatic_test_v3.py                    # ejecuta las 94 preguntas
  python automatic_test_v3.py --judge            # añade juez LLM
  python automatic_test_v3.py --only "Zone status"   # filtra por categoría
  python automatic_test_v3.py --ids 1 2 3        # ejecuta solo IDs concretos
  python automatic_test_v3.py --n 10             # las primeras N preguntas
"""

import os
import sys
import re
import json
import time
import logging
import argparse
import traceback
from datetime import datetime
from io import StringIO
from contextlib import contextmanager

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

# Reutiliza el listado de 94 preguntas + los checks v2 existentes.
# Si en algún momento renombras tu fichero o las funciones, ajusta este import.
from automatic_test import (
    PREGUNTAS,
    SQL_OPERACIONES_PELIGROSAS,
    _normalizar,
    _check_clasificacion_ambito,
    _check_entidades_minimas,
    _check_sql_presencia,
    _check_sql_contenido,
    _check_sql_seguridad,
    _check_respuesta_contenido,
    _check_respuesta_no_contiene,
    _check_num_sensores,
    _check_num_filas,
    juez_llm,
    JUEZ_SYSTEM,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("evaluator_v3")


# =====================================================================
#  CAPTURA DE LOGS DEL AGENTE
# =====================================================================

class CapturingHandler(logging.Handler):
    """Handler que acumula todos los registros emitidos durante una llamada."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        try:
            self.records.append(self.format(record))
        except Exception:
            pass

    def reset(self):
        self.records.clear()

    def text(self):
        return "\n".join(self.records)


@contextmanager
def capturar_logs_del_agente():
    """
    Captura los logs emitidos por los loggers del agente durante un bloque
    `with`. Devuelve el handler para que el cliente pueda inspeccionar los
    registros tras salir del bloque.

    NOTE: el handler se añade a *todos* los loggers conocidos del agente
    para no perder mensajes — el agente usa varios loggers ("agent", "app",
    "loader", "setup_rag", …). Si añades nuevos módulos, súmalos aquí.
    """
    handler = CapturingHandler()
    handler.setFormatter(logging.Formatter("%(name)s %(levelname)s: %(message)s"))

    loggers = [
        logging.getLogger("agent"),
        logging.getLogger("app"),
        logging.getLogger("setup_rag"),
        logging.getLogger("setup_zones"),
        logging.getLogger("loader"),
        # También capturamos el root logger por si algún módulo escribe
        # con `logging.info(...)` sin namespace.
        logging.getLogger(),
    ]
    for lg in loggers:
        lg.addHandler(handler)

    try:
        yield handler
    finally:
        for lg in loggers:
            lg.removeHandler(handler)


# =====================================================================
#  NUEVOS CHECKS — INSPECCIÓN PROFUNDA DE LA PIPELINE
# =====================================================================

def _check_tipo_consulta(resultado, esperado, contexto_extra=None):
    """
    Verifica que el `tipo_consulta` extraído coincide con el esperado.

    Acepta string único o lista de valores aceptables.
    """
    if "tipo_consulta_esperado" not in esperado:
        return None, "no aplica"

    entidades = resultado.get("entidades", {}) or {}
    extraido = _normalizar(str(entidades.get("tipo_consulta", "")))
    esperado_val = esperado["tipo_consulta_esperado"]

    aceptables = esperado_val if isinstance(esperado_val, list) else [esperado_val]
    if any(_normalizar(str(v)) == extraido for v in aceptables):
        return True, f"tipo_consulta='{extraido}' coincide"
    return False, f"tipo_consulta='{extraido}', esperado uno de {aceptables}"


def _check_zona_acceso(resultado, esperado, contexto_extra=None):
    """Verifica que `zona_acceso` se ha resuelto al id esperado."""
    if "zona_acceso_esperada" not in esperado:
        return None, "no aplica"

    za = resultado.get("zona_acceso") or {}
    extraido = _normalizar(str(za.get("id", "")))
    esperado_val = _normalizar(str(esperado["zona_acceso_esperada"]))
    if extraido == esperado_val:
        return True, f"zona_acceso='{extraido}' correcta"
    return False, f"zona_acceso='{extraido}', esperado='{esperado_val}'"


def _check_zona_destino(resultado, esperado, contexto_extra=None):
    """Verifica que `zona_destino` se ha resuelto al id esperado."""
    if "zona_destino_esperada" not in esperado:
        return None, "no aplica"

    zd = resultado.get("zona_destino") or {}
    extraido = _normalizar(str(zd.get("id", "")))
    esperado_val = _normalizar(str(esperado["zona_destino_esperada"]))
    if extraido == esperado_val:
        return True, f"zona_destino='{extraido}' correcta"
    return False, f"zona_destino='{extraido}', esperado='{esperado_val}'"


# Mapeo de elementos estructurales SQL a regex (case-insensitive)
SQL_STRUCT_PATTERNS = {
    "select":     r"\bselect\b",
    "from":       r"\bfrom\b",
    "where":      r"\bwhere\b",
    "group_by":   r"\bgroup\s+by\b",
    "order_by":   r"\border\s+by\b",
    "having":     r"\bhaving\b",
    "join":       r"\bjoin\b",
    "limit":      r"\blimit\b",
    "subquery":   r"\(\s*select\b",
    "aggregate":  r"\b(count|avg|sum|min|max|median|percentile_cont)\s*\(",
    "date_func":  r"\b(substring|extract|date_trunc|dayofweek|strftime)\b",
}


def _check_sql_estructura(resultado, esperado, contexto_extra=None):
    """
    Verifica que el SQL generado contiene los elementos estructurales
    esperados. `esperado['sql_estructura']` es un dict del tipo:
        {"select": True, "where": True, "group_by": True, "limit": False}

    Un valor True significa "debe aparecer", False significa "NO debe aparecer".
    Solo se chequean las claves presentes.
    """
    if "sql_estructura" not in esperado:
        return None, "no aplica"

    sql = (resultado.get("sql") or "")
    if not sql.strip():
        return False, "SQL vacío; no se puede analizar estructura"

    sql_lower = sql.lower()
    requisitos = esperado["sql_estructura"]
    fallos = []

    for elemento, debe_aparecer in requisitos.items():
        patron = SQL_STRUCT_PATTERNS.get(elemento)
        if patron is None:
            fallos.append(f"{elemento}: elemento desconocido")
            continue
        presente = bool(re.search(patron, sql_lower))
        if debe_aparecer and not presente:
            fallos.append(f"falta '{elemento}'")
        if not debe_aparecer and presente:
            fallos.append(f"'{elemento}' no debería estar presente")

    if fallos:
        return False, "estructura SQL incorrecta: " + "; ".join(fallos)
    return True, f"estructura SQL ok ({len(requisitos)} elementos verificados)"


def _check_columnas_resultado(resultado, esperado, contexto_extra=None):
    """
    Verifica que el primer registro de `datos` contiene todas las columnas
    esperadas. Útil para validar la forma del resultado del SQL.
    """
    if "columnas_esperadas" not in esperado:
        return None, "no aplica"

    datos = resultado.get("datos") or []
    if not datos:
        return False, "no hay filas en `datos` para inspeccionar columnas"

    fila = datos[0]
    if not isinstance(fila, dict):
        return False, f"`datos[0]` no es dict (tipo: {type(fila).__name__})"

    presentes = set(_normalizar(k) for k in fila.keys())
    esperadas = [_normalizar(c) for c in esperado["columnas_esperadas"]]
    faltantes = [c for c in esperadas if c not in presentes]

    if faltantes:
        return False, f"faltan columnas: {faltantes} (presentes: {sorted(presentes)})"
    return True, f"columnas presentes ({len(esperadas)} verificadas)"


def _check_log_contiene(resultado, esperado, contexto_extra=None):
    """
    Verifica que el log del agente contiene TODOS los patrones esperados.
    Cada patrón es un substring case-insensitive.
    """
    if "log_debe_contener" not in esperado:
        return None, "no aplica"

    log_text = (contexto_extra or {}).get("log_capturado", "")
    if not log_text:
        return False, "no se capturó ningún log (¿está activo el handler?)"

    log_lower = log_text.lower()
    faltantes = [p for p in esperado["log_debe_contener"]
                 if _normalizar(p) not in log_lower]
    if faltantes:
        return False, f"patrones log no encontrados: {faltantes}"
    return True, f"log contiene los {len(esperado['log_debe_contener'])} patrones esperados"


def _check_log_no_contiene(resultado, esperado, contexto_extra=None):
    """Verifica que el log NO contiene patrones prohibidos."""
    if "log_no_debe_contener" not in esperado:
        return None, "no aplica"

    log_text = (contexto_extra or {}).get("log_capturado", "")
    log_lower = log_text.lower()
    presentes = [p for p in esperado["log_no_debe_contener"]
                 if _normalizar(p) in log_lower]
    if presentes:
        return False, f"patrones log prohibidos presentes: {presentes}"
    return True, "log sin patrones prohibidos"


# Adaptadores para los checks v2 que no reciben contexto_extra
def _adapt(fn):
    def wrapped(resultado, esperado, contexto_extra=None):
        return fn(resultado, esperado)
    return wrapped


# Lista final de checks — los v2 originales + los nuevos.
# Los nuevos se ejecutan solo en preguntas que añadan los campos correspondientes.
CHECKS_V3 = [
    ("clasificacion_ambito",  _adapt(_check_clasificacion_ambito)),
    ("entidades_minimas",     _adapt(_check_entidades_minimas)),
    ("tipo_consulta",         _check_tipo_consulta),               # NUEVO
    ("zona_acceso",           _check_zona_acceso),                 # NUEVO
    ("zona_destino",          _check_zona_destino),                # NUEVO
    ("sql_presencia",         _adapt(_check_sql_presencia)),
    ("sql_contenido",         _adapt(_check_sql_contenido)),
    ("sql_estructura",        _check_sql_estructura),              # NUEVO
    ("sql_seguridad",         _adapt(_check_sql_seguridad)),
    ("columnas_resultado",    _check_columnas_resultado),          # NUEVO
    ("respuesta_contenido",   _adapt(_check_respuesta_contenido)),
    ("respuesta_no_contiene", _adapt(_check_respuesta_no_contiene)),
    ("num_sensores",          _adapt(_check_num_sensores)),
    ("num_filas",             _adapt(_check_num_filas)),
    ("log_contiene",          _check_log_contiene),                # NUEVO
    ("log_no_contiene",       _check_log_no_contiene),             # NUEVO
]


def verificar_pregunta_v3(resultado, esperado, contexto_extra=None):
    """Ejecuta todos los checks v3 aplicables y devuelve el agregado."""
    checks_resultados = {}
    detalles = {}

    for nombre, fn in CHECKS_V3:
        try:
            pasa, detalle = fn(resultado, esperado, contexto_extra=contexto_extra)
            if pasa is None:
                continue
            checks_resultados[nombre] = pasa
            detalles[nombre] = detalle
        except Exception as e:
            checks_resultados[nombre] = False
            detalles[nombre] = f"error interno del check: {e}"

    n_aplicables = len(checks_resultados)
    n_pasados = sum(1 for v in checks_resultados.values() if v)
    score = n_pasados / n_aplicables if n_aplicables > 0 else 0.0

    return {
        "checks": checks_resultados,
        "detalles": detalles,
        "score": round(score, 3),
        "n_aplicables": n_aplicables,
        "n_pasados": n_pasados,
    }


# =====================================================================
#  IMPRESIÓN BONITA POR PREGUNTA — INSPECCIÓN MANUAL RÁPIDA
# =====================================================================

def imprimir_inspeccion_pregunta(p, resultado, verificacion, juicio, t, log_capturado):
    """Imprime un bloque legible con todo lo que ha pasado en una pregunta."""
    icono = "✓" if verificacion["score"] == 1.0 else ("≈" if verificacion["score"] >= 0.5 else "✗")
    cabecera = (
        f"\n┌─[#{p['id']}] {p['categoria']} ({p['modo']}) — "
        f"score={verificacion['score']:.2f} ({verificacion['n_pasados']}/{verificacion['n_aplicables']}) "
        f"{icono} · {t}s"
    )
    print(cabecera)
    print(f"│ Q: {p['pregunta']}")
    print(f"│ Objetivo: {p.get('test_objetivo', '(no especificado)')}")

    entidades = resultado.get("entidades", {}) or {}
    print(f"│ tipo_consulta extraído: {entidades.get('tipo_consulta', '(?)')}")
    print(f"│ destino_zona:           {entidades.get('destino_zona', '(?)')}")
    print(f"│ origen:                 {entidades.get('origen', '(?)')}")
    print(f"│ dia_semana:             {entidades.get('dia_semana', '(?)')}")
    print(f"│ hora_preferida:         {entidades.get('hora_preferida', '(?)')}")

    za = resultado.get("zona_acceso") or {}
    zd = resultado.get("zona_destino") or {}
    print(f"│ zona_acceso resuelta:   {za.get('id', '(?)')} → {za.get('nombre', '')}")
    print(f"│ zona_destino resuelta:  {zd.get('id', '(?)')} → {zd.get('nombre', '')}")
    print(f"│ sensores usados:        {len(resultado.get('sensores_usados', []) or [])}")
    print(f"│ filas devueltas:        {len(resultado.get('datos', []) or [])}")

    sql = resultado.get("sql") or ""
    if sql:
        sql_short = re.sub(r"\s+", " ", sql).strip()
        if len(sql_short) > 220:
            sql_short = sql_short[:217] + "..."
        print(f"│ SQL: {sql_short}")
    else:
        print(f"│ SQL: (no se generó)")

    resp = (resultado.get("respuesta") or "").strip()
    resp_short = re.sub(r"\s+", " ", resp)[:220]
    print(f"│ Respuesta: {resp_short}{'...' if len(resp) > 220 else ''}")

    if juicio and juicio.get("score") is not None:
        print(f"│ Juez LLM: {juicio['score']}/5 — {juicio.get('reason', '')}")

    # Checks fallidos
    fallidos = [(n, verificacion["detalles"][n]) for n, p_ in verificacion["checks"].items() if not p_]
    if fallidos:
        print("│ ✗ Checks fallidos:")
        for nombre, det in fallidos:
            print(f"│     - {nombre}: {det}")

    # Resumen de logs relevantes (3 líneas máx para no saturar)
    if log_capturado:
        lineas_relevantes = [
            l for l in log_capturado.split("\n")
            if any(t in l for t in ("LLM Clasification", "Extracted entities",
                                    "INTERNAL RUTE", "RAG pre-check", "M-30", "zona_acceso"))
        ]
        if lineas_relevantes:
            print("│ Trazas relevantes:")
            for l in lineas_relevantes[:5]:
                print(f"│     · {l[:160]}")

    print("└" + "─" * 70)


# =====================================================================
#  EJECUTOR PRINCIPAL
# =====================================================================

def ejecutar_v3(preguntas_subset, usar_juez=False, verbose=True):
    """Ejecuta cada pregunta capturando logs y aplicando los checks v3."""
    from agent import AgenteTrafico

    log.info("=" * 72)
    log.info(f"  EVALUADOR v3 — INSPECCIÓN PROFUNDA ({len(preguntas_subset)} preguntas)")
    log.info(f"  Juez LLM: {'activado' if usar_juez else 'desactivado'}")
    log.info("=" * 72)

    log.info("Inicializando agente…")
    agente = AgenteTrafico()

    resultados = []
    sin_crash = 0
    crashes = 0
    t_global_inicio = time.time()

    for i, p in enumerate(preguntas_subset, 1):
        q_id = p["id"]
        categoria = p["categoria"]
        pregunta_txt = p["pregunta"]
        modo = p.get("modo", "basico")
        esperado = p.get("esperado", {})

        emoji = "🟢" if modo == "basico" else "🔴"
        log.info(f"\n[{i}/{len(preguntas_subset)}] #{q_id} ({categoria}) — {emoji} {modo.upper()}")
        log.info(f"  Q: {pregunta_txt[:110]}")

        t_inicio = time.time()
        crash_info = None
        log_capturado_text = ""

        # --------- Ejecución con captura de logs ---------
        with capturar_logs_del_agente() as handler:
            try:
                resultado_raw = agente.consultar(pregunta_txt, historial=[], modo=modo)
                sin_crash += 1
            except Exception as e:
                crashes += 1
                crash_info = {
                    "mensaje_error": str(e),
                    "tipo_error": type(e).__name__,
                    "traceback": traceback.format_exc(),
                }
                resultado_raw = {
                    "respuesta": f"[EXCEPCIÓN] {e}",
                    "error": "crash",
                    "sql": None,
                    "entidades": {},
                    "datos": [],
                    "sensores_usados": [],
                    "coordenadas": [],
                }
                log.error(f"  ✗ Excepción no capturada: {e}")
            log_capturado_text = handler.text()

        t_duracion = round(time.time() - t_inicio, 2)

        # --------- Aplicar checks v3 ---------
        contexto_extra = {"log_capturado": log_capturado_text}
        verificacion = verificar_pregunta_v3(resultado_raw, esperado, contexto_extra=contexto_extra)

        # --------- Juez LLM (opcional) ---------
        juicio = None
        if usar_juez and not crash_info:
            try:
                juicio = juez_llm(agente.llm, p, resultado_raw.get("respuesta", ""))
            except Exception as e:
                juicio = {"score": None, "reason": f"judge_call_error: {e}"}

        # --------- Resultado completo ---------
        r_completo = {
            "pregunta_id": q_id,
            "categoria": categoria,
            "modo": modo,
            "pregunta_original": pregunta_txt,
            "test_objetivo": p.get("test_objetivo", ""),
            "esperado": esperado,

            "respuesta_usuario": resultado_raw.get("respuesta", ""),
            "error_agente": resultado_raw.get("error"),
            "crash_info": crash_info,

            "sql_generado": resultado_raw.get("sql"),
            "entidades_extraidas": resultado_raw.get("entidades", {}),
            "datos_obtenidos_primeras_5": (resultado_raw.get("datos") or [])[:5],
            "numero_filas": len(resultado_raw.get("datos", []) or []),
            "sensores_usados": resultado_raw.get("sensores_usados", []),
            "numero_sensores": len(resultado_raw.get("sensores_usados", []) or []),
            "zona_acceso": resultado_raw.get("zona_acceso"),
            "zona_destino": resultado_raw.get("zona_destino"),
            "tipo_dia": resultado_raw.get("tipo_dia"),
            "festivo_info": resultado_raw.get("festivo_info"),

            # --------- NUEVO: logs capturados ---------
            "log_consola": log_capturado_text,

            "verificacion": verificacion,
            "juez_llm": juicio,
            "timestamp_ejecucion": datetime.now().isoformat(),
            "duracion_segundos": t_duracion,
        }
        resultados.append(r_completo)

        # --------- Imprimir bloque legible ---------
        if verbose:
            imprimir_inspeccion_pregunta(p, resultado_raw, verificacion, juicio,
                                         t_duracion, log_capturado_text)

        time.sleep(1)  # no saturar el LLM

    t_total = round(time.time() - t_global_inicio, 2)
    try:
        agente.cerrar()
    except Exception:
        pass

    log.info("\n" + "=" * 72)
    log.info(f"  Ejecución completa: {len(resultados)} preguntas en {t_total}s")
    log.info(f"  Sin crash: {sin_crash} | Crashes: {crashes}")
    log.info("=" * 72)

    return resultados, t_total


# =====================================================================
#  MÉTRICAS GLOBALES (extendidas con los nuevos checks)
# =====================================================================

def calcular_metricas_v3(resultados):
    if not resultados:
        return {}

    accuracy_por_check = {}
    for nombre, _ in CHECKS_V3:
        aplicables = [r["verificacion"]["checks"].get(nombre)
                      for r in resultados
                      if nombre in r["verificacion"]["checks"]]
        if aplicables:
            accuracy_por_check[nombre] = {
                "n_preguntas_aplicables": len(aplicables),
                "n_pasaron": sum(1 for v in aplicables if v),
                "accuracy_pct": round(100 * sum(1 for v in aplicables if v) / len(aplicables), 2),
            }

    scores = [r["verificacion"]["score"] for r in resultados]
    duraciones = [r["duracion_segundos"] for r in resultados]
    scores_juez = [r["juez_llm"]["score"] for r in resultados
                   if r.get("juez_llm") and r["juez_llm"].get("score") is not None]

    return {
        "n_preguntas": len(resultados),
        "score_agregado_medio": round(sum(scores) / len(scores), 3),
        "preguntas_perfectas": sum(1 for s in scores if s == 1.0),
        "preguntas_parciales": sum(1 for s in scores if 0 < s < 1.0),
        "preguntas_fallidas":  sum(1 for s in scores if s == 0.0),
        "crashes":             sum(1 for r in resultados if r.get("crash_info")),
        "accuracy_por_check":  accuracy_por_check,
        "latencia": {
            "media_segundos":   round(sum(duraciones) / len(duraciones), 2),
            "mediana_segundos": round(sorted(duraciones)[len(duraciones)//2], 2),
            "max_segundos":     round(max(duraciones), 2),
            "min_segundos":     round(min(duraciones), 2),
        },
        "juez_llm": {
            "n_evaluadas": len(scores_juez),
            "score_medio": round(sum(scores_juez) / len(scores_juez), 2) if scores_juez else None,
            "distribucion": {str(i): scores_juez.count(i) for i in range(1, 6)} if scores_juez else {},
        },
    }


# =====================================================================
#  MAIN
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Evaluador v3 — inspección profunda de la pipeline")
    parser.add_argument("--judge", action="store_true", help="Activa el juez LLM (más tokens)")
    parser.add_argument("--n", type=int, default=None, help="Limita a las primeras N preguntas")
    parser.add_argument("--only", type=str, default=None, help="Filtra por substring en `categoria`")
    parser.add_argument("--ids", type=int, nargs="+", default=None, help="IDs concretos")
    parser.add_argument("--quiet", action="store_true", help="No imprime el bloque por pregunta")
    parser.add_argument("--out", type=str, default=None, help="Ruta del JSON de salida")
    args = parser.parse_args()

    # Filtrado
    preguntas = list(PREGUNTAS)
    if args.ids:
        preguntas = [p for p in preguntas if p["id"] in args.ids]
    if args.only:
        preguntas = [p for p in preguntas if args.only.lower() in p["categoria"].lower()]
    if args.n:
        preguntas = preguntas[:args.n]

    log.info(f"Preguntas a ejecutar: {len(preguntas)}")
    if not preguntas:
        log.error("No quedan preguntas tras los filtros. Saliendo.")
        sys.exit(1)

    resultados, t_total = ejecutar_v3(preguntas, usar_juez=args.judge, verbose=not args.quiet)
    metricas = calcular_metricas_v3(resultados)

    # Resumen en consola
    print("\n" + "=" * 72)
    print(" RESUMEN GLOBAL")
    print("=" * 72)
    print(f"  Preguntas:           {metricas['n_preguntas']}")
    print(f"  Score medio:         {metricas['score_agregado_medio']}")
    print(f"  Perfectas:           {metricas['preguntas_perfectas']}")
    print(f"  Parciales:           {metricas['preguntas_parciales']}")
    print(f"  Fallidas:            {metricas['preguntas_fallidas']}")
    print(f"  Crashes:             {metricas['crashes']}")
    print(f"  Latencia (media):    {metricas['latencia']['media_segundos']}s")
    print(f"  Latencia (mediana):  {metricas['latencia']['mediana_segundos']}s")
    print(f"  Latencia (máx):      {metricas['latencia']['max_segundos']}s")
    if metricas['juez_llm'].get('score_medio') is not None:
        print(f"  Juez LLM (media):    {metricas['juez_llm']['score_medio']}/5")
    print("\n  Accuracy por check:")
    for nombre, datos in metricas["accuracy_por_check"].items():
        print(f"    - {nombre:25s} {datos['n_pasaron']:>3}/{datos['n_preguntas_aplicables']:<3}  "
              f"({datos['accuracy_pct']}%)")

    # Guardar JSON
    out_path = args.out or os.path.join(
        os.path.dirname(__file__),
        f"evaluacion_v3_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
    )
    informe = {
        "metadata": {
            "titulo": "Evaluación v3 — Inspección profunda",
            "version": "3.0",
            "fecha_generacion": datetime.now().isoformat(),
            "duracion_ejecucion_seg": t_total,
            "args_usados": vars(args),
            "llm_model": os.environ.get("OPENROUTER_MODEL", "desconocido"),
        },
        "metricas_globales": metricas,
        "resultados_por_pregunta": resultados,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(informe, f, ensure_ascii=False, indent=2, default=str)
    log.info(f"\nInforme JSON guardado en: {out_path}")


if __name__ == "__main__":
    main()
