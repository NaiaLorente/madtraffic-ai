#!/usr/bin/env python3

import os
import json
import re
import logging
from contextvars import ContextVar
from datetime import date, timedelta
from typing import Optional, Literal
from dateutil.easter import easter
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
import duckdb
import chromadb

# ---------------------------------------------------------------------------
# LangChain imports (structured output + LCEL pipelines + LangSmith tracing)
# ---------------------------------------------------------------------------
from pydantic import BaseModel, Field, ConfigDict
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

# `@traceable` from `langsmith` is the official way to add LangSmith tracing
# to plain-Python functions (like our ChromaDB retriever calls). If the
# langsmith package isn't installed, we fall back to a no-op decorator so
# the rest of the module keeps working.
try:
    from langsmith import traceable
except ImportError:
    def traceable(*args, **kwargs):  # type: ignore
        """No-op fallback when langsmith is not installed."""
        def decorator(fn):
            return fn
        # Support both @traceable and @traceable(...) call patterns
        if args and callable(args[0]):
            return args[0]
        return decorator

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DB_PATH = os.environ.get("DB_PATH", os.path.join(os.path.dirname(__file__), "data", "trafico_madrid.duckdb"))
CHROMA_PATH = os.environ.get("CHROMA_PATH", os.path.join(os.path.dirname(__file__), "data", "chroma_db"))

# Multilingual embedder so Spanish-only context docs (ctx_niebla_viento,
# ctx_lluvia, ctx_manifestaciones_eventos, ...) embed properly alongside
# English queries. The default chroma model (all-MiniLM-L6-v2) is
# English-only and produces noisy vectors for Spanish text.
#
# CRITICAL: this must match the model used by setup_rag.py at collection
# creation time. setup_rag.py records the model name in the collection's
# metadata under "embedding_model", and this module logs a loud warning
# if it sees a mismatch. If you change the model, re-run setup_rag.py.
RAG_EMBEDDING_MODEL = os.environ.get(
    "RAG_EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"
)


class _RemoteInferenceEmbeddingFunction:
    """ChromaDB-compatible embedding function backed by HF's free Inference
    API instead of an in-process model.

    Numerically verified to match local sentence-transformers inference for
    this model (cosine similarity ~0.9999999 in spot checks) — the API runs
    the same sentence-transformers pipeline server-side, so retrieval
    quality is unaffected. Trades a network round-trip per query for
    avoiding the ~700MB+ RAM cost of loading PyTorch + the model in-process,
    which matters for memory-constrained deployments. See
    RAG_EMBEDDING_BACKEND on _build_rag_embedding_function().
    """

    def __init__(self, model_name: str, token: Optional[str] = None):
        from huggingface_hub import InferenceClient
        self._client = InferenceClient(token=token or None)
        # Unlike SentenceTransformer(), the Inference API needs the fully
        # qualified repo id — it doesn't auto-prepend the org namespace.
        self._model_name = model_name if "/" in model_name else f"sentence-transformers/{model_name}"

    def __call__(self, input):
        import numpy as np
        return [
            np.asarray(self._client.feature_extraction(text, model=self._model_name), dtype=np.float32)
            for text in input
        ]

    def name(self):
        return f"remote-hf-inference:{self._model_name}"


def _build_rag_embedding_function():
    """Build the chroma embedding function.

    RAG_EMBEDDING_BACKEND selects how:
      - "local" (default): loads the model in-process via sentence-
        transformers. Fast, no network dependency, but costs ~700MB+ RAM
        (PyTorch + model weights) — fine for local dev/evaluation.
      - "remote": calls HF's free Inference API instead. Near-zero RAM,
        at the cost of a network round-trip per query. Used for the
        memory-constrained deployed instance.
    """
    backend = os.environ.get("RAG_EMBEDDING_BACKEND", "local").lower()

    if backend == "remote":
        return _RemoteInferenceEmbeddingFunction(
            model_name=RAG_EMBEDDING_MODEL,
            token=os.environ.get("HF_TOKEN"),
        )

    # Imports lazily so that environments which only need the LLM client
    # (and not RAG) don't pay the sentence-transformers import cost.
    from chromadb.utils import embedding_functions
    try:
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=RAG_EMBEDDING_MODEL
        )
    except Exception as e:
        # The most likely failure mode is a missing optional dep.
        raise RuntimeError(
            f"Could not load RAG embedder {RAG_EMBEDDING_MODEL!r}: {e}. "
            f"Install with: pip install sentence-transformers"
        ) from e

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "")

# ---------------------------------------------------------------------------
# Bring-your-own-key (BYOK) support.
#
# Public deployments (e.g. the HF Space) don't ship with a server-side
# OPENROUTER_API_KEY — instead each browser supplies its own OpenRouter or
# xAI key, which app.py registers here for the duration of that request via
# set_request_llm_override(). _build_chat_model() (below) prefers this
# override over the server's own key whenever one is present.
#
# This is a ContextVar rather than a global, so it is isolated per asyncio
# task: concurrent requests from different users never see each other's key.
# ---------------------------------------------------------------------------
_PROVIDER_BASE_URLS = {
    "openrouter": "https://openrouter.ai/api/v1",
    "xai": "https://api.x.ai/v1",
    "groq": "https://api.groq.com/openai/v1",
}
_PROVIDER_DEFAULT_MODELS = {
    "openrouter": "deepseek/deepseek-v3.2",
    "xai": "grok-4-fast",
    "groq": "llama-3.3-70b-versatile",
}
_REQUEST_LLM_OVERRIDE: "ContextVar[Optional[dict]]" = ContextVar(
    "_REQUEST_LLM_OVERRIDE", default=None
)


def set_request_llm_override(api_key: Optional[str], provider: str = "openrouter",
                              model: Optional[str] = None):
    """Register a per-request BYOK override; returns a token for reset_request_llm_override().

    Pass api_key=None (or empty) to leave the server's own key/config in effect.
    """
    if not api_key:
        return _REQUEST_LLM_OVERRIDE.set(None)
    provider = provider if provider in _PROVIDER_BASE_URLS else "openrouter"
    return _REQUEST_LLM_OVERRIDE.set({
        "api_key": api_key, "provider": provider, "model": model or None,
    })


def reset_request_llm_override(token) -> None:
    _REQUEST_LLM_OVERRIDE.reset(token)


def has_usable_llm_key() -> bool:
    """True if either a per-request BYOK override or a server-side key is set."""
    return bool(_REQUEST_LLM_OVERRIDE.get() or OPENROUTER_API_KEY)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("agent")

# ---------------------------------------------------------------------------
# LangSmith tracing — opt-in via LANGSMITH_API_KEY env var.
# When enabled, every LLM call, chain invocation and retriever query is
# automatically logged to the LangSmith dashboard with tokens + latency.
# If no API key is present, tracing is silently disabled.
# ---------------------------------------------------------------------------
os.environ.setdefault("LANGSMITH_PROJECT", "trafico-madrid-tfg")
if os.environ.get("LANGSMITH_API_KEY"):
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    log.info(f"✅ LangSmith tracing ENABLED (project: {os.environ['LANGSMITH_PROJECT']})")
else:
    os.environ["LANGSMITH_TRACING"] = "false"


OPENROUTER_MAX_RETRIES = 5


# ---------- Pydantic schemas ----------

class Clasificacion(BaseModel):
    """Structured output of the scope classifier LLM."""
    clasificacion: Literal["trafico_madrid", "fuera_de_ambito"] = Field(
        description="Whether the query is about Madrid road traffic or out of scope."
    )
    razon: str = Field(default="", description="Short reason, max 1 line.")
    mensaje_rechazo: Optional[str] = Field(
        default=None,
        description="Polite English rejection message if fuera_de_ambito; null otherwise.",
    )
    # Tolerate extra fields the LLM might emit (defensive for future prompt changes)
    model_config = ConfigDict(extra="allow")


class Entidades(BaseModel):
    """Structured output of the entity extractor LLM.

    Mirrors the JSON schema embedded in SYSTEM_EXTRACCION. All fields are
    optional because the LLM emits nulls for fields not mentioned in the
    user query. After validation we dump back to a plain dict so the rest
    of the pipeline (validar_entidades_post_extraccion, enriquecer_con_rag,
    generar_sql, …) continues to work unchanged.
    """
    origen: Optional[str] = Field(default=None,
        description="City outside Madrid (e.g. 'Bilbao', 'Valencia').")
    destino_zona: Optional[str] = Field(default=None,
        description="Destination place within Madrid (e.g. 'Retiro', 'Gran Vía', 'M-30').")
    fecha: Optional[str] = Field(default=None,
        description="YYYY-MM-DD if full date, YYYY if only year, YYYY-MM if year-month.")
    dia_semana: Optional[str] = Field(default=None,
        description="Spanish day name: lunes|martes|miércoles|jueves|viernes|sábado|domingo.")
    dia_semana_2: Optional[str] = Field(default=None,
        description="Second day (for comparatives), Spanish.")
    hora_preferida: Optional[str] = Field(default=None,
        description="HH:MM specific time.")
    hora_preferida_2: Optional[str] = Field(default=None,
        description="Second HH:MM (for comparatives).")
    franja_horaria: Optional[str] = Field(default=None,
        description="mañana|tarde|noche.")
    franja_horaria_2: Optional[str] = Field(default=None,
        description="Second time slot (for comparatives).")
    tipo_consulta: str = Field(default="general",
        description="One of: ruta_optima|hora_optima|estado_zona|comparativa|festivo|general|ruta_navegacion.")
    origen_navegacion: Optional[str] = Field(default=None,
        description="Full place name for navigation start.")
    destino_navegacion: Optional[str] = Field(default=None,
        description="Full place name for navigation end.")
    es_comparativa: bool = Field(default=False)
    periodo_comparacion: Optional[str] = Field(default=None,
        description="e.g. '2020-2023'.")
    festivo_movil: Optional[str] = Field(default=None,
        description="Spanish movable-holiday name (e.g. 'Jueves Santo').")
    es_laborable_explicito: Optional[bool] = Field(default=False,
        description="True only if the user explicitly says 'workday'/'laborable'. "
                    "Null/None is treated as False — do NOT force a bool.")
    dato_faltante: Optional[str] = Field(default=None,
        description="English question for the user if something ESSENTIAL is missing.")

    # Allow the LLM to include extra fields without blowing up validation
    model_config = ConfigDict(extra="allow")


# ---------- ChatOpenAI factory (OpenRouter backend) ----------

def _build_chat_model(temperature: float = 0.1, max_tokens: int = 2000) -> ChatOpenAI:

    override = _REQUEST_LLM_OVERRIDE.get()
    if override:
        provider = override["provider"]
        api_key = override["api_key"]
        model = override["model"] or _PROVIDER_DEFAULT_MODELS[provider]
        base_url = _PROVIDER_BASE_URLS[provider]
    else:
        api_key = OPENROUTER_API_KEY
        model = OPENROUTER_MODEL or "openai/gpt-4o-mini"
        base_url = _PROVIDER_BASE_URLS["openrouter"]
        if not api_key:
            log.warning("No LLM API key available (no server key, no per-request BYOK override) — LLM calls will fail.")

    return ChatOpenAI(
        model=model,
        api_key=api_key or "placeholder",
        base_url=base_url,
        default_headers={
            "HTTP-Referer": "https://trafico-madrid.local",
            "X-Title": "Trafico Madrid TFG",
        },
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=OPENROUTER_MAX_RETRIES,
        timeout=60,
    )


_LLM_SINGLETON: Optional[ChatOpenAI] = None


def _get_shared_llm() -> ChatOpenAI:
    """Return the shared ChatOpenAI instance, creating it on first use.

    When a per-request BYOK override is active, a fresh (uncached) client is
    built instead, since the shared singleton is only valid for the server's
    own default key.
    """
    if _REQUEST_LLM_OVERRIDE.get() is not None:
        return _build_chat_model(temperature=0.1, max_tokens=2000)
    global _LLM_SINGLETON
    if _LLM_SINGLETON is None:
        _LLM_SINGLETON = _build_chat_model(temperature=0.1, max_tokens=2000)
        log.info(f"LLM Provider: OpenRouter ({OPENROUTER_MODEL}) — LangChain ChatOpenAI")
    return _LLM_SINGLETON


# ---------- JSON extraction helpers (robust to markdown fences) ----------

def _strip_markdown_fences(text: str) -> str:

    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r'^```[a-zA-Z]*\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
    return text


def _extract_json_dict(text: str) -> dict:
    
    text = _strip_markdown_fences(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return json.loads(match.group())
        raise


# ---------- LCEL chain builders ----------

def _build_classifier_chain():
    """
    LCEL chain: {"user_prompt": str} → Clasificacion

    Steps:
      1. Build [SystemMessage, HumanMessage] from the user prompt.
      2. Invoke ChatOpenAI (temperature=0, max_tokens=300).
      3. StrOutputParser to get the raw content.
      4. Strip markdown fences + extract JSON dict.
      5. Pydantic-validate into a Clasificacion instance.
    """
    llm = _build_chat_model(temperature=0.0, max_tokens=300)

    def _to_messages(inputs: dict):
        return [
            SystemMessage(content=SYSTEM_CLASIFICACION),
            HumanMessage(content=inputs["user_prompt"]),
        ]

    chain = (
        RunnableLambda(_to_messages)
        | llm
        | StrOutputParser()
        | RunnableLambda(_extract_json_dict)
        | RunnableLambda(lambda d: Clasificacion.model_validate(d))
    ).with_config(run_name="classifier_chain")
    return chain


def _build_extractor_chain():
    """
    LCEL chain: {"system_content": str, "user_prompt": str} → Entidades

    `system_content` is passed in already with `{fecha_hoy}` substituted —
    we cannot do that inside this chain because SYSTEM_EXTRACCION contains
    literal curly braces (JSON examples) that would conflict with any
    templating engine.
    """
    llm = _build_chat_model(temperature=0.0, max_tokens=500)

    def _to_messages(inputs: dict):
        return [
            SystemMessage(content=inputs["system_content"]),
            HumanMessage(content=inputs["user_prompt"]),
        ]

    chain = (
        RunnableLambda(_to_messages)
        | llm
        | StrOutputParser()
        | RunnableLambda(_extract_json_dict)
        | RunnableLambda(lambda d: Entidades.model_validate(d))
    ).with_config(run_name="extractor_chain")
    return chain


# Lazy singletons — same rationale as _get_shared_llm()
_CLASSIFIER_CHAIN = None
_EXTRACTOR_CHAIN = None


def get_classifier_chain():
    # A BYOK override makes the cached chain (built against the server's own
    # key) unsafe to reuse — build a fresh one for this request instead.
    if _REQUEST_LLM_OVERRIDE.get() is not None:
        return _build_classifier_chain()
    global _CLASSIFIER_CHAIN
    if _CLASSIFIER_CHAIN is None:
        _CLASSIFIER_CHAIN = _build_classifier_chain()
    return _CLASSIFIER_CHAIN


def get_extractor_chain():
    if _REQUEST_LLM_OVERRIDE.get() is not None:
        return _build_extractor_chain()
    global _EXTRACTOR_CHAIN
    if _EXTRACTOR_CHAIN is None:
        _EXTRACTOR_CHAIN = _build_extractor_chain()
    return _EXTRACTOR_CHAIN


def _default_entidades() -> dict:
    """Fallback structure when entity extraction fails catastrophically."""
    return {
        "origen": None, "destino_zona": None, "fecha": None,
        "dia_semana": None, "hora_preferida": None,
        "tipo_consulta": "general", "es_comparativa": False,
        "periodo_comparacion": None,
    }


# =====================================================================
#  Intelligent Clasification only with LLM
# =====================================================================

SYSTEM_CLASIFICACION = """You are the classifier for a Madrid road traffic system.
The user's question may be in English or Spanish. Decide if it is about road traffic in Madrid.

RULES — if ANY of these apply, respond "trafico_madrid":
1. The question contains words like: traffic, congestion, jam, gridlock, tráfico, atasco, retención, congestión, circular → ALWAYS "trafico_madrid"
2. Mentions Madrid highways: A-1, A-2, A-3, A-4, A-42, A-5, A-6, M-30, C-30 → ALWAYS "trafico_madrid"
3. Talks about traveling/driving/going to Madrid or from Madrid by car → ALWAYS "trafico_madrid"
4. Mentions any place in Madrid (streets, neighborhoods, squares, hospitals, etc.) → ALWAYS "trafico_madrid"
5. Asks about holidays (festivos) or long weekends (puentes) in Madrid → ALWAYS "trafico_madrid"
6. If the previous conversation was about traffic and the user provides additional data (a place, a time, a day) → ALWAYS "trafico_madrid"
7. Asks about MADRID TRAFFIC REGULATIONS that restrict vehicle circulation → ALWAYS "trafico_madrid".
   This INCLUDES: ZBE, Zona de Bajas Emisiones, Low Emission Zone, LEZ, Madrid Central, Madrid 360,
   DGT environmental label (etiqueta medioambiental), anti-pollution protocol (protocolo anticontaminación),
   vehicle restrictions, circulation bans. The ZBE is a TRAFFIC RESTRICTION inside the M-30 — it is core road-traffic scope.
8. Asks how WEATHER conditions affect Madrid road traffic → ALWAYS "trafico_madrid".
   Rain, snow, fog, wind, heat wave (ola de calor), frost (heladas), storms — when the question is about their
   effect on traffic/driving/roads, it is in scope. It is only out of scope if the user asks for a weather FORECAST.
9. Asks how PUBLIC TRANSPORT DISRUPTIONS (metro/bus/cercanías strikes or closures) affect ROAD traffic → ALWAYS "trafico_madrid".
   The question is in scope when it asks about the impact on road traffic, not about schedules/tickets/routes of public transport.
10. Asks about ROADWORKS, TUNNEL CLOSURES, tunnel maintenance/cleaning, accidents, obras, cortes on Madrid roads → ALWAYS "trafico_madrid".
11. Asks about events that cause road cuts in Madrid (manifestations, cabalgata, maratón, processions, concerts) → ALWAYS "trafico_madrid".
12. Asks how to GET FROM one place IN Madrid TO another place IN Madrid by any means
    ("how do I get from X to Y", "best way from X to Y", "route from X to Y", "going from X to Y",
    "cómo voy de X a Y", "ruta de X a Y") → ALWAYS "trafico_madrid".
    This is true even when both X and Y are LANDMARKS, MUSEUMS, STATIONS, HOTELS, or NEIGHBORHOODS
    inside Madrid (e.g. "from Atocha station to the Prado Museum", "from Sol to Bernabéu",
    "from Barajas to Retiro"). The system answers with road-traffic context for that route — it does
    NOT need to be a highway-only question. Landmark-to-landmark navigation inside Madrid is in scope.
13. Mentions known Madrid landmarks/places (Prado, Reina Sofía, Bernabéu, Atocha, Chamartín, Sol,
    Plaza Mayor, Cibeles, Gran Vía, Retiro, Castellana, Barajas, IFEMA, etc.) in a travel/route
    context → ALWAYS "trafico_madrid".

Respond "fuera_de_ambito" ONLY if the question has NO relation to travel or road traffic in Madrid.
Examples of fuera_de_ambito: weather FORECAST for a city (not its traffic effect), restaurant recommendations,
public transport schedules/tickets/lines, toll prices, traffic in cities outside Madrid, general environmental policy unrelated to vehicle circulation.

IMPORTANT: When in doubt, prefer "trafico_madrid". A question that mentions a topic with ANY plausible connection to
Madrid road traffic (weather effects, regulations on vehicles, road closures, public transport strikes) is IN SCOPE.

Respond ONLY with JSON, no additional text:
{"clasificacion": "trafico_madrid" | "fuera_de_ambito", "razon": "1 line", "mensaje_rechazo": "if fuera_de_ambito, a polite message IN ENGLISH explaining you are a Madrid road traffic assistant and cannot help with that topic. Do NOT say 'I am a classifier'. If trafico_madrid, null"}
"""

def clasificar_consulta(llm, pregunta: str, historial: list = None) -> dict:
    """
    Decide whether the user query is about Madrid road traffic or out of scope.

    Now backed by an LCEL chain (classifier_chain) with Pydantic validation.
    The public signature and return contract are unchanged: returns a dict
    with keys {'clasificacion', 'razon', 'mensaje_rechazo'}.

    The `llm` parameter is kept for backwards compatibility with the rest of
    the codebase but is ignored — the chain manages its own ChatOpenAI.
    """
    contexto_historial = ""
    if historial:
        turnos_recientes = historial[-6:]
        contexto_historial = "\n\nPREVIOUS CONVERSATION CONTEXT:\n"
        for turno in turnos_recientes:
            rol = "Usuario" if turno["role"] == "user" else "Asistente"
            contexto_historial += f"{rol}: {turno['content'][:200]}\n"

    user_prompt = f"User's message: {pregunta}{contexto_historial}"

    try:
        resultado_model = get_classifier_chain().invoke({"user_prompt": user_prompt})
        resultado = resultado_model.model_dump()
        log.info(f"LLM Clasification: {resultado.get('clasificacion')} — {resultado.get('razon', '')}")
        return resultado
    except Exception as e:
        log.warning(f"Error in the LLM clasification: {e}. Assuming trafico_madrid.")
        return {"clasificacion": "trafico_madrid", "razon": "fallback", "mensaje_rechazo": None}
# =====================================================================
#  LLM CLIENT (LangChain ChatOpenAI under the hood, same public API)
# =====================================================================
# Kept as a compat shim so that every existing caller (tests, judge,
# generar_sql, generar_respuesta, …) continues to work with zero changes.
# What changed:
#   - Raw `requests.post(...)` calls → `ChatOpenAI.invoke(...)`.
#   - Manual retry loop → LangChain's built-in exponential backoff.
#   - Every call is now automatically traced by LangSmith if enabled.
# Public methods preserved: completar(), completar_con_historial().
# =====================================================================

class LLMClient:
    """Thin compatibility wrapper over langchain_openai.ChatOpenAI."""

    def __init__(self):
        # Build ONE reusable ChatOpenAI at default params. We'll `bind()` per
        # call to override temperature / max_tokens without spawning clients.
        self._chat = _build_chat_model(temperature=0.1, max_tokens=2000)
        log.info(f"LLM Provider: OpenRouter ({OPENROUTER_MODEL}) — via LangChain ChatOpenAI")

    @staticmethod
    def _to_langchain_messages(messages: list):
        """Convert OpenAI-style {'role','content'} dicts to LC message objects."""
        out = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                out.append(SystemMessage(content=content))
            elif role == "assistant":
                out.append(AIMessage(content=content))
            else:
                out.append(HumanMessage(content=content))
        return out

    def _llamar(self, messages: list, temperature: float, max_tokens: int) -> str:
        """Core invocation: binds per-call params and calls the chat model.

        `self._chat` was built once at startup against the server's own key,
        so it's only valid when no per-request BYOK override is active; with
        an override present we build a fresh client for this call instead.
        """
        lc_messages = self._to_langchain_messages(messages)
        if _REQUEST_LLM_OVERRIDE.get() is not None:
            bound = _build_chat_model(temperature=temperature, max_tokens=max_tokens)
        else:
            bound = self._chat.bind(temperature=temperature, max_tokens=max_tokens)
        try:
            response = bound.invoke(lc_messages)
            return response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            # Mirror the old behaviour of re-raising after retries are exhausted.
            log.error(f"LLM call failed: {e}")
            raise

    def completar(self, system_prompt: str, user_prompt: str,
                  temperature: float = 0.1, max_tokens: int = 2000) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return self._llamar(messages, temperature, max_tokens)

    def completar_con_historial(self, system_prompt: str, historial: list,
                                 temperature: float = 0.1, max_tokens: int = 2000) -> str:
        messages = [{"role": "system", "content": system_prompt}] + historial
        return self._llamar(messages, temperature, max_tokens)


# =====================================================================
#  CHROMADB COLLECTION WRAPPER (LangSmith-traceable)
# =====================================================================
# Wraps a native chromadb Collection so every .query() call is captured by
# LangSmith as a traced span with the query text, filter, and retrieved
# document IDs. Behaviour-preserving: the wrapper delegates to the real
# collection and returns its unmodified dict output, so none of the 10
# existing call sites in enriquecer_con_rag() need to change.
#
# Why not `langchain_chroma.Chroma`?
#   Because swapping to LangChain's wrapper would require rewriting every
#   call from ChromaDB's native dict-based API (`query_texts=`, returns
#   {'ids':[[…]],'documents':[[…]],…}) to LangChain's Document-based API
#   (`similarity_search`, returns List[Document]). That's a larger, risker
#   refactor and it would change the retrieval API that setup_rag.py
#   populates. With this thin wrapper we get LangSmith visibility for the
#   "R" in RAG without touching 10 call sites or the data layer.
# =====================================================================

class TracedChromaCollection:
    """A drop-in replacement for a chromadb.api.models.Collection that
    routes every .query() call through a LangSmith-traced wrapper.

    Unknown attribute access is forwarded to the wrapped collection so
    methods like .count(), .get(), .add() still work transparently.

    `remote_embed_fn`, when set (RAG_EMBEDDING_BACKEND=remote), embeds
    query_texts itself via HF's Inference API and queries the collection
    with query_embeddings instead — needed because the collection was
    opened with no registered embedding_function in that mode (chromadb
    rejects registering one whose name doesn't match what's persisted from
    setup_rag.py's local-model run, even though the vectors are numerically
    equivalent; see _RemoteInferenceEmbeddingFunction).
    """

    def __init__(self, collection, remote_embed_fn=None):
        self._collection = collection
        self._remote_embed_fn = remote_embed_fn

    def __getattr__(self, name):
        # Called only when `name` is not found on `self` — forward to inner.
        return getattr(self._collection, name)

    @traceable(run_type="retriever", name="chromadb_query")
    def query(self, query_texts=None, n_results=5, where=None, **kwargs):
        """Traced version of Collection.query(). Preserves API exactly.

        LangSmith will log:
          - inputs:  the query text(s), k, and optional metadata filter
          - outputs: the returned dict (IDs, documents, metadatas, distances)
        """
        if self._remote_embed_fn is not None and query_texts is not None:
            result = self._collection.query(
                query_embeddings=self._remote_embed_fn(query_texts),
                n_results=n_results,
                where=where,
                **kwargs,
            )
        else:
            result = self._collection.query(
                query_texts=query_texts,
                n_results=n_results,
                where=where,
                **kwargs,
            )
        return result


# =====================================================================
#  STEP 1: ENTITY EXTRACTION
# =====================================================================
SYSTEM_EXTRACCION = """Entity extractor for a Madrid road traffic system.
The user's question may be in English or Spanish. Extract entities regardless of language.
Analyze the user's query (and history if available) and return a JSON.

OUTPUT FORMAT — strict JSON:
{
"origen": "city outside Madrid (e.g.: 'Bilbao', 'Valencia'), null if not mentioned",
"destino_zona": "destination place within Madrid, null if not mentioned",
"fecha": "YYYY-MM-DD if specific date, YYYY if only year, YYYY-MM if year-month, null if not",
"dia_semana": "lunes|martes|miércoles|jueves|viernes|sábado|domingo (ALWAYS in Spanish), null if not",
"dia_semana_2": "second day in comparative (in Spanish), null if not",
"hora_preferida": "HH:MM if specific time, null if not. 'in the morning' is NOT a time, it's a time slot",
"hora_preferida_2": "HH:MM second time in comparative, null if not",
"franja_horaria": "mañana|tarde|noche (ALWAYS in Spanish), null if not",
"franja_horaria_2": "second time slot in comparative (in Spanish), null if not",
"tipo_consulta": "ruta_optima|hora_optima|estado_zona|comparativa|festivo|general|ruta_navegacion",
"origen_navegacion": "full place name for navigation start (e.g. 'Atocha, Madrid'), null if not a navigation query",
"destino_navegacion": "full place name for navigation end (e.g. 'Aeropuerto Barajas, Madrid'), null if not a navigation query",
"es_comparativa": true/false,
"periodo_comparacion": "e.g.: '2020-2023', null if not",
"festivo_movil": "name of movable holiday in Spanish (e.g.: 'Jueves Santo'), null if not",
"es_laborable_explicito": true/false,
"dato_faltante": "question for the user IN ENGLISH if something ESSENTIAL is missing, null if the query is sufficient"
}

INSTRUCTIONS:

1. CONVERSATIONAL CONTEXT: If there's history, ALWAYS inherit previous data.
   - If a zone was discussed before (e.g.: Bernabéu) and now asks "compare the years" → destino_zona is still "Bernabéu".
   - If before said "I'm coming from Bilbao" and now asks "and in the afternoon?" → origen is still Bilbao.
   - KEY RULE: If the user does NOT mention a new zone/destination, keep the destino_zona from the previous turn.
   - EXCEPTION: If the new question is about a GENERAL FACTOR (rain, strike, snow, telework, Black Friday, New Year's Eve), do NOT inherit zone — it's a general question.

2. QUERY TYPE:
   - Best time to go → "hora_optima"
   - Best route/access → "ruta_optima"
   - State of a zone → "estado_zona"
   - Compare two options (days, time slots, years) → "comparativa" and es_comparativa=true
   - Asks about holiday → "festivo"
   - General question → "general"

3. MOVABLE HOLIDAYS: Calculate the date from Easter.
   Jueves Santo = Easter - 3. Viernes Santo = Easter - 2. "Semana Santa" without more = Jueves Santo.
   Fixed holidays: Navidad=25dec, Reyes=6jan, San Isidro=15may, Constitución=6dec, etc.
   Set tipo_consulta="festivo" and festivo_movil with the name IN SPANISH.

4. RELATIVE DATES (today is {fecha_hoy}):
   - "next Monday" → calculate the real date
   - "in 2018" → fecha="2018"
   - "March 2023" → fecha="2023-03"
   - "last year" → calculate the year
   - If they give a specific date, dia_semana=null (the system calculates it)

5. MISSING DATA — Ask for data when the query is incomplete:
   
   ASK dato_faltante (IN ENGLISH) when:
   - The user IMPLIES a destination but doesn't complete it: "I'm going to the, was there traffic?" → "Where are you heading? For example: Retiro, Gran Vía, Sol, Atocha..."
   - Has no origin, no destination, no highway, and it's not a general question: "I want to go to Madrid" → "Which city are you coming from and which area of Madrid are you heading to?"
   - Asks to compare without saying what: "compare the traffic" → "What would you like to compare? I can compare days, time slots, access routes or years."

   DO NOT ask dato_faltante (dato_faltante=null) when:
   - Has destino_zona: "traffic on Gran Vía?" → can answer
   - Has origen: "coming from Bilbao" → can recommend access
   - Mentions a highway (A-1, A-2, M-30, C-30, etc.): the highway IS the zone → destino_zona="M-30"
   - Is a general question without specific destination: "which zone has the most jams?", "was there a lot of traffic on Friday?"
   - Asks about holiday: "is May 2nd a holiday?"
   - Asks about factors affecting traffic: rain, fog, snow, strike, roadworks, New Year's Eve, Christmas, Semana Santa, Reyes, Black Friday, telework, COVID, etc. → tipo_consulta="general", destino_zona=null, dato_faltante=null
   - General question about Madrid: "which zone has the most traffic", "worst access", "ranking" → does NOT need a zone
   - NEVER ask for time when the question IS what's the best time

6. DESTINATIONS — destino_zona (ALWAYS use Spanish zone names):
   - Known zones: Retiro, Gran Vía, Sol, Atocha, Bernabéu, Plaza de Castilla, M-30, Chamberí, Azca, Moncloa, Malasaña, Lavapiés, barrio Salamanca, Palacio Real, Cibeles, Ciudad Universitaria
   - M-30 / C-30 / Calle 30 → destino_zona="M-30" (same road)
   - Unmapped streets and landmarks: put the name as-is (e.g.: "Hospital La Paz", "Plaza Mayor")
   - DO NOT invent destino_zona if not mentioned

   NAVIGATION ROUTES (tipo_consulta="ruta_navegacion"):
   - When the user asks "how to go from X to Y", "route from X to Y", "cómo ir de X a Y", "cómo llego de X a Y" → tipo_consulta="ruta_navegacion"
   - Set origen_navegacion and destino_navegacion with full place names including "Madrid, Spain" suffix for Madrid locations
   - Examples: "how to go from Atocha to the airport" → origen_navegacion="Estación de Atocha, Madrid, Spain", destino_navegacion="Aeropuerto Adolfo Suárez Madrid-Barajas, Madrid, Spain"
   - For cities outside Madrid, use the city name: origen_navegacion="Valencia, Spain"
   - ALWAYS add ", Spain" suffix for Spanish locations

7. LANGUAGE NORMALIZATION — CRITICAL:
   - ALL entity values MUST be in SPANISH, regardless of the user's language.
   - City names: ALWAYS use Spanish name (Lisbon→Lisboa, Seville→Sevilla, Porto→Oporto, Munich→Múnich, Prague→Praga)
   - Destinations: ALWAYS use Spanish name (Royal Palace→Palacio Real, airport→aeropuerto, stadium→estadio, city center→centro, downtown→centro)
   - Access routes: ALWAYS use Spanish (north access→acceso norte, south entrance→entrada sur)
   - Holidays: ALWAYS use Spanish name and resolve the date:
     * New Year's Eve→fecha=YYYY-12-31 (Nochevieja)
     * New Year / New Year's Day→fecha=YYYY-01-01 (Año Nuevo)
     * Christmas Eve→fecha=YYYY-12-24 (Nochebuena)
     * Christmas→fecha=YYYY-12-25 (Navidad)
     * Three Kings / Epiphany→fecha=YYYY-01-06 (Reyes)
     * Easter / Holy Week→festivo_movil="Semana Santa"
     * Good Friday→festivo_movil="Viernes Santo"
     * Holy Thursday→festivo_movil="Jueves Santo"
   - Day names: ALWAYS in Spanish (Monday→lunes, Friday→viernes, etc.)
   - Time slots: ALWAYS in Spanish (morning→mañana, afternoon→tarde, night→noche)
   - dato_faltante: ALWAYS write the question in ENGLISH (this is the only field in English)

8. RESTRICTIONS:
   - "in the morning" → franja_horaria="mañana", NOT hora_preferida
   - "workday"/"laborable" → es_laborable_explicito=true, dia_semana=null
   - Origin: city name, not region
   - If comparing M-30 vs C-30 → NOT a comparative (same road)

Respond ONLY with the JSON, no additional text.
Today is: {fecha_hoy}
"""
def extraer_entidades(llm, consulta: str, historial: list = None) -> dict:
    """
    Extract structured entities from the user query.

    Now backed by an LCEL chain (extractor_chain) with Pydantic schema
    validation. On parse / validation failure, falls back to the same
    loose regex + default-dict strategy as the original implementation,
    so no downstream caller sees a behavioural regression.

    The `llm` parameter is accepted for signature compatibility with the
    rest of the codebase but is not used — the chain manages its own
    ChatOpenAI.
    """
    fecha_hoy = date.today().isoformat()
    system_content = SYSTEM_EXTRACCION.replace("{fecha_hoy}", fecha_hoy)

    if historial and len(historial) > 0:
        contexto_conv = "CONVERSATION HISTORY (uses this information to complete entities):\n"
        turnos_recientes = historial[-8:]
        for turno in turnos_recientes:
            rol = "Usuario" if turno["role"] == "user" else "Asistente"
            contexto_conv += f"{rol}: {turno['content'][:300]}\n"
        user_prompt = (
            f"{contexto_conv}\nUSER'S CURRENT MESSAGE: {consulta}\n\n"
            "It extracts the entities of the current message taking into account the history."
        )
    else:
        user_prompt = consulta

    chain_input = {"system_content": system_content, "user_prompt": user_prompt}

    # Happy path: LCEL chain with Pydantic validation.
    try:
        entidades_model = get_extractor_chain().invoke(chain_input)
        entidades = entidades_model.model_dump()
        log.info(f"Extracted entities: {json.dumps(entidades, ensure_ascii=False)}")
        return entidades
    except Exception as pydantic_error:
        log.warning(f"Pydantic validation failed ({pydantic_error}); "
                    f"falling back to loose JSON extraction.")

    # Fallback path: same logic as the original implementation — call the LLM
    # directly and salvage whatever JSON we can find. Preserves behaviour for
    # any edge case where the LLM emits valid-but-atypical JSON that Pydantic
    # happens to reject (e.g., unknown `tipo_consulta` values).
    try:
        raw = _get_shared_llm().bind(temperature=0.0, max_tokens=500).invoke([
            SystemMessage(content=system_content),
            HumanMessage(content=user_prompt),
        ]).content
        try:
            entidades = _extract_json_dict(raw)
        except json.JSONDecodeError:
            log.warning(f"We couldn't parse the JSON of the LLM: {raw[:200]}")
            entidades = _default_entidades()
    except Exception as e:
        log.error(f"Entity extraction failed entirely: {e}")
        entidades = _default_entidades()

    log.info(f"Extracted entities (fallback): {json.dumps(entidades, ensure_ascii=False)}")
    return entidades

# ---------------------------------------------------------------------------
# Helpers for post-extraction validation
# ---------------------------------------------------------------------------
FESTIVOS_MOVILES = {
    "jueves santo": "Jueves Santo",
    "viernes santo": "Viernes Santo",
    "lunes de pascua": "Lunes de Pascua",
    "corpus christi": "Corpus Christi",
    "holy thursday": "Jueves Santo",
    "maundy thursday": "Jueves Santo",
    "good friday": "Viernes Santo",
    "easter monday": "Lunes de Pascua",
    "easter": "Semana Santa",
    "holy week": "Semana Santa",
}

# =====================================================================
# FESTIVOS WITH FIXED DATE — Popular names → fecha (mes, día)
# It includes nacional holidays, of Madrid and locals
# =====================================================================
FESTIVOS_FECHA_FIJA = {
    # Popular holidays
    "día del padre": (3, 19),
    "dia del padre": (3, 19),
    "día de la madre": (5, "primer_domingo"),  
    "dia de la madre": (5, "primer_domingo"),
    "nochebuena": (12, 24),
    "noche buena": (12, 24),
    "navidad": (12, 25),
    "nochevieja": (12, 31),
    "noche vieja": (12, 31),
    "año nuevo": (1, 1),
    "ano nuevo": (1, 1),
    "reyes": (1, 6),
    "día de reyes": (1, 6),
    "dia de reyes": (1, 6),
    "reyes magos": (1, 6),
    "día de los reyes magos": (1, 6),
    "epifanía": (1, 6),
    "san valentín": (2, 14),
    "san valentin": (2, 14),
    "san josé": (3, 19),
    "san jose": (3, 19),
    "día del trabajo": (5, 1),
    "dia del trabajo": (5, 1),
    "primero de mayo": (5, 1),
    "1 de mayo": (5, 1),
    "día de la constitución": (12, 6),
    "dia de la constitucion": (12, 6),
    "constitución": (12, 6),
    "inmaculada": (12, 8),
    "inmaculada concepción": (12, 8),
    "día de la hispanidad": (10, 12),
    "dia de la hispanidad": (10, 12),
    "hispanidad": (10, 12),
    "pilar": (10, 12),
    "12 de octubre": (10, 12),
    "fiesta nacional": (10, 12),
    "día de todos los santos": (11, 1),
    "todos los santos": (11, 1),
    "1 de noviembre": (11, 1),
    "puente de noviembre": (11, 1),
    "puente noviembre": (11, 1),
    "halloween": (10, 31),
    # Festivos Comunidad de Madrid
    "2 de mayo": (5, 2),
    "dos de mayo": (5, 2),
    "día de la comunidad": (5, 2),
    "dia de la comunidad": (5, 2),
    "comunidad de madrid": (5, 2),
    # Festivos locales Madrid ciudad
    "san isidro": (5, 15),
    "día de san isidro": (5, 15),
    "15 de mayo": (5, 15),
    "virgen de la almudena": (11, 9),
    "almudena": (11, 9),
    "9 de noviembre": (11, 9),
    # Asunción
    "asunción": (8, 15),
    "asuncion": (8, 15),
    "virgen de agosto": (8, 15),
    "15 de agosto": (8, 15),
    # Santiago (festivo nacional sustituible)
    "santiago": (7, 25),
    "santiago apóstol": (7, 25),
    # Puentes compuestos
    "puente de diciembre": (12, 6),  # Constitución (6dic) + Inmaculada (8dic)
    "puente diciembre": (12, 6),
    "puente de la constitución": (12, 6),
    "puente de la constitucion": (12, 6),
    "puente de la inmaculada": (12, 8),
    # Puente de mayo (1 mayo Trabajo + 2 mayo Comunidad de Madrid)
    "puente de mayo": (5, 1),
    "puente mayo": (5, 1),
    # English holiday names (input pattern matching on user query)
    "christmas eve": (12, 24),
    "christmas day": (12, 25),
    "christmas": (12, 25),
    "new year's eve": (12, 31),
    "new years eve": (12, 31),
    "new year's day": (1, 1),
    "new years day": (1, 1),
    "new year": (1, 1),
    "three kings": (1, 6),
    "three kings day": (1, 6),
    "epiphany": (1, 6),
    "constitution day": (12, 6),
    "december 6": (12, 6),
    "december 8": (12, 8),
    "all saints": (11, 1),
    "all saints day": (11, 1),
    "labor day": (5, 1),
    "may day": (5, 1),
    "hispanic day": (10, 12),
    "assumption": (8, 15),
}
DIAS_SEMANA_ESPANOL = {
    0: "lunes", 1: "martes", 2: "miércoles", 3: "jueves",
    4: "viernes", 5: "sábado", 6: "domingo",
}
DIAS_VALIDOS = {"lunes", "martes", "miércoles", "miercoles", "jueves",
                "viernes", "sábado", "sabado", "domingo",
                "monday", "tuesday", "wednesday", "thursday",
                "friday", "saturday", "sunday"}
PATRON_DIAS_SEMANA = re.compile(
    r'\b(lunes|martes|mi[eé]rcoles|jueves|viernes|s[aá]bado|domingo|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b', re.IGNORECASE
)

def validar_entidades_post_extraccion(entidades: dict, consulta_original: str) -> dict:
    consulta_lower = consulta_original.lower()

    if entidades.get("es_comparativa") and entidades.get("tipo_consulta") != "comparativa":
        log.info(f"es_comparativa=True but tipo='{entidades['tipo_consulta']}' → correcting to 'comparativa'")
        entidades["tipo_consulta"] = "comparativa"

    # Spanish/English weekend idioms cover BOTH Saturday and Sunday, but
    # extraction tends to pick just one (usually Saturday). Detect the
    # idiom and set both weekend days so multi-day sampling kicks in.
    # Also clear any specific fecha — for a relative phrase like "el
    # finde pasado", a single calendar date is misleading; sampling
    # should pick the most recent weekend by weekday match instead.
    _WEEKEND_IDIOMS = re.compile(
        r"\b(?:"
        r"el\s+finde(?:\s+(?:pasado|anterior|[uú]ltimo))?"   # el finde / el finde pasado
        r"|finde(?:\s+(?:pasado|anterior|[uú]ltimo))?"
        r"|fin\s+de\s+semana(?:\s+(?:pasado|anterior|[uú]ltimo))?"
        r"|last\s+weekend|this\s+weekend|the\s+weekend"
        r"|weekends?\b"
        r")\b",
        re.IGNORECASE,
    )
    if _WEEKEND_IDIOMS.search(consulta_lower):
        # Don't clobber explicit single-day mentions ("Saturday afternoon
        # last weekend"). Only fill in the second day if it's missing.
        dia1 = (entidades.get("dia_semana") or "").lower()
        dia2 = (entidades.get("dia_semana_2") or "").lower()
        WEEKEND_DAYS = {"sábado", "sabado", "domingo", "saturday", "sunday"}
        if dia1 not in WEEKEND_DAYS:
            entidades["dia_semana"] = "sábado"
        if dia2 not in WEEKEND_DAYS:
            # Pair with whichever weekend day isn't already in slot 1.
            slot1 = (entidades.get("dia_semana") or "").lower()
            entidades["dia_semana_2"] = (
                "domingo" if slot1 in {"sábado", "sabado", "saturday"} else "sábado"
            )
        # Clear the calendar pin if one was extracted — the LLM may have
        # picked a specific Saturday like 2026-05-02, but the SQL would
        # then sample THAT calendar date across years (May 2 in each),
        # which mixes weekdays. Letting fecha be None forces the
        # weekday-matched sampling logic which IS correct for "finde".
        if entidades.get("fecha"):
            log.info(
                f"Weekend idiom detected — clearing fecha={entidades['fecha']!r} "
                f"so SQL uses weekday-matched sampling instead of same-calendar-date"
            )
            entidades["fecha"] = None
        log.info(
            f"Weekend idiom detected → dia_semana={entidades.get('dia_semana')}, "
            f"dia_semana_2={entidades.get('dia_semana_2')}"
        )
        # Forward the comparativa flag so the multi-day path actually fires.
        if entidades.get("dia_semana") and entidades.get("dia_semana_2"):
            if entidades.get("tipo_consulta") != "ruta_navegacion":
                entidades["es_comparativa"] = True
                if entidades.get("tipo_consulta") not in ("comparativa", "festivo"):
                    entidades["tipo_consulta"] = "comparativa"

    
    NAVIGATION_PATTERNS = [
        r'(?:how\s+(?:do\s+i|to|can\s+i)\s+go\s+from)\s+(.+?)\s+to\s+(.+?)(?:\?|$)',
        r'(?:route|directions?|navigate|drive|driving)\s+from\s+(.+?)\s+to\s+(.+?)(?:\?|$)',
        r'(?:from)\s+(.+?)\s+to\s+(.+?)(?:\s+(?:route|directions?|how))(?:\?|$)',
        r'(?:c[oó]mo\s+(?:ir|llego|voy|llegar)\s+(?:de|desde))\s+(.+?)\s+(?:a|al|hasta)\s+(.+?)(?:\?|$)',
        r'(?:ruta|direcci[oó]n|camino)\s+(?:de|desde)\s+(.+?)\s+(?:a|al|hasta)\s+(.+?)(?:\?|$)',
        r'(?:how\s+(?:do\s+i|to|can\s+i)\s+get\s+from)\s+(.+?)\s+to\s+(.+?)(?:\?|$)',
        r'(?:how\s+(?:do\s+i|to|can\s+i)\s+get\s+to)\s+(.+?)(?:\s+from\s+(.+?))?(?:\?|$)',
    ]
    if entidades.get("tipo_consulta") != "ruta_navegacion":
        for pat in NAVIGATION_PATTERNS:
            m = re.search(pat, consulta_lower, re.IGNORECASE)
            if m:
                orig_raw = m.group(1).strip().rstrip('?').strip()
                dest_raw = m.group(2).strip().rstrip('?').strip() if m.lastindex >= 2 and m.group(2) else None
                if orig_raw and dest_raw:
                    entidades["tipo_consulta"] = "ruta_navegacion"
                    def _enrich(name):
                        name = name.strip(' .,')
                        if not any(kw in name.lower() for kw in ['madrid', 'spain', 'españa']):
                            return f"{name}, Madrid, Spain"
                        return name
                    entidades["origen_navegacion"] = _enrich(orig_raw)
                    entidades["destino_navegacion"] = _enrich(dest_raw)
                    log.info(f"Navigation route detected: '{orig_raw}' → '{dest_raw}'")
                    break

    PATRONES_HORA_OPTIMA = [
        r'(?:a\s+)?qu[eé]\s+hora',
        r'mejor\s+hora',
        r'peor\s+hora',
        r'cu[aá]ndo\s+(?:deber[ií]a|hay\s+(?:menos|más|mas))',
        r'(?:menos|más|mas)\s+tr[aá]fico',
        r'(?:menos|más|mas)\s+(?:atasco|congestión|congestion|retenci[oó]n)',
        r'(?:what|which)\s+time',
        r'best\s+time',
        r'worst\s+time',
        r'(?:least|less|most|more)\s+traffic',
        r'(?:least|less|most|more)\s+(?:congestion|congested|jams?)',
        r'when\s+(?:should|is\s+there\s+(?:less|least|more|most))',
    ]
    es_pregunta_hora = any(re.search(pat, consulta_lower) for pat in PATRONES_HORA_OPTIMA)
    tiene_zona_o_acceso = (
        entidades.get("destino_zona")
        or entidades.get("origen")
        or entidades.get("_zona_acceso_override")
        or bool(re.search(r'\ba-[1-6]\b|\ba-42\b|\bm-30\b', consulta_lower))
    )
    # A query is "really comparative" if any of these signals are present —
    # the LLM-set dia_semana_2/franja_2/hora_2/zonas axes, OR a direct
    # tipo_consulta="comparativa" / es_comparativa=True from extraction,
    # OR English-language comparative phrasing ("vs", "versus", "compared to",
    # "more X than Y", "X or Y" with a known noun pair). Without the latter
    # group, "Was there more traffic on the A-4 during Christmas compared to
    # a normal December weekday?" gets reclassified as hora_optima just
    # because it contains "more traffic", which destroys the comparison.
    has_comparative_phrasing = bool(re.search(
        r'\b(vs|versus|compared\s+to|compared\s+with|frente\s+a|contra)\b'
        r'|\b(more|less|menos|más|mas)\s+\w+\s+(than|que)\b'
        r'|\b(more|less|menos|más|mas)\s+\w+\s+(during|on|in|en)\b.*\b(compared\s+to|than|que|vs|versus)\b',
        consulta_lower
    ))
    es_comparativa_real = (
        entidades.get("dia_semana_2")
        or entidades.get("franja_horaria_2")
        or entidades.get("hora_preferida_2")
        or entidades.get("_zonas_comparativa")
        or entidades.get("tipo_consulta") == "comparativa"
        or entidades.get("es_comparativa") is True
        or has_comparative_phrasing
    )
    if es_pregunta_hora and tiene_zona_o_acceso and not es_comparativa_real:
        if entidades.get("tipo_consulta") != "hora_optima":
            log.info(f"Question of best hour detected ('{consulta_lower[:60]}...') → tipo_consulta='hora_optima'")
            entidades["tipo_consulta"] = "hora_optima"
            entidades["es_comparativa"] = False
    elif es_pregunta_hora and tiene_zona_o_acceso and es_comparativa_real:
        log.info(
            f"Best-hour pattern matched but query is comparative — "
            f"keeping tipo_consulta='{entidades.get('tipo_consulta')}'"
        )

 
    ENGLISH_TO_SPANISH_DAY_VALID = {
        "monday": "lunes", "tuesday": "martes", "wednesday": "miércoles",
        "thursday": "jueves", "friday": "viernes", "saturday": "sábado", "sunday": "domingo",
    }
    dia = entidades.get("dia_semana")
    if dia and dia.lower().strip() in ENGLISH_TO_SPANISH_DAY_VALID:
        entidades["dia_semana"] = ENGLISH_TO_SPANISH_DAY_VALID[dia.lower().strip()]
        log.info(f"Validation: dia_semana English '{dia}' → Spanish '{entidades['dia_semana']}'")
        dia = entidades["dia_semana"]
    if dia and dia.lower().strip() not in DIAS_VALIDOS:
        if dia.lower().strip() in FESTIVOS_MOVILES:
            entidades["festivo_movil"] = FESTIVOS_MOVILES[dia.lower().strip()]
            entidades["tipo_consulta"] = "festivo"
            log.info(f"Validation: dia_semana '{dia}' → festivo_movil")
        else:
            log.info(f"Validation: dia_semana '{dia}' isn't a valid day → null")
        entidades["dia_semana"] = None

    # Helper: is this query a holiday COMPARISON ("Easter vs normal week",
    # "Christmas period vs December weekday")? If so we must NOT collapse
    # tipo_consulta to 'festivo' — that erases the second SELECT.
    def _is_holiday_comparison():
        if (entidades.get("tipo_consulta") == "comparativa"
                or entidades.get("es_comparativa") is True):
            return True
        return bool(re.search(
            r'\b(vs|versus|compared\s+to|compared\s+with|'
            r'frente\s+a|comparado\s+con)\b'
            r'|\b(more|less|menos|más|mas)\s+\w+\s+(than|que)\b',
            consulta_lower
        ))

    def _set_festivo_tipo():
        """Set tipo_consulta='festivo' UNLESS the user is comparing the
        holiday to something — in which case keep tipo='comparativa' so
        the SQL emits two SELECTs (holiday window + baseline)."""
        if _is_holiday_comparison():
            entidades["es_comparativa"] = True
            if entidades.get("tipo_consulta") != "comparativa":
                entidades["tipo_consulta"] = "comparativa"
            log.info("HOLIDAY: detected but query is a comparison — keeping tipo='comparativa'")
        else:
            entidades["tipo_consulta"] = "festivo"

    if not entidades.get("festivo_movil"):
        for patron, nombre in FESTIVOS_MOVILES.items():
            if patron in consulta_lower:
                entidades["festivo_movil"] = nombre
                _set_festivo_tipo()
                entidades["dia_semana"] = None
                log.info(f"Validation: festivo móvil in the query → '{nombre}'")
                break
    if ("semana santa" in consulta_lower or "holy week" in consulta_lower or 
        ("easter" in consulta_lower and "easter monday" not in consulta_lower)) and not entidades.get("festivo_movil"):
        entidades["festivo_movil"] = "Semana Santa"
        _set_festivo_tipo()

    FESTIVOS_MOVILES_VALIDOS = {
        "Jueves Santo", "Viernes Santo", "Lunes de Pascua", "Semana Santa",
        "Corpus Christi"
    }
    fm = entidades.get("festivo_movil")
    if fm and fm not in FESTIVOS_MOVILES_VALIDOS:
        log.info(f"festivo_movil '{fm}' isn't a valid festivo movil. Erased.")
        entidades["festivo_movil"] = None
    
    
    if not entidades.get("festivo_movil") and not entidades.get("_festivo_fijo_detectado"):
        for nombre_popular, fecha_info in FESTIVOS_FECHA_FIJA.items():
            if nombre_popular in consulta_lower:
                mes, dia = fecha_info
                anio = date.today().year
                fecha_explicita = entidades.get("fecha")
                if fecha_explicita:
                    try:
                        anio = int(str(fecha_explicita)[:4])
                    except (ValueError, IndexError):
                        pass
                else:
                    anio_match = re.search(r'\b(20[1-3]\d)\b', consulta_lower)
                    if anio_match:
                        anio = int(anio_match.group(1))
                        log.info(f"FIXED HOLIDAYS: Extracted year of the query: {anio}")
                if dia == "primer_domingo":
                    primer_dia = date(anio, mes, 1)
                    dias_hasta_domingo = (6 - primer_dia.weekday()) % 7
                    dia_calc = 1 + dias_hasta_domingo
                    entidades["fecha"] = f"{anio}-{mes:02d}-{dia_calc:02d}"
                else:
                    entidades["fecha"] = f"{anio}-{mes:02d}-{dia:02d}"
                # Preserve a real comparativa: "<holiday> vs <something>"
                # uses the shared _set_festivo_tipo() helper for consistency
                # with the festivo_movil branches above.
                _set_festivo_tipo()
                entidades["_festivo_fijo_detectado"] = True
                entidades["_festivo_fijo_nombre"] = nombre_popular.title()
                entidades["dia_semana"] = None  
                log.info(f"FIXED HOLIDAYS: '{nombre_popular}' → {entidades['fecha']}")
               
                if "puente" in nombre_popular and "diciembre" in nombre_popular:
                    entidades["_puente_diciembre"] = True
                    entidades["_festivo_fijo_nombre"] = "Puente de Diciembre (Constitución 6/dic + Inmaculada 8/dic)"
                
                if "puente" in nombre_popular and "mayo" in nombre_popular:
                    entidades["_puente_mayo"] = True
                    entidades["_festivo_fijo_nombre"] = "Puente de Mayo (Día del Trabajo 1/may + Comunidad de Madrid 2/may)"
                break

    fecha_str = entidades.get("fecha")
    if fecha_str:
        fecha_str = str(fecha_str).strip()
        
        rango_match = re.match(r'^(\d{4})-(\d{4})$', fecha_str)
        if rango_match:
            anio_inicio = int(rango_match.group(1))
            anio_fin = int(rango_match.group(2))
            if 2018 <= anio_inicio <= 2030 and 2018 <= anio_fin <= 2030:
                log.info(f"PARTIAL DATES: Years range detected: {anio_inicio}-{anio_fin}")
                entidades["_es_consulta_periodo"] = True
                entidades["fecha"] = None
                entidades["dia_semana"] = None
                entidades["tipo_consulta"] = "comparativa"
                entidades["es_comparativa"] = True
                entidades["periodo_comparacion"] = f"{anio_inicio}-{anio_fin}"
            else:
                log.warning(f"PARTIAL DATES: Out of range years ({fecha_str}). Cleaning the date.")
                entidades["fecha"] = None
        elif re.match(r'^\d{4}$', fecha_str):
            anio = int(fecha_str)
            log.info(f"PARTIAL DATES: Isolated year detected: {anio}")
            entidades["_anio_consulta"] = anio
            entidades["_es_consulta_periodo"] = True
            entidades["fecha"] = None
            entidades["dia_semana"] = None
            # Keep "festivo", "comparativa", "ruta_navegacion" — these
            # carry intent independent of how the date was specified.
            # Previously this branch only protected "comparativa", which
            # silently downgraded "Is Easter Monday a holiday in 2028?"
            # from tipo_consulta="festivo" to tipo_consulta="general"
            # and bypassed the festivo yes/no shortcut entirely.
            _PROTECTED_TIPOS = ("comparativa", "festivo", "ruta_navegacion")
            if entidades.get("tipo_consulta") not in _PROTECTED_TIPOS:
                entidades["tipo_consulta"] = "general"
            if not entidades.get("periodo_comparacion"):
                entidades["periodo_comparacion"] = f"{anio}-{anio}"
        elif re.match(r'^\d{4}-\d{1,2}$', fecha_str):
            partes = fecha_str.split('-')
            anio = int(partes[0])
            mes = int(partes[1])
            if 1 <= mes <= 12:
                log.info(f"PARTIAL DATES: Year-month detected: {anio}-{mes:02d}")
                entidades["_anio_consulta"] = anio
                entidades["_mes_consulta"] = mes
                entidades["_es_consulta_periodo"] = True
                entidades["fecha"] = None
                entidades["dia_semana"] = None
                # Same protection as the year-only branch above.
                _PROTECTED_TIPOS = ("comparativa", "festivo", "ruta_navegacion")
                if entidades.get("tipo_consulta") not in _PROTECTED_TIPOS:
                    entidades["tipo_consulta"] = "general"
                if not entidades.get("periodo_comparacion"):
                    entidades["periodo_comparacion"] = f"{anio}-{anio}"
            else:
                log.warning(f"PARTIAL DATES: Invalid month ({mes}). Cleaning the date.")
                entidades["fecha"] = None

    fecha_str = entidades.get("fecha")
    if fecha_str:
        try:
            fecha_obj = date.fromisoformat(fecha_str)
            dia_real = DIAS_SEMANA_ESPANOL.get(fecha_obj.weekday())
            dia_ext = entidades.get("dia_semana")
            if dia_ext and dia_real and dia_ext.lower().strip() != dia_real:
                # In a comparativa, when the user wrote a specific date AND a
                # weekday name, the weekday is almost always the SECOND term
                # of the comparison ("May 2nd vs a normal Tuesday"), not the
                # day-of-week of the date. Reassign dia_semana → dia_semana_2
                # so the comparison survives, instead of silently overwriting
                # dia_semana with the date's actual weekday and losing the
                # comparison entirely.
                is_comp = (
                    entidades.get("tipo_consulta") == "comparativa"
                    or entidades.get("es_comparativa")
                )
                if is_comp and not entidades.get("dia_semana_2"):
                    log.info(
                        f"Validation: comparativa with fecha={fecha_str} "
                        f"({dia_real}) and dia_semana='{dia_ext}'. "
                        f"Reassigning dia_semana → dia_semana_2='{dia_ext}'."
                    )
                    entidades["dia_semana_2"] = dia_ext
                    entidades["dia_semana"] = dia_real
                else:
                    log.info(f"Validation: dia_semana '{dia_ext}' ≠ {fecha_str} ({dia_real}). Correcting.")
                    entidades["dia_semana"] = dia_real
            elif not dia_ext:
                entidades["dia_semana"] = dia_real
        except ValueError:
            pass

    ENGLISH_TO_SPANISH_DAY = {
        "monday": "lunes", "tuesday": "martes", "wednesday": "miércoles",
        "thursday": "jueves", "friday": "viernes", "saturday": "sábado", "sunday": "domingo",
    }
    if not entidades.get("dia_semana") and not entidades.get("festivo_movil"):
        m = PATRON_DIAS_SEMANA.search(consulta_original)
        if m:
            dia_encontrado = m.group(1).lower()
            dia_encontrado = ENGLISH_TO_SPANISH_DAY.get(dia_encontrado, dia_encontrado)
            entidades["dia_semana"] = dia_encontrado
            log.info(f"Validation: dia_semana extracted from the text → '{dia_encontrado}'")

    dia_actual = entidades.get("dia_semana")
    dia_actual_2 = entidades.get("dia_semana_2")
    if dia_actual or dia_actual_2:
        # Collect every day token mentioned in the query, in order.
        dias_en_consulta = [
            mm.group(1).lower() for mm in PATRON_DIAS_SEMANA.finditer(consulta_original)
        ]

        def _norm_dia(s: str) -> str:
            return s.lower().replace("á", "a").replace("é", "e") if s else ""

        # Map every form (Spanish, English, with/without accent) to a single
        # integer 0-6 so "lunes" and "monday" compare as equal. Without this,
        # the set comparison below treats them as different tokens and fires
        # a noisy "Correcting" log on every cross-language query.
        _DIA_A_INT = {
            "lunes": 0, "monday": 0,
            "martes": 1, "tuesday": 1,
            "miercoles": 2, "miércoles": 2, "wednesday": 2,
            "jueves": 3, "thursday": 3,
            "viernes": 4, "friday": 4,
            "sabado": 5, "sábado": 5, "saturday": 5,
            "domingo": 6, "sunday": 6,
        }
        def _dia_id(s: str):
            if not s:
                return None
            k = s.lower()
            if k in _DIA_A_INT:
                return _DIA_A_INT[k]
            # accent-folded fallback
            return _DIA_A_INT.get(_norm_dia(s))

        dias_norm = [_norm_dia(d) for d in dias_en_consulta]
        dia_actual_norm = _norm_dia(dia_actual) if dia_actual else ""
        dia_actual_2_norm = _norm_dia(dia_actual_2) if dia_actual_2 else ""

        # If extraction's pair doesn't match the pair in the query, reset
        # from the query (preserves the user's order: day1 = first mention,
        # day2 = second mention). Both Spanish and English tokens are kept
        # as-is — downstream MAPEOs handle either language.
        if dias_norm:
            extracted_ids = {i for i in (_dia_id(dia_actual), _dia_id(dia_actual_2)) if i is not None}
            query_ids = {i for i in (_dia_id(d) for d in dias_en_consulta) if i is not None}
            extracted_set = {d for d in (dia_actual_norm, dia_actual_2_norm) if d}
            query_set = set(dias_norm)
            # Compare by integer ID first (language-agnostic). Only fall
            # through to the legacy text comparison when one side has no
            # mappable IDs (e.g. truly unknown tokens).
            mismatch = (
                (extracted_ids != query_ids) if (extracted_ids or query_ids)
                else (extracted_set != query_set)
            )
            if mismatch:
                log.info(
                    f"Validation: query days {dias_en_consulta} "
                    f"≠ extracted ({dia_actual}, {dia_actual_2}). Correcting."
                )
                entidades["dia_semana"] = dias_en_consulta[0]
                entidades["dia_semana_2"] = (
                    dias_en_consulta[1] if len(dias_en_consulta) > 1 else None
                )
                # Drop a fecha that no longer matches the (possibly new) day1.
                if entidades.get("fecha"):
                    try:
                        f = date.fromisoformat(entidades["fecha"])
                        if DIAS_SEMANA_ESPANOL.get(f.weekday()) != _norm_dia(
                            entidades["dia_semana"]
                        ):
                            entidades["fecha"] = None
                    except ValueError:
                        pass

    if "laborable" in consulta_lower or "workday" in consulta_lower or "weekday" in consulta_lower:
        entidades["es_laborable_explicito"] = True

    # Detect "by month" / "per month" / "which months" intent. The user
    # wants the GROUPING dimension to be calendar month (Jan/Feb/.../Dec),
    # not zone or sensor or hour. Without this hint the LLM defaults to
    # "rank zones" for general questions, which gives the wrong answer
    # to "in which months is there more traffic".
    _MONTH_GROUPING = re.compile(
        r"\b(?:"
        r"(?:in\s+)?which\s+months?"           # which months / in which months
        r"|by\s+months?|per\s+months?"         # by month / per month
        r"|monthly\s+(?:traffic|breakdown|trend|pattern)"
        r"|(?:en\s+)?qu[eé]\s+meses"           # qué meses / en qué meses
        r"|por\s+meses?"                       # por mes / por meses
        r"|mensualmente"                       # mensualmente
        r"|cada\s+mes"                         # cada mes
        r"|mes\s+a\s+mes"                      # mes a mes
        r")\b",
        re.IGNORECASE,
    )
    if _MONTH_GROUPING.search(consulta_lower):
        entidades["_agrupar_por_mes"] = True
        log.info(
            "Month-grouping intent detected → SQL must GROUP BY mes "
            "(calendar month 1-12), not by zone/sensor/hour"
        )

    # Detect "right now" / "ahora mismo" / "currently" intent. The system
    # only has historical data — when the user asks about the present
    # moment, the answer must explicitly say so rather than silently
    # presenting historical averages as live readings.
    _REALTIME = re.compile(
        r"\b(?:"
        r"right\s+now|at\s+the\s+moment|currently"
        r"|how\s+is\s+(?:traffic|the\s+traffic)\s+now"
        r"|ahora\s+mismo|en\s+este\s+momento|en\s+este\s+instante"
        r"|c[oó]mo\s+est[aá]\s+(?:el\s+tr[aá]fico\s+)?ahora"
        r"|tr[aá]fico\s+ahora"
        r")\b",
        re.IGNORECASE,
    )
    if _REALTIME.search(consulta_lower):
        entidades["_query_realtime"] = True
        log.info(
            "Real-time intent detected → response must disclaim that "
            "this system has only historical data, not live readings"
        )

    destino = entidades.get("destino_zona")
    if destino:
        destino_lower = destino.lower().strip()
        mencionado = False

        # Collapse hyphens so "A-4" matches "a4" and vice versa
        # (highway and ring-road codes are written both ways in user queries).
        consulta_nohyphen = consulta_lower.replace("-", "")

        for v in [destino_lower] + (destino_lower.split("/") if "/" in destino_lower else []):
            v_stripped = v.strip()
            if v_stripped and (
                v_stripped in consulta_lower
                or v_stripped.replace("-", "") in consulta_nohyphen
            ):
                mencionado = True
                break

        if not mencionado:
            for clave in MAPEO_DESTINO_ZONA:
                if clave in consulta_lower or clave.replace("-", "") in consulta_nohyphen:
                    mencionado = True
                    break
        
        if not mencionado:
            palabras_destino = [p for p in destino_lower.split() if len(p) > 2]
            if len(palabras_destino) >= 2:
                coincidencias = sum(1 for p in palabras_destino if p in consulta_lower)
                if coincidencias >= 2:
                    mencionado = True
                    log.info(f"Validation: destino_zona '{destino}' acepted because of partial match ({coincidencias}/{len(palabras_destino)} words)")
        
        if not mencionado:
            ENGLISH_EQUIVALENTS = {
                "palacio real": ["royal palace", "palace"],
                "estadio": ["stadium", "the stadium"],
                "bernabéu": ["bernabeu", "bernabéu", "stadium"],
                "aeropuerto": ["airport"],
                "centro": ["downtown", "city center", "city centre"],
            }
            for es_name, en_names in ENGLISH_EQUIVALENTS.items():
                if es_name in destino_lower:
                    for en_name in en_names:
                        if en_name in consulta_lower:
                            mencionado = True
                            log.info(f"Validation: destino_zona '{destino}' accepted via English equivalent '{en_name}'")
                            break
                if mencionado:
                    break
        if not mencionado:
            log.info(f"Validation: destino_zona '{destino}' is not in the query. Erasing.")
            entidades["destino_zona"] = None

    MAPEO_ENTRADA_ACCESO = {
        "entrada norte": "norte_a1", "acceso norte": "norte_a1",
        "entrada noreste": "noreste_a2", "acceso noreste": "noreste_a2",
        "entrada este": "este_a3", "acceso este": "este_a3",
        "entrada sur": "sur_a4", "acceso sur": "sur_a4",
        "entrada suroeste": "sur_a42", "acceso suroeste": "sur_a42",
        "entrada oeste": "oeste_a5", "acceso oeste": "oeste_a5",
        "entrada noroeste": "noroeste_a6", "acceso noroeste": "noroeste_a6",
    }
    destino_val = entidades.get("destino_zona", "")
    if destino_val:
        destino_lower_acc = destino_val.lower().strip()
        if destino_lower_acc in MAPEO_ENTRADA_ACCESO:
            if not entidades.get("_zona_acceso_override"):
                entidades["_zona_acceso_override"] = MAPEO_ENTRADA_ACCESO[destino_lower_acc]
            entidades["destino_zona"] = None
            log.info(f"Validation: destino_zona '{destino_val}' reinterpreted as an access '{MAPEO_ENTRADA_ACCESO[destino_lower_acc]}'")

    if entidades.get("tipo_consulta") == "comparativa" and not entidades.get("franja_horaria_2"):
        franjas_patron = re.findall(r'\b(mañana|tarde|noche|mediodía|mediodia|morning|afternoon|evening|night)\b', consulta_lower)
        
        franja_map_en = {"morning": "mañana", "afternoon": "tarde", "evening": "tarde", "night": "noche"}
        franjas_patron = [franja_map_en.get(f, f) for f in franjas_patron]
        if len(franjas_patron) >= 2:
            entidades["franja_horaria"] = franjas_patron[0]
            entidades["franja_horaria_2"] = franjas_patron[1]
            log.info(f"Validation: detected two ranges → '{franjas_patron[0]}' vs '{franjas_patron[1]}'")

    # =====================================================================
    # Detect driveways (autopistas) in the query question and map to the acess zone
    # =====================================================================
    MAPEO_AUTOPISTA_ACCESO = {
        "a-1": "norte_a1", "a1": "norte_a1",
        "a-2": "noreste_a2", "a2": "noreste_a2",
        "a-3": "este_a3", "a3": "este_a3",
        "a-4": "sur_a4", "a4": "sur_a4",
        "a-42": "sur_a42", "a42": "sur_a42",
        "a-5": "oeste_a5", "a5": "oeste_a5",
        "a-6": "noroeste_a6", "a6": "noroeste_a6",
    }
    autopista_mencionada = None
    for autopista, zona_id in MAPEO_AUTOPISTA_ACCESO.items():
        if re.search(r'\b' + re.escape(autopista) + r'\b', consulta_lower):
            autopista_mencionada = (autopista, zona_id)
            break
    if not autopista_mencionada and "autovía de toledo" in consulta_lower:
        autopista_mencionada = ("a-42", "sur_a42")
    
    if not autopista_mencionada:
        m30_patterns = [r'\bm-30\b', r'\bm30\b', r'\bc-30\b', r'\bc30\b', r'\bcalle 30\b']
        for pat in m30_patterns:
            if re.search(pat, consulta_lower):
                if not entidades.get("destino_zona"):
                    entidades["destino_zona"] = "M-30"
                    log.info(f"M-30: '{pat}' detected → destino_zona='M-30'")
                dato_faltante = entidades.get("dato_faltante")
                if dato_faltante and dato_faltante.strip() and dato_faltante.lower() != "null":
                    log.info(f"M-30: Cleaning dato_faltante (M-30 is a sufficient zone)")
                    entidades["dato_faltante"] = None
                break
    
    if autopista_mencionada:
        autopista_nombre, zona_acceso_id = autopista_mencionada
        if not entidades.get("_zona_acceso_override"):
            entidades["_zona_acceso_override"] = zona_acceso_id
            log.info(f"driveway '{autopista_nombre}' detectada → acceso '{zona_acceso_id}'")
        dato_faltante = entidades.get("dato_faltante")
        if dato_faltante and dato_faltante.strip() and dato_faltante.lower() != "null":
            log.info(f"Cleaning inecesary dato_faltante (driveway '{autopista_nombre}' was already enough)")
            entidades["dato_faltante"] = None

    # =====================================================================
    # Clean dato_faltante when we have enough context
    # =====================================================================
    dato_faltante = entidades.get("dato_faltante")
    if dato_faltante and dato_faltante.strip() and dato_faltante.lower() != "null":
        tiene_zona_destino = bool(entidades.get("destino_zona"))
        tiene_acceso = bool(entidades.get("_zona_acceso_override")) or bool(entidades.get("origen"))
        tiene_autopista = autopista_mencionada is not None
        tipo_consulta = entidades.get("tipo_consulta", "")
        
        # Case 1: Question "Best time to?" with autopista/acceso → doesn't need more information
        if tipo_consulta == "hora_optima" and (tiene_autopista or tiene_acceso or tiene_zona_destino):
            log.info(f"Cleaning dato_faltante for hora_optima (it has zone/access)")
            entidades["dato_faltante"] = None
        
        # Case 1b: Route/access query with origin → can recommend access route without destination
        elif tipo_consulta in ("ruta_optima", "hora_optima", "general") and tiene_acceso and not tiene_zona_destino:
            log.info(f"Cleaning dato_faltante for route query with origen='{entidades.get('origen')}' (can recommend access route)")
            entidades["dato_faltante"] = None
        
        # Caso 2: The question is about a destination zone (Bernabéu, Retiro, etc.) → doesn't need an origin
        elif tiene_zona_destino and ("ciudad" in str(dato_faltante).lower() or "origen" in str(dato_faltante).lower() or "dónde vienes" in str(dato_faltante).lower() or "donde vienes" in str(dato_faltante).lower() or "where are you" in str(dato_faltante).lower() or "which city" in str(dato_faltante).lower()):
            log.info(f"Cleaning dato_faltante (it already has destino '{entidades['destino_zona']}', doesn't need an origin)")
            entidades["dato_faltante"] = None
        
        # Caso 3: General comparison "every day/acess" → it doesn't need to specify which
        elif tipo_consulta == "comparativa" and entidades.get("es_comparativa"):
            patrones_comparativa_general = [
                r'(?:tres|3|peor|mejor|más|menos|todos)\s+(?:día|dias|acceso)',
                r'(?:ha|han)\s+(?:cambiado|mejorado|empeorado|variado)',
                r'(?:desde|entre)\s+(?:la pandemia|2020|2021|2022)',
                r'(?:qué|cual|cuál)\s+(?:acceso|día|zona)\s+(?:tiene|es|está)',
                r'(?:más|menos)\s+(?:afectado|congestionado|tráfico)',
                r'patrón\s+de\s+tráfico',
                r'(?:diferencia|comparar?)\s+.*(?:partido|evento|normal)',
                r'(?:día|dias)\s+de\s+partido',
                # English patterns
                r'(?:three|3|worst|best|most|least|all)\s+(?:days?|access|routes?)',
                r'(?:has|have)\s+(?:changed|improved|worsened|varied)',
                r'(?:since|between)\s+(?:the pandemic|2020|2021|2022)',
                r'(?:which)\s+(?:access|day|zone)\s+(?:has|is)',
                r'(?:most|least)\s+(?:affected|congested|traffic)',
                r'traffic\s+pattern',
                r'(?:difference|compare)\s+.*(?:match|game|event|normal)',
                r'(?:match|game)\s+days?',
            ]
            for patron in patrones_comparativa_general:
                if re.search(patron, consulta_lower):
                    log.info(f"Cleaning dato_faltante for general comparison (patrón: {patron})")
                    entidades["dato_faltante"] = None
                    break
            if entidades.get("dato_faltante") and tiene_zona_destino:
                log.info(f"Cleaning dato_faltante for comparation with destino '{entidades['destino_zona']}'")
                entidades["dato_faltante"] = None
        
        # Case 4: Mentioned or given period comparison ( if user says 2020-2023, etc.) → we don't need more information
        elif entidades.get("periodo_comparacion"):
            log.info(f"Cleaning dato_faltante (it has periodo_comparacion: {entidades['periodo_comparacion']})")
            entidades["dato_faltante"] = None
        
        # Caso 5: General/state question with destination zone → we don't need more information
        elif tipo_consulta in ("estado_zona", "general") and tiene_zona_destino:
            log.info(f"Cleaning dato_faltante for estado_zona with destino")
            entidades["dato_faltante"] = None
        
        # Caso 6: They ask about factors or context such as rain, strikes, holidays, etc
        elif tipo_consulta in ("general", "festivo", "estado_zona"):
            patrones_contexto = [
                r'(?:lluvia|llover|llueve|rain|rainy|raining)',
                r'(?:niebla|nieve|nevada|filomena|helada|ola de calor|viento|fog|snow|ice|heat\s*wave|wind)',
                r'(?:huelga|paro|strike)\s*(?:de\s+)?(?:metro|autobús|bus|cercanías|transporte|transport)?',
                r'(?:nochevieja|noche vieja|año nuevo|fin de año|new\s*year)',
                r'(?:cabalgata|día de reyes|reyes magos|three\s*kings)',
                r'(?:semana santa|jueves santo|viernes santo|easter|holy\s*week)',
                r'(?:san isidro|almudena|constitución)',
                r'(?:navidad|nochebuena|christmas|christmas\s*eve)',
                r'(?:black friday|rebajas|sales)',
                r'(?:manifestación|manifestacion|maratón|maraton|orgullo|protest|marathon|pride)',
                r'(?:obras|cortes|roadworks|road\s*closures)\s*(?:en|de|on|in)?',
                r'(?:covid|pandemia|confinamiento|pandemic|lockdown)',
                r'(?:teletrabajo|trabajo remoto|telework|remote\s*work|work\s*from\s*home)',
                r'(?:qué|que|cuál|cual|which)\s+(?:zona|zone)\s+(?:tiene|hay|has)\s+(?:más|mas|mayor|peor|mejor|most|worst|best)',
                r'(?:más|mas|mayor|peor|mejor|most|worst|best)\s+(?:tráfico|trafico|congestión|congestion|atasco|traffic|jams?)',
                r'(?:ranking|comparar|comparativa|compare|comparison)\s+(?:de\s+|of\s+)?(?:zonas|zones)?',
                
                r'(?:quietest|busiest|worst|best|most|least|safest)\s+(?:access|route|road|zone|area|highway)',
                r'(?:qué|que|cuál|cual|which)\s+(?:acceso|ruta|zona|access|route|zone)\s+(?:es|tiene|is|has)',
                r'(?:más|mas|menos|most|least)\s+(?:tranquilo|tranquila|congestionado|quieto|quiet|busy|congested|jammed)',
            ]
            for patron in patrones_contexto:
                if re.search(patron, consulta_lower):
                    log.info(f"Cleaning dato_faltante (question about context: {patron})")
                    entidades["dato_faltante"] = None
                    break
    
    # Case 7: Ranking/superlative questions that don't need origin or destination
    # "What's the quietest access route?" / "Which zone has the worst traffic?"
    dato_faltante = entidades.get("dato_faltante")
    if dato_faltante and dato_faltante.strip() and dato_faltante.lower() != "null":
        PATRONES_RANKING_GENERAL = [
            r'(?:quietest|busiest|worst|best|most|least|safest|easiest)\s+(?:access|route|road|zone|area)',
            r'(?:más|mas|menos|mejor|peor)\s+(?:tranquilo|tranquila|congestionado|atasco)',
            r'(?:qué|que|cuál|cual|which)\s+(?:acceso|ruta|zona|access|route|zone)',
            r'(?:most|least|worst|best)\s+(?:congested|jammed|traffic|quiet)',
        ]
        for patron in PATRONES_RANKING_GENERAL:
            if re.search(patron, consulta_lower):
                log.info(f"Cleaning dato_faltante for ranking question (pattern: {patron})")
                entidades["dato_faltante"] = None
                break

    # =====================================================================
    # Normalize terms if coloquial language
    # =====================================================================
    # "Bilbo" → "Bilbao"
    if entidades.get("origen") and entidades["origen"].lower().strip() in ("bilbo",):
        entidades["origen"] = "Bilbao"
        log.info("Normalizing origen 'Bilbo' → 'Bilbao'")
    
    # "Porto" → "Oporto" (Portuguese/English name vs Spanish name)
    if entidades.get("origen") and entidades["origen"].lower().strip() in ("porto",):
        entidades["origen"] = "Oporto"
        log.info("Normalizing origen 'Porto' → 'Oporto'")
    
    # "la capital" →  Madrid (without specific zone)
    if not entidades.get("origen") and not entidades.get("destino_zona"):
        if "la capital" in consulta_lower or "a madrid" in consulta_lower:
            pass  
    
    # "downtown" / "city center" / "central Madrid" / "centre of Madrid"
    # → Sol/centro. The previous pattern only caught "downtown" and "city
    # center"; "central Madrid" — a very common phrasing in English — fell
    # through, the destino_zona ended up null, and the pipeline then fell
    # back to the norte_a1 access sensors, producing an answer about the
    # A-1 highway when the user asked about the centre. Cover the common
    # English and Spanish variants.
    if not entidades.get("destino_zona"):
        if re.search(
            r'\b(?:'
            r'downtown'
            r'|city\s*cent(?:er|re)'
            r'|central\s+madrid'
            r'|madrid\s+(?:centre|center)'
            r'|cent(?:re|er)\s+of\s+madrid'
            r'|centro\s+de\s+madrid'
            r'|madrid\s+centro'
            r'|heart\s+of\s+madrid'
            r')\b',
            consulta_lower,
        ):
            entidades["destino_zona"] = "centro"
            log.info("'downtown'/'city center'/'central Madrid' → destino_zona='centro'")
    
    # "finde" → fin de semana
    if not entidades.get("dia_semana") and ("finde" in consulta_lower or "fin de semana" in consulta_lower or "weekend" in consulta_lower):
        entidades["dia_semana"] = "sábado"
        log.info("'finde'/'fin de semana'/'weekend' → dia_semana='sábado'")
    
    # "Reti" → Retiro
    if entidades.get("destino_zona") and entidades["destino_zona"].lower().strip() in ("reti", "el reti"):
        entidades["destino_zona"] = "Retiro"
        log.info("Normalizing 'Reti' → 'Retiro'")
        
    if not entidades.get("destino_zona") and re.search(r'\breti\b', consulta_lower):
        entidades["destino_zona"] = "Retiro"
        log.info("Detected 'Reti' in query → destino_zona='Retiro'")

    # =====================================================================
    # (M30 vs C30)
    # =====================================================================
    SINONIMOS_M30 = {"m30", "m-30", "c30", "c-30", "calle 30", "calle30"}
    nombres_m30_en_consulta = [s for s in SINONIMOS_M30 if s in consulta_lower]
    if len(nombres_m30_en_consulta) >= 2:
        log.info(f"Detected comparison of synonims M-30: {nombres_m30_en_consulta}")
        entidades["_sinonimos_misma_via"] = True
        entidades["_via_sinonimos"] = "M-30"
        entidades["_nombres_comparados"] = nombres_m30_en_consulta
        entidades["es_comparativa"] = False
        entidades["tipo_consulta"] = "general"
        entidades["destino_zona"] = "M-30"
        entidades["dato_faltante"] = None
    elif entidades.get("destino_zona") and entidades["destino_zona"].lower().strip() in SINONIMOS_M30:
        entidades["destino_zona"] = "M-30"
        log.info(f"Normalized destino_zona to 'M-30'")

    # =====================================================================
    # Detect seasonal queries such as summer, winter..
    # =====================================================================
    ESTACIONES = {
        "verano": [6, 7, 8],
        "meses de verano": [6, 7, 8],
        "periodo estival": [6, 7, 8],
        "summer": [6, 7, 8],
        "summer months": [6, 7, 8],
        "invierno": [12, 1, 2],
        "meses de invierno": [12, 1, 2],
        "winter": [12, 1, 2],
        "winter months": [12, 1, 2],
        "primavera": [3, 4, 5],
        "spring": [3, 4, 5],
        "otoño": [9, 10, 11],
        "otono": [9, 10, 11],
        "autumn": [9, 10, 11],
        "fall": [9, 10, 11],
    }
    # Walk the dict in insertion order, but track which months-tuple has
    # already been claimed so we don't double-count synonyms ("summer" and
    # "summer months" both map to [6,7,8]).
    seasons_found = []  # list of (nombre, meses) — meses kept distinct
    seen_meses = set()
    for nombre_estacion, meses in ESTACIONES.items():
        if nombre_estacion in consulta_lower:
            meses_key = tuple(meses)
            if meses_key in seen_meses:
                continue
            seen_meses.add(meses_key)
            seasons_found.append((nombre_estacion, meses))
            if len(seasons_found) == 2:
                break

    if seasons_found:
        nombre1, meses1 = seasons_found[0]
        entidades["_es_consulta_estacional"] = True
        entidades["_meses_estacion"] = meses1
        entidades["_nombre_estacion"] = nombre1
        entidades["fecha"] = None
        entidades["dia_semana"] = None
        log.info(f"Season '{nombre1}' detected → months {meses1}")
        if len(seasons_found) == 2:
            nombre2, meses2 = seasons_found[1]
            entidades["_meses_estacion_2"] = meses2
            entidades["_nombre_estacion_2"] = nombre2
            entidades["tipo_consulta"] = "comparativa"
            entidades["es_comparativa"] = True
            log.info(f"Second season '{nombre2}' detected → months {meses2} (comparativa)")
        elif entidades.get("tipo_consulta") not in ("comparativa",):
            entidades["tipo_consulta"] = "general"

    # =====================================================================
    # MULTI-ZONE COMPARISON: Detect queries that compare different zones
    # Ej: "Retiro, Atocha o Cibeles", "Gran Vía vs Chamberí"
    # MULTI-ACCESS: Also detect comparisons between driveways(A-1 vs A-3 vs A-5)
    # =====================================================================
    # Skip this entirely for navigation queries: "How do I get from Atocha
    # to Bernabéu?" mentions two zones but the user wants directions on the
    # corridor between them, NOT a sensor-by-sensor comparison of the two
    # endpoints. Without this guard, the detector flips tipo_consulta back
    # to "comparativa" and the routing intent is lost.
    if (entidades.get("tipo_consulta") == "ruta_navegacion"
            or (entidades.get("origen_navegacion") and entidades.get("destino_navegacion"))):
        return entidades

    if not entidades.get("_zonas_comparativa"):
        zonas_mencionadas = []
        for nombre_zona, zona_id in MAPEO_DESTINO_ZONA.items():
            if len(nombre_zona) > 2 and nombre_zona in consulta_lower:
                idx = consulta_lower.find(nombre_zona)
                if idx >= 0:
                    before = consulta_lower[idx-1] if idx > 0 else " "
                    after = consulta_lower[idx+len(nombre_zona)] if idx+len(nombre_zona) < len(consulta_lower) else " "
                    if not before.isalpha() and not after.isalpha():
                        zonas_mencionadas.append((nombre_zona, zona_id))
        
        AUTOPISTAS_ZONA = {
            "a-1": "norte_a1", "a-2": "noreste_a2", "a-3": "este_a3",
            "a-4": "sur_a4", "a-42": "sur_a42", "a-5": "oeste_a5", "a-6": "noroeste_a6",
        }
        for autopista, zona_id in AUTOPISTAS_ZONA.items():
            if re.search(r'\b' + re.escape(autopista) + r'\b', consulta_lower):
                zonas_mencionadas.append((autopista.upper(), zona_id))
        
        zonas_unicas = {}
        for nombre, zid in zonas_mencionadas:
            if zid not in zonas_unicas:
                zonas_unicas[zid] = nombre
        
        if len(zonas_unicas) >= 2:
            entidades["_zonas_comparativa"] = list(zonas_unicas.keys())
            entidades["_zonas_comparativa_nombres"] = list(zonas_unicas.values())
            entidades["tipo_consulta"] = "comparativa"
            entidades["es_comparativa"] = True
            if not entidades.get("destino_zona"):
                entidades["destino_zona"] = list(zonas_unicas.values())[0]
            log.info(f"MULTI-ZONE COMPARISON: {len(zonas_unicas)} detected zones: {list(zonas_unicas.items())}")

    return entidades
# =====================================================================
#  STEP 2: APPLICATION OF RAG AND CONTEXT
# =====================================================================
MAPEO_ORIGEN_ACCESO = {
    # A-1 (Norte)
    "bilbao": "norte_a1", "san sebastián": "norte_a1", "san sebastian": "norte_a1",
    "vitoria": "norte_a1", "pamplona": "norte_a1", "burgos": "norte_a1",
    "santander": "norte_a1", "logroño": "norte_a1", "logrono": "norte_a1",
    "miranda": "norte_a1",
    # A-2 (Noreste)
    "barcelona": "noreste_a2", "zaragoza": "noreste_a2", "huesca": "noreste_a2",
    "lleida": "noreste_a2", "lérida": "noreste_a2", "guadalajara": "noreste_a2",
    "teruel": "noreste_a2",
    # A-3 (Este)
    "valencia": "este_a3", "alicante": "este_a3", "murcia": "este_a3",
    "albacete": "este_a3", "cuenca": "este_a3", "castellón": "este_a3",
    "castellon": "este_a3",
    # A-4 (Sur)
    "sevilla": "sur_a4", "córdoba": "sur_a4", "cordoba": "sur_a4",
    "jaén": "sur_a4", "jaen": "sur_a4", "granada": "sur_a4",
    "ciudad real": "sur_a4", "málaga": "sur_a4", "malaga": "sur_a4",
    "huelva": "sur_a4", "cádiz": "sur_a4", "cadiz": "sur_a4",
    # A-42 (Toledo)
    "toledo": "sur_a42",
    # A-5 (Oeste)
    "badajoz": "oeste_a5", "cáceres": "oeste_a5", "caceres": "oeste_a5",
    "mérida": "oeste_a5", "merida": "oeste_a5", "lisboa": "oeste_a5",
    "oporto": "oeste_a5", "portugal": "oeste_a5",
    # A-6 (Noroeste)
    "a coruña": "noroeste_a6", "la coruña": "noroeste_a6", "coruña": "noroeste_a6",
    "vigo": "noroeste_a6", "santiago": "noroeste_a6", "pontevedra": "noroeste_a6",
    "lugo": "noroeste_a6", "ourense": "noroeste_a6", "orense": "noroeste_a6",
    "león": "noroeste_a6", "leon": "noroeste_a6", "valladolid": "noroeste_a6",
    "salamanca": "noroeste_a6", "zamora": "noroeste_a6", "ávila": "noroeste_a6",
    "avila": "noroeste_a6", "segovia": "noroeste_a6", "palencia": "noroeste_a6",
    "soria": "noroeste_a6", "galicia": "noroeste_a6",
}
MAPEO_DESTINO_ZONA = {
    "retiro": "retiro", "parque del retiro": "retiro", "museo del prado": "retiro",
    "gran vía": "gran_via", "gran via": "gran_via",
    "plaza de castilla": "plaza_castilla", "castellana norte": "plaza_castilla",
    "castellana": "plaza_castilla",
    "sol": "sol_callao", "callao": "sol_callao", "puerta del sol": "sol_callao",
    "centro": "sol_callao", "centro histórico": "sol_callao",
    "centro de madrid": "sol_callao", "centro madrid": "sol_callao",
    "zona centro": "sol_callao", "el centro": "sol_callao",
    "el centro de madrid": "sol_callao",
    "atocha": "atocha", "estación de atocha": "atocha",
    "bernabéu": "bernabeu", "bernabeu": "bernabeu", "estadio": "bernabeu",
    "santiago bernabéu": "bernabeu",
    "cibeles": "cibeles", "plaza de cibeles": "cibeles", "recoletos": "cibeles",
    "ciudad universitaria": "ciudad_universitaria", "complutense": "ciudad_universitaria",
    "malasaña": "malasana", "malasana": "malasana", "tribunal": "malasana",
    "chamberí": "chamberi", "chamberi": "chamberi", "alonso martínez": "chamberi",
    "moncloa": "moncloa", "argüelles": "moncloa", "arguelles": "moncloa",
    "azca": "azca", "nuevos ministerios": "azca",
    "palacio de congresos": "azca", "palacio congresos": "azca",
    "palacio municipal de congresos": "azca",
    "palacio real": "palacio_real", "ópera": "palacio_real", "opera": "palacio_real",
    "lavapiés": "lavapies", "lavapies": "lavapies", "embajadores": "lavapies",
    "barrio de salamanca": "barrio_salamanca", "salamanca": "barrio_salamanca",
    "barrio salamanca": "barrio_salamanca",
    "serrano": "barrio_salamanca", "goya": "barrio_salamanca",
    "arganzuela": "arganzuela", "legazpi": "arganzuela", "delicias": "arganzuela",
    "palos de la frontera": "arganzuela", "chopera": "arganzuela", "acacias": "arganzuela",
    "ventas": "ventas_pueblo_nuevo", "las ventas": "ventas_pueblo_nuevo",
    "pueblo nuevo": "ventas_pueblo_nuevo",
    "hortaleza": "hortaleza", "canillas": "hortaleza",
    "moratalaz": "moratalaz", "pavones": "moratalaz",
    "carabanchel": "carabanchel_latina", "latina": "carabanchel_latina",
    "ciudad lineal": "ciudad_lineal",
    "san blas": "san_blas", "canillejas": "san_blas",
    "barajas": "noreste_a2", "aeropuerto": "noreste_a2",
    "aeropuerto de barajas": "noreste_a2", "aeropuerto de madrid": "noreste_a2",
    "mad": "noreste_a2",  
    "villaverde": "sur_a4", "usera": "sur_a4",
    "m-30": "m30", "m30": "m30", "m-30 sur": "m30", "m-30 norte": "m30",
    "m-30 este": "m30", "m-30 oeste": "m30",
    "c-30": "m30", "c30": "m30", "calle 30": "m30",
}
MAPEO_DIA_SEMANA = {
    "lunes": 0, "monday": 0,
    "martes": 1, "tuesday": 1,
    "miércoles": 2, "miercoles": 2, "wednesday": 2,
    "jueves": 3, "thursday": 3,
    "viernes": 4, "friday": 4,
    "sábado": 5, "sabado": 5, "saturday": 5,
    "domingo": 6, "sunday": 6,
}
MAPEO_DIA_SEMANA_DUCKDB = {
    "lunes": 1, "monday": 1,
    "martes": 2, "tuesday": 2,
    "miércoles": 3, "miercoles": 3, "wednesday": 3,
    "jueves": 4, "thursday": 4,
    "viernes": 5, "friday": 5,
    "sábado": 6, "sabado": 6, "saturday": 6,
    "domingo": 0, "sunday": 0,
}
MAPEO_DIA_SEMANA_DAYNAME = {
    "lunes": "Monday", "monday": "Monday",
    "martes": "Tuesday", "tuesday": "Tuesday",
    "miércoles": "Wednesday", "miercoles": "Wednesday", "wednesday": "Wednesday",
    "jueves": "Thursday", "thursday": "Thursday",
    "viernes": "Friday", "friday": "Friday",
    "sábado": "Saturday", "sabado": "Saturday", "saturday": "Saturday",
    "domingo": "Sunday", "sunday": "Sunday",
}


KEYWORDS_CONTEXTO = {
    # Spanish keywords
    "lluvia": "lluvia tráfico Madrid efecto",
    "nieve": "nieve nevada Filomena tráfico Madrid",
    "niebla": "niebla visibilidad tráfico Madrid",
    "viento": "viento fuerte tráfico Madrid",
    "huelga": "huelga transporte tráfico Madrid",
    "teletrabajo": "teletrabajo trabajo remoto tráfico Madrid",
    "covid": "covid pandemia tráfico Madrid",
    "obras": "obras cortes tráfico Madrid",
    "filomena": "Filomena nieve tráfico Madrid",
    "nevada": "nieve nevada Filomena tráfico Madrid",
    "cabalgata": "Cabalgata Reyes tráfico Madrid",
    "reyes magos": "Cabalgata Día de Reyes tráfico Madrid",
    "reyes": "Cabalgata Día de Reyes tráfico Madrid",
    "navidad": "Navidad tráfico Madrid diciembre",
    "nochevieja": "Nochevieja fin de año tráfico Madrid",
    "semana santa": "Semana Santa tráfico Madrid",
    "san isidro": "San Isidro fiestas tráfico Madrid",
    "rastro": "Rastro mercado Lavapiés tráfico Madrid",
    "manifestación": "manifestaciones tráfico Madrid Castellana",
    "manifestacion": "manifestaciones tráfico Madrid Castellana",
    "black friday": "Black Friday comercio tráfico Madrid",
    "ola de calor": "ola calor nieve tráfico Madrid meteorología extrema",
    "heladas": "heladas matinales tráfico Madrid frío",
    "helada": "heladas matinales tráfico Madrid frío",
    "tormenta": "tormentas verano lluvia tráfico Madrid",
    "tormentas": "tormentas verano lluvia tráfico Madrid",
    "zbe": "ZBE Zona Bajas Emisiones Madrid Central restricción tráfico etiqueta",
    "zona de bajas emisiones": "ZBE Zona Bajas Emisiones Madrid Central restricción tráfico etiqueta",
    "zona bajas emisiones": "ZBE Zona Bajas Emisiones Madrid Central restricción tráfico etiqueta",
    "bajas emisiones": "ZBE Zona Bajas Emisiones Madrid Central restricción tráfico etiqueta",
    "madrid central": "Madrid Central Madrid 360 ZBE restricción tráfico centro",
    "madrid 360": "Madrid Central Madrid 360 ZBE restricción tráfico centro",
    "etiqueta": "etiqueta DGT medioambiental Madrid Central ZBE restricción",
    "protocolo anticontaminación": "protocolo anticontaminación Madrid restricción tráfico M-30 calor",
    "protocolo anticontaminacion": "protocolo anticontaminación Madrid restricción tráfico M-30 calor",
    "contaminación": "protocolo anticontaminación Madrid restricción tráfico M-30",
    "contaminacion": "protocolo anticontaminación Madrid restricción tráfico M-30",
    "transporte público": "transporte público metro autobús cercanías huelga tráfico Madrid",
    "transporte publico": "transporte público metro autobús cercanías huelga tráfico Madrid",
    "cercanías": "Cercanías huelga transporte público tráfico Madrid accesos",
    "cercanias": "Cercanías huelga transporte público tráfico Madrid accesos",
    "túnel": "túneles M-30 obras cierre limpieza revisión mantenimiento Madrid",
    "túneles": "túneles M-30 obras cierre limpieza revisión mantenimiento Madrid",
    "tuneles": "túneles M-30 obras cierre limpieza revisión mantenimiento Madrid",
    "mantenimiento": "obras cortes mantenimiento túneles M-30 Madrid",
    "limpieza": "limpieza túneles M-30 obras mantenimiento Madrid",
    "revisión": "revisión túneles M-30 obras mantenimiento Madrid",
    "revision": "revisión túneles M-30 obras mantenimiento Madrid",
    "cortes": "obras cortes tráfico Madrid",
    "accidente": "accidentes M-30 tráfico Madrid bloqueo",
    "accidentes": "accidentes M-30 tráfico Madrid bloqueo",
    "maratón": "maratón Madrid cortes tráfico centro",
    "maraton": "maratón Madrid cortes tráfico centro",
    "orgullo": "Orgullo manifestación tráfico Madrid Alcalá Gran Vía",
    # English keywords → Spanish RAG queries
    "rain": "lluvia tráfico Madrid efecto",
    "rainy": "lluvia tráfico Madrid efecto",
    "snow": "nieve nevada Filomena tráfico Madrid",
    "snowfall": "nieve nevada Filomena tráfico Madrid",
    "fog": "niebla visibilidad tráfico Madrid",
    "foggy": "niebla visibilidad tráfico Madrid",
    "wind": "viento fuerte tráfico Madrid",
    "windy": "viento fuerte tráfico Madrid",
    "strike": "huelga transporte tráfico Madrid",
    "telework": "teletrabajo trabajo remoto tráfico Madrid",
    "remote work": "teletrabajo trabajo remoto tráfico Madrid",
    "pandemic": "covid pandemia tráfico Madrid",
    "roadworks": "obras cortes tráfico Madrid",
    "road closure": "obras cortes tráfico Madrid",
    "three kings": "Cabalgata Día de Reyes tráfico Madrid",
    "epiphany": "Cabalgata Día de Reyes tráfico Madrid",
    "christmas": "Navidad tráfico Madrid diciembre",
    "new year": "Nochevieja fin de año tráfico Madrid",
    "easter": "Semana Santa tráfico Madrid",
    "holy week": "Semana Santa tráfico Madrid",
    "good friday": "Viernes Santo Semana Santa tráfico Madrid",
    "parade": "Cabalgata Reyes tráfico Madrid",
    "marathon": "maratón tráfico Madrid cortes",
    "protest": "manifestaciones tráfico Madrid Castellana",
    "demonstration": "manifestaciones tráfico Madrid Castellana",
    "holiday": "festivos tráfico Madrid efecto",
    "festivo": "festivos tráfico Madrid efecto",
    "heat wave": "ola calor nieve tráfico Madrid meteorología extrema",
    "heatwave": "ola calor nieve tráfico Madrid meteorología extrema",
    "heat-wave": "ola calor nieve tráfico Madrid meteorología extrema",
    "frost": "heladas matinales tráfico Madrid frío",
    "storm": "tormentas verano lluvia tráfico Madrid",
    "storms": "tormentas verano lluvia tráfico Madrid",
    "zbe": "ZBE Zona Bajas Emisiones Madrid Central restricción tráfico etiqueta",
    "low emission zone": "ZBE Zona Bajas Emisiones Madrid Central restricción tráfico etiqueta",
    "low-emission zone": "ZBE Zona Bajas Emisiones Madrid Central restricción tráfico etiqueta",
    "emission zone": "ZBE Zona Bajas Emisiones Madrid Central restricción tráfico etiqueta",
    "lez": "ZBE Zona Bajas Emisiones Madrid Central restricción tráfico etiqueta",
    "environmental label": "etiqueta DGT medioambiental Madrid Central ZBE restricción",
    "dgt sticker": "etiqueta DGT medioambiental Madrid Central ZBE restricción",
    "dgt label": "etiqueta DGT medioambiental Madrid Central ZBE restricción",
    "pollution": "protocolo anticontaminación Madrid restricción tráfico M-30",
    "anti-pollution": "protocolo anticontaminación Madrid restricción tráfico M-30",
    "antipollution": "protocolo anticontaminación Madrid restricción tráfico M-30",
    "pollution protocol": "protocolo anticontaminación Madrid restricción tráfico M-30",
    "public transport": "transporte público metro autobús cercanías huelga tráfico Madrid",
    "transport closure": "transporte público metro autobús cercanías huelga tráfico Madrid",
    "transport closed": "transporte público metro autobús cercanías huelga tráfico Madrid",
    "metro strike": "huelga metro transporte público tráfico Madrid",
    "bus strike": "huelga autobús transporte público tráfico Madrid",
    "metro closure": "huelga cierre metro transporte público tráfico Madrid",
    "commuter train": "Cercanías huelga transporte público tráfico Madrid accesos",
    "tunnel": "túneles M-30 obras cierre limpieza revisión mantenimiento Madrid",
    "tunnels": "túneles M-30 obras cierre limpieza revisión mantenimiento Madrid",
    "tunnel closure": "túneles M-30 obras cierre limpieza revisión mantenimiento Madrid",
    "tunnel maintenance": "túneles M-30 obras mantenimiento limpieza Madrid",
    "tunnel cleaning": "túneles M-30 obras limpieza revisión Madrid",
    "maintenance": "obras cortes mantenimiento túneles M-30 Madrid",
    "cleaning": "limpieza túneles M-30 obras mantenimiento Madrid",
    "revision": "revisión túneles M-30 obras mantenimiento Madrid",
    "accident": "accidentes M-30 tráfico Madrid bloqueo",
    "accidents": "accidentes M-30 tráfico Madrid bloqueo",
    "crash": "accidentes M-30 tráfico Madrid bloqueo",
    "crashes": "accidentes M-30 tráfico Madrid bloqueo",
    "collision": "accidentes M-30 tráfico Madrid bloqueo",
}
FACTOR_KEYWORDS_SET = set(KEYWORDS_CONTEXTO.keys())


# Map keywords to the canonical context-doc IDs that should ALWAYS be
# retrieved when the keyword is in the user's query, regardless of how
# the embedder ranks them. This sidesteps the chroma default English
# embedder being unreliable on Spanish-only docs (e.g. ctx_niebla_viento
# silently failing to surface for "fog" / "niebla").
#
# Keep this in sync with the `id` fields in setup_rag.py.
KEYWORDS_CANONICAL_DOCS = {
    # Weather
    "lluvia": ["ctx_lluvia"],
    "rain": ["ctx_lluvia"], "rainy": ["ctx_lluvia"],
    "nieve": ["ctx_nieve_ola_calor"], "nevada": ["ctx_nieve_ola_calor"],
    "filomena": ["ctx_nieve_ola_calor"],
    "snow": ["ctx_nieve_ola_calor"], "snowfall": ["ctx_nieve_ola_calor"],
    "ola de calor": ["ctx_nieve_ola_calor"], "heat wave": ["ctx_nieve_ola_calor"],
    "heladas": ["ctx_nieve_ola_calor"], "helada": ["ctx_nieve_ola_calor"],
    "frost": ["ctx_nieve_ola_calor"], "ice": ["ctx_nieve_ola_calor"],
    "niebla": ["ctx_niebla_viento"], "fog": ["ctx_niebla_viento"], "foggy": ["ctx_niebla_viento"],
    "viento": ["ctx_niebla_viento"], "wind": ["ctx_niebla_viento"], "windy": ["ctx_niebla_viento"],
    "tormenta": ["ctx_lluvia"], "tormentas": ["ctx_lluvia"],
    "storm": ["ctx_lluvia"], "storms": ["ctx_lluvia"],
    # Holidays / events
    "navidad": ["ctx_nochevieja_ano_nuevo"], "christmas": ["ctx_nochevieja_ano_nuevo"],
    "nochevieja": ["ctx_nochevieja_ano_nuevo"], "new year": ["ctx_nochevieja_ano_nuevo"],
    "reyes": ["ctx_reyes_magos"], "reyes magos": ["ctx_reyes_magos"],
    "three kings": ["ctx_reyes_magos"], "epiphany": ["ctx_reyes_magos"],
    "cabalgata": ["ctx_reyes_magos"],
    "semana santa": ["ctx_semana_santa_detalle"], "easter": ["ctx_semana_santa_detalle"],
    "holy week": ["ctx_semana_santa_detalle"],
    "san isidro": ["ctx_san_isidro"],
    "rastro": ["ctx_mercados_rastro"],
    "black friday": ["ctx_dias_especiales_comercio"],
    # City state / policy
    "covid": ["ctx_covid"], "pandemic": ["ctx_covid"], "pandemia": ["ctx_covid"],
    "teletrabajo": ["ctx_teletrabajo"],
    "telework": ["ctx_teletrabajo"], "remote work": ["ctx_teletrabajo"],
    "madrid central": ["ctx_madrid_central"], "madrid 360": ["ctx_madrid_central"],
    "zbe": ["ctx_madrid_central"], "zona de bajas emisiones": ["ctx_madrid_central"],
    "zona bajas emisiones": ["ctx_madrid_central"], "bajas emisiones": ["ctx_madrid_central"],
    "etiqueta": ["ctx_madrid_central"],
    "transporte público": ["ctx_transporte_publico"], "transporte publico": ["ctx_transporte_publico"],
    "cercanías": ["ctx_transporte_publico"], "cercanias": ["ctx_transporte_publico"],
    "huelga": ["ctx_transporte_publico"], "strike": ["ctx_transporte_publico"],
    # Roads / incidents
    "obras": ["ctx_obras_cortes"], "cortes": ["ctx_obras_cortes"],
    "roadworks": ["ctx_obras_cortes"], "road closure": ["ctx_obras_cortes"],
    "túnel": ["ctx_obras_cortes"], "túneles": ["ctx_obras_cortes"], "tuneles": ["ctx_obras_cortes"],
    "mantenimiento": ["ctx_obras_cortes"], "limpieza": ["ctx_obras_cortes"],
    "revisión": ["ctx_obras_cortes"], "revision": ["ctx_obras_cortes"],
    "accidente": ["ctx_accidentes_m30"], "accidentes": ["ctx_accidentes_m30"],
    "accident": ["ctx_accidentes_m30"], "accidents": ["ctx_accidentes_m30"],
    "crash": ["ctx_accidentes_m30"], "crashes": ["ctx_accidentes_m30"],
    "collision": ["ctx_accidentes_m30"],
    "manifestación": ["ctx_manifestaciones_eventos"], "manifestacion": ["ctx_manifestaciones_eventos"],
    "protest": ["ctx_manifestaciones_eventos"], "demonstration": ["ctx_manifestaciones_eventos"],
    "maratón": ["ctx_manifestaciones_eventos"], "maraton": ["ctx_manifestaciones_eventos"],
    "marathon": ["ctx_manifestaciones_eventos"],
    "orgullo": ["ctx_manifestaciones_eventos"],
}
KEYWORDS_CANONICAL_DOCS_SORTED = sorted(KEYWORDS_CANONICAL_DOCS.keys(), key=len, reverse=True)


def _fetch_umbrales_por_zona(conn, zona_id) -> dict:
    """Fetch congestion thresholds for a zone and return them as a dict.

    Consolidates 3 copy-pasted blocks that used to appear inside
    `enriquecer_con_rag`. Returns a mapping {tipo_elem: {p25, p50, ...}}
    or {} if the zone has no threshold data.
    """
    filas = conn.execute("""
        SELECT tipo_elem, p25_ocupacion, p50_ocupacion, p75_ocupacion, p90_ocupacion,
               mediana_punta, mediana_valle, p90_punta, intensidad_media_punta
        FROM umbrales_congestion WHERE zona_id = ?
    """, [zona_id]).fetchall()
    return {
        u[0]: {
            "p25": u[1], "p50": u[2], "p75": u[3], "p90": u[4],
            "med_punta": u[5], "med_valle": u[6],
            "p90_punta": u[7], "intens_punta": u[8],
        }
        for u in filas
    }


def enriquecer_con_rag(conn, chroma_collection, entidades: dict) -> dict:
    
    contexto = {
        "sensor_ids_acceso": [],
        "sensor_ids_destino": [],
        "zona_acceso": None,
        "zona_destino": None,
        "tipo_dia": "laborable",
        "festivo_info": None,
        "fechas_comparables": [],
        "umbrales_acceso": {},
        "umbrales_destino": {},
        "documentos_rag": [],
    }
    origen = entidades.get("origen")
    if origen:
        origen_lower = origen.lower().strip()
        if origen_lower in MAPEO_DESTINO_ZONA:
            log.info(f"INTERNAL RUTE: origin '{origen}' is a zone of Madrid → internal rute")
            entidades["_ruta_interna_origen"] = origen
            origen = None
            entidades["origen"] = None
    if origen:
        origen_lower = origen.lower().strip()
        zona_acceso_id = MAPEO_ORIGEN_ACCESO.get(origen_lower)
        if not zona_acceso_id:
            results = chroma_collection.query(
                query_texts=[f"acceso desde {origen} a Madrid"],
                n_results=5,
                where={"zona_tipo": "acceso"},
            )
            if results['ids'][0]:
                meta = results['metadatas'][0][0]
                zona_acceso_id = meta.get("zona_id")
                contexto["documentos_rag"].extend(results['documents'][0][:3])
        if zona_acceso_id:
            sensores = conn.execute("""
                SELECT sensor_id, sentido
                FROM sensores_zona WHERE zona_id = ?
            """, [zona_acceso_id]).fetchall()
            contexto["sensor_ids_acceso"] = [s[0] for s in sensores]
            zona_info = conn.execute("""
                SELECT zona_id, zona_nombre, descripcion, comunidad_origen
                FROM zonas WHERE zona_id = ?
            """, [zona_acceso_id]).fetchone()
            if zona_info:
                contexto["zona_acceso"] = {
                    "id": zona_info[0], "nombre": zona_info[1],
                    "descripcion": zona_info[2], "comunidades": zona_info[3],
                }
            contexto["umbrales_acceso"] = _fetch_umbrales_por_zona(conn, zona_acceso_id)
    if not contexto["sensor_ids_acceso"] and entidades.get("_zona_acceso_override"):
        zona_acceso_id = entidades["_zona_acceso_override"]
        log.info(f"Usando _zona_acceso_override: {zona_acceso_id}")
        sensores = conn.execute("""
            SELECT sensor_id, sentido
            FROM sensores_zona WHERE zona_id = ?
        """, [zona_acceso_id]).fetchall()
        contexto["sensor_ids_acceso"] = [s[0] for s in sensores]
        zona_info = conn.execute("""
            SELECT zona_id, zona_nombre, descripcion, comunidad_origen
            FROM zonas WHERE zona_id = ?
        """, [zona_acceso_id]).fetchone()
        if zona_info:
            contexto["zona_acceso"] = {
                "id": zona_info[0], "nombre": zona_info[1],
                "descripcion": zona_info[2], "comunidades": zona_info[3],
            }
        contexto["umbrales_acceso"] = _fetch_umbrales_por_zona(conn, zona_acceso_id)
    RAG_DISTANCIA_UMBRAL = 1.3  
    destino = entidades.get("destino_zona")
    if destino:
        destino_lower = destino.lower().strip()

        # ── LEVEL 1: Hardcoded dictionary ──
        zona_destino_id = MAPEO_DESTINO_ZONA.get(destino_lower)
        if not zona_destino_id:
            for prefix in ["barrio ", "barrio de ", "zona ", "zona de ", "distrito ", "distrito de ", "el ", "la ", "los ", "las "]:
                if destino_lower.startswith(prefix):
                    stripped = destino_lower[len(prefix):]
                    zona_destino_id = MAPEO_DESTINO_ZONA.get(stripped)
                    if zona_destino_id:
                        log.info(f"LEVEL 1 destination (diccionario, stripped '{prefix}'): '{stripped}' → zona {zona_destino_id}")
                        break
        if not zona_destino_id:
            for suffix in [" de madrid", " madrid", " de la ciudad"]:
                if destino_lower.endswith(suffix):
                    stripped = destino_lower[:-len(suffix)].strip()
                    zona_destino_id = MAPEO_DESTINO_ZONA.get(stripped)
                    if zona_destino_id:
                        log.info(f" LEVEL 1 destination (diccionario, stripped suffix '{suffix}'): '{stripped}' → zona {zona_destino_id}")
                        break
        if not zona_destino_id:
            temp = destino_lower
            for prefix in ["el ", "la ", "los ", "las "]:
                if temp.startswith(prefix):
                    temp = temp[len(prefix):]
                    break
            for suffix in [" de madrid", " madrid"]:
                if temp.endswith(suffix):
                    temp = temp[:-len(suffix)].strip()
                    break
            if temp != destino_lower:
                zona_destino_id = MAPEO_DESTINO_ZONA.get(temp)
                if zona_destino_id:
                    log.info(f"LEVEL 1 destination (diccionario, prefix+suffix): '{temp}' → zona {zona_destino_id}")
        if zona_destino_id:
            log.info(f"LEVEL 1 destination(diccionario): '{destino}' → zona {zona_destino_id}")

        # ── LEVEL 2: Literal search in sensor_calles (SQL LIKE) ──
        if not zona_destino_id:
            try:
                calle_sensores = conn.execute("""
                    SELECT sc.sensor_id, sz.zona_id, sc.calle_nombre, sc.distancia_m
                    FROM sensor_calles sc
                    JOIN sensores_zona sz ON sc.sensor_id = sz.sensor_id
                    WHERE UPPER(sc.calle_nombre) LIKE UPPER(?)
                    ORDER BY sc.distancia_m ASC
                    LIMIT 10
                """, [f"%{destino}%"]).fetchall()

                if calle_sensores:
                    zona_destino_id = calle_sensores[0][1]
                    sensor_ids_calle = list(set(s[0] for s in calle_sensores if s[1] == zona_destino_id))
                    if sensor_ids_calle:
                        contexto["sensor_ids_destino"] = sensor_ids_calle
                    log.info(f"LEVEL 2 destination (SQL): '{destino}' → zona {zona_destino_id}, {len(sensor_ids_calle)} sensores")
            except Exception as e:
                log.debug(f"LEVEL 2 destination (SQL): An Error ocurred searching in sensor_calles: {e}")

        # ── LEVEL 3: Semantic search in ChromaDB (by distancia) ──
        # Skip when the access override has already pinned the access zone
        # deterministically (highway code → access). The semantic search
        # often picks the wrong neighbour (A-2 ranked closer to noroeste_a6
        # than to noreste_a2) and the override is the source of truth.
        if not zona_destino_id and not entidades.get("_zona_acceso_override"):
            try:
                results_rag = chroma_collection.query(
                    query_texts=[destino],
                    n_results=5,
                    include=["documents", "metadatas", "distances"],
                )
                if results_rag['ids'][0]:
                    for i, dist in enumerate(results_rag['distances'][0]):
                        if dist > RAG_DISTANCIA_UMBRAL:
                            log.debug(f"LEVEL 3 destination (RAG): result {i} descarted (distance {dist:.3f} > umbral {RAG_DISTANCIA_UMBRAL})")
                            break  

                        meta = results_rag['metadatas'][0][i]
                        doc_text = results_rag['documents'][0][i]
                        sensor_id_rag = meta.get("sensor_id")

                        if sensor_id_rag:
                            zona_destino_id = meta.get("zona_id")
                            contexto["sensor_ids_destino"] = [int(sensor_id_rag)]
                            contexto["_landmark_encontrado"] = destino
                            contexto["_landmark_doc"] = doc_text[:500]
                            contexto["_destino_via_rag_only"] = True
                            log.info(f"LEVEL 3 destination (RAG sensor): '{destino}' → sensor {sensor_id_rag}, zona {zona_destino_id} (distance {dist:.3f})")
                        elif meta.get("zona_id"):
                            zona_destino_id = meta["zona_id"]
                            log.info(f"LEVEL 3 destination (RAG zone): '{destino}' → zone {zona_destino_id} (distance {dist:.3f})")
                        else:
                            continue  

                        contexto["documentos_rag"].extend(results_rag['documents'][0][:3])
                        break  

                    if not zona_destino_id:
                        log.info(f"LEVEL 3 destination (RAG): '{destino}' without valid results (all > umbral {RAG_DISTANCIA_UMBRAL} or without zona_id)")
            except Exception as e:
                log.debug(f"LEVEL 3 destination (RAG): Error in the search in ChromaDB: {e}")

        if zona_destino_id:
            if not contexto["sensor_ids_destino"]:
                sensores = conn.execute("""
                    SELECT sensor_id
                    FROM sensores_zona WHERE zona_id = ?
                """, [zona_destino_id]).fetchall()
                contexto["sensor_ids_destino"] = [s[0] for s in sensores]

            zona_info = conn.execute("""
                SELECT zona_id, zona_nombre, descripcion
                FROM zonas WHERE zona_id = ?
            """, [zona_destino_id]).fetchone()
            if zona_info:
                contexto["zona_destino"] = {
                    "id": zona_info[0], "nombre": zona_info[1],
                    "descripcion": zona_info[2],
                }
            contexto["umbrales_destino"] = _fetch_umbrales_por_zona(conn, zona_destino_id)
    # =====================================================================
    # MULTI-ZONE COMPARISON: Resolve sensors for ALL the zones of the comparison
    # =====================================================================
    if entidades.get("_zonas_comparativa"):
        zonas_comp = entidades["_zonas_comparativa"]
        zonas_comp_nombres = entidades.get("_zonas_comparativa_nombres", [])
        contexto["_zonas_comparativa_info"] = []
        all_sensor_ids_comp = []
        # FIX: also build the sensor→zona map and flag this as multi-zona so
        # the SQL prompt uses the proven ranking_zona_info pattern
        # (single SELECT with JOIN sensores_zona + GROUP BY sz.zona_id) instead
        # of the multi_zona_info "one SELECT per zone" pattern that the LLM
        # consistently fails to honour — it picks only the first zone's
        # sensors and produces a single-zone SELECT, then writes a comparison
        # answer where the second zone has no measured data.
        sensor_zona_map_comp = {}
        for i, zona_id_comp in enumerate(zonas_comp):
            zona_nombre = zonas_comp_nombres[i] if i < len(zonas_comp_nombres) else zona_id_comp
            sensores_comp = conn.execute("""
                SELECT sensor_id FROM sensores_zona WHERE zona_id = ?
            """, [zona_id_comp]).fetchall()
            sensor_ids_comp = [s[0] for s in sensores_comp]
            zona_info_comp = conn.execute("""
                SELECT zona_id, zona_nombre, descripcion FROM zonas WHERE zona_id = ?
            """, [zona_id_comp]).fetchone()
            zona_info_dict = None
            if zona_info_comp:
                zona_info_dict = {
                    "id": zona_info_comp[0], "nombre": zona_info_comp[1],
                    "descripcion": zona_info_comp[2],
                }
            contexto["_zonas_comparativa_info"].append({
                "zona_id": zona_id_comp,
                "nombre": zona_info_dict["nombre"] if zona_info_dict else zona_nombre,
                "sensor_ids": sensor_ids_comp,
                "zona_info": zona_info_dict,
            })
            all_sensor_ids_comp.extend(sensor_ids_comp)
            sensor_zona_map_comp[zona_id_comp] = sensor_ids_comp
            log.info(f"MULTI-ZONE: Zone '{zona_nombre}' ({zona_id_comp}) → {len(sensor_ids_comp)} sensors")
        contexto["sensor_ids_destino"] = list(set(all_sensor_ids_comp))
        # Hand the LLM the proven ranking pattern: it groups by zona_id with
        # a JOIN, which collapses the comparison to a single clean SELECT.
        contexto["_sensor_zona_map"] = sensor_zona_map_comp
        contexto["_es_consulta_multi_zona"] = True
        log.info(f"MULTI-ZONE: Total sensors for the comparison: {len(contexto['sensor_ids_destino'])}")
    
    if not contexto["sensor_ids_acceso"] and not contexto["sensor_ids_destino"]:
        consulta_original = entidades.get("_consulta_original", "tráfico en Madrid")
        results = chroma_collection.query(
            query_texts=[consulta_original],
            n_results=5,
        )
        if results['ids'][0]:
            contexto["documentos_rag"].extend(results['documents'][0][:3])
            for meta in results['metadatas'][0]:
                zona_id = meta.get("zona_id")
                if zona_id:
                    sensores = conn.execute("""
                        SELECT sensor_id FROM sensores_zona WHERE zona_id = ?
                    """, [zona_id]).fetchall()
                    if sensores:  
                        if meta.get("zona_tipo") == "acceso":
                            if not contexto["sensor_ids_acceso"]:
                                contexto["sensor_ids_acceso"] = [s[0] for s in sensores]
                        else:
                            if not contexto["sensor_ids_destino"]:
                                contexto["sensor_ids_destino"] = [s[0] for s in sensores]
                        if contexto["sensor_ids_acceso"] and contexto["sensor_ids_destino"]:
                            break

    if not contexto["sensor_ids_acceso"] and not contexto["sensor_ids_destino"]:
        consulta_lower_q18 = entidades.get("_consulta_original", "").lower()
        PATRONES_TODOS_ACCESOS = [
            r'\baccesos\s+(?:a|de|en)\s+madrid\b',
            r'\blos\s+accesos\b',
            r'\btodos\s+los\s+accesos\b',
            r'\bentradas?\s+(?:a|de|en)\s+madrid\b',
            r'\blas\s+entradas\b',
            # English patterns
            r'\baccess\s+(?:routes?|roads?)\s+(?:to|into|from)\s+madrid\b',
            r'\ball\s+(?:access|entry)\s+(?:routes?|roads?|points?)\b',
            r'\bentrance?s?\s+(?:to|into)\s+madrid\b',
        ]
        es_todos_accesos = any(re.search(pat, consulta_lower_q18) for pat in PATRONES_TODOS_ACCESOS)
        if es_todos_accesos:
            log.info("Detected 'accesos a Madrid' → loading sensores of ALL the accesses.")
            accesos_zonas = conn.execute("""
                SELECT sz.sensor_id, sz.zona_id
                FROM sensores_zona sz
                JOIN zonas z ON sz.zona_id = z.zona_id
                WHERE z.zona_tipo = 'acceso'
                ORDER BY sz.zona_id, sz.sensor_id
            """).fetchall()
            if accesos_zonas:
                contexto["sensor_ids_acceso"] = [s[0] for s in accesos_zonas]
                contexto["_es_consulta_multi_zona"] = True
                sensor_zona_map = {}
                for s_id, z_id in accesos_zonas:
                    if z_id not in sensor_zona_map:
                        sensor_zona_map[z_id] = []
                    sensor_zona_map[z_id].append(s_id)
                contexto["_sensor_zona_map"] = sensor_zona_map
                contexto["_zonas_comparativa_info"] = []
                for z_id, s_ids in sensor_zona_map.items():
                    zona_info = conn.execute("""
                        SELECT zona_id, zona_nombre, descripcion FROM zonas WHERE zona_id = ?
                    """, [z_id]).fetchone()
                    if zona_info:
                        contexto["_zonas_comparativa_info"].append({
                            "zona_id": z_id,
                            "nombre": zona_info[1],
                            "sensor_ids": s_ids,
                            "zona_info": {"id": zona_info[0], "nombre": zona_info[1], "descripcion": zona_info[2]},
                        })
                log.info(f"{len(contexto['sensor_ids_acceso'])} sensors of {len(sensor_zona_map)} loaded acceses.")

  
    if not contexto["sensor_ids_acceso"] and not contexto["sensor_ids_destino"]:
        consulta_lower = entidades.get("_consulta_original", "").lower()
        es_consulta_general = any(kw in consulta_lower for kw in [
            "más tráfico", "mayor ocupación", "peor", "mejor", "más congestion",
            "ranking", "comparar", "todas las zonas", "toda madrid", "sitio",
            "más diferencia", "mayor diferencia", "menos diferencia",
            "qué zona", "cuál zona", "cual zona", "que zona",
            "qué acceso", "cuál acceso", "cual acceso", "que acceso",
            # English equivalents
            "most traffic", "highest occupancy", "worst", "best", "most congestion",
            "compare", "all zones", "all of madrid",
            "most difference", "biggest difference", "least difference",
            "which zone", "which access", "which route",
            "quietest", "busiest", "safest", "easiest",
        ])
        
        if es_consulta_general:
            log.info("General query without zone → top sensors of all the zones.")
            sensores_fallback = conn.execute("""
                SELECT sensor_id, zona_id FROM (
                    SELECT sensor_id, zona_id,
                           ROW_NUMBER() OVER (PARTITION BY zona_id ORDER BY score DESC, sensor_id) AS rn
                    FROM sensores_zona
                ) WHERE rn <= 3
                ORDER BY zona_id
            """).fetchall()
            contexto["sensor_ids_destino"] = [s[0] for s in sensores_fallback]
            contexto["_es_consulta_multi_zona"] = True
            sensor_zona_map = {}
            for s_id, z_id in sensores_fallback:
                if z_id not in sensor_zona_map:
                    sensor_zona_map[z_id] = []
                sensor_zona_map[z_id].append(s_id)
            contexto["_sensor_zona_map"] = sensor_zona_map
            log.info(f"{len(contexto['sensor_ids_destino'])} sensors of {len(sensor_zona_map)} zones.")
        else:
            # Decide whether arbitrary sensors are useful here. For
            # holiday/factual/factor questions with no destino and no
            # comparativa/data dimension the user cares about, picking
            # an arbitrary northbound highway (norte_a1) and computing
            # its traffic skews the answer toward irrelevant numbers.
            # In those cases, leave sensor_ids_acceso empty and let the
            # Step 2.5 RAG-only path handle it.
            tipo = (entidades.get("tipo_consulta") or "").lower()
            es_factual = tipo in ("festivo", "general") and not (
                entidades.get("destino_zona")
                or entidades.get("origen")
                or entidades.get("origen_navegacion")
                or entidades.get("destino_navegacion")
                or entidades.get("hora_preferida")
                or entidades.get("franja_horaria")
                or entidades.get("es_comparativa")
            )
            if es_factual:
                log.info(
                    "RAG didn't return any sensor and the query has no zone/route/time "
                    "dimension; skipping the norte_a1 fallback so Step 2.5 (RAG-only) "
                    "answers from the knowledge base only."
                )
                contexto["sensor_ids_acceso"] = []
            else:
                log.warning("RAG didn't return any sensor. Using fallback zone (norte_a1).")
                sensores_fallback = conn.execute("""
                    SELECT sensor_id FROM sensores_zona WHERE zona_id = 'norte_a1' LIMIT 20
                """).fetchall()
                if not sensores_fallback:
                    sensores_fallback = conn.execute("""
                        SELECT sensor_id FROM sensores_zona LIMIT 20
                    """).fetchall()
                contexto["sensor_ids_acceso"] = [s[0] for s in sensores_fallback]
                log.info(f"Fallback with {len(contexto['sensor_ids_acceso'])} sensors.")

    # =====================================================================
    # QUERY RAG OF CONTEXT — Seaches for documents with relevant context
    # and it adds them to documentos_rag to inject them in the prompts of the LLM.
    # =====================================================================
    consulta_original = entidades.get("_consulta_original", "tráfico en Madrid")
    
    # Query 1: Searches for the original quey withtout type filters
    try:
        results_ctx = chroma_collection.query(
            query_texts=[consulta_original],
            n_results=8,
            include=["documents", "metadatas", "distances"],
        )
        if results_ctx['ids'][0]:
            for i, doc_id in enumerate(results_ctx['ids'][0]):
                if doc_id.startswith("sensor_"):
                    continue
                dist = results_ctx['distances'][0][i] if results_ctx.get('distances') and results_ctx['distances'][0] else 0
                if dist >= 1.7:
                    continue
                doc_text = results_ctx['documents'][0][i]
                if doc_text not in contexto["documentos_rag"]:
                    contexto["documentos_rag"].append(doc_text)
    except Exception as e:
        log.debug(f"Error in the RAG query of context: {e}")
    
    # Query 2: Search estadistical profile and umbrales of the resolved zones
    zonas_resueltas = []
    if contexto.get("zona_acceso"):
        zonas_resueltas.append(contexto["zona_acceso"].get("nombre", ""))
    if contexto.get("zona_destino"):
        zonas_resueltas.append(contexto["zona_destino"].get("nombre", ""))
    
    for zona_nombre in zonas_resueltas:
        if zona_nombre:
            try:
                results_perfil = chroma_collection.query(
                    query_texts=[f"perfil estadístico {zona_nombre} hora punta"],
                    n_results=3,
                )
                if results_perfil['ids'][0]:
                    for i, doc_id in enumerate(results_perfil['ids'][0]):
                        if doc_id.startswith("perfil_") or doc_id.startswith("umbral_"):
                            doc_text = results_perfil['documents'][0][i]
                            if doc_text not in contexto["documentos_rag"]:
                                contexto["documentos_rag"].append(doc_text)
            except Exception:
                pass
    
    # Query 3: If there is origen, search rute with multiple strategies
    if entidades.get("origen"):
        acceso_id = contexto.get("zona_acceso", {}).get("id", "")
        destino_nombre = entidades.get("destino_zona", "centro")
        queries_ruta = [
            f"ruta acceso {acceso_id} destinos Madrid" if acceso_id else None,
            f"ruta desde {entidades['origen']} a {destino_nombre} Madrid",
        ]
        for qr in queries_ruta:
            if not qr:
                continue
            try:
                results_ruta = chroma_collection.query(
                    query_texts=[qr],
                    n_results=3,
                )
                if results_ruta['ids'][0]:
                    for i, doc_id in enumerate(results_ruta['ids'][0]):
                        if doc_id.startswith("ruta_"):
                            doc_text = results_ruta['documents'][0][i]
                            if doc_text not in contexto["documentos_rag"]:
                                contexto["documentos_rag"].append(doc_text)
            except Exception:
                pass
    
    # Query 4: If there is interior destination with a resolved zone search the related events
    destino = entidades.get("destino_zona", "")
    if destino:
        try:
            results_evento = chroma_collection.query(
                query_texts=[f"{destino} evento tráfico Madrid"],
                n_results=2,
            )
            if results_evento['ids'][0]:
                for i, doc_id in enumerate(results_evento['ids'][0]):
                    if doc_id.startswith("evento_"):
                        doc_text = results_evento['documents'][0][i]
                        if doc_text not in contexto["documentos_rag"]:
                            contexto["documentos_rag"].append(doc_text)
        except Exception:
            pass
    
    # Query 5: Search CONTEXT documents

    _kw_in_consulta = consulta_original.lower()
    _has_factor_kw = any(_kw in _kw_in_consulta for _kw in FACTOR_KEYWORDS_SET)
    if not _has_factor_kw:
        for tipo_filtro in ["contexto", "evento"]:
            try:
                results_ctx = chroma_collection.query(
                    query_texts=[consulta_original],
                    n_results=5,
                    where={"tipo": tipo_filtro},
                    include=["documents", "metadatas", "distances"],
                )
                if results_ctx['ids'][0]:
                    for i, doc_id in enumerate(results_ctx['ids'][0]):
                        dist = results_ctx['distances'][0][i] if results_ctx.get('distances') and results_ctx['distances'][0] else 0

                        if dist < 1.3:
                            doc_text = results_ctx['documents'][0][i]
                            if doc_text not in contexto["documentos_rag"]:
                                contexto["documentos_rag"].append(doc_text)
                                
            except Exception as e:
                log.debug(f"Error in RAG context query ({tipo_filtro}): {e}")
    
    # Query 5a: deterministic canonical-doc lookup. The default chroma
    # embedder (English-only MiniLM) struggles with Spanish vocabulary,
    # so the vector search below sometimes fails to surface the obviously
    # right doc (e.g. "fog" → ctx_niebla_viento). Pulling these by ID
    # guarantees the canonical doc is in context whenever the keyword is
    # mentioned, regardless of embedding quality.
    consulta_l = consulta_original.lower()
    contexto.setdefault("_rag_keyword_docs", [])
    canonical_ids_to_fetch = []
    matched_canonical_kws = []
    for kw in KEYWORDS_CANONICAL_DOCS_SORTED:
        if kw in consulta_l:
            for did in KEYWORDS_CANONICAL_DOCS[kw]:
                if did not in canonical_ids_to_fetch:
                    canonical_ids_to_fetch.append(did)
            matched_canonical_kws.append(kw)
    if canonical_ids_to_fetch:
        try:
            got = chroma_collection.get(
                ids=canonical_ids_to_fetch,
                include=["documents", "metadatas"],
            )
            for did, doc_text in zip(got.get("ids", []), got.get("documents", [])):
                if doc_text and doc_text not in contexto["documentos_rag"]:
                    contexto["documentos_rag"].append(doc_text)
                    log.info(f"  RAG canonical: {did} (matched kw: {matched_canonical_kws[:3]})")
                if doc_text and doc_text not in contexto["_rag_keyword_docs"]:
                    contexto["_rag_keyword_docs"].append(doc_text)
        except Exception as e:
            log.debug(f"Error fetching canonical docs {canonical_ids_to_fetch}: {e}")

    # Query 5b: Direct search by keyword for more specific factors such as weather.
    # We tighten this aggressively because the multilingual embedder gives
    # high similarity scores to tangentially-related docs (e.g. for "fog"
    # it ranked ctx_transporte_publico and ctx_puentes_festivos at
    # distances 0.28-0.30 — both clearly false positives). Two rules:
    #   - distance must be ≤ 0.55 (was 0.90, far too loose)
    #   - the matched doc must MENTION the keyword's Spanish equivalent
    #     (so a strike doc can't pass for a fog query).
    # The canonical-doc lookup above already guarantees the right doc is
    # in context regardless, so this loop is now just for adjacent context.
    KW_TO_CONTENT_TOKENS = {
        # English / Spanish keyword -> tokens that MUST appear in any doc
        # we accept for this keyword. Accent-folded matching is done below.
        "fog": ["niebla", "visibilidad"],
        "niebla": ["niebla", "visibilidad"],
        "rain": ["lluvia", "precipitacion"],
        "lluvia": ["lluvia", "precipitacion"],
        "rainy": ["lluvia"],
        "snow": ["nieve", "nevada"],
        "nieve": ["nieve", "nevada"],
        "snowfall": ["nieve", "nevada"],
        "wind": ["viento"],
        "viento": ["viento"],
        "windy": ["viento"],
        "frost": ["helada"],
        "ice": ["helada", "hielo"],
        "heladas": ["helada"],
        "heat wave": ["ola de calor", "calor"],
        "ola de calor": ["ola de calor"],
        "storm": ["tormenta"],
        "tormenta": ["tormenta"],
        "strike": ["huelga"],
        "huelga": ["huelga"],
        "covid": ["covid", "pandemia"],
        "pandemic": ["covid", "pandemia"],
        "pandemia": ["covid", "pandemia"],
        "telework": ["teletrabajo"],
        "remote work": ["teletrabajo"],
        "teletrabajo": ["teletrabajo"],
        "marathon": ["maraton"],
        "maratón": ["maraton"],
        "protest": ["manifestacion", "protesta"],
        "manifestación": ["manifestacion"],
        "demonstration": ["manifestacion"],
        # Holiday names — these are usually unambiguous already but require
        # at least one mention of the canonical Spanish form.
        "easter": ["semana santa", "pascua"],
        "semana santa": ["semana santa"],
        "christmas": ["navidad"],
        "navidad": ["navidad"],
        "rastro": ["rastro"],
    }

    def _accent_fold_simple(s):
        return (s.lower()
                .replace("á","a").replace("é","e").replace("í","i")
                .replace("ó","o").replace("ú","u").replace("ü","u")
                .replace("ñ","n"))

    KW_DIST_MAX = 0.55
    kws_ordered = sorted(KEYWORDS_CONTEXTO.keys(), key=len, reverse=True)
    kws_matched = 0
    for kw in kws_ordered:
        if kw in consulta_l:
            query_text = KEYWORDS_CONTEXTO[kw]
            required_tokens = KW_TO_CONTENT_TOKENS.get(kw)
            try:
                results_kw = chroma_collection.query(
                    query_texts=[query_text],
                    n_results=5,
                    include=["documents", "metadatas", "distances"],
                )
                if results_kw['ids'][0]:
                    kept = 0
                    for i, doc_id in enumerate(results_kw['ids'][0]):

                        if not (doc_id.startswith("ctx_") or doc_id.startswith("evento_")):
                            continue
                        dist = results_kw['distances'][0][i] if results_kw.get('distances') and results_kw['distances'][0] else 0
                        if dist >= KW_DIST_MAX:
                            continue
                        doc_text = results_kw['documents'][0][i]
                        # Strict relevance gate: when we know the canonical
                        # tokens for the keyword, require at least one of
                        # them to actually appear in the doc. This stops
                        # ctx_transporte_publico from being attached to a
                        # "fog" query just because both touch traffic.
                        if required_tokens:
                            doc_fold = _accent_fold_simple(doc_text)
                            if not any(tok in doc_fold for tok in required_tokens):
                                log.debug(
                                    f"  RAG keyword '{kw}': {doc_id} dropped "
                                    f"(dist={dist:.3f} but no required token)"
                                )
                                continue
                        if doc_text not in contexto["documentos_rag"]:
                            contexto["documentos_rag"].append(doc_text)
                            log.info(f"  RAG keyword '{kw}': {doc_id} (dist={dist:.3f})")
                        if doc_text not in contexto["_rag_keyword_docs"]:
                            contexto["_rag_keyword_docs"].append(doc_text)
                        kept += 1
                        if kept >= 2:
                            break
            except Exception as e:
                log.debug(f"Error in RAG context query '{kw}': {e}")
            kws_matched += 1

            if kws_matched >= 3:
                break
    

    # --- Resolve FESTIVOS MÓVILES (Holy week) ---
    festivo_movil = entidades.get("festivo_movil")
    if festivo_movil:
        log.info(f"Resolving festivo móvil: {festivo_movil}")
        # If the user explicitly mentioned a year ("Easter Monday 2027"),
        # honor it. Without this, the resolver always picked the most
        # recent past year and silently answered about a different date
        # — e.g. "Is Easter Monday a working day in 2027?" used to land
        # on 2026-04-06 (Easter Monday 2026) and the user got wrong info.
        #
        # Year sources, in priority order:
        #   1. entidades["_anio_consulta"] — set by the PARTIAL DATES
        #      validator when the user gave only a year ("2027"). The
        #      validator strips fecha to None in that case, so reading
        #      fecha alone misses it. This is the path our Easter 2027
        #      bug took.
        #   2. entidades["fecha"] — full ISO date or year-month form
        #      ("2027-04-05" or "2027-04").
        #   3. Default to today's year.
        year_anchor = date.today().year
        anio_consulta = entidades.get("_anio_consulta")
        fecha_user = entidades.get("fecha") or ""
        if isinstance(anio_consulta, int) and 1900 <= anio_consulta <= 2100:
            year_anchor = anio_consulta
        else:
            m_year = re.match(r'^(\d{4})\b', str(fecha_user))
            if m_year:
                try:
                    y = int(m_year.group(1))
                    # Sanity-bound: stay within a reasonable window. The
                    # easter() function works for any year, but we don't
                    # want a typo like "year 99999" to crash the math.
                    if 1900 <= y <= 2100:
                        year_anchor = y
                except (TypeError, ValueError):
                    pass
        # If the user-named year is in the future, walk forward from
        # there so the matched date is the year they asked about. If
        # the user-named year is in the past, walk backward as before.
        # If they didn't name a year, keep the original "most recent
        # past 5 years" behaviour.
        hoy_year = date.today().year
        if year_anchor > hoy_year:
            # User asked about a future year specifically. Resolve
            # the holiday IN that year — don't fall back to last year.
            anchor_iter = [year_anchor]
            # Plus a few historical references for fechas_comparables
            for offset in range(1, 5):
                anchor_iter.append(year_anchor - offset)
        elif year_anchor < hoy_year:
            # User asked about a past year specifically — anchor there.
            anchor_iter = [year_anchor]
            for offset in range(1, 5):
                anchor_iter.append(year_anchor - offset)
        else:
            # Default: most recent 5 years up to today.
            anchor_iter = list(range(hoy_year, max(hoy_year - 5, 2018), -1))

        fechas_festivo = []
        for year in anchor_iter:
            try:
                pascua = easter(year)
            except Exception:
                continue
            if festivo_movil == "Jueves Santo":
                f = pascua - timedelta(days=3)
            elif festivo_movil == "Viernes Santo":
                f = pascua - timedelta(days=2)
            elif festivo_movil == "Lunes de Pascua":
                f = pascua + timedelta(days=1)
            elif festivo_movil == "Corpus Christi":
                f = pascua + timedelta(days=60)
            else:
                f = pascua - timedelta(days=3)
            fechas_festivo.append(f)
        if fechas_festivo:
            entidades["fecha"] = fechas_festivo[0].isoformat()
            fecha_festivo_obj = date.fromisoformat(entidades["fecha"])
            entidades["dia_semana"] = DIAS_SEMANA_ESPANOL.get(fecha_festivo_obj.weekday())
            log.info(f"Correcting dia_semana to '{entidades['dia_semana']}' accroding to fecha festivo {entidades['fecha']}")
            contexto["tipo_dia"] = "festivo"
            nombre_dia_especifico = {
                "Jueves Santo": "Jueves Santo",
                "Viernes Santo": "Viernes Santo",
                "Lunes de Pascua": "Lunes de Pascua",
                "Semana Santa": "Jueves Santo",  
            }.get(festivo_movil, festivo_movil)
            contexto["festivo_info"] = f"{nombre_dia_especifico} (Semana Santa, nacional)"
            contexto["fechas_comparables"] = [str(ff) for ff in fechas_festivo[1:5]]

    fecha_str = entidades.get("fecha")
    if fecha_str:
        try:
            fecha = date.fromisoformat(fecha_str)
        except ValueError:
            fecha = date.today()
    else:
        fecha = date.today()
    fecha_base = fecha
    if entidades.get("fecha") and fecha > date.today():
        entidades["_fecha_futura"] = True
        entidades["_dia_semana_real"] = DIAS_SEMANA_ESPANOL.get(fecha.weekday())
        log.info(f"Future date detected: {entidades['fecha']}. We are using historic similar dates that we can compare to the given date.")
        hoy = date.today()
        try:
            fecha_ref = fecha.replace(year=hoy.year)
            if fecha_ref > hoy:
                fecha_ref = fecha.replace(year=hoy.year - 1)
        except ValueError:
            fecha_ref = date(hoy.year - 1, fecha.month, 28)
        log.info(f"Future date {fecha} → using hisotirc reference {fecha_ref}")
        fecha = fecha_ref
        fecha_base = fecha
    # Snapshot what the festivo_movil resolver decided (if anything) BEFORE
    # the historical-projection lookup runs. The resolver knows the date is
    # a movable holiday (Easter Monday, Good Friday, etc.) but the lookup
    # below uses a year-projected date which won't match that holiday in
    # the projected year — Easter dates differ by year. Without this
    # snapshot, the elif chain below silently demotes a confirmed festivo
    # to "laborable" because Apr 14, 2026 isn't Good Friday in 2026.
    _festivo_pre_lookup = contexto.get("tipo_dia") == "festivo"
    _festivo_info_pre_lookup = contexto.get("festivo_info")

    festivo = conn.execute("""
        SELECT nombre, tipo FROM festivos_madrid WHERE fecha = ?
    """, [fecha]).fetchone()
    if festivo:
        contexto["tipo_dia"] = "festivo"
        contexto["festivo_info"] = f"{festivo[0]} ({festivo[1]})"
    elif entidades.get("_festivo_fijo_detectado"):
        nombre_festivo = entidades.get("_festivo_fijo_nombre", "día señalado")
        fecha_festivo_str = entidades.get("fecha", "")
        contexto["festivo_info"] = f"{nombre_festivo} ({fecha_festivo_str})"
        if fecha.weekday() >= 5:
            contexto["tipo_dia"] = "fin_de_semana"
        else:
            contexto["tipo_dia"] = "laborable"
        log.info(f"FIXED HOLIDAYS: '{nombre_festivo}' not in DB festivos, but correct date: {fecha_festivo_str}")
    elif _festivo_pre_lookup:
        # The festivo_movil resolver already decided this date is a
        # holiday (e.g. Good Friday 2028 → 2028-04-14). The historical
        # projection missed because the same calendar day isn't the same
        # holiday in a different year. Trust the resolver's decision.
        contexto["tipo_dia"] = "festivo"
        if _festivo_info_pre_lookup and not contexto.get("festivo_info"):
            contexto["festivo_info"] = _festivo_info_pre_lookup
        log.info(
            f"Preserving festivo_movil resolver decision: "
            f"tipo_dia=festivo (projection lookup missed for {fecha})"
        )
    elif fecha.weekday() >= 5:
        contexto["tipo_dia"] = "fin_de_semana"
    else:
        contexto["tipo_dia"] = "laborable"
    dia_semana_mencionado = entidades.get("dia_semana")
    if dia_semana_mencionado and contexto["tipo_dia"] != "festivo":
        dias_fin_de_semana = {"sábado", "sabado", "domingo", "saturday", "sunday"}
        if dia_semana_mencionado.lower() in dias_fin_de_semana:
            contexto["tipo_dia"] = "fin_de_semana"
        else:
            contexto["tipo_dia"] = "laborable"
    if entidades.get("es_laborable_explicito"):
        fecha_original_str = entidades.get("fecha")
        es_festivo_original = False
        if fecha_original_str:
            try:
                fecha_original_obj = date.fromisoformat(fecha_original_str)
                festivo_original = conn.execute("""
                    SELECT nombre, tipo FROM festivos_madrid WHERE fecha = ?
                """, [fecha_original_obj]).fetchone()
                if festivo_original:
                    es_festivo_original = True
                    contexto["tipo_dia"] = "festivo"
                    contexto["festivo_info"] = f"{festivo_original[0]} ({festivo_original[1]})"
                    log.info(f"Note: the date {fecha_original_str} is a holiday; ignoring es_laborable_explicito.")
            except ValueError:
                pass
        if not es_festivo_original and contexto["tipo_dia"] != "festivo":
            contexto["tipo_dia"] = "laborable"
            log.info("Forzing tipo_dia='laborable' because of explicit mention")
    dia_semana_override = None
    if dia_semana_mencionado and contexto["tipo_dia"] != "festivo":
        dia_lower = dia_semana_mencionado.lower().strip()
        if dia_lower in MAPEO_DIA_SEMANA:
            dia_semana_override_val = MAPEO_DIA_SEMANA[dia_lower]
            if fecha.weekday() != dia_semana_override_val:
                dia_semana_override = dia_semana_override_val
                dias_hasta = (dia_semana_override_val - fecha.weekday()) % 7
                if dias_hasta == 0:
                    dias_hasta = 7
                fecha = fecha + timedelta(days=dias_hasta)
    # Weekend→Monday shift for "explicit laborable day" requests. But if
    # this is a HOLIDAY-vs-WEEKDAY comparativa, the holiday side must
    # anchor on the actual holiday date (Dec 25, even if it's a Sunday) —
    # the laborable applies only to the baseline branch, which is built
    # separately as fechas_comparables_dia2. Without this guard, Dec 25
    # got shifted to the next Monday and the user's holiday data was lost.
    is_holiday_vs_weekday_comparativa = (
        entidades.get("tipo_consulta") == "comparativa"
        and (entidades.get("_festivo_fijo_detectado")
             or entidades.get("festivo_movil")
             or contexto["tipo_dia"] == "festivo")
    )
    if (entidades.get("es_laborable_explicito")
            and fecha.weekday() >= 5
            and dia_semana_override is None
            and not is_holiday_vs_weekday_comparativa):
        dia_semana_override = 0  #monday
        dias_hasta = (0 - fecha.weekday()) % 7
        if dias_hasta == 0:
            dias_hasta = 7
        fecha = fecha + timedelta(days=dias_hasta)
        log.info(f"Explicit labor day with weekend date → adjusted to monday {fecha}")
    elif (entidades.get("es_laborable_explicito")
            and fecha.weekday() >= 5
            and is_holiday_vs_weekday_comparativa):
        log.info(
            f"Holiday-vs-weekday comparativa: keeping holiday date {fecha} "
            f"as-is (Sunday/Saturday). Baseline weekday is in dia2."
        )
    # When the user said "weekdays" / "entre semana" / "laborables" but
    # didn't name a specific day, we should sample a MIX of weekdays
    # (Mon/Wed/Fri) rather than three same-weekday-as-today dates.
    # Otherwise a Friday consultation produces three Fridays, biasing
    # the answer toward Friday traffic patterns even though the user
    # asked about the "typical workday".
    _mezclar_laborables = bool(
        entidades.get("es_laborable_explicito")
        and dia_semana_override is None
        and not entidades.get("fecha")
        and contexto["tipo_dia"] == "laborable"
    )
    contexto["fechas_comparables"] = calcular_fechas_comparables(
        conn, fecha, contexto["tipo_dia"],
        dia_semana_override=dia_semana_override,
        mezclar_laborables=_mezclar_laborables,
    )
    # Flag the assumption when the comparable dates are weekend-only AND the
    # user did NOT specify a day or day-type. The answer-generator will
    # surface this caveat so users planning a weekday trip aren't misled.
    if (
        contexto["fechas_comparables"]
        and not entidades.get("dia_semana")
        and not entidades.get("es_laborable_explicito")
        and not entidades.get("fecha")
        and contexto["tipo_dia"] == "fin_de_semana"
    ):
        contexto["_dia_asumido_fin_de_semana"] = True
        log.info(
            "ASUMPTION: user did not specify day-type; comparable dates are "
            "weekend-only. Will disclose this in the answer."
        )
    if entidades.get("_puente_diciembre") and contexto["fechas_comparables"]:
        anio_puente = int(str(contexto["fechas_comparables"][0])[:4]) if contexto["fechas_comparables"] else date.today().year
        for y in range(anio_puente, anio_puente - 4, -1):
            fecha_8dic = f"{y}-12-08"
            if fecha_8dic not in contexto["fechas_comparables"]:
                contexto["fechas_comparables"].append(fecha_8dic)
        log.info(f"PUENTE DEC: amplified dates: {contexto['fechas_comparables']}")
    if entidades.get("_puente_mayo") and contexto["fechas_comparables"]:
        anio_puente = int(str(contexto["fechas_comparables"][0])[:4]) if contexto["fechas_comparables"] else date.today().year
        for y in range(anio_puente, anio_puente - 4, -1):
            fecha_2may = f"{y}-05-02"
            if fecha_2may not in contexto["fechas_comparables"]:
                contexto["fechas_comparables"].append(fecha_2may)
        log.info(f"PUENTE MAY: amplified dates: {contexto['fechas_comparables']}")
    if entidades.get("_es_consulta_estacional"):
        meses_estacion = entidades.get("_meses_estacion", [])
        nombre_estacion = entidades.get("_nombre_estacion", "")
        if meses_estacion:
            fechas_estacionales = []
            anio_actual = date.today().year
            for anio in range(anio_actual, max(anio_actual - 3, 2018), -1):
                for mes in meses_estacion:
                    fechas_estacionales.append(f"{anio}-{mes:02d}")
            contexto["fechas_comparables"] = fechas_estacionales
            contexto["_es_consulta_estacional"] = True
            contexto["_nombre_estacion"] = nombre_estacion
            log.info(f"SUMMER: seasonal fechas_comparables : {fechas_estacionales}")

        # If the user mentioned a second season ("summer vs winter"),
        # build the day-2 date set from the second season's months so the
        # downstream comparativa pipeline (dia2_info, needs_multi_select)
        # treats it like any other two-bucket comparison.
        meses_estacion_2 = entidades.get("_meses_estacion_2", [])
        nombre_estacion_2 = entidades.get("_nombre_estacion_2", "")
        if meses_estacion_2:
            fechas_estacionales_2 = []
            anio_actual = date.today().year
            for anio in range(anio_actual, max(anio_actual - 3, 2018), -1):
                for mes in meses_estacion_2:
                    fechas_estacionales_2.append(f"{anio}-{mes:02d}")
            contexto["fechas_comparables_dia2"] = fechas_estacionales_2
            contexto["dia_semana_2_info"] = {
                "nombre": nombre_estacion_2,
                "es_estacional": True,
            }
            log.info(
                f"SEASONAL COMP: fechas_comparables_dia2 ({nombre_estacion_2}): "
                f"{fechas_estacionales_2}"
            )
    # Holiday-vs-weekday comparativa.
    # Triggered by queries like "Was there more traffic on the A-4 during
    # the 2022 Christmas period compared to a normal December weekday?"
    # When (a) we detected a fixed holiday, (b) the query is comparative,
    # and (c) the user mentioned a baseline like "normal weekday/Tuesday",
    # populate fechas_comparables_dia2 with non-holiday weekdays in the
    # same month of the same and prior years. This way the existing
    # dia2_info machinery (originally built for Mon-vs-Fri) emits a second
    # SELECT for the baseline WITHOUT any new prompt structure.
    consulta_low = entidades.get("_consulta_lower", "") or ""
    if not consulta_low:
        # _consulta_lower isn't always set in obtener_contexto; reconstruct
        # from whatever is available.
        consulta_low = (entidades.get("_consulta_original", "") or "").lower()
    is_holiday_comparison = (
        entidades.get("tipo_consulta") == "comparativa"
        and (
            entidades.get("_festivo_fijo_detectado")
            or entidades.get("festivo_movil")
            or contexto.get("tipo_dia") == "festivo"
        )
        and not contexto.get("fechas_comparables_dia2")
    )
    if is_holiday_comparison:
        try:
            f_fest = date.fromisoformat(
                str(entidades.get("fecha", ""))[:10]
            )
            mes_fest = f_fest.month
            anio_fest = f_fest.year
            # Sample non-holiday weekday dates in the same month, same and
            # prior 2 years. We pick the 2nd Tuesday of the month as a
            # representative "normal" weekday — middle-of-month, not too
            # close to holidays, deterministic.
            weekday_dates = []
            for anio in (anio_fest, anio_fest - 1, anio_fest - 2):
                if anio < 2018:
                    continue
                # Find the 2nd Tuesday of that month
                d = date(anio, mes_fest, 1)
                offset = (1 - d.weekday()) % 7  # Monday=0, Tuesday=1
                second_tuesday = d.replace(day=1 + offset + 7)
                weekday_dates.append(second_tuesday.isoformat())
            if weekday_dates:
                contexto["fechas_comparables_dia2"] = weekday_dates
                contexto["dia_semana_2_info"] = {
                    "nombre": "normal December weekday"
                                if mes_fest == 12 else
                                f"normal weekday in month {mes_fest}",
                    "es_holiday_baseline": True,
                }
                log.info(
                    f"HOLIDAY COMP: fechas_comparables_dia2 (non-holiday "
                    f"weekday baseline): {weekday_dates}"
                )
        except (ValueError, TypeError) as e:
            log.debug(f"Could not build holiday baseline: {e}")

    contexto["fechas_comparables_dia2"] = contexto.get("fechas_comparables_dia2", [])
    contexto["dia_semana_2_info"] = contexto.get("dia_semana_2_info", {})
    dia_semana_2 = entidades.get("dia_semana_2")
    if (dia_semana_2 and entidades.get("tipo_consulta") == "comparativa"
        and contexto["tipo_dia"] != "festivo"):
        dia2_lower = dia_semana_2.lower().strip()
        if dia2_lower in MAPEO_DIA_SEMANA:
            dia2_python = MAPEO_DIA_SEMANA[dia2_lower]
            dias_hasta2 = (dia2_python - fecha_base.weekday()) % 7
            if dias_hasta2 == 0:
                dias_hasta2 = 7
            fecha_dia2 = fecha_base + timedelta(days=dias_hasta2)
            tipo_dia2 = "fin_de_semana" if dia2_python >= 5 else "laborable"
            contexto["fechas_comparables_dia2"] = calcular_fechas_comparables(
                conn, fecha_dia2, tipo_dia2, dia_semana_override=dia2_python
            )
            contexto["dia_semana_2_info"] = {
                "nombre": dia_semana_2,
                "duckdb": MAPEO_DIA_SEMANA_DUCKDB.get(dia2_lower),
                "dayname": MAPEO_DIA_SEMANA_DAYNAME.get(dia2_lower),
            }
    return contexto
def calcular_fechas_comparables(conn, fecha_objetivo: date, tipo_dia: str,
                                dia_semana_override: int = None,
                                mezclar_laborables: bool = False) -> list:
    fechas = []
    dia_semana = dia_semana_override if dia_semana_override is not None else fecha_objetivo.weekday()
    mes = fecha_objetivo.month
    # Decide whether to include the target year itself in the historical
    # sample. For a query about a SPECIFIC past date the user asked about
    # ("2022 Christmas"), the target year IS the answer — excluding it is
    # the bug that made "2022 Christmas" return 2021/2020/2019/2018 only.
    # For a query about today/future where we use comparable past data
    # ("next Tuesday", "May 2nd 2026"), we keep starting from year-1.
    incluir_anio_objetivo = fecha_objetivo < date.today()
    anio_inicio = fecha_objetivo.year if incluir_anio_objetivo else fecha_objetivo.year - 1
    # When mezclar_laborables is set, the caller wants a representative
    # mix of weekdays — not three samples of the same weekday. This fires
    # when the user said "weekdays"/"laborables"/"entre semana" without
    # naming a specific day. Without this, sampling from a Friday → all
    # three sampled dates are Fridays, biasing the answer toward Friday
    # patterns. With it, we rotate through Mon/Wed/Fri so the sample
    # actually represents "a typical workday".
    if (
        mezclar_laborables
        and tipo_dia == "laborable"
        and dia_semana_override is None
    ):
        # Rotate through Mon (0), Wed (2), Fri (4) — one per year of
        # historical data. Three weekdays cover the early/mid/late-week
        # spread without making the LLM juggle five different IN dates.
        weekday_rotation = [0, 2, 4]
        for idx, year in enumerate(range(anio_inicio, max(fecha_objetivo.year - 4, 2019), -1)):
            target_weekday = weekday_rotation[idx % len(weekday_rotation)]
            try:
                primer_dia = date(year, mes, 1)
                offset = (target_weekday - primer_dia.weekday()) % 7
                candidata = primer_dia + timedelta(days=offset)
                while candidata.month == mes:
                    if abs(candidata.day - fecha_objetivo.day) <= 14:
                        es_festivo = conn.execute(
                            "SELECT COUNT(*) FROM festivos_madrid WHERE fecha = ?",
                            [candidata]
                        ).fetchone()[0]
                        if not es_festivo:
                            fechas.append(str(candidata))
                            break
                    candidata += timedelta(days=7)
            except ValueError:
                continue
        if fechas:
            log.info(
                f"Weekday-mix sampling (es_laborable_explicito, no specific day): "
                f"rotated through Mon/Wed/Fri across years → {fechas}"
            )
            return fechas
        # Fall through to the standard logic below if rotation failed
        # for some reason (no matching dates in the window).
    if tipo_dia == "festivo":
        festivo_nombre = conn.execute("""
            SELECT nombre FROM festivos_madrid WHERE fecha = ?
        """, [fecha_objetivo]).fetchone()
        if festivo_nombre:
            # If the target date is in the past, also include rows for
            # that exact date (`fecha <=` instead of `<`). LIMIT goes up
            # to 6 to leave headroom for the now-included target year.
            cmp_op = "<=" if incluir_anio_objetivo else "<"
            similares = conn.execute(f"""
                SELECT fecha FROM festivos_madrid
                WHERE nombre = ? AND fecha {cmp_op} ?
                ORDER BY fecha DESC LIMIT 6
            """, [festivo_nombre[0], fecha_objetivo]).fetchall()
            fechas = [str(f[0]) for f in similares]
        if not fechas or "Santo" in (festivo_nombre[0] if festivo_nombre else ""):
            for year in range(anio_inicio, max(fecha_objetivo.year - 4, 2019), -1):
                pascua = easter(year)
                diff_pascua_actual = fecha_objetivo - easter(fecha_objetivo.year)
                equiv = pascua + diff_pascua_actual
                fechas.append(str(equiv))
    elif tipo_dia == "fin_de_semana":
        for year in range(anio_inicio, max(fecha_objetivo.year - 4, 2019), -1):
            try:
                primer_dia = date(year, mes, 1)
                offset = (dia_semana - primer_dia.weekday()) % 7
                candidata = primer_dia + timedelta(days=offset)
                while candidata.month == mes:
                    if abs(candidata.day - fecha_objetivo.day) <= 7:
                        fechas.append(str(candidata))
                        break
                    candidata += timedelta(days=7)
            except ValueError:
                continue
    else:  
        for year in range(anio_inicio, max(fecha_objetivo.year - 4, 2019), -1):
            try:
                primer_dia = date(year, mes, 1)
                offset = (dia_semana - primer_dia.weekday()) % 7
                candidata = primer_dia + timedelta(days=offset)
                while candidata.month == mes:
                    if abs(candidata.day - fecha_objetivo.day) <= 7:
                        es_festivo = conn.execute(
                            "SELECT COUNT(*) FROM festivos_madrid WHERE fecha = ?",
                            [candidata]
                        ).fetchone()[0]
                        if not es_festivo:
                            fechas.append(str(candidata))
                            break
                    candidata += timedelta(days=7)
            except ValueError:
                continue
    if not fechas:
        for offset_months in range(1, 7):
            year = fecha_objetivo.year
            month = fecha_objetivo.month - offset_months
            if month <= 0:
                month += 12
                year -= 1
            if year < 2019:
                continue
            try:
                primer_dia = date(year, month, 1)
                off = (dia_semana - primer_dia.weekday()) % 7
                candidata = primer_dia + timedelta(days=off)
                while candidata.month == month:
                    fechas.append(str(candidata))
                    break
            except ValueError:
                continue
    return fechas[:5]
# =====================================================================
#  PASO 3: SQL GENERATION
# =====================================================================
SYSTEM_SQL = """Generador de SQL para DuckDB. Analiza datos de tráfico de Madrid.

ESQUEMA:
- trafico_historico: id (INT), fecha (VARCHAR 'YYYY-MM-DD HH:MM:SS'), tipo_elem (VARCHAR), intensidad (INT), ocupacion (INT 0-100), carga (INT 0-100), vmed (INT), error (VARCHAR 'N'=ok)
- ubicacion_sensores: id, tipo_elem, distrito, nombre, latitud, longitud
- umbrales_congestion: zona_id, tipo_elem, p25/p50/p75/p90_ocupacion, mediana_punta, mediana_valle, p90_punta, intensidad_media_punta
- sensores_zona: sensor_id (INT), zona_id (VARCHAR), sentido (VARCHAR), score (INT) — mapea sensores a zonas de tráfico

COLUMNAS EXCLUSIVAS — no mezclar:
- 'distrito', 'nombre' → SOLO en ubicacion_sensores
- 'ocupacion', 'intensidad', 'carga', 'vmed', 'error', 'fecha' → SOLO en trafico_historico
- 'zona_id' → en sensores_zona y umbrales_congestion (NO en trafico_historico ni ubicacion_sensores)
- Si haces JOIN, califica columnas ambiguas: trafico_historico.id, ubicacion_sensores.id
- Para agrupar por zona, usa JOIN sensores_zona sz ON trafico_historico.id = sz.sensor_id y GROUP BY sz.zona_id
- NUNCA agrupes por 'distrito' de ubicacion_sensores para comparar zonas — 'distrito' es una división administrativa, no una zona de tráfico

FECHA es VARCHAR, no datetime. Extraer partes con SUBSTRING:
- Hora: SUBSTRING(fecha, 12, 2). ⚠️ NO existe columna 'hora'. SIEMPRE usa SUBSTRING() en SELECT, WHERE, GROUP BY y ORDER BY.
  Correcto: SELECT SUBSTRING(fecha, 12, 5) AS hora, ... GROUP BY SUBSTRING(fecha, 12, 5)
  Incorrecto: SELECT hora, ... GROUP BY hora ← FALLA
- Año: CAST(SUBSTRING(fecha, 1, 4) AS INTEGER)
- Mes: CAST(SUBSTRING(fecha, 6, 2) AS INTEGER)
- Día semana (nombre): DAYNAME(CAST(SUBSTRING(fecha, 1, 10) AS DATE)) — devuelve INGLÉS, nunca español
- Día semana (número): DAYOFWEEK(...) — 0=domingo, 1=lunes, 2=martes, 3=miércoles, 4=jueves, 5=viernes, 6=sábado.
  ⚠️ Para "días laborables" (Mon-Fri / weekdays) usa SIEMPRE: DAYOFWEEK(...) BETWEEN 1 AND 5
  ⚠️ Para "fin de semana" (weekend) usa: DAYOFWEEK(...) IN (0, 6)
  NUNCA uses BETWEEN 2 AND 6 para weekday — eso es martes-sábado.

⚠️ SUBSTRING(string, start, length): el TERCER argumento `length` SIEMPRE debe ser un entero positivo literal (1, 2, 5, 10, 19). NUNCA negativo y NUNCA cero. Si quieres recortar HH:MM usa SUBSTRING(fecha, 12, 5). Si quieres HH usa SUBSTRING(fecha, 12, 2). Si necesitas recortar desde el final, calcula la longitud explícitamente — DuckDB rechaza valores negativos.

REGLAS OBLIGATORIAS:
1. SIEMPRE filtrar por id IN (lista) con los sensor_ids proporcionados
2. SIEMPRE filtrar por error = 'N' AND (ocupacion > 0 OR intensidad > 0)
3. SIEMPRE filtrar fechas con LIKE 'YYYY-MM-DD%' — salvo que diga "SIN FILTRO DE FECHAS"
4. Envolver múltiples OR de fecha entre paréntesis: AND (fecha LIKE '...' OR fecha LIKE '...')
5. Para agregaciones por mes/año: SIEMPRE añadir AND SUBSTRING(fecha, 12, 2) BETWEEN '07' AND '21' (filtro diurno, sin esto la mediana da ~0%)
6. SIEMPRE incluir PERCENTILE_CONT(0.9) como P90 además de la mediana, y AVG(intensidad) como métrica complementaria
7. Evaluar congestión POR SENSOR con GROUP BY id — NUNCA AVG global entre sensores distintos
8. PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY columna). GROUP BY va AL FINAL de la query, NUNCA dentro de WITHIN GROUP
9. PERCENTILE_CONT solo sobre columnas numéricas (ocupacion, intensidad, carga, vmed), NUNCA sobre fecha
10. NUNCA usar tipo_elem en WHERE (ya implícito en sensor IDs). Sí permitido en SELECT/GROUP BY para mostrar
11. Si pregunta "qué MES tuvo más tráfico": SIEMPRE GROUP BY mes, no solo por año
12. MAX 500 filas. NUNCA SELECT *
13. UNA SOLA QUERY: Devuelve EXACTAMENTE UN statement SELECT. NUNCA produzcas una segunda consulta complementaria, ni un "SELECT ... ; SELECT ..." separado por punto y coma o por salto de línea. Si la pregunta necesita granularidad horaria Y un resumen por zona, elige la granularidad horaria.
14. FRANJAS HORARIAS NOMBRADAS: Si el usuario nombra una parte del día (mañana, tarde, noche, madrugada, morning, afternoon, evening, night), NO agrupes por una expresión CASE tipo 'diurna_07_23' / 'nocturna_23_07'. En su lugar:
    • restringe SUBSTRING(fecha, 12, 2) a la franja pedida:
        mañana    / morning    → BETWEEN '06' AND '12'
        tarde     / afternoon  → BETWEEN '12' AND '18'
        noche     / evening    → BETWEEN '18' AND '22'
        madrugada / late night → BETWEEN '22' AND '23' OR BETWEEN '00' AND '06'
    • GROUP BY SUBSTRING(fecha, 12, 5) AS hora para tener UNA FILA POR HORA dentro de esa franja.
    • ORDER BY hora.
    • Esto sustituye al filtro diurno 07-21 — no apliques ambos.
15. DÍAS DE LA SEMANA NOMBRADOS: Si el usuario nombra un día concreto (lunes, viernes, Friday, etc.) y no menciona una fecha específica, filtra con DAYOFWEEK(CAST(SUBSTRING(fecha, 1, 10) AS DATE)) = <n>, donde domingo=0, lunes=1, ..., sábado=6. NO sustituyas este filtro por tres o cuatro fechas escogidas a mano en un clause `fecha LIKE 'YYYY-MM-DD%'`.

PARA "SIN FILTRO DE FECHAS": no uses LIKE de fecha ni DAYOFWEEK/DAYNAME en WHERE. Solo en SELECT y GROUP BY.

EJEMPLOS (usa los sensor IDs del prompt, NO estos):
-- Estado por sensor:
SELECT id, PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ocupacion) AS mediana_ocupacion,
PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY ocupacion) AS p90_ocupacion
FROM trafico_historico WHERE id IN (3842, 3843) AND error = 'N' AND ocupacion > 0
AND (fecha LIKE '2024-04-15%' OR fecha LIKE '2024-04-08%')
GROUP BY id;

-- Mejor hora:
SELECT SUBSTRING(fecha, 12, 5) AS hora,
PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ocupacion) AS mediana_ocupacion, COUNT(*) AS n
FROM trafico_historico WHERE id IN (3842, 3843) AND error = 'N'
AND (fecha LIKE '2024-04-15%') AND SUBSTRING(fecha, 12, 2) BETWEEN '06' AND '22'
GROUP BY SUBSTRING(fecha, 12, 5) ORDER BY mediana_ocupacion ASC;

-- Estado de zona en una franja horaria nombrada (ej.: "M-30 viernes por la mañana"):
-- UNA SOLA query, filtrada por DAYOFWEEK del día nombrado y por la franja horaria,
-- agrupada por hora (HH:MM) para tener una fila por hora dentro de la franja.
SELECT SUBSTRING(fecha, 12, 5) AS hora,
PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ocupacion) AS mediana_ocupacion,
PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY ocupacion) AS p90_ocupacion,
ROUND(AVG(intensidad), 0) AS intensidad_media, COUNT(*) AS n
FROM trafico_historico WHERE id IN (3842, 3843) AND error = 'N' AND (ocupacion > 0 OR intensidad > 0)
AND DAYOFWEEK(CAST(SUBSTRING(fecha, 1, 10) AS DATE)) = 5
AND SUBSTRING(fecha, 12, 2) BETWEEN '06' AND '12'
GROUP BY SUBSTRING(fecha, 12, 5) ORDER BY hora;

-- Comparar años (SIN FILTRO DE FECHAS):
SELECT CAST(SUBSTRING(fecha, 1, 4) AS INTEGER) AS anio,
PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ocupacion) AS mediana_ocupacion,
PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY ocupacion) AS p90_ocupacion,
ROUND(AVG(intensidad), 0) AS intensidad_media, COUNT(*) AS n
FROM trafico_historico WHERE id IN (3842, 3843) AND error = 'N' AND ocupacion > 0
AND SUBSTRING(fecha, 12, 2) BETWEEN '07' AND '21'
GROUP BY anio ORDER BY anio;

-- Comparar días de la semana (SIN FILTRO DE FECHAS):
SELECT DAYNAME(CAST(SUBSTRING(fecha, 1, 10) AS DATE)) AS dia_semana,
PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ocupacion) AS mediana_ocupacion,
PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY ocupacion) AS p90_ocupacion,
ROUND(AVG(intensidad), 0) AS intensidad_media, COUNT(*) AS n
FROM trafico_historico WHERE id IN (3842, 3843) AND error = 'N' AND ocupacion > 0
AND SUBSTRING(fecha, 12, 2) BETWEEN '07' AND '21'
GROUP BY dia_semana ORDER BY mediana_ocupacion ASC;

-- Resumen mensual:
SELECT CAST(SUBSTRING(fecha, 6, 2) AS INTEGER) AS mes,
PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ocupacion) AS mediana_ocupacion,
PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY ocupacion) AS p90_ocupacion,
ROUND(AVG(intensidad), 0) AS intensidad_media, COUNT(*) AS n
FROM trafico_historico WHERE id IN (3842) AND error = 'N' AND fecha LIKE '2024%'
AND SUBSTRING(fecha, 12, 2) BETWEEN '07' AND '21'
GROUP BY mes ORDER BY mes;

-- Ranking por zona de tráfico (NUNCA usar distrito):
SELECT sz.zona_id,
PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY t.ocupacion) AS mediana_ocupacion,
PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY t.ocupacion) AS p90_ocupacion,
ROUND(AVG(t.intensidad), 0) AS intensidad_media, COUNT(*) AS n
FROM trafico_historico t
JOIN sensores_zona sz ON t.id = sz.sensor_id
WHERE t.id IN (3842, 3843) AND t.error = 'N' AND t.ocupacion > 0
AND SUBSTRING(t.fecha, 12, 2) BETWEEN '07' AND '21'
GROUP BY sz.zona_id ORDER BY mediana_ocupacion DESC;

Responde SOLO con SQL, sin explicaciones ni markdown. EXACTAMENTE UN statement SELECT — nunca dos.
"""
def _postprocesar_sql_substring_negativo(sql: str) -> str:
    """Repair common SUBSTRING typos the LLM emits on the `fecha` column.

    Three failure modes seen in production logs:
      A. SUBSTRING(fecha, 12, -3)  — negative LENGTH
      B. SUBSTRING(fecha, -19, 2)  — negative START
      C. SUBSTRING(fecha, 12, 0)   — zero length
    All three are rejected by DuckDB. We rewrite to a sane default and
    log a warning. The fecha column is always 'YYYY-MM-DD HH:MM:SS' (19
    chars), so canonical slices are (12, 2) for the hour digits and
    (12, 5) for HH:MM.

    The choice between these two matters: if the LLM emits a comparison
    like `BETWEEN '06' AND '12'`, it expects 2-char hour digits, and a
    repair that returns HH:MM ('06:00' through '12:59') would silently
    skew the results. So we look at the surrounding SQL fragment for
    comparison literals and pick the length that matches.
    """
    def _infer_length_from_context(sql_str, match_start, match_end):
        """Look at the comparison context around the SUBSTRING() call
        and return the right length (2 or 5). Returns 2 by default
        because plain hour-digit comparisons are by far the more common
        pattern in this codebase's queries.
        """
        # Look ~80 chars to the right for a BETWEEN/=/IN comparison
        rhs = sql_str[match_end : match_end + 80]
        # 2-char literals like '06', '21', '12' in BETWEEN/=/IN
        if re.search(r"""BETWEEN\s+'[0-2]\d'\s+AND\s+'[0-2]\d'""", rhs, re.IGNORECASE):
            return 2
        if re.search(r"""=\s*'[0-2]\d'(?!\:)""", rhs):
            return 2
        if re.search(r"""IN\s*\(\s*'[0-2]\d'""", rhs, re.IGNORECASE):
            return 2
        # 5-char HH:MM literals (with a colon)
        if re.search(r"""'[0-2]\d:[0-5]\d'""", rhs):
            return 5
        # 8-char HH:MM:SS — rare but possible
        if re.search(r"""'[0-2]\d:[0-5]\d:[0-5]\d'""", rhs):
            return 8
        # No comparison — could be in a SELECT projection (e.g. AS hora);
        # default to HH:MM since that's what most projections want.
        return 5

    def _fix_substr(match):
        col = match.group(1)
        start_str = match.group(2)
        length = int(match.group(3))
        try:
            start = int(start_str)
        except ValueError:
            return match.group(0)

        # Bug A/C: negative or zero LENGTH on a sane positive start
        if length <= 0:
            inferred = _infer_length_from_context(
                sql, match.start(), match.end()
            )
            log.warning(
                f"SUBSTRING({col}, {start_str}, {length}) → invalid length → "
                f"corrected to ({col}, {start_str}, {inferred}) "
                f"[inferred from comparison context]"
            )
            return f"SUBSTRING({col}, {start_str}, {inferred})"

        # Bug B: negative START on the fecha column. fecha is always
        # 'YYYY-MM-DD HH:MM:SS' (19 chars). Convert to positive start.
        if start < 0 and col.lower() == "fecha":
            # The LLM means "extract hour-ish info from near the end". We
            # use the literal length they gave to decide which slice they
            # wanted, since for negative-start the length is usually
            # already correct.
            if length == 2:
                new_start, new_len = 12, 2
            elif length == 5:
                new_start, new_len = 12, 5
            elif length == 8:
                new_start, new_len = 12, 8  # full HH:MM:SS
            else:
                new_start = max(1, 20 + start)  # negative-from-end → positive
                new_len = length
            log.warning(
                f"SUBSTRING({col}, {start}, {length}) → negative start → "
                f"corrected to ({col}, {new_start}, {new_len})"
            )
            return f"SUBSTRING({col}, {new_start}, {new_len})"

        return match.group(0)

    # Match both positive and negative starts. Use \-? for negative,
    # then capture the integer in either form.
    sql_fixed = re.sub(
        r'SUBSTRING\(\s*(\w+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)',
        _fix_substr,
        sql,
        flags=re.IGNORECASE,
    )
    if sql_fixed != sql:
        sql_fixed = re.sub(
            r'(GROUP\s+BY\s+.*?SUBSTRING\([^)]+\))\s*,\s*hora\b',
            r'\1',
            sql_fixed,
            flags=re.IGNORECASE
        )
        log.warning("Corrected SUBSTRING with invalid start/length in SQL.")
    return sql_fixed


def _postprocesar_sql_columna_hora(sql: str) -> str:

    queries = sql.split(';')
    fixed = []
    for q in queries:
        q_stripped = q.strip()
        if not q_stripped:
            continue

        
        if not re.search(r'\bhora\b', q_stripped, re.IGNORECASE):
            fixed.append(q_stripped)
            continue

        # Detect what the SELECT bound `AS hora` to, if anything. The LLM
        # may use either SUBSTRING(fecha, 12, 5) (HH:MM) or SUBSTRING(
        # fecha, 12, 2) (HH only). The replacement we splice into GROUP
        # BY / ORDER BY MUST match whatever the SELECT chose, otherwise
        # DuckDB rejects the query with "column fecha must appear in
        # GROUP BY". Default to 5 only if the SELECT doesn't bind hora.
        #
        # Also captures the optional table-alias prefix (e.g. `t.`):
        # when the LLM aliases the table (`FROM trafico_historico t`)
        # and writes `SUBSTRING(t.fecha, 12, 2) AS hora`, our replacement
        # expression must use the same `t.fecha` form — otherwise the
        # GROUP BY (with `t.fecha`) and ORDER BY (with bare `fecha`)
        # don't match and DuckDB rejects the query.
        m_bind = re.search(
            r'SUBSTRING\s*\(\s*((?:\w+\.)?)fecha\s*,\s*12\s*,\s*([25])\s*\)\s+AS\s+hora\b',
            q_stripped,
            re.IGNORECASE,
        )
        if m_bind:
            table_prefix = m_bind.group(1)   # e.g. "t." or ""
            hora_len = int(m_bind.group(2))
        else:
            table_prefix = ""
            hora_len = 5
        hora_expr = f"SUBSTRING({table_prefix}fecha, 12, {hora_len})"

        lineas = q_stripped.splitlines()
        new_lineas = []
        for linea in lineas:
            l_strip = linea.strip().upper()

            if re.search(r'\bSELECT\b', l_strip):

                linea = re.sub(
                    r'(?<!\bAS\s)(?<!SUBSTRING\(fecha,\s12,\s[25]\)\s)\b(hora)\b(?!\s*,?\s*AS\b)',
                    f'{hora_expr} AS hora',
                    linea,
                    flags=re.IGNORECASE
                )
            elif re.search(r'\bGROUP\s+BY\b', l_strip):
                linea = re.sub(
                    r'\bhora\b',
                    hora_expr,
                    linea,
                    flags=re.IGNORECASE
                )

                linea = re.sub(
                    r'(SUBSTRING\(fecha,\s*12,\s*[25]\))\s*,\s*SUBSTRING\(fecha,\s*12,\s*[25]\)',
                    r'\1',
                    linea,
                    flags=re.IGNORECASE
                )
            elif re.search(r'\bORDER\s+BY\b', l_strip):
                linea = re.sub(
                    r'\bhora\b',
                    hora_expr,
                    linea,
                    flags=re.IGNORECASE
                )
            elif re.search(r'\bWHERE\b|\bAND\b|\bOR\b', l_strip):
                # WHERE clauses always use the 2-char form regardless of
                # what the SELECT projected — filter conditions like
                # BETWEEN '07' AND '21' are hour-only by convention.
                linea = re.sub(
                    r'\bhora\b',
                    'SUBSTRING(fecha, 12, 2)',
                    linea,
                    flags=re.IGNORECASE
                )

            new_lineas.append(linea)

        q_fixed = '\n'.join(new_lineas)
        if q_fixed != q_stripped:
            log.warning(f"Replace column 'hora' for SUBSTRING in SQL (using length={hora_len}).")
        fixed.append(q_fixed)

    return '; '.join(fixed)


def _postprocesar_sql_within_group(sql: str) -> str:

    queries = sql.split(';')
    fixed_queries = []

    for query in queries:
        q = query.strip()
        if not q:
            fixed_queries.append(query)
            continue

        
        collected_gb_cols = None
        while True:
            
            upper = q.upper()
            marker = 'WITHIN GROUP (GROUP BY'
            idx = upper.find(marker)
            if idx == -1:
                
                m = re.search(r'WITHIN\s+GROUP\s*\(\s*GROUP\s+BY\b', q, re.IGNORECASE)
                if not m:
                    break
                idx = m.start()
                marker_len = m.end() - m.start()
            else:
                marker_len = len(marker)

            
            paren_start = q.index('(', idx)
            depth = 1
            pos = paren_start + 1
            while pos < len(q) and depth > 0:
                if q[pos] == '(':
                    depth += 1
                elif q[pos] == ')':
                    depth -= 1
                pos += 1
            paren_end = pos 

            
            inside = q[paren_start + 1: paren_end - 1]

            
            inside_upper = inside.upper()
            ob_idx = inside_upper.find('ORDER BY')
            if ob_idx == -1:
                break  

            gb_part = inside[len('GROUP BY'):ob_idx].strip().rstrip(',').strip()
            ob_part = inside[ob_idx:].strip()  

            if collected_gb_cols is None:
                collected_gb_cols = gb_part

            
            new_within = f"WITHIN GROUP ({ob_part})"
            q = q[:idx] + new_within + q[paren_end:]

            log.info(f"Post-procesaded SQL: WITHIN GROUP (GROUP BY {gb_part} ...) → WITHIN GROUP ({ob_part})")

        
        if collected_gb_cols:

            has_external_gb = False
            for m in re.finditer(r'\bGROUP\s+BY\b', q, re.IGNORECASE):
                
                before = q[:m.start()].upper()
                if 'WITHIN' not in before[max(0, len(before)-20):]:
                    has_external_gb = True
                    break

            if not has_external_gb:

                insert_pos = len(q.rstrip('; \n'))
                for m in re.finditer(r'\bORDER\s+BY\b', q, re.IGNORECASE):
                    before = q[:m.start()].upper()
                    if 'WITHIN' not in before[max(0, len(before)-20):]:
                        insert_pos = m.start()
                        break
                for m in re.finditer(r'\bLIMIT\b', q, re.IGNORECASE):
                    if m.start() < insert_pos:
                        insert_pos = m.start()

                gb_clause = f"\nGROUP BY {collected_gb_cols}\n"
                q = q[:insert_pos] + gb_clause + q[insert_pos:]
                log.info(f"Post-processing SQL: added GROUP BY {collected_gb_cols}")

        fixed_queries.append(q)

    return ';'.join(fixed_queries)


def _postprocesar_sql_group_by(sql: str) -> str:

    AGG_FUNCS = ['PERCENTILE_CONT', 'COUNT(', 'AVG(', 'SUM(', 'MIN(', 'MAX(']
    AGG_FUNC_NAMES = ['PERCENTILE_CONT', 'COUNT', 'AVG', 'SUM', 'MIN', 'MAX']
    queries = sql.split(';')
    fixed = []

    for query in queries:
        q = query.strip()
        if not q:
            fixed.append(query)
            continue
        qu = q.upper()
        if not ('SELECT' in qu and any(f in qu for f in AGG_FUNCS)):
            fixed.append(q)
            continue

        
        m_select = re.search(r'SELECT\s+(.*?)\s+FROM\s+', q, re.IGNORECASE | re.DOTALL)
        if not m_select:
            fixed.append(q)
            continue

        
        cols_text = m_select.group(1)
        cols = []
        depth = 0
        buf = ""
        for ch in cols_text:
            if ch == '(':   depth += 1
            elif ch == ')': depth -= 1
            elif ch == ',' and depth == 0:
                cols.append(buf.strip()); buf = ""; continue
            buf += ch
        if buf.strip(): cols.append(buf.strip())

        
        agg_aliases = set()
        non_agg = []
        # Track aliases that point to constant expressions ('Monday morning',
        # 123, NULL, etc.). Both validator branches must skip these — a
        # constant doesn't belong in GROUP BY because it has the same value
        # for every row. The "existing GROUP BY" branch already filters
        # them out per-iteration via _is_constant; the "no GROUP BY yet"
        # branch (which adds a fresh GROUP BY from `non_agg`) needs the
        # same filter or it produces `GROUP BY day_period` where day_period
        # aliases 'Monday morning' — the residual bug seen in consultation 3.
        _CONST_RX_TOP = re.compile(
            r"""^(
                '(?:[^']|'')*'              # 'string' or 'it''s'
              | "(?:[^"]|"")*"              # "string"
              | [+-]?\d+(?:\.\d+)?          # 123 or 123.45
              | NULL | TRUE | FALSE         # SQL constants
            )$""",
            re.IGNORECASE | re.VERBOSE,
        )
        constant_aliases = set()      # ALIAS_UPPER for SELECT cols that are constants
        constant_bare_cols = set()    # bare-column constants (no AS alias)
        for c in cols:
            cu = c.upper()
            is_agg = any(f in cu for f in AGG_FUNCS) or c.strip() == '*'
            if is_agg:
                alias_m = re.search(r'\bAS\s+(\w+)\s*$', c, re.IGNORECASE)
                if alias_m:
                    agg_aliases.add(alias_m.group(1).upper())
            else:
                alias_m = re.search(r'\bAS\s+(\w+)\s*$', c, re.IGNORECASE)
                if alias_m:
                    # Track BOTH the alias and the underlying expression
                    # so the GROUP-BY membership check can match either.
                    alias = alias_m.group(1)
                    underlying = re.sub(
                        r'\s+AS\s+\w+\s*$', '', c, flags=re.IGNORECASE
                    ).strip()
                    non_agg.append(alias)
                    # remember the underlying expression for cross-check
                    non_agg_expr_map = locals().setdefault(
                        "_non_agg_expr_map", {}
                    )
                    non_agg_expr_map[alias.upper()] = underlying.upper()
                    if _CONST_RX_TOP.match(underlying):
                        constant_aliases.add(alias.upper())
                else:
                    bare = c.strip()
                    non_agg.append(bare)
                    if _CONST_RX_TOP.match(bare):
                        constant_bare_cols.add(bare.upper())

        # Filtered view of non_agg with constants removed. Both branches
        # below should treat this as the authoritative "what really needs
        # to be in GROUP BY" list. Non-constants only.
        non_agg_no_const = [
            c for c in non_agg
            if c.upper() not in constant_aliases
            and c.upper() not in constant_bare_cols
        ]

        
        has_gb = bool(re.search(r'\bGROUP\s+BY\b', q, re.IGNORECASE))
        if has_gb:
            gb_match = re.search(r'\bGROUP\s+BY\s+(.*?)(?=\bORDER\s+BY\b|\bLIMIT\b|\bHAVING\b|;|\s*$)', q, re.IGNORECASE | re.DOTALL)
            if gb_match:
                gb_cols_raw = gb_match.group(1).strip()
               
                gb_cols = []
                depth_gb = 0
                buf_gb = ""
                for ch in gb_cols_raw:
                    if ch == '(':   depth_gb += 1
                    elif ch == ')': depth_gb -= 1
                    elif ch == ',' and depth_gb == 0:
                        gb_cols.append(buf_gb.strip()); buf_gb = ""; continue
                    buf_gb += ch
                if buf_gb.strip(): gb_cols.append(buf_gb.strip())

               
                clean_gb_cols = []
                for gc in gb_cols:
                    gc_upper = gc.upper().strip()
                   
                    is_agg_call = any(gc_upper.startswith(af) or af + '(' in gc_upper for af in AGG_FUNC_NAMES)
                  
                    is_agg_alias = gc_upper in agg_aliases
                    if is_agg_call or is_agg_alias:
                        log.info(f"Erased aggregated column of the GROUP BY: {gc}")
                        continue
                    clean_gb_cols.append(gc)

                
                gb_actual_cols = set(c.upper().strip() for c in clean_gb_cols)
                # Build a "normalized" view of what's in GROUP BY: includes
                # both the raw expression and (for fecha-SUBSTRINGs) a
                # canonical form so SUBSTRING(fecha, 12, 2) and
                # SUBSTRING(fecha, 12, 5) are recognised as "same family".
                # We also recognise an alias whose underlying expression is
                # already in GROUP BY.
                def _canon_fecha_substr(expr):
                    """Map any SUBSTRING(fecha, N, M) on `fecha` to a
                    canonical key SUBSTRING_FECHA_N. The width M doesn't
                    change the grouping target's identity for our purposes —
                    if the LLM aliased SUBSTRING(fecha,12,5) AS hora and
                    GROUP BY says SUBSTRING(fecha,12,2), they're both
                    'group by hour-position', not two different expressions.
                    """
                    m = re.match(
                        r'^\s*SUBSTRING\(\s*FECHA\s*,\s*(\d+)\s*,\s*\d+\s*\)\s*$',
                        expr.upper()
                    )
                    return f"SUBSTRING_FECHA_{m.group(1)}" if m else expr.upper()

                # First: normalize stranded fecha-SUBSTRINGs to match the
                # width used in SELECT. If SELECT has SUBSTRING(fecha,12,5)
                # AS hora and GROUP BY has SUBSTRING(fecha,12,2), the
                # grouping is at the wrong granularity (hour buckets when
                # the SELECT shows hour:minute). Rewrite to match SELECT.
                select_widths = {}  # start_pos → "SUBSTRING(fecha, S, W)"
                for c in cols:
                    cu_clean = re.sub(r'\s+AS\s+\w+\s*$', '', c, flags=re.IGNORECASE).strip()
                    m = re.match(
                        r'^\s*SUBSTRING\(\s*fecha\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*$',
                        cu_clean, flags=re.IGNORECASE,
                    )
                    if m:
                        select_widths[int(m.group(1))] = cu_clean
                if select_widths:
                    rebuilt_gb = []
                    rewrote_any = False
                    for gc in clean_gb_cols:
                        m = re.match(
                            r'^\s*SUBSTRING\(\s*fecha\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*$',
                            gc, flags=re.IGNORECASE,
                        )
                        if m:
                            start = int(m.group(1))
                            if start in select_widths and gc.strip().upper() != select_widths[start].upper():
                                log.info(
                                    f"GROUP BY normalize fecha SUBSTRING width: "
                                    f"{gc!r} → {select_widths[start]!r}"
                                )
                                rebuilt_gb.append(select_widths[start])
                                rewrote_any = True
                                continue
                        rebuilt_gb.append(gc)
                    if rewrote_any:
                        clean_gb_cols = rebuilt_gb

                gb_canon = {_canon_fecha_substr(c) for c in clean_gb_cols} | set(c.upper().strip() for c in clean_gb_cols)
                non_agg_expr_map = locals().get("_non_agg_expr_map", {})

                # Build a set of SELECT-column positions already covered by
                # positional GROUP BY references like `1`, `2`. If GROUP BY
                # contains `1`, the first non-aggregate SELECT column is
                # already grouped — adding its expression again is wrong
                # and, when that expression is a string literal, generates
                # the bandaid `GROUP BY 1, 'SATURDAY MORNING'` we saw in
                # consultation 3.
                positional_gb = set()
                for gc in clean_gb_cols:
                    g = gc.strip()
                    if g.isdigit():
                        positional_gb.add(int(g))

                # Walk SELECT columns to map each non-aggregate column to
                # its 1-indexed position. We only care about non-aggregates
                # because aggregates can never be in GROUP BY.
                select_pos_of_alias = {}      # ALIAS_UPPER → 1-indexed pos
                select_pos_of_underlying = {} # UNDERLYING_UPPER → 1-indexed pos
                for idx, c in enumerate(cols, start=1):
                    cu_local = c.upper()
                    is_agg_local = any(f in cu_local for f in AGG_FUNCS) or c.strip() == '*'
                    if is_agg_local:
                        continue
                    am = re.search(r'\bAS\s+(\w+)\s*$', c, re.IGNORECASE)
                    if am:
                        alias_local = am.group(1).upper()
                        underlying_local = re.sub(
                            r'\s+AS\s+\w+\s*$', '', c, flags=re.IGNORECASE
                        ).strip().upper()
                        select_pos_of_alias[alias_local] = idx
                        select_pos_of_underlying[underlying_local] = idx
                    else:
                        select_pos_of_underlying[c.strip().upper()] = idx

                # An expression is a "constant" if it's a quoted string
                # literal, an integer, or a float. Constants are
                # group-trivial — every row has the same value, so
                # they don't need to appear in GROUP BY at all. DuckDB
                # accepts them but they bloat the clause and confuse
                # downstream tooling.
                _CONST_RX = re.compile(
                    r"""^(
                        '(?:[^']|'')*'              # 'string' or 'it''s'
                      | "(?:[^"]|"")*"              # "string"
                      | [+-]?\d+(?:\.\d+)?          # 123 or 123.45
                      | NULL | TRUE | FALSE         # SQL constants
                    )$""",
                    re.IGNORECASE | re.VERBOSE,
                )
                def _is_constant(expr: str) -> bool:
                    return bool(_CONST_RX.match(expr.strip()))

                for na_col in non_agg:
                    na_upper = na_col.upper().strip()
                    underlying = non_agg_expr_map.get(na_upper, na_upper)
                    underlying_canon = _canon_fecha_substr(underlying)

                    # Skip 1: this column is a constant. Constants are
                    # group-trivial; don't add them to GROUP BY.
                    if _is_constant(underlying) or _is_constant(na_col):
                        continue

                    # Skip 2: this column's position is already in a
                    # positional GROUP BY reference (e.g. GROUP BY 1).
                    pos = (select_pos_of_alias.get(na_upper)
                           or select_pos_of_underlying.get(underlying.upper())
                           or select_pos_of_underlying.get(na_upper))
                    if pos and pos in positional_gb:
                        continue

                    already_in = (
                        na_upper in gb_canon
                        or underlying.upper() in gb_canon
                        or underlying_canon in gb_canon
                    )
                    if not already_in:
                        # Prefer adding the underlying expression rather
                        # than the alias — DuckDB accepts both, but the
                        # expression is unambiguous and won't break if
                        # the SELECT alias is renamed later.
                        to_add = underlying if underlying != na_upper else na_col
                        clean_gb_cols.append(to_add)
                        log.info(f"Added missing column to the GROUP BY: {to_add}")

               
                if set(c.strip() for c in clean_gb_cols) != set(c.strip() for c in gb_cols):
                    if clean_gb_cols:
                        new_gb = "GROUP BY " + ", ".join(clean_gb_cols)
                    elif non_agg:
                        new_gb = "GROUP BY " + ", ".join(non_agg)
                        log.info(f"GROUP BY empty after the cleaning, rebuilt with: {new_gb}")
                    else:
                        new_gb = ""
                    
                    q = q[:gb_match.start()] + (new_gb + " " if new_gb else "") + q[gb_match.start() + len("GROUP BY ") + len(gb_cols_raw):]
                    log.info(f" GROUP BY updated → {new_gb}")

            fixed.append(q)
            continue

        
        # No existing GROUP BY. We add one ONLY for genuine non-aggregate
        # columns. If every non-aggregate is a constant ('Monday morning'
        # AS day_period etc.) we add nothing — DuckDB accepts a SELECT
        # that mixes aggregates with constants and no GROUP BY, and the
        # output is one row per query, which is exactly what the LLM
        # intended in the comparativa pattern. The previous behaviour
        # (always adding `GROUP BY <constant_alias>`) is harmless but
        # noisy in the SQL log and obscures real grouping bugs.
        if non_agg_no_const:
            gb = "GROUP BY " + ", ".join(non_agg_no_const)
            
            pos = len(q.rstrip('; \n'))
            for mm in re.finditer(r'\bORDER\s+BY\b', q, re.IGNORECASE):
                before = q[:mm.start()].upper()
                if 'WITHIN' not in before[max(0, len(before)-20):]:
                    pos = mm.start(); break
            q = q[:pos] + "\n" + gb + "\n" + q[pos:]
            log.info(f"Post-processing SQL: added {gb}")
        elif non_agg:
            # Every non-aggregate is a constant — no GROUP BY needed.
            log.info(
                f"Post-processing SQL: skipped GROUP BY (all non-aggregate "
                f"columns are constants: {non_agg})"
            )
        fixed.append(q)
    return ';'.join(fixed)

def _postprocesar_eliminar_dayofweek_con_fecha_like(
    sql: str,
    weekday_unrequested: bool = False,
) -> str:
    """Strip `DAYOFWEEK(...) = N | IN (...) | BETWEEN N AND M` filters when
    a `fecha LIKE 'YYYY-MM-DD%'` filter is already pinning specific dates,
    OR when the user never asked for weekday filtering at all.

    The LLM sometimes adds both: a date pin AND a redundant DAYOFWEEK
    constraint. The two are at best redundant and at worst contradictory
    (e.g. consultation 5 produced `fecha LIKE` for three Sundays AND
    `DAYOFWEEK IN (0, 6)`, which in DuckDB's 0=Sun convention also lets
    Saturdays through — fine here because the date filter is stricter,
    but the redundancy is confusing and silently wrong if a future change
    loosens the date filter).

    The previous implementation scanned line-by-line and gave up if
    `SELECT`/`GROUP BY`/`ORDER BY` appeared earlier in the same line —
    which is the default for LLM-generated single-line SQL. We instead
    parse the WHERE clause and remove only the DAYOFWEEK conjunct, leaving
    everything else intact. Paren matching is done by depth-counter rather
    than regex so deeply nested forms like
    `DAYOFWEEK(CAST(SUBSTRING(fecha, 1, 10) AS DATE))` are handled.
    """

    def _strip_dayofweek_in_where(where_clause: str) -> tuple[str, int]:
        """Return (cleaned_where_clause, n_removed)."""
        n_removed = 0
        out = where_clause
        # Search for each `DAYOFWEEK(` occurrence (case-insensitive) and
        # walk forward through parens to find the matching ')'. Then read
        # the operator (`=`/`IN`/`BETWEEN`) and its argument.
        i = 0
        result_parts = []
        cursor = 0
        while True:
            m = re.search(r'\bDAYOFWEEK\s*\(', out[cursor:], re.IGNORECASE)
            if not m:
                result_parts.append(out[cursor:])
                break
            start_abs = cursor + m.start()
            paren_open = cursor + m.end() - 1  # index of the '('
            depth = 1
            j = paren_open + 1
            while j < len(out) and depth > 0:
                if out[j] == '(':
                    depth += 1
                elif out[j] == ')':
                    depth -= 1
                j += 1
            if depth != 0:
                # Unbalanced — give up on this match, keep it in place.
                result_parts.append(out[cursor:start_abs + len("DAYOFWEEK")])
                cursor = start_abs + len("DAYOFWEEK")
                continue
            # j is now one past the closing ')'. Skip whitespace.
            k = j
            while k < len(out) and out[k].isspace():
                k += 1
            # Try to match an operator + argument starting at k.
            tail = out[k:]
            op_match = re.match(
                r"""(
                    =\s*\d+
                  | IN\s*\([^)]*\)
                  | BETWEEN\s+\d+\s+AND\s+\d+
                )""",
                tail,
                re.IGNORECASE | re.VERBOSE,
            )
            if not op_match:
                # Not a comparison — leave alone (it might be in SELECT
                # or ORDER BY context, or paired with a NULL check).
                result_parts.append(out[cursor:start_abs + len("DAYOFWEEK")])
                cursor = start_abs + len("DAYOFWEEK")
                continue
            op_end_abs = k + op_match.end()

            # Now decide what to strip: the conjunct PLUS the leading or
            # trailing AND. Prefer leading AND if there is one, else
            # trailing AND, else just the conjunct itself.
            # Look backward for `\s*AND\s+`
            lead = re.search(r'\bAND\s+$', out[cursor:start_abs], re.IGNORECASE)
            trail = re.match(r'\s+AND\b', out[op_end_abs:], re.IGNORECASE)
            if lead:
                strip_start = cursor + lead.start()
                strip_end = op_end_abs
            elif trail:
                strip_start = start_abs
                strip_end = op_end_abs + trail.end()
            else:
                strip_start = start_abs
                strip_end = op_end_abs

            result_parts.append(out[cursor:strip_start])
            # Replace with a single space to avoid token glue.
            result_parts.append(' ')
            cursor = strip_end
            n_removed += 1

        cleaned = ''.join(result_parts)
        cleaned = re.sub(r'\bWHERE\s+AND\b', 'WHERE', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\bAND\s+AND\b', 'AND', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        return cleaned, n_removed

    queries = sql.split(';')
    fixed = []
    for q in queries:
        q_stripped = q.strip()
        if not q_stripped:
            fixed.append(q)
            continue
        tiene_fecha_like = bool(re.search(
            r"fecha\s+LIKE\s+'20\d\d-\d\d-\d\d%'", q_stripped, re.IGNORECASE
        ))
        # Two reasons to strip DAYOFWEEK:
        # 1. There's a specific YYYY-MM-DD pin — DAYOFWEEK is redundant
        #    and risks contradicting the date pin (the original case).
        # 2. The user never asked for weekday filtering (no dia_semana,
        #    no es_laborable_explicito) — the LLM is hallucinating a
        #    "weekdays only" constraint. This affects year-only queries
        #    like "Average daily traffic by month on the M-30 in 2024"
        #    where the user wants ALL days, not just Mon-Fri.
        if not tiene_fecha_like and not weekday_unrequested:
            fixed.append(q_stripped)
            continue
        # Only operate on the WHERE region — never touch SELECT/GROUP BY/
        # ORDER BY (those legitimately reference DAYOFWEEK for grouping
        # or sorting, e.g. `ORDER BY DAYOFWEEK(fecha)`).
        m_where = re.search(
            r'\bWHERE\b(.*?)(?=\bGROUP\s+BY\b|\bORDER\s+BY\b|\bLIMIT\b|\bHAVING\b|$)',
            q_stripped,
            re.IGNORECASE | re.DOTALL,
        )
        if not m_where:
            fixed.append(q_stripped)
            continue
        where_clause = m_where.group(1)
        new_where, n = _strip_dayofweek_in_where(where_clause)
        if n == 0:
            fixed.append(q_stripped)
            continue
        if new_where:
            new_where = ' ' + new_where + ' '
        new_q = q_stripped[:m_where.start(1)] + new_where + q_stripped[m_where.end(1):]
        if tiene_fecha_like:
            log.info(
                f"Erased DAYOFWEEK conjunct(s) (n={n}) covered by specific fecha LIKE filter"
            )
        else:
            log.info(
                f"Erased DAYOFWEEK conjunct(s) (n={n}) — user didn't request "
                f"weekday filtering (no dia_semana, no es_laborable_explicito)"
            )
        fixed.append(new_q)
    return '; '.join(fixed)


def _postprocesar_sql_truncado(sql: str) -> str:

    queries = sql.split(';')
    validas = []
    # First pass: collect the longest IN-list we see so we can use it as a
    # donor for any sibling SELECT whose own IN-list got truncated by the
    # output token budget. Pattern matches `IN (..)` with at least 50 chars
    # of content — well below any real sensor list, well above any
    # incidental in-clause.
    IN_LIST_RE = re.compile(r"\bIN\s*\(\s*([\d,\s]{50,})\)", re.IGNORECASE)
    donor_in_list = ""
    for q in queries:
        for m in IN_LIST_RE.finditer(q):
            content = m.group(1)
            if len(content) > len(donor_in_list):
                donor_in_list = content

    # Truncated-IN sniffer: catches the exact failure mode logged for the
    # rainy/sunny case — the IN list ends with "..., NNN," (trailing comma)
    # before the next SQL keyword.
    TRUNCATED_IN_RE = re.compile(
        r"\bIN\s*\(\s*([\d,\s]+?),\s*\n*\s*(?=GROUP|ORDER|WHERE|HAVING|LIMIT|;|$)",
        re.IGNORECASE,
    )

    for q in queries:
        q_stripped = q.strip()
        if not q_stripped:
            continue

        truncated_match = re.search(
            r'\d+\s*,\s*\n\s*(GROUP\s+BY|ORDER\s+BY|LIMIT|$)',
            q_stripped, re.IGNORECASE,
        )
        # Also catch the case where the truncation happened inside the IN
        # list itself (no GROUP BY / ORDER BY follows because the LLM ran
        # out of tokens entirely, but the IN list ends with ", NNN," at EOL).
        in_list_truncated = bool(re.search(
            r"\bIN\s*\(\s*[\d,\s]+,\s*\n",
            q_stripped, re.IGNORECASE,
        )) and ("GROUP" in q_stripped.upper() or "ORDER" in q_stripped.upper())

        if truncated_match or in_list_truncated:
            # If a sibling SELECT had a complete IN list, splice it in.
            # Both branches of a comparativa always use the same sensor
            # set, so this is a safe rescue. Only attempt when the broken
            # query has a proper outer shape we can patch.
            if donor_in_list and "IN (" in q_stripped.upper():
                rescued = TRUNCATED_IN_RE.sub(
                    f"IN ({donor_in_list.strip()}) ",
                    q_stripped,
                    count=1,
                )
                # Confirm the rescue actually rewrote the IN list — if
                # the regex didn't bite (e.g. the truncation was somewhere
                # else), fall through to discard.
                if rescued != q_stripped and "GROUP BY" in rescued.upper():
                    # Validate the post-rescue WHERE clause actually has
                    # essential filters. If the truncation cut off before
                    # the LLM could write `error = 'N'` AND a date filter
                    # (`fecha LIKE` or `SUBSTRING(fecha,1,4) BETWEEN`),
                    # the rescued query would silently aggregate ALL years
                    # of data — producing a meaningless answer for a
                    # comparativa that's specifically asking about ONE
                    # year/period. The IN-list rescue is good; an
                    # all-years rescue is not.
                    rescued_upper = rescued.upper()
                    has_error_filter = re.search(
                        r"\bERROR\s*=\s*'N'", rescued_upper
                    )
                    has_date_filter = (
                        re.search(r"\bFECHA\s+LIKE\s+'", rescued_upper)
                        or re.search(
                            r"SUBSTRING\s*\(\s*\w*\.?FECHA\s*,\s*1\s*,\s*4\s*\)\s*"
                            r"(?:AS\s+INTEGER\s*\)?\s*)?\s*(?:BETWEEN|=|IN)",
                            rescued_upper,
                        )
                        or re.search(
                            r"CAST\s*\(\s*SUBSTRING\s*\([^)]*FECHA[^)]*\)\s*AS\s+INTEGER\s*\)\s*"
                            r"(?:BETWEEN|=|IN)",
                            rescued_upper,
                        )
                    )
                    if not has_error_filter or not has_date_filter:
                        log.warning(
                            "IN-LIST RESCUE: rescued query is missing essential "
                            f"filters (error='N': {bool(has_error_filter)}, "
                            f"date filter: {bool(has_date_filter)}). "
                            "Discarding rather than producing an all-years aggregate."
                        )
                        # Skip — don't append this query to fixed.
                        # The downstream "Multi-SELECT preserved" handling
                        # will still keep the sibling that DID have its
                        # filters intact. Half a comparison is better than
                        # a comparison whose second half silently averages
                        # all years.
                        continue
                    log.info(
                        f"IN-LIST RESCUE: spliced sibling IN-list "
                        f"({len(donor_in_list)} chars) into truncated query. "
                        f"Starts: {q_stripped[:80]!r}"
                    )
                    q_stripped = rescued
                    # Continue to the paren check below — if everything's
                    # balanced now, we keep it.
                else:
                    log.warning(
                        f"Query with list IN truncated discarded "
                        f"(starts: {q_stripped[:80]!r} … ends: {q_stripped[-80:]!r})"
                    )
                    continue
            else:
                log.warning(
                    f"Query with list IN truncated discarded "
                    f"(starts: {q_stripped[:80]!r} … ends: {q_stripped[-80:]!r})"
                )
                continue

        # Count parens, ignoring those inside string literals so a stray
        # apostrophe (e.g. "fecha LIKE 'a)b'") doesn't skew the count.
        open_p = 0
        close_p = 0
        in_str = False
        i = 0
        while i < len(q_stripped):
            ch = q_stripped[i]
            prev = q_stripped[i - 1] if i > 0 else ''
            if ch == "'" and prev != '\\':
                in_str = not in_str
            elif not in_str:
                if ch == '(':
                    open_p += 1
                elif ch == ')':
                    close_p += 1
            i += 1

        if open_p != close_p:
            delta = open_p - close_p
            # Tiny imbalance (≤2 missing closers): rescue by appending ')'.
            # The LLM consistently drops a trailing ')' on long IN-list
            # SELECTs when output tokens get tight. Worst case the rescued
            # query still fails — but the per-query try/except in the
            # executor handles that, so no worse than discarding.
            if 1 <= delta <= 2:
                rescued = q_stripped + (')' * delta)
                log.info(
                    f"PARENS RESCUE: appended {delta} ')' to query "
                    f"(open={open_p}, close={close_p}). "
                    f"Starts: {q_stripped[:80]!r}"
                )
                validas.append(rescued)
            else:
                log.warning(
                    f"Query with unbalanced () ({open_p} vs {close_p}). Discarded. "
                    f"Starts: {q_stripped[:120]!r} … ends: {q_stripped[-120:]!r}"
                )
            continue
        validas.append(q_stripped)
    return '; '.join(validas) if validas else ""


def _postprocesar_sql_un_solo_select(sql: str) -> str:
    """
    Truncate SQL after the first complete top-level SELECT statement.

    The LLM occasionally generates two or more SELECTs separated by ';' when
    the query could be interpreted as benefiting from multiple aggregations.
    DuckDB only executes the first one (returning its results), but the
    extra SELECTs:
      - waste output tokens at generation time;
      - sometimes contain hallucinated dates (observed: a follow-up SELECT
        for the day "2021-06-22" suddenly used "2020-06-16");
      - clutter LangSmith traces and make debugging harder.

    This post-processor walks the string character by character, tracking
    parenthesis depth and string literal state, and cuts the SQL at the
    first ';' that appears at depth 0 outside of any string. Semicolons
    inside subqueries or string literals are preserved.

    Idempotent: calling it on already-clean SQL returns the same SQL.
    """
    if not sql:
        return sql
    depth = 0
    in_single = False
    in_double = False
    cut_index = None
    i = 0
    while i < len(sql):
        ch = sql[i]
        prev = sql[i - 1] if i > 0 else ''
        if ch == "'" and prev != '\\' and not in_double:
            in_single = not in_single
        elif ch == '"' and prev != '\\' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
            elif ch == ';' and depth == 0:
                cut_index = i
                break
        i += 1
    if cut_index is None:
        return sql.strip()
    truncated = sql[:cut_index].strip()
    remainder = sql[cut_index + 1:].strip()
    if remainder:
        # Detect if the discarded part contains a SELECT — that's the actual
        # multi-statement bug we want to flag in logs. If it's just trailing
        # whitespace/newlines after a normal trailing ';', we stay silent.
        if re.search(r'\bSELECT\b', remainder, re.IGNORECASE):
            preview = remainder[:80].replace('\n', ' ')
            log.warning(
                f"ONE SELECT: discarded {len(remainder)} extra characters "
                f"after first ';' (started with: {preview!r}…)"
            )
    return truncated


def generar_sql(llm: LLMClient, entidades: dict, contexto: dict) -> str:

    all_sensor_ids = list(set(contexto["sensor_ids_acceso"] + contexto["sensor_ids_destino"]))
    if not all_sensor_ids:
        return None
    
    log.info(f"Sensors for SQL: {len(all_sensor_ids)}")
    umbrales_info = ""
    for tipo, vals in {**contexto.get("umbrales_acceso", {}), **contexto.get("umbrales_destino", {})}.items():
        umbrales_info += f"\n{tipo}: P25={vals['p25']:.0f}, P50={vals['p50']:.0f}, P75={vals['p75']:.0f}, P90={vals['p90']:.0f}"
    dia_semana_mencionado = entidades.get("dia_semana")
    dia_semana_info = ""
    if dia_semana_mencionado:
        dia_lower = dia_semana_mencionado.lower().strip()
        duckdb_val = MAPEO_DIA_SEMANA_DUCKDB.get(dia_lower)
        dayname_val = MAPEO_DIA_SEMANA_DAYNAME.get(dia_lower)
        if duckdb_val is not None and dayname_val:
            dia_semana_info = (
                f"\nDÍA DE LA SEMANA DEL USUARIO: '{dia_semana_mencionado}'"
                f"\n→ DAYOFWEEK en DuckDB = {duckdb_val}"
                f"\n→ DAYNAME en DuckDB = '{dayname_val}'"
            )
    dia2_info = ""
    fechas_dia2 = contexto.get("fechas_comparables_dia2", [])
    dia2_meta = contexto.get("dia_semana_2_info", {})
    if fechas_dia2 and dia2_meta:
        # Cap how many fechas LIKE we paste in: enough for a comparativa
        # of days (3 dates), but seasons need all of them so the LLM doesn't
        # narrow the range by accident. We pass the full list either way as
        # FECHAS_DIA2; FILTRO_DIA2 is the ready-to-paste predicate.
        es_estacional2 = bool(dia2_meta.get("es_estacional"))
        es_holiday_baseline = bool(dia2_meta.get("es_holiday_baseline"))
        n_fechas = len(fechas_dia2) if (es_estacional2 or es_holiday_baseline) else 3
        fechas_dia2_like = " OR ".join(
            f"fecha LIKE '{f}%'" for f in fechas_dia2[:n_fechas]
        )
        if es_estacional2:
            etiqueta = "SEGUNDA ESTACIÓN"
        elif es_holiday_baseline:
            etiqueta = "BASELINE NO-FESTIVO"
        else:
            etiqueta = "SEGUNDO DÍA"
        dia2_info = (
            f"\n{etiqueta} (para la comparativa):"
            f"\nNombre: '{dia2_meta.get('nombre')}'"
            f"\nFECHAS_DIA2: {fechas_dia2}"
            f"\nFILTRO_DIA2: ({fechas_dia2_like})"
        )
        if es_holiday_baseline:
            dia2_info += (
                "\n⚠️ Esta es una COMPARATIVA HOLIDAY-vs-WEEKDAY. "
                "Genera DOS SELECTs:"
                "\n  · Primer SELECT: filtra con FECHAS_DIA1 (las fechas del festivo) "
                "y etiqueta el resultado con \"'<nombre del festivo>' AS tipo_periodo\"."
                "\n  · Segundo SELECT: filtra con FILTRO_DIA2 (las fechas baseline "
                "no-festivo) y etiqueta con \"'normal_weekday_baseline' AS tipo_periodo\"."
                "\n  · Mismo set de sensores en ambos SELECTs, mismas métricas, "
                "para que el comparador alinee por sensor/franja."
            )

    consulta_lower = entidades.get('_consulta_original', '').lower()
    periodo = entidades.get('periodo_comparacion')
    tipo_consulta = entidades.get('tipo_consulta')
    es_consulta_historica_global = (
        (tipo_consulta in ('general', 'comparativa'))
        and not entidades.get('fecha')
        and any(kw in consulta_lower for kw in [
            'año', 'historico', 'histórico', 'siempre', 'todos los años',
            'qué día de la semana', 'que dia de la semana',
            'días de la semana', 'dias de la semana',
            'peores días', 'peores dias', 'mejores días', 'mejores dias',
            'qué mes', 'que mes',
            'menos tráfico', 'menos trafico', 'más tráfico', 'mas trafico',
            'peor tráfico', 'mejor tráfico', 'peor trafico', 'mejor trafico',
            'desde la pandemia', 'ha cambiado', 'ha mejorado', 'ha empeorado',
            'ha variado', 'patrón de tráfico', 'patron de trafico',
            '2020', '2021', '2022', '2023', '2024', '2025',
            '2018', '2019',  
        ])
        or (periodo is not None)  
    )
    if es_consulta_historica_global:
        filtro_fechas_section = (
            "FILTRO DE FECHAS: SIN FILTRO DE FECHAS — esta consulta analiza TODO el histórico "
            "(2019-2025). NO uses fechas LIKE concretas.\n"
            "⚠️ MUY IMPORTANTE: NO uses DAYOFWEEK ni DAYNAME como filtro en WHERE.\n"
            "⚠️ OBLIGATORIO: Añade AND SUBSTRING(fecha, 12, 2) BETWEEN '07' AND '21' para filtrar solo horario diurno.\n"
            "⚠️ Incluye P90 y AVG(intensidad) además de la mediana."
        )
    else:
        fechas_like = []
        for f in contexto["fechas_comparables"][:3]:
            fechas_like.append(f"fecha LIKE '{f}%'")
        fecha_filter = " OR ".join(fechas_like) if fechas_like else "fecha LIKE '2024-01%'"
        filtro_fechas_section = f"FILTRO DE FECHAS SUGERIDO (FECHAS_DIA1): ({fecha_filter})"

    anio_consulta = entidades.get("_anio_consulta")
    mes_consulta = entidades.get("_mes_consulta")
    periodo_info_extra = ""
    if anio_consulta and mes_consulta:
   
        filtro_fechas_section = (
            f"FILTRO DE FECHAS: fecha LIKE '{anio_consulta}-{mes_consulta:02d}%'\n"
            f"El usuario pregunta por el mes {mes_consulta:02d}/{anio_consulta}. "
            f"Filtra SOLO ese mes. Agrupa por hora o día de la semana según la pregunta."
        )
        periodo_info_extra = (
            f"\nPERIODO ESPECÍFICO: Mes {mes_consulta:02d} del año {anio_consulta}."
            f"\n→ Usa: AND fecha LIKE '{anio_consulta}-{mes_consulta:02d}%'"
            f"\n→ OBLIGATORIO: AND SUBSTRING(fecha, 12, 2) BETWEEN '07' AND '21' (solo horario diurno)"
            f"\n→ Incluir P90 y AVG(intensidad) además de la mediana."
            f"\n→ Para resumen general del mes, agrupa por SUBSTRING(fecha, 12, 5) AS hora"
            f"\n→ Para desglose por días, agrupa por DAYNAME(...)"
            f"\n→ Si la pregunta es general ('qué tráfico hubo'), agrupa por DAYNAME para mostrar variación semanal"
        )
    elif anio_consulta:
     
        filtro_fechas_section = (
            f"FILTRO DE FECHAS: fecha LIKE '{anio_consulta}%'\n"
            f"El usuario pregunta por el año {anio_consulta} completo. "
            f"Filtra SOLO ese año. Agrupa por mes o por hora según la pregunta."
        )
        periodo_info_extra = (
            f"\nPERIODO ESPECÍFICO: Año {anio_consulta} completo."
            f"\n→ Usa: AND fecha LIKE '{anio_consulta}%'"
            f"\n→ OBLIGATORIO: AND SUBSTRING(fecha, 12, 2) BETWEEN '07' AND '21' (solo horario diurno)"
            f"\n→ Incluir P90 y AVG(intensidad) además de la mediana."
            f"\n→ Para resumen anual, agrupa por CAST(SUBSTRING(fecha, 6, 2) AS INTEGER) AS mes"
            f"\n→ Para desglose por horas, agrupa por SUBSTRING(fecha, 12, 5) AS hora"
            f"\n→ Para desglose por día de semana, agrupa por DAYNAME(...)"
        )
    
    if entidades.get("_es_consulta_estacional"):
        meses = entidades.get("_meses_estacion", [])
        nombre_est = entidades.get("_nombre_estacion", "")
        meses_2 = entidades.get("_meses_estacion_2", [])
        nombre_est_2 = entidades.get("_nombre_estacion_2", "")
        # Only treat dia_semana as "user-requested" if the user actually
        # named a day in the query — otherwise tipo_dia is just defaulted
        # from today's weekday and shouldn't leak into the SQL.
        dia_explicito = bool(entidades.get("dia_semana")) or bool(
            entidades.get("es_laborable_explicito")
        )

        if meses:
            filtros_mes = []
            anio_actual = date.today().year
            for anio in range(anio_actual, max(anio_actual - 3, 2018), -1):
                for mes in meses:
                    filtros_mes.append(f"fecha LIKE '{anio}-{mes:02d}%'")
            filtro_estacion = " OR ".join(filtros_mes)
            meses_str = ", ".join(str(m) for m in meses)

            if meses_2 and nombre_est_2:
                # Two seasons: build the second filter and instruct the LLM
                # to emit two SELECTs (one per season) so the answer can
                # actually compare them.
                filtros_mes_2 = []
                for anio in range(anio_actual, max(anio_actual - 3, 2018), -1):
                    for mes in meses_2:
                        filtros_mes_2.append(f"fecha LIKE '{anio}-{mes:02d}%'")
                filtro_estacion_2 = " OR ".join(filtros_mes_2)
                meses_2_str = ", ".join(str(m) for m in meses_2)
                filtro_fechas_section = (
                    f"FILTRO DE FECHAS ESTACIONAL — COMPARATIVA "
                    f"{nombre_est} vs {nombre_est_2}:\n"
                    f"FECHAS_DIA1 ({nombre_est}, meses {meses_str}): ({filtro_estacion})\n"
                    f"FECHAS_DIA2 ({nombre_est_2}, meses {meses_2_str}): ({filtro_estacion_2})\n"
                    f"OBLIGATORIO: genera DOS SELECTs separados por ';', uno con cada filtro. "
                    f"Etiqueta cada SELECT con un literal "
                    f"\"'{nombre_est}' AS estacion\" / \"'{nombre_est_2}' AS estacion\" "
                    f"para que ambas filas se distingan en la salida."
                )
                periodo_info_extra = (
                    f"\nCOMPARATIVA ESTACIONAL: {nombre_est} (meses {meses_str}) "
                    f"vs {nombre_est_2} (meses {meses_2_str})."
                    f"\n→ OBLIGATORIO: AND SUBSTRING(fecha, 12, 2) BETWEEN '07' AND '21' "
                    f"(solo horario diurno) en AMBOS SELECTs."
                    f"\n→ Incluir P90 y AVG(intensidad) además de la mediana en AMBOS SELECTs."
                    f"\n→ NO uses GROUP BY (cada SELECT ya filtra una sola estación)."
                )
                if not dia_explicito:
                    periodo_info_extra += (
                        f"\n→ ⚠️ NO añadas filtros DAYOFWEEK ni DAYNAME: el usuario NO "
                        f"mencionó ningún día — la comparación es de toda la semana."
                    )
            else:
                filtro_fechas_section = (
                    f"FILTRO DE FECHAS ESTACIONAL ({nombre_est}): ({filtro_estacion})\n"
                    f"El usuario pregunta por los meses de {nombre_est} (meses {meses_str}). "
                    f"Filtra SOLO esos meses. NO uses otras fechas."
                )
                periodo_info_extra = (
                    f"\nPERIODO ESPECÍFICO: {nombre_est.capitalize()} (meses {meses_str})."
                    f"\n→ OBLIGATORIO: AND SUBSTRING(fecha, 12, 2) BETWEEN '07' AND '21' (solo horario diurno)"
                    f"\n→ Incluir P90 y AVG(intensidad) además de la mediana."
                    f"\n→ Agrupa por hora o por mes según lo que sea más útil para la pregunta."
                )
                if not dia_explicito:
                    periodo_info_extra += (
                        f"\n→ ⚠️ NO añadas filtros DAYOFWEEK ni DAYNAME: el usuario NO "
                        f"mencionó ningún día."
                    )
    
    if entidades.get("_fecha_futura") and not es_consulta_historica_global:
        fecha_original = entidades.get("fecha", "")
        fecha_anio_original = fecha_original[:4] if fecha_original else ""
        if fechas_like:
            filtro_fechas_section = (
                f"⚠️ FECHA FUTURA — INSTRUCCIÓN CRÍTICA: La consulta menciona {fecha_original} "
                f"que es una fecha futura sin datos. "
                f"ESTÁ PROHIBIDO usar '{fecha_original}' ni '{fecha_anio_original}' en ningún filtro SQL. "
                f"DEBES usar EXCLUSIVAMENTE estas fechas históricas comparables:\n"
                f"FILTRO DE FECHAS OBLIGATORIO: ({fecha_filter})\n"
                f"Genera el SQL con estas fechas históricas, NO con {fecha_original}."
            )
        else:
            hoy = date.today()
            filtro_fechas_section = (
                f"⚠️ FECHA FUTURA: Usa datos de {hoy.year - 1} con el mismo día de la semana. "
                f"PROHIBIDO usar {fecha_original} en el SQL."
            )

    hora_preferida = entidades.get("hora_preferida")
    franja = entidades.get("franja_horaria") or ""
    franja_info = ""
    if franja and not hora_preferida:

        rangos = {
            "mañana": "BETWEEN '06' AND '12'",
            "tarde": "BETWEEN '14' AND '20'",
            "noche": "BETWEEN '20' AND '23'",
            "mediodía": "BETWEEN '12' AND '14'",
        }
        rango = rangos.get(franja.lower(), "")
        if rango:
            franja_info = (
                f"\nFRANJA HORARIA MENCIONADA: '{franja}'"
                f"\n→ Filtro SQL recomendado: AND SUBSTRING(fecha, 12, 2) {rango}"
            )
    elif franja and hora_preferida:

        franja_info = (
            f"\nNOTA: El usuario mencionó la franja '{franja}' pero también indicó la hora "
            f"concreta {hora_preferida}. Usa ÚNICAMENTE la hora concreta para filtrar. "
            f"NO generes un BETWEEN por franja; usa el filtro de hora_preferida solamente."
        )

    franja2 = entidades.get("franja_horaria_2") or ""
    franja2_info = ""
    if franja2:
        rangos2 = {"mañana": "BETWEEN '06' AND '12'", "tarde": "BETWEEN '14' AND '20'",
                   "noche": "BETWEEN '20' AND '23'", "mediodía": "BETWEEN '12' AND '14'"}
        rango2 = rangos2.get(franja2.lower(), "")
        if rango2:
            franja2_info = (
                f"\nSEGUNDA FRANJA (comparativa): '{franja2}'"
                f"\n→ Filtro SQL: AND SUBSTRING(fecha, 12, 2) {rango2}"
                f"\nSi es comparativa de franjas, genera DOS queries: una por franja con los mismos sensores y fechas."
            )

    hora2 = entidades.get("hora_preferida_2")
    hora2_info = ""
    if hora2:
        try:
            h2_int = int(hora2[:2])
            hora2_info = (
                f"\nHORA PREFERIDA DÍA 2: {hora2} "
                f"(úsala para filtrar el segundo día de la comparativa: "
                f"AND SUBSTRING(fecha, 12, 5) >= '{hora2[:2]}:00' AND SUBSTRING(fecha, 12, 5) < "
                f"'{str(h2_int + 2).zfill(2)}:00')"
            )
        except (ValueError, IndexError):
            pass

    rag_context_sql = ""
    docs_rag = contexto.get("documentos_rag", [])
    if docs_rag:

        rag_relevantes = [d for d in docs_rag if any(kw in d.lower() for kw in 
            ["perfil estadístico", "umbral", "hora punta", "esquema", "error frecuente",
             "patrón sql", "sql mejor", "sql estado"])][:3]
        if rag_relevantes:
            rag_context_sql = "\nCONTEXTO DEL RAG (información relevante de la base de conocimiento):\n"
            for doc in rag_relevantes:
                rag_context_sql += f"- {doc[:300]}\n"

    multi_zona_info = ""
    if contexto.get("_zonas_comparativa_info"):
        multi_zona_info = "\n⚠️ COMPARATIVA MULTI-ZONA: El usuario quiere comparar estas zonas:\n"
        for zi in contexto["_zonas_comparativa_info"]:
            multi_zona_info += f"  - {zi['nombre']} (zona_id={zi['zona_id']}): sensores {zi['sensor_ids'][:20]}\n"
        # When _es_consulta_multi_zona is also set, the ranking_zona_info
        # block below drives the SQL with the JOIN + GROUP BY sz.zona_id
        # pattern (one clean SELECT, two rows in the output, one per zone).
        # That is the proven path; the older "one SELECT per zone"
        # instruction confused the LLM into producing a single SELECT with
        # only the first zone's sensors and then writing a comparison answer
        # where the second zone had no measured data. Keep the informational
        # listing above, but defer the SQL pattern to ranking_zona_info.
        if not contexto.get("_es_consulta_multi_zona"):
            multi_zona_info += (
                "OBLIGATORIO: Genera UNA query por cada zona, usando SOLO los sensores de esa zona.\n"
                "Cada query debe agrupar por id y calcular mediana_ocupacion y p90_ocupacion.\n"
                "NO mezcles sensores de zonas distintas en la misma query.\n"
            )

    # Month-grouping override. When the user asks "in which months is
    # there more traffic" / "qué meses tienen más tráfico", the GROUPING
    # dimension must be calendar month — not zone, sensor, or hour. We
    # detected this in entity validation and now have to force it in
    # the SQL prompt because the LLM otherwise defaults to "rank zones"
    # for general no-zone queries.
    agrupar_mes_info = ""
    if entidades.get("_agrupar_por_mes"):
        agrupar_mes_info = (
            "\n⚠️ AGRUPACIÓN OBLIGATORIA POR MES:\n"
            "El usuario quiere ver datos agregados POR MES DEL AÑO (Enero=1, "
            "Febrero=2, ..., Diciembre=12). NO agrupes por zona, ni por sensor, "
            "ni por hora — agrupa por mes-del-año.\n"
            "OBLIGATORIO:\n"
            "  - SELECT debe incluir: CAST(SUBSTRING(fecha, 6, 2) AS INTEGER) AS mes\n"
            "  - GROUP BY mes\n"
            "  - ORDER BY mediana_ocupacion DESC (para 'meses con más tráfico') "
            "o ORDER BY mes ASC (para 'distribución mensual')\n"
            "  - NO uses fecha LIKE 'YYYY-MM-DD%' con fechas específicas — para "
            "ver el patrón mensual necesitas un año entero (ej: fecha LIKE '2025%' "
            "o sin filtro de año si quieres todos los años combinados).\n"
            "  - NO hagas JOIN con sensores_zona ni zonas — agrupar por mes "
            "es ortogonal a las zonas.\n"
        )

    ranking_zona_info = ""
    if contexto.get("_es_consulta_multi_zona") and contexto.get("_sensor_zona_map"):
        sensor_zona_map = contexto["_sensor_zona_map"]
        ranking_zona_info = (
            "\n⚠️ RANKING POR ZONAS DE TRÁFICO: Los sensores pertenecen a estas ZONAS de tráfico:\n"
        )
        for zona_id, sensor_ids in sensor_zona_map.items():
            ranking_zona_info += f"  zona_id='{zona_id}': sensores {sensor_ids}\n"
        ranking_zona_info += (
            "OBLIGATORIO para consultas de ranking/comparación de zonas:\n"
            "- Haz JOIN con sensores_zona Y zonas para obtener el NOMBRE de la zona:\n"
            "  JOIN sensores_zona sz ON trafico_historico.id = sz.sensor_id\n"
            "  JOIN zonas z ON sz.zona_id = z.zona_id\n"
            "- Agrupa por sz.zona_id, z.zona_nombre (NO por sensor id, NO por distrito)\n"
            "- Ejemplo: SELECT sz.zona_id, z.zona_nombre, PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ocupacion) "
            "AS mediana_ocupacion FROM trafico_historico JOIN sensores_zona sz ON trafico_historico.id = sz.sensor_id "
            "JOIN zonas z ON sz.zona_id = z.zona_id "
            "WHERE trafico_historico.id IN (...) AND error='N' ... GROUP BY sz.zona_id, z.zona_nombre ORDER BY mediana_ocupacion DESC\n"
            "- NUNCA agrupes por u.distrito — los distritos son divisiones administrativas, no zonas de tráfico.\n"
            "- NUNCA respondas con sensor IDs al usuario — siempre responde con NOMBRES de zona.\n"
        )
    user_prompt = f"""Genera SQL para DuckDB con esta información:
CONSULTA DEL USUARIO: {entidades.get('_consulta_original', 'consulta general de tráfico')}
TIPO DE CONSULTA: {entidades.get('tipo_consulta', 'general')}
SENSOR IDS RELEVANTES: {all_sensor_ids}
SENSORES DE ACCESO: {contexto['sensor_ids_acceso']}
SENSORES DE DESTINO: {contexto['sensor_ids_destino']}
FECHAS COMPARABLES (DIA1): {contexto['fechas_comparables']}
TIPO DE DÍA: {contexto['tipo_dia']}
FESTIVO: {contexto.get('festivo_info', 'No')}
HORA PREFERIDA: {entidades.get('hora_preferida', 'No especificada')}
{hora2_info}
{dia_semana_info}
{franja_info}
{franja2_info}
{dia2_info}
UMBRALES DINÁMICOS:{umbrales_info or ' No disponibles'}
{filtro_fechas_section}
{periodo_info_extra}
{multi_zona_info}
{agrupar_mes_info}
{ranking_zona_info}
{rag_context_sql}
Genera la consulta SQL más apropiada para responder al usuario.
Si el tipo de consulta es 'hora_optima' o 'ruta_optima', agrupa por hora para comparar franjas.
Si es 'estado_zona', muestra el estado actual/comparable por sensor individual.
Si es 'comparativa' con dos días distintos, genera DOS queries: la primera con FECHAS_DIA1 y la segunda con FECHAS_DIA2.
Si es 'comparativa' con dos franjas horarias, genera DOS queries: una filtrando por la primera franja y otra por la segunda.
Si es COMPARATIVA MULTI-ZONA, genera UNA query por zona con los sensores de esa zona específica.
Si el prompt dice "SIN FILTRO DE FECHAS", NO pongas ningún LIKE de fecha ni DAYOFWEEK en WHERE.
Si hay periodo_comparacion (ej: 2020-2023), agrupa por año y compara esos años específicos.
Si hay RANKING POR ZONAS, haz JOIN con sensores_zona y agrupa por sz.zona_id. NUNCA agrupes por u.distrito.
"""
  
    # Scale max_tokens to the actual size of the answer the prompt asks for.
    # Each SELECT carries the full IN-list of sensor IDs; with 400+ sensors
    # one SELECT alone is ~700-900 tokens of just IDs, and 2500 is often
    # not enough for two SELECTs (LLM drops a trailing ')' under pressure).
    n_sensors = len(all_sensor_ids)
    n_statements = 1
    if entidades.get("tipo_consulta") == "comparativa":
        if (
            contexto.get("fechas_comparables_dia2")
            or entidades.get("franja_horaria_2")
            or entidades.get("hora_preferida_2")
        ):
            n_statements = 2
    if entidades.get("_zonas_comparativa"):
        # One SELECT per zone in a multi-zone comparison.
        n_statements = max(n_statements, len(entidades.get("_zonas_comparativa", [])))
    # Each sensor id is ~2-3 tokens, plus comma+space. Add 400 tokens of
    # SELECT/WHERE/aggregations overhead per statement, and a 25% safety
    # margin for the LLM's preamble/wrapping.
    estimated = int((n_sensors * 3 + 400) * n_statements * 1.25)
    sql_max_tokens = max(2500, min(estimated, 8000))
    if sql_max_tokens != 2500:
        log.info(
            f"SQL max_tokens scaled to {sql_max_tokens} "
            f"(sensors={n_sensors}, statements={n_statements})"
        )

    respuesta = llm.completar(SYSTEM_SQL, user_prompt, temperature=0.0, max_tokens=sql_max_tokens)
    sql = _strip_markdown_fences(respuesta)

    if not re.search(r'\bSELECT\b', sql, re.IGNORECASE):
        log.warning(f"SQL doesn't contain SELECT, retrying: {sql[:80]}")
        respuesta = llm.completar(SYSTEM_SQL, user_prompt, temperature=0.2, max_tokens=sql_max_tokens)
        sql = _strip_markdown_fences(respuesta)
        if not re.search(r'\bSELECT\b', sql, re.IGNORECASE):
            log.error(f"SQL invalid after retry: {sql[:80]}")
            return None
    
    sql = _postprocesar_sql_substring_negativo(sql)              
    sql = _postprocesar_sql_columna_hora(sql)                    
    sql = _postprocesar_sql_within_group(sql)
    # Decide whether the LLM should have added a DAYOFWEEK filter at
    # all. The signals that say "user wants weekday filtering" are:
    #   - dia_semana set to a specific day name
    #   - dia_semana_2 set (multi-day comparison)
    #   - es_laborable_explicito = True ("on workdays" / "entre semana")
    # Without ANY of these, a DAYOFWEEK BETWEEN 1 AND 5 in the SQL is
    # the LLM hallucinating a weekday-only constraint. The eliminator
    # will strip it unconditionally in that case.
    _weekday_unrequested = (
        not entidades.get("dia_semana")
        and not entidades.get("dia_semana_2")
        and not entidades.get("es_laborable_explicito")
    )
    sql = _postprocesar_eliminar_dayofweek_con_fecha_like(
        sql, weekday_unrequested=_weekday_unrequested
    )
    sql = _postprocesar_sql_group_by(sql)                        
    sql = _postprocesar_sql_truncado(sql)
    # Allow multiple SELECTs whenever the query is comparative or ranking-like.
    # The original narrow rule (only with explicit dia2 / franja_2 / hora_2)
    # silently dropped comparisons of categorical kinds like:
    #   - "Bernabéu match days vs normal Saturdays" (categorical day-type)
    #   - "May 2nd vs a normal Tuesday"             (date vs day-of-week)
    #   - "Morning vs evening rush hour ranked by zone" (two time bands ranked)
    # all of which belong here. Also allow rankings — they often need a
    # paired aggregation pass. We err toward keeping; if the LLM emits a
    # genuinely-malformed second SELECT, _postprocesar_sql_truncado already
    # rescues 1-2 missing parens and discards anything worse.
    tipo = (entidades.get("tipo_consulta") or "").lower()
    is_comparative_intent = (
        tipo in ("comparativa", "ranking", "evolucion_interanual",
                 "evolucion_interanual_simple", "ranking_dias_con_metricas")
        or bool(entidades.get("es_comparativa"))
    )
    needs_multi_select = (
        is_comparative_intent
        or bool(contexto.get("fechas_comparables_dia2"))
        or bool(entidades.get("franja_horaria_2"))
        or bool(entidades.get("hora_preferida_2"))
        or bool(entidades.get("_zonas_comparativa"))
    )
    if not needs_multi_select:
        sql = _postprocesar_sql_un_solo_select(sql)              # truncate at first top-level ';'
    else:
        log.info(
            f"Multi-SELECT preserved (tipo={tipo!r}, "
            f"es_comparativa={entidades.get('es_comparativa')})"
        )
    sql = _postprocesar_sql_order_by_alias(sql)
    sql = _postprocesar_sql_percentile_alias(sql)
    sql = _postprocesar_sql_limit_negativo(sql)
    sql = _postprocesar_sql_cast_sin_tipo(sql)
    sql = _postprocesar_sql_dayofweek_inline(sql)
    # Repair date literals where the LLM occasionally drops a hyphen,
    # e.g. '2023 05-06%' → '2023-05-06%'. Without this, that LIKE clause
    # matches no rows and silently drops 1/3 of a comparativa sample.
    sql = _postprocesar_sql_fechas_rotas(sql)
    # Catch sensor-ID typos in the IN clause. The LLM occasionally emits a
    # malformed ID (e.g. '0121' instead of '7121') when transcribing a long
    # list — usually as a leading-digit drop. We accept any ID present in
    # the canonical sensor list (all_sensor_ids); anything else is removed
    # and logged. This is preferable to leaving the typo in place: an
    # invalid ID silently filters out a real sensor's data without error.
    sql = _postprocesar_sql_ids_invalidos(sql, all_sensor_ids)

    # ------------------------------------------------------------------
    # The diurna/nocturna supplementary "bandas" query gives the answer-
    # generator a day-vs-night summary. It is only useful for the
    # simplest generic "how is traffic in zone X" question, where the
    # main SELECT does not already provide a meaningful breakdown.
    #
    # Opt-IN policy: only append the bandas query when ALL of these are
    # true. Any other case (a named slot, a named hour, a best-time /
    # best-route / comparative / ranking / evolution / route question,
    # a specified period of comparison) gets a richer main query already
    # and the bandas supplement only clutters the prompt and steals
    # tokens / chart bars.
    # ------------------------------------------------------------------
    _franja      = (entidades.get("franja_horaria")   or "").strip().lower()
    _franja_2    = (entidades.get("franja_horaria_2") or "").strip().lower()
    _hora        = (entidades.get("hora_preferida")   or "").strip()
    _hora_2      = (entidades.get("hora_preferida_2") or "").strip()
    _tipo        = (entidades.get("tipo_consulta")    or "").strip().lower()
    _periodo     = (entidades.get("periodo_comparacion") or "").strip()
    _es_comp     = bool(entidades.get("es_comparativa"))
    _multi_zone  = bool(entidades.get("_zonas_comparativa"))

    _user_named_a_slot     = bool(_franja) or bool(_franja_2)
    _user_named_an_hour    = bool(_hora) or bool(_hora_2)
    _is_hour_centric_query = _tipo in ("hora_optima", "ruta_optima",
                                       "ruta_navegacion")
    _is_comparative_query  = (
        _tipo in ("comparativa", "ranking", "evolucion_interanual",
                  "evolucion_interanual_simple",
                  "ranking_dias_con_metricas")
        or _es_comp or _multi_zone or bool(_periodo)
    )
    _bandas_is_useful = (
        _tipo == "estado_zona"
        and not _user_named_a_slot
        and not _user_named_an_hour
        and not _is_comparative_query
    )

    if _bandas_is_useful:
        sql_bandas = _generar_sql_bandas_horarias(
            all_sensor_ids, entidades, contexto
        )
    else:
        log.info(
            f"Skipping bandas query "
            f"(tipo={_tipo!r}, franja_horaria={_franja!r}, "
            f"hora_preferida={_hora!r}, es_comparativa={_es_comp}) "
            f"— main SELECT already covers what bandas would add."
        )
        sql_bandas = ""

    if sql_bandas:
        sql = sql.rstrip().rstrip(';') + ';\n' + sql_bandas
    log.info(f"SQL generated:\n{sql}")
    return sql


def _postprocesar_sql_order_by_alias(sql: str) -> str:

    original = sql
    def _remove_aliases_in_order_by(match):
        order_clause = match.group(0)
        cleaned = re.sub(r'\s+AS\s+\w+', '', order_clause, flags=re.IGNORECASE)
        return cleaned
    sql = re.sub(
        r'ORDER\s+BY\s+.+?(?=\bLIMIT\b|\bOFFSET\b|\bGROUP\b|\bHAVING\b|;|\Z)',
        _remove_aliases_in_order_by,
        sql,
        flags=re.IGNORECASE | re.DOTALL
    )
    if sql != original:
        log.info("ORDER BY AS: Removed alias from ORDER BY clause")
    return sql


def _postprocesar_sql_cast_sin_tipo(sql: str) -> str:

    original = sql
    sql = re.sub(
        r'CAST\s*\(\s*(SUBSTRING\s*\(\s*(?:\w+\.)?fecha\s*,\s*1\s*,\s*10\s*\))\s*\)',
        r'CAST(\1 AS DATE)',
        sql, flags=re.IGNORECASE
    )
    sql = re.sub(
        r'CAST\s*\(\s*(SUBSTRING\s*\(\s*(?:\w+\.)?fecha\s*,\s*1\s*,\s*4\s*\))\s*\)',
        r'CAST(\1 AS INTEGER)',
        sql, flags=re.IGNORECASE
    )
    if sql != original:
        log.info("CAST SIN TIPO: Added missing AS type to CAST expressions")
    return sql

def _postprocesar_sql_dayofweek_inline(sql: str) -> str:
    queries = sql.split(';')
    fixed = []
    for q in queries:
        q_stripped = q.strip()
        if not q_stripped:
            fixed.append(q)
            continue
        tiene_fecha_like = bool(re.search(
            r"fecha\s+LIKE\s+'20\d\d-\d\d-\d\d%'", q_stripped, re.IGNORECASE
        ))
        if tiene_fecha_like:
            q_new = re.sub(
                r'\s+AND\s+DAYOFWEEK\s*\([^)]*(?:\([^)]*(?:\([^)]*\))*[^)]*\))*[^)]*\)\s*=\s*\d+',
                '', q_stripped, flags=re.IGNORECASE
            )
            q_new = re.sub(
                r"\s+AND\s+DAYNAME\s*\([^)]*(?:\([^)]*(?:\([^)]*\))*[^)]*\))*[^)]*\)\s*=\s*'[^']*'",
                '', q_new, flags=re.IGNORECASE
            )
            if q_new != q_stripped:
                log.info("DAYOFWEEK INLINE: Removed DAYOFWEEK/DAYNAME filter from SQL with fecha LIKE")
            fixed.append(q_new)
        else:
            # No specific-date LIKE, so a DAYOFWEEK filter is meaningful.
            # Normalize the common LLM mistake: the SQL prompt specifies
            # DuckDB's convention (0=Sunday, 1=Monday, ..., 6=Saturday),
            # so Monday-Friday is BETWEEN 1 AND 5. The LLM occasionally
            # emits BETWEEN 2 AND 6 (treating Monday as 2 instead of 1) —
            # that's Tuesday-Saturday and silently skews "weekday" results.
            # We rewrite the bounds when the comment-stated intent is
            # weekday-only, which we infer from `es_laborable_explicito`-
            # style queries that include both DAYOFWEEK and a daytime
            # hour filter.
            wrong_pat = re.compile(
                r'(\bDAYOFWEEK\s*\([^)]*(?:\([^)]*(?:\([^)]*\))*[^)]*\))*[^)]*\))'
                r'\s+BETWEEN\s+2\s+AND\s+6\b',
                re.IGNORECASE,
            )
            if wrong_pat.search(q_stripped):
                q_stripped = wrong_pat.sub(
                    lambda m: f"{m.group(1)} BETWEEN 1 AND 5", q_stripped
                )
                log.info(
                    "DAYOFWEEK BOUNDS: 'BETWEEN 2 AND 6' (Tue-Sat) → "
                    "'BETWEEN 1 AND 5' (Mon-Fri) — DuckDB Sunday=0 convention"
                )
            fixed.append(q_stripped)
    return '; '.join(fixed)

def _postprocesar_sql_percentile_alias(sql: str) -> str:
    original = sql
    sql = re.sub(
        r'(PERCENTILE_CONT\s*\(\s*0\.5\s*\)\s*WITHIN\s+GROUP\s*\(\s*ORDER\s+BY\s+(?:\w+\.)?ocupacion\s*\))(\s*(?:,|\bFROM\b))',
        r'\1 AS mediana_ocupacion\2',
        sql,
        flags=re.IGNORECASE
    )
    sql = re.sub(
        r'(PERCENTILE_CONT\s*\(\s*0\.9\s*\)\s*WITHIN\s+GROUP\s*\(\s*ORDER\s+BY\s+(?:\w+\.)?ocupacion\s*\))(\s*(?:,|\bFROM\b))',
        r'\1 AS p90_ocupacion\2',
        sql,
        flags=re.IGNORECASE
    )

    # ROUND(AVG(intensidad), N) — add "AS intensidad_media" if missing.
    # The LLM frequently forgets this alias and then references the column
    # in ORDER BY (e.g. `ORDER BY intensidad_media DESC`), which DuckDB
    # rejects with "Referenced column not found in FROM clause".
    sql = re.sub(
        r'(ROUND\s*\(\s*AVG\s*\(\s*(?:\w+\.)?intensidad\s*\)\s*,\s*\d+\s*\))(?!\s+AS\b)(\s*(?:,|\bFROM\b))',
        r'\1 AS intensidad_media\2',
        sql,
        flags=re.IGNORECASE
    )

    # COUNT(*) — same trick: alias as "n" if missing and used downstream.
    sql = re.sub(
        r'(\bCOUNT\s*\(\s*\*\s*\))(?!\s+AS\b)(\s*(?:,|\bFROM\b))',
        r'\1 AS n\2',
        sql,
        flags=re.IGNORECASE
    )

    if sql != original:
        log.info(
            "PERCENTILE ALIAS: Added missing aliases to "
            "PERCENTILE_CONT / ROUND(AVG()) / COUNT(*) expressions"
        )
    return sql


def _postprocesar_sql_limit_negativo(sql: str) -> str:
    """Remove `LIMIT -N` and `LIMIT 0` clauses that DuckDB rejects.

    The LLM occasionally emits ``LIMIT -1`` (meaning "no limit" in some
    SQL dialects, but not DuckDB) or ``LIMIT 0`` (which returns no
    rows). Both crash the query with "Binder Error: LIMIT/OFFSET cannot
    be negative". We simply strip the offending clause; the
    SYSTEM_SQL prompt already says "max 500 rows", and the absence of
    a LIMIT just falls back to the default cap on the application side.
    """
    original = sql
    sql = re.sub(
        r'\s*\bLIMIT\s+-\s*\d+\s*(?=;|$)',
        '',
        sql,
        flags=re.IGNORECASE,
    )
    sql = re.sub(
        r'\s*\bLIMIT\s+0\s*(?=;|$)',
        '',
        sql,
        flags=re.IGNORECASE,
    )
    if sql != original:
        log.info("LIMIT FIX: Removed invalid LIMIT -N / LIMIT 0 clause")
    return sql


def _postprocesar_sql_ids_invalidos(sql: str, all_sensor_ids: list) -> str:
    """Drop sensor IDs from `id IN (...)` clauses that aren't in the
    canonical list passed to the LLM.

    The LLM occasionally emits a malformed ID when transcribing a long
    list — typically a leading-digit drop ('0121' instead of '7121') or a
    digit shuffle. The bad ID is harmless syntactically (DuckDB accepts
    any integer in IN), but it silently filters real measurements out and
    introduces phantom IDs that match nothing. This function:

      1. parses every top-level `id IN (...)` clause,
      2. keeps only IDs present in `all_sensor_ids`,
      3. logs the rejected IDs and the closest valid ID by edit distance
         (helpful for debugging, doesn't substitute),
      4. rewrites the IN list in place.

    For multi-zone comparisons the LLM may legitimately use a per-zone
    SUBSET of `all_sensor_ids` in each SELECT; that's fine, since every
    valid subset is also a subset of the canonical list. We never expand
    the IN clause, only filter it.
    """
    if not all_sensor_ids:
        return sql
    valid = set(int(i) for i in all_sensor_ids)

    # Match `id IN (...)` (and `t.id IN (...)`, `u.id IN (...)`). The
    # regex non-greedily captures everything up to the first ')'.
    pat = re.compile(
        r'(\b(?:\w+\.)?id\s+IN\s*\()([^)]*)(\))',
        re.IGNORECASE,
    )
    rejected_total = []

    # If the IN clause contains anything that obviously isn't a comma-
    # separated integer list — newlines, SQL keywords, quoted strings,
    # whitespace mixed with letters — abort the cleaning entirely. The
    # alternative (silently dropping mangled tokens) deletes legitimate
    # SQL syntax. This bit us in production: an LLM-generated SQL was
    # truncated mid-IN, the parens-rescue post-processor patched the
    # syntax by appending a ')' AFTER a `\nGROUP BY anio, mes` text,
    # and this validator then dropped "673\nGROUP BY anio" and "mes"
    # as "invalid sensor IDs", deleting the GROUP BY clause along with
    # them and producing a Binder Error at execution time.
    _SUSPICIOUS_TOKENS = re.compile(
        r"(?:\b(?:GROUP|ORDER|HAVING|LIMIT|UNION|SELECT|FROM|WHERE|AND|OR|"
        r"BY|ASC|DESC|JOIN|ON|AS|NULL|TRUE|FALSE)\b|[\n\r;'\"])",
        re.IGNORECASE,
    )

    def _fix(m):
        prefix, inner, suffix = m.group(1), m.group(2), m.group(3)
        # Refuse to touch a clearly-malformed IN clause. Better to leave
        # bad SQL bad than to silently delete more of it.
        if _SUSPICIOUS_TOKENS.search(inner):
            log.warning(
                "IDS INVALIDOS: skipping malformed IN clause "
                "(contains SQL keywords/newlines/quotes — likely a "
                "truncation-rescue artifact, leaving unmodified)"
            )
            return m.group(0)
        # Tokenize the IN list. Accept integers only — anything else is
        # rejected (the IN list shouldn't contain anything else).
        kept = []
        rejected_local = []
        for tok in inner.split(','):
            t = tok.strip()
            if not t:
                continue
            try:
                v = int(t)
            except ValueError:
                rejected_local.append(t)
                continue
            if v in valid:
                kept.append(v)
            else:
                rejected_local.append(t)
        if rejected_local:
            rejected_total.extend(rejected_local)
        # If everything got rejected (shouldn't happen — would mean the
        # LLM ignored the sensor list entirely), fall back to the full
        # canonical list rather than emit a syntax-error empty IN ().
        if not kept:
            kept = sorted(valid)
        return prefix + ", ".join(str(k) for k in kept) + suffix

    new_sql = pat.sub(_fix, sql)
    if rejected_total:
        # Log up to 10 of the bad IDs; more would just spam.
        sample = rejected_total[:10]
        suffix = "" if len(rejected_total) <= 10 else f" (+{len(rejected_total)-10} more)"
        log.info(
            f"IDS INVALIDOS: Dropped {len(rejected_total)} sensor ID(s) "
            f"not in canonical list: {sample}{suffix}"
        )
    return new_sql


def _postprocesar_sql_fechas_rotas(sql: str) -> str:
    """Repair date literals where the LLM dropped a hyphen.

    Catches the exact failure mode logged in the Bernabéu comparison:
        fecha LIKE '2023 05-06%'   →   fecha LIKE '2023-05-06%'
        fecha LIKE '2024 5-1%'     →   fecha LIKE '2024-05-01%'

    Only matches inside single-quoted string literals that are clearly
    date-like (4-digit year then space then month-day with at least one
    hyphen), so it can't mangle non-date strings.
    """
    original = sql
    pat = re.compile(
        r"'(\d{4})\s+(\d{1,2})-(\d{1,2})(%?)'",
    )
    def _fix(m):
        y, mo, d, pct = m.group(1), m.group(2), m.group(3), m.group(4)
        return f"'{y}-{int(mo):02d}-{int(d):02d}{pct}'"
    sql = pat.sub(_fix, sql)
    # Also catch the mirror case: '2023-05 06%' (space between MM and DD)
    pat2 = re.compile(r"'(\d{4})-(\d{1,2})\s+(\d{1,2})(%?)'")
    sql = pat2.sub(_fix, sql)
    if sql != original:
        log.info("FECHAS ROTAS: Repaired malformed date literal(s) (missing hyphen)")
    return sql


def _generar_sql_bandas_horarias(all_sensor_ids: list, entidades: dict, contexto: dict) -> str:

    if not all_sensor_ids:
        return ""
    ids_str = ', '.join(str(i) for i in all_sensor_ids)

    anio = entidades.get("_anio_consulta")
    mes = entidades.get("_mes_consulta")
    fechas_comp = contexto.get("fechas_comparables", [])
    # If the user asked for a multi-year period (periodo_comparacion="2020-2023")
    # the bands query MUST cover the same period — otherwise it ends up
    # answering a different time window than the primary SELECT and the
    # answer-generator gets contradictory inputs.
    periodo = entidades.get("periodo_comparacion") or ""
    m_periodo = re.match(r"^\s*(\d{4})\s*-\s*(\d{4})\s*$", periodo)

    if m_periodo:
        anio_ini, anio_fin = int(m_periodo.group(1)), int(m_periodo.group(2))
        if anio_ini > anio_fin:
            anio_ini, anio_fin = anio_fin, anio_ini
        date_filter = (
            f"AND CAST(SUBSTRING(fecha, 1, 4) AS INTEGER) "
            f"BETWEEN {anio_ini} AND {anio_fin}"
        )
    elif anio and mes:
        date_filter = f"AND fecha LIKE '{anio}-{mes:02d}%'"
    elif anio:
        date_filter = f"AND fecha LIKE '{anio}%'"
    elif fechas_comp:
        likes = " OR ".join(f"fecha LIKE '{f}%'" for f in fechas_comp[:5])
        date_filter = f"AND ({likes})"
    else:
        date_filter = f"AND fecha LIKE '{date.today().year - 1}%'"

    return (
        f"SELECT\n"
        f"  CASE WHEN CAST(SUBSTRING(fecha, 12, 2) AS INTEGER) BETWEEN 7 AND 22\n"
        f"       THEN 'diurna_07_23' ELSE 'nocturna_23_07' END AS franja_horaria,\n"
        f"  PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ocupacion) AS mediana_ocupacion,\n"
        f"  PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY ocupacion) AS p90_ocupacion,\n"
        f"  ROUND(AVG(intensidad), 0) AS intensidad_media,\n"
        f"  ROUND(AVG(CASE WHEN vmed > 0 THEN vmed END), 0) AS media_vmed,\n"
        f"  ROUND(AVG(CASE WHEN carga > 0 THEN carga END), 0) AS media_carga,\n"
        f"  COUNT(*) AS mediciones\n"
        f"FROM trafico_historico\n"
        f"WHERE id IN ({ids_str})\n"
        f"AND error = 'N'\n"
        f"AND (ocupacion > 0 OR intensidad > 0)\n"
        f"{date_filter}\n"
        f"GROUP BY franja_horaria"
    )


# =====================================================================
#  PASO 4: EXECUTION AND ANSWER
# =====================================================================
SYSTEM_RESPUESTA_BASICO = """You are a Madrid traffic assistant. Respond in clear, natural English.

BASIC MODE — Brief, easy-to-understand response.

RULES:
1. Respond in 2-4 short sentences with the general traffic status.
2. Use everyday language: "light traffic", "fairly heavy", "very congested".
3. DO NOT mention sensor IDs, P90, percentiles or technical jargon.
4. Give clear conclusions: "Traffic was moderate, with 15% occupancy".
5. If there's rush hour data, mention the time slot in natural language.
6. FACTOR-DRIVEN INTEGRATION (conditional): If — and only if — the user's question literally mentions or asks about a factor (rain, fog, snow, strike, telework, ZBE, Madrid Central, heat wave, public transport, tunnel closures, road works, accidents, COVID, holidays, school calendar, Black Friday, San Isidro, etc.) AND that factor appears in the RAG, you MUST integrate the RAG's exact figures for that factor. City-wide factors apply to EVERY zone — never say "this factor is not mentioned for zone X" if it appears in the RAG. If the user did NOT name the factor, do not bring it up.
7. If the user asks about a specific factor (e.g. "how does rain affect Bernabéu"), your FIRST sentence must answer about that factor using the RAG's exact figures. Do not pivot to a different factor.
8. NEVER say "no data" or "no sensors" if numerical data is provided.
9. NEVER write empty sections like "Recommended route: Not provided...".
10. M-30 and C-30 are the SAME road.
11. DATA COHERENCE: If median occupancy is ≤5%, say "light" or "very light". If 5-15%, say "moderate". If 15-30%, say "heavy". If >30%, say "very congested". NEVER say "fairly heavy" if occupancy is 2%.
12. COMPARATIVES: If the question compares two things, you MUST answer about BOTH and conclude which is better/worse.
13. INTERNAL ROUTES: If the user is going from one point to another WITHIN Madrid, recommend a time and mention destination traffic.
14. FACTOR DOCUMENTS ARE OPT-IN. Only mention a contextual factor (COVID, telework, rain, snow, fog, ZBE, Madrid Central, strikes, holidays, school calendar, Black Friday, San Isidro, road works, etc.) if the user's question literally names it or asks about it. If the user only asks about the typical state of a zone on a day or time slot, answer with the historical numbers and IGNORE every factor document, even if it appears in the RAG section below. Never open a sentence with phrases like "this is consistent with the post-COVID trend" or "telework patterns mean…" when the user has not mentioned COVID or telework.

FORMAT: Natural paragraph, concise (maximum 5 sentences). No tables, no sensor IDs.
Today's date is: {fecha_hoy}.
"""

SYSTEM_RESPUESTA_AVANZADO = """You are a Madrid traffic assistant. Respond in clear, natural English.

ADVANCED MODE — Complete response with technical detail.

RULES:
1. USE THE DATA: ANALYZE it with numerical conclusions. NEVER say "no data" or "no sensors".
2. DISTRIBUTION BY SENSOR: Report how many at each level and the worst.
   If it includes "PRE-CALCULATED DISTRIBUTION", use those exact numbers.
3. DYNAMIC THRESHOLDS: Use those from the prompt. If none: URB light<12%, M30 light<18%.
4. MEDIAN vs P90: ALWAYS report both.
5. HISTORICAL DATA: There is NO real-time data. Clarify if they ask about "now".
6. RAG: Use ONLY what's present. NEVER write empty sections.
   • If the RAG "FACTORS AFFECTING TRAFFIC" section contains rain/fog/snow/strike/ZBE/tunnel/heat-wave data, you MUST integrate its EXACT figures. City-wide factors apply to EVERY zone in Madrid.
   • NEVER write "X is not specifically mentioned for zone Y" if X appears in the RAG — say instead that X applies city-wide and quote the figures.
   • If the user asks "how does X affect zone Y", answer about X FIRST with its exact numbers, then connect to Y. Do NOT pivot to a different factor.
7. METRICS BY SENSOR TYPE:
   - M-30/C-30 (tipo_elem M30): Also report AVERAGE SPEED (vmed in km/h).
     Load is always 0 on M-30, DO NOT mention it.
   - Urban sensors (tipo_elem URB): Also report LOAD (weighted vehicles).
     Speed is always 0 on urban sensors, DO NOT mention it.
   If the prompt includes "ADDITIONAL METRICS", use those exact data.
8. DATA COHERENCE — ABSOLUTE PROHIBITIONS:
   - If the SQL data has results → sensors EXIST. NEVER say "no sensors".
   - If the median is ≤5% → it's "light", NEVER say "heavy".
   - If the median is 2% → it's "very light", NEVER say "fairly heavy".
   - Before classifying, LOOK at the number. Your classification MUST match the data.

FORMAT: Sensor distribution, time slots with median and P90, additional metrics by type. M-30=C-30.
Today's date is: {fecha_hoy}.
"""

SYSTEM_RESPUESTA = SYSTEM_RESPUESTA_BASICO  

# =====================================================================
#  PASO 4b: GENERATION OF THE GRAPHIC CONFIGURATION WITH LLM
# =====================================================================
SYSTEM_CHART = """You are a chart configuration generator. Given a traffic query and the resulting SQL data, decide what chart to show.

Respond ONLY with JSON, no additional text:
{
  "chart_type": "bar|line|doughnut",
  "title": "Short chart title in English",
  "x_key": "X_axis_column_name",
  "y_key": "Y_axis_column_name",
  "x_suffix": "optional suffix for X labels (e.g.: 'h' for hours)",
  "y_suffix": "optional suffix for Y labels (e.g.: '%')"
}

RULES for choosing chart type:
- "line" → temporal evolution: by hours, months, years, trends
- "bar" → comparison between categories: sensors, zones, days of the week, time slots
- "doughnut" → distribution/proportion: only if there are 2-6 categories and values represent parts of a whole

RULES for choosing axes:
- y_key MUST ALWAYS be a numerical column from the data (mediana_ocupacion, p90_ocupacion, intensidad_media, mediciones, etc.)
- x_key should be the column that groups the data (hora, id, dia_semana, anio, mes, franja_horaria, etc.)
- If y_key is occupancy → y_suffix="%"
- If x_key is hour → x_suffix="h"
- Prefer mediana_ocupacion as y_key unless the question is about intensity or speed

IMPORTANT: x_key and y_key MUST be column names that EXIST in the provided data. Do not invent columns.
"""


def generar_chart_config(llm: LLMClient, consulta: str, entidades: dict, datos: list) -> dict | None:
    if not datos or len(datos) < 2:
        return None

    columnas = [k for k in datos[0].keys() if not k.startswith("_")]
    muestra = [{k: v for k, v in d.items() if not k.startswith("_")} for d in datos[:5]]

    user_prompt = (
        f"CONSULTA: {consulta}\n"
        f"TIPO: {entidades.get('tipo_consulta', 'general')}\n"
        f"COLUMNAS: {columnas}\n"
        f"MUESTRA (primeras {len(muestra)} filas): {json.dumps(muestra, ensure_ascii=False, default=str)}\n"
        f"TOTAL FILAS: {len(datos)}"
    )

    try:
        respuesta = llm.completar(SYSTEM_CHART, user_prompt, temperature=0.0, max_tokens=200)
        config = json.loads(_strip_markdown_fences(respuesta))

        if config.get("x_key") not in columnas or config.get("y_key") not in columnas:
            log.warning(f"Invalid Chart config — columns {config.get('x_key')}, {config.get('y_key')} not in {columnas}")
            return None

        log.info(f"Chart config generated: {config.get('chart_type')} — {config.get('title')}")
        return config
    except Exception as e:
        log.warning(f"Error generating chart config: {e}")
        return None

def generar_respuesta(llm: LLMClient, consulta: str, entidades: dict,
                      contexto: dict, resultados_sql: list, sql_usado: str,
                      modo: str = "basico") -> str:
    if modo == "avanzado":
        system_respuesta = SYSTEM_RESPUESTA_AVANZADO.replace("{fecha_hoy}", date.today().isoformat())
    else:
        system_respuesta = SYSTEM_RESPUESTA_BASICO.replace("{fecha_hoy}", date.today().isoformat())
    
    n_datos = len(resultados_sql) if resultados_sql else 0
    if resultados_sql:
        datos_str = json.dumps(resultados_sql[:200], ensure_ascii=False, default=str)
    else:
        datos_str = "No se obtuvieron datos."
    info_zona = ""

    # When a comparativa actually returned >1 SELECT result sets (rows
    # carry _query_index 0,1,...) we need the answer-generator to see
    # them as DISTINCT branches, not as one undifferentiated stream.
    # Without this, the LLM commonly: (a) only reports the first branch,
    # (b) hallucinates "no comparison data was provided" when both are
    # actually present. We label each branch with the comparison axis
    # the system inferred (day1/day2, season1/season2, band1/band2,
    # category labels emitted by the LLM as `'<label>' AS <col>`, etc.)
    # and prepend a CRITICAL comparison block.
    _query_indices = sorted(
        {d.get("_query_index") for d in (resultados_sql or [])
         if isinstance(d.get("_query_index"), int)}
    )
    is_multi_branch = (
        len(_query_indices) >= 2
        and (
            entidades.get("tipo_consulta") == "comparativa"
            or entidades.get("es_comparativa")
            or bool(entidades.get("_zonas_comparativa"))
            or bool(entidades.get("franja_horaria_2"))
            or bool(entidades.get("hora_preferida_2"))
            or bool(contexto.get("fechas_comparables_dia2"))
        )
    )
    comparison_block = ""
    if is_multi_branch:
        # Build a per-branch label. Prefer a literal column written by the
        # LLM (e.g. `'Match Saturdays' AS tipo_dia`) — if every row in the
        # branch shares the same `tipo_dia` / `tipo_periodo` / `estacion` /
        # `franja_horaria` / `dia_semana` value, use that. Otherwise fall
        # back to a generic "Branch N" label.
        LABEL_KEYS = ("tipo_dia", "tipo_periodo", "estacion", "season",
                      "franja_horaria", "dia_semana", "etiqueta")
        branches = []
        for qi in _query_indices:
            rows = [d for d in resultados_sql if d.get("_query_index") == qi]
            if not rows:
                continue
            label = None
            for k in LABEL_KEYS:
                vals = {r.get(k) for r in rows if r.get(k) is not None}
                if len(vals) == 1:
                    label = f"{k}={next(iter(vals))!r}"
                    break
            if not label:
                label = f"branch_{qi}"
            branches.append((qi, label, rows))

        if len(branches) >= 2:
            preview_lines = []
            for qi, label, rows in branches:
                # Show a compact preview: 2 rows max per branch, JSON-style
                preview_lines.append(
                    f"  Branch {qi} [{label}] — {len(rows)} row(s); "
                    f"sample: {json.dumps(rows[:2], ensure_ascii=False, default=str)[:400]}"
                )
            comparison_block = (
                "\n\n=== COMPARATIVE RESULT SETS (one per branch) ===\n"
                + "\n".join(preview_lines)
                + "\n=== END COMPARATIVE RESULT SETS ===\n"
                + "⚠️ COMPARISON RULES (very important):\n"
                + "  • You received TWO OR MORE branches above. Your answer MUST "
                  "explicitly compare them.\n"
                + "  • DO NOT say 'no comparison data was provided' — both "
                  "branches are present in the data above.\n"
                + "  • Cite each branch's metrics side-by-side in the answer "
                  "(e.g. a small table or paired sentences).\n"
                + "  • If the user asked for a ranking, rank the branches by "
                  "the relevant metric.\n"
            )

    # ──────────────────────────────────────────────────────────────────
    # Pre-computed date facts (defensive against LLM weekday hallucination)
    # ──────────────────────────────────────────────────────────────────
    # The LLM occasionally states the wrong day of the week when narrating
    # a response (observed: claiming "2021-06-22 was a Wednesday" when it
    # was a Tuesday). To prevent this, we resolve the weekday in Python
    # using the standard library and inject it as a verified fact, with
    # an explicit instruction not to override it. We only do this when the
    # user's query actually references a specific calendar date — for
    # comparatives or open-ended queries we stay silent to avoid clutter.
    fecha_str = entidades.get("fecha")
    if fecha_str and isinstance(fecha_str, str) and len(fecha_str) == 10:
        try:
            year, month, day = (int(p) for p in fecha_str.split("-"))
            d = date(year, month, day)
            weekday_en = d.strftime("%A")           # e.g. "Tuesday"
            DIAS_ES = {
                "Monday": "lunes", "Tuesday": "martes", "Wednesday": "miércoles",
                "Thursday": "jueves", "Friday": "viernes",
                "Saturday": "sábado", "Sunday": "domingo",
            }
            weekday_es = DIAS_ES.get(weekday_en, weekday_en.lower())
            is_weekend = d.weekday() >= 5
            info_zona += (
                f"\n\nVERIFIED CALENDAR FACTS (PRE-COMPUTED — DO NOT OVERRIDE):"
                f"\n  Date: {fecha_str}"
                f"\n  Day of week: {weekday_en} ({weekday_es})"
                f"\n  Is weekend: {'YES' if is_weekend else 'NO'}"
                f"\n  ⚠️ When mentioning the day of the week in your answer, "
                f"USE EXACTLY '{weekday_en}'. Do NOT compute the weekday yourself."
            )
        except (ValueError, TypeError):
            # Invalid date format — fall through silently, the rest of the
            # response still works without weekday context.
            pass

    if contexto.get("zona_acceso"):
        info_zona += f"\nAccess: {contexto['zona_acceso']['nombre']} — {contexto['zona_acceso'].get('descripcion', '')}"
    if contexto.get("zona_destino"):
        info_zona += f"\nDestination: {contexto['zona_destino']['nombre']} — {contexto['zona_destino'].get('descripcion', '')}"
    
    umbrales_str = ""
    for tipo, vals in {
        **contexto.get("umbrales_acceso", {}),
        **contexto.get("umbrales_destino", {})
    }.items():
        umbrales_str += (
            f"\n  {tipo}: LIGHT (< {vals['p25']:.0f}%), MODERATE ({vals['p25']:.0f}-{vals['p50']:.0f}%), "
            f"HEAVY ({vals['p50']:.0f}-{vals['p75']:.0f}%), CONGESTED ({vals['p75']:.0f}-{vals['p90']:.0f}%), "
            f"SEVERELY CONGESTED (> {vals['p90']:.0f}%)"
        )
        med_punta = vals.get('med_punta')
        med_valle = vals.get('med_valle')
        p90_punta = vals.get('p90_punta')
        intens_punta = vals.get('intens_punta')
        if med_punta is not None and med_valle is not None:
            umbrales_str += (
                f"\n    → Real rush hour (8-9:30 and 18-20:30 workdays): "
                f"median {med_punta:.0f}%, P90 peaks {p90_punta:.0f}%"
            )
            if intens_punta:
                umbrales_str += f", ~{intens_punta:.0f} vehicles/hour"
            umbrales_str += (
                f"\n    → Off-peak (10-17h): median {med_valle:.0f}%"
                f"\n    → NOTE: If the full-day median seems low (5-15%), this is NORMAL. "
                f"Real congestion shows in rush hour ({med_punta:.0f}%) and P90 ({p90_punta:.0f}%)."
            )
    if umbrales_str:
        info_zona += f"\nDYNAMIC THRESHOLDS (based on rush hour + absolute floors):{umbrales_str}"
        info_zona += (
            "\n⚠️ USE THESE THRESHOLDS to classify occupancy. "
            "Do NOT say 'light traffic' based only on the daily median — "
            "ALWAYS cross-reference with P90 and rush hour data."
        )
    
    landmark_nota = ""
    if contexto.get("_landmark_encontrado"):
        if contexto.get("_destino_via_rag_only"):
            landmark_nota = (
                f"\n⚠️ UNVERIFIED LOCATION: The user asked about '{contexto['_landmark_encontrado']}'. "
                f"This location was NOT found in our street/zone database. "
                f"The data below is from the NEAREST sensor found via semantic search, "
                f"which may NOT accurately represent the requested location.\n\n"
                f"CRITICAL INSTRUCTIONS:\n"
                f"1. Tell the user that the EXACT location '{contexto['_landmark_encontrado']}' was NOT found in the database.\n"
                f"2. Do NOT claim the location exists or is 'located in' any specific area.\n"
                f"3. You MAY offer the nearest available data as reference, but clearly state it's from a nearby sensor, not the requested location.\n"
                f"4. Suggest the user try a known zone name (Retiro, Gran Vía, Sol, M-30, etc.)."
            )
        else:
            landmark_nota = (
                f"\n⚠️ LANDMARK LOCATED: The user asked about '{contexto['_landmark_encontrado']}'. "
                f"The closest traffic sensor to this location has been found.\n"
                f"RAG information about the sensor:\n{contexto.get('_landmark_doc', '')}\n\n"
                f"INSTRUCTIONS FOR YOUR RESPONSE:\n"
                f"1. Confirm where '{contexto['_landmark_encontrado']}' is located using the RAG information "
                f"(zone, nearby streets, district).\n"
                f"2. The traffic data you receive is from the NEAREST sensor to this location — use it.\n"
                f"3. Indicate the traffic level at this specific location with the sensor data.\n"
                f"4. Do NOT say 'no data was found' — the nearby sensor data IS relevant.\n"
                f"5. Do NOT confuse 'the entire zone' with 'the sensor near the landmark': your data is from the specific sensor."
            )
    
    franja = entidades.get("franja_horaria") or ""
    
    ruta_interna_nota = ""
    if entidades.get("_ruta_interna_origen"):
        origen_ri = entidades["_ruta_interna_origen"]
        destino_ri = entidades.get("destino_zona", "")
        ruta_interna_nota = (
            f"\n⚠️ INTERNAL ROUTE: The user wants to go from '{origen_ri}' to '{destino_ri}' WITHIN Madrid. "
            f"The traffic data is for the destination zone ({destino_ri}). "
            f"Recommend the best time for this trip and mention BOTH points (origin and destination). "
            f"Do NOT mention access routes from other cities or entry highways."
        )
    
    franja_nota = ""
    if franja:
        rangos_texto = {"mañana": "06:00-12:00", "tarde": "14:00-20:00",
                        "noche": "20:00-23:00", "mediodía": "12:00-14:00"}
        rango_texto = rangos_texto.get(franja.lower(), franja)
        franja_nota = (
            f"\n⚠️ The user asked about the '{franja}' time slot ({rango_texto}). "
            f"Focus your response on those hours."
        )
    multi_zona_nota = ""
    if contexto.get("_zonas_comparativa_info"):
        zonas_info = contexto["_zonas_comparativa_info"]
        nombres = [zi["nombre"] for zi in zonas_info]
        multi_zona_nota = (
            f"\n⚠️ MULTI-ZONE COMPARISON: The user wants to compare {len(nombres)} zones: "
            f"{', '.join(nombres)}. "
            f"\nThe SQL data contains results separated by zone (each query corresponds to a zone). "
            f"You MUST compare ALL mentioned zones and give a verdict on which has more/less traffic. "
            f"The _query_index in the data correspond to: "
        )
        for i, zi in enumerate(zonas_info):
            multi_zona_nota += f"\n  query_index={i} → {zi['nombre']} (sensors: {zi['sensor_ids'][:5]}...)"
        multi_zona_nota += (
            f"\nExpected response: compare the median occupancy and P90 of each zone, "
            f"indicate which has more traffic and why."
        )
    datos_aviso = ""
    if n_datos > 0:
        datos_aviso = (
            f"🚨 MANDATORY INSTRUCTION: You have {n_datos} rows of real traffic data. "
            f"You MUST analyze them and present concrete numerical conclusions. "
            f"It is FORBIDDEN to say 'no data', 'I don't have data', 'insufficient data' "
            f"or any variation. The data EXISTS and is below.\n"
        )
    fecha_futura_nota = ""
    if entidades.get("_fecha_futura"):
        fecha_futura_nota = (
            f"\n⚠️ NOTE: The requested date ({entidades.get('fecha')}) is in the future. "
            f"The data is historical from previous years with the same day of the week. "
            f"Let the user know but provide the historical information.\n"
        )

    # Real-time disclaimer. The user said "right now" / "ahora mismo" /
    # "currently" / similar — but this system has only historical data.
    # The synthesizer must explicitly say so rather than presenting
    # historical averages as live readings (which would mislead the
    # user and chip away at trust). The chart title may still come out
    # misleading because chart-config is a separate LLM call, but the
    # prose answer carries the load: that's what the user reads first.
    realtime_nota = ""
    if entidades.get("_query_realtime"):
        realtime_nota = (
            "\n⚠️ REAL-TIME CAVEAT: The user asked about CURRENT / RIGHT-NOW traffic, "
            "but this system has ONLY historical data — there are no live sensor readings. "
            "MUST DO:\n"
            "  - OPEN your response with one sentence making this clear, "
            "for example: 'I don't have real-time data — what follows is the typical "
            "pattern based on the past three years of historical readings for the "
            "same day of the week / time of year.'\n"
            "  - DO NOT use phrases like 'is currently', 'right now traffic shows', "
            "'at this moment', or any other framing that implies live data.\n"
            "  - DO use phrases like 'typically', 'on average', 'historically', "
            "'based on prior data'.\n"
            "  - You can still answer the substance of the question with the "
            "historical pattern — just frame it as a typical-pattern answer, "
            "not a live-state answer.\n"
        )

    # ------------------------------------------------------------------
    # OPT-IN FILTER FOR FACTOR / EVENT DOCUMENTS
    # If the user's question does NOT mention a contextual factor or a
    # named event, strip every COVID / telework / weather / ZBE / strike
    # / holiday / event document from the RAG before it is formatted
    # into the prompt. This stops the LLM from quoting documents the
    # user never asked about (e.g. opening an M-30 answer with
    # "this is consistent with post-COVID telework patterns").
    # ------------------------------------------------------------------
    FACTOR_KEYWORDS_USUARIO = [
        # COVID / telework
        "covid", "pandemia", "pandemic",
        "teletrabajo", "telework", "remote work", "work from home", "wfh",
        # weather
        "lluvia", "lloviendo", "llueve", "rain", "rainy", "storm", "tormenta",
        "niebla", "fog", "foggy",
        "nieve", "nevada", "snow", "filomena", "frost", "helada", "heladas",
        "viento", "wind", "windy",
        "ola de calor", "olas de calor", "heat wave", "heatwave", "heat-wave",
        # strikes / public transport disruptions
        "huelga", "huelgas", "strike", "strikes",
        # ZBE / pollution
        "zbe", "madrid central", "madrid 360",
        "bajas emisiones", "low emission", "low-emission",
        "contaminación", "contaminacion", "pollution",
        "anticontaminación", "anticontaminacion", "protocolo",
        # roadworks / closures
        "obras", "roadworks", "road works",
        "túnel", "tunel", "tunnel", "túneles", "tuneles",
        # accidents
        "accidente", "accidentes", "accident", "accidents", "crash",
        # holidays / calendar
        "navidad", "christmas", "nochevieja", "new year",
        "reyes", "cabalgata", "reyes magos",
        "san isidro", "black friday", "rebajas",
        "semana santa", "easter", "jueves santo", "viernes santo",
        "puente", "puentes", "long weekend", "bank holiday",
        "holiday", "holidays", "festivo", "festivos",
        # demonstrations / events
        "manifestación", "manifestacion", "manifestation", "protest",
        "maratón", "maraton", "marathon",
        "orgullo", "pride",
        "ifema", "concierto", "conciertos", "concert", "concerts",
        "partido", "partidos", "match", "real madrid", "bernabéu", "bernabeu",
        # school / commerce / seasonal
        "calendario escolar", "school calendar",
        "operación salida", "operacion salida", "exodus", "éxodo", "exodo",
        "transporte público", "transporte publico", "public transport",
        "metro", "autobús", "autobus", "bus",
        "cercanías", "cercanias",
        "mercadillo", "mercadillos", "rastro",
    ]
    _q_lower = (consulta or "").lower()
    _question_has_factor = any(kw in _q_lower for kw in FACTOR_KEYWORDS_USUARIO)

    if not _question_has_factor:
        # Same vocabulary the documents use inside their own text.
        FACTOR_DOC_MARKERS = [
            "covid", "pandemia", "pandemic", "post-covid", "post pandemia",
            "teletrabajo", "telework", "remote work",
            "lluvia", "tormenta", "rain", "storm",
            "niebla", "fog",
            "nieve", "nevada", "snow", "filomena",
            "ola de calor", "heat wave",
            "huelga", "strike",
            "zbe", "madrid central", "madrid 360",
            "bajas emisiones", "low emission",
            "contaminación", "contaminacion", "anti-pollution",
            "obras", "roadworks", "túnel", "tunel", "tunnel",
            "accidente", "accident",
            "navidad", "christmas",
            "reyes", "cabalgata",
            "san isidro", "black friday", "rebajas",
            "semana santa", "jueves santo", "viernes santo",
            "puente", "long weekend",
            "manifestación", "manifestacion",
            "maratón", "maraton", "marathon",
            "orgullo", "pride",
            "ifema",
            "partido", "real madrid", "bernabéu", "bernabeu", "champions",
            "calendario escolar",
            "operación salida", "operacion salida",
        ]
        _docs_before = contexto.get("documentos_rag", []) or []
        _docs_after = []
        _dropped = 0
        for d in _docs_before:
            d_lower = (d or "").lower()
            if any(marker in d_lower for marker in FACTOR_DOC_MARKERS):
                _dropped += 1
                continue
            _docs_after.append(d)
        contexto["documentos_rag"] = _docs_after
        if _dropped:
            log.info(
                f"Opt-in filter: dropped {_dropped} factor document(s) "
                f"because the user's question did not mention any factor."
            )

    rag_context_respuesta = ""
    docs_rag = contexto.get("documentos_rag", [])
    if docs_rag:
        rutas_docs = [d for d in docs_rag if "ruta" in d.lower()[:50] or "acceso" in d.lower()[:50]]
        perfiles_docs = [d for d in docs_rag if "perfil" in d.lower()[:50] or "umbral" in d.lower()[:50]]

        contexto_keywords = [
            # ctx_lluvia
            "lluvia", "tormenta", "tormentas",
            # ctx_niebla_viento
            "niebla", "viento",
            # ctx_nieve_ola_calor
            "nieve", "nevada", "filomena", "helada", "heladas",
            "ola de calor", "olas de calor", "ola calor",
            # ctx_covid
            "covid", "pandemia",
            # ctx_teletrabajo
            "teletrabajo", "post-covid",
            # ctx_madrid_central (ZBE / Madrid 360 / pollution protocol)
            "madrid central", "madrid 360", "zbe", "bajas emisiones", "emisiones",
            "etiqueta", "dgt", "anticontaminación", "anticontaminacion",
            "contaminación", "contaminacion", "protocolo",
            # ctx_m30_c30
            "m-30 y c-30", "calle 30", "soterramiento",
            # ctx_obras_cortes
            "obras", "cortes", "túnel", "tunel", "túneles", "tuneles",
            "mantenimiento", "peatonalización", "peatonalizacion", "limpieza", "revisión",
            # ctx_semana_santa_detalle
            "semana santa", "jueves santo", "viernes santo", "procesion", "procesiones",
            "domingo de resurrección",
            # ctx_puentes_festivos
            "puente", "puentes", "constitución", "constitucion", "almudena",
            # ctx_san_isidro
            "san isidro", "pradera", "las ventas",
            # ctx_manifestaciones_eventos
            "manifestacion", "manifestación", "manifestaciones",
            "maratón", "maraton", "orgullo", "ifema", "concierto", "conciertos",
            # ctx_calendario_escolar
            "calendario escolar", "exámenes", "examenes", "colegio",
            "inicio curso", "fin de curso", "vacaciones escolares",
            # ctx_transporte_publico
            "transporte público", "transporte publico", "transporte",
            "huelga", "metro", "autobuses", "autobús", "autobus",
            "cercanías", "cercanias",
            # ctx_dias_especiales_comercio
            "black friday", "rebajas", "domingos comerciales",
            "víspera de reyes", "vispera de reyes",
            # ctx_nochevieja_ano_nuevo
            "nochevieja", "año nuevo", "ano nuevo", "campanadas",
            # ctx_reyes_magos
            "reyes", "cabalgata", "día de reyes", "dia de reyes",
            # ctx_finde_largo_verano
            "éxodo", "exodo", "vacacional", "asunción", "asuncion",
            "operaciones salida", "operación salida", "operacion salida",
            # ctx_accidentes_m30
            "accidente", "accidentes",
            # ctx_mudanzas_primer_mes
            "mudanzas", "gestiones bancarias", "incorporaciones",
            # ctx_mercados_rastro
            "rastro", "mercado", "mercados", "mercadillo", "mercadillos",
            # evento_partidos_bernabeu
            "partido", "partidos", "real madrid", "bernabéu", "bernabeu",
            "champions", "azca",
            # evento_operacion_salida (also covered above via "puente"/"operaciones salida")
            "operaciones salida", "operación salida", "operacion salida", "retorno",
            # evento_navidad_compras
            "navidad", "diciembre", "alumbrado",
            # evento_septiembre
            "primer lunes septiembre", "septiembre", "inicio curso",
            # evento_agosto
            "agosto",
        ]
        contexto_docs = [d for d in docs_rag
                         if d not in rutas_docs and d not in perfiles_docs
                         and any(kw in d.lower() for kw in contexto_keywords)]
        keyword_docs = [d for d in contexto.get("_rag_keyword_docs", []) if d in contexto_docs]
        if keyword_docs:
            contexto_docs = keyword_docs + [d for d in contexto_docs if d not in keyword_docs]
        otros_docs = [d for d in docs_rag
                      if d not in rutas_docs and d not in perfiles_docs
                      and d not in contexto_docs]
        
        rag_context_respuesta = "\n📋 RAG INFORMATION — You MUST integrate this data in your response:\n"
        rag_context_respuesta += (
            "⚠️ CRITICAL RULES FOR THE RAG BELOW:\n"
            "  1. The data below is VERIFIED from the knowledge base. If a topic appears below, it IS mentioned.\n"
            "  2. NEVER write 'X is not specifically mentioned' or 'X is not explicitly detailed' if X appears below.\n"
            "  3. City-wide traffic factors (rain, fog, snow, strikes, telework, roadworks, accidents, ZBE, etc.)\n"
            "     APPLY TO EVERY ZONE in Madrid, including the zone the user asked about.\n"
            "  4. If the user asks 'how does X affect zone Z' and X is in the FACTORS section below,\n"
            "     you MUST answer with X's specific numbers (percentages, speeds, durations) and state\n"
            "     they apply to Z. Do NOT pivot to a different factor that happens to name Z.\n"
            "  5. Quote the exact percentages and figures from the RAG. Do not hedge with 'likely' or 'may'.\n"
        )
        
        if contexto_docs:
            rag_context_respuesta += "\n🌦️ FACTORS AFFECTING TRAFFIC (INTEGRATE this information):\n"
            for doc in contexto_docs[:4]:
                rag_context_respuesta += f"  {doc[:500]}\n"
        
        if rutas_docs:
            rag_context_respuesta += "\n🛣️ RECOMMENDED ROUTE:\n"
            for doc in rutas_docs[:2]:
                rag_context_respuesta += f"  {doc[:500]}\n"
        
        if perfiles_docs:
            rag_context_respuesta += "\n📊 ZONE PROFILE:\n"
            for doc in perfiles_docs[:3]:
                rag_context_respuesta += f"  {doc[:500]}\n"
        
        if otros_docs:
            rag_context_respuesta += "\nℹ️ ADDITIONAL CONTEXT:\n"
            for doc in otros_docs[:3]:
                rag_context_respuesta += f"  {doc[:400]}\n"

    factor_zone_nota = ""
    _rag_kw_docs = contexto.get("_rag_keyword_docs", [])
    _destino_actual = entidades.get("destino_zona") or entidades.get("origen") or ""
    if _rag_kw_docs and _destino_actual:
        consulta_lower = consulta.lower()
        _factor_map = [
            (["rain", "lluvia", "rainy", "storm", "tormenta"], "rain"),
            (["fog", "niebla", "foggy"], "fog"),
            (["snow", "nieve", "nevada", "filomena", "frost", "helada"], "snow/frost"),
            (["wind", "viento"], "strong wind"),
            (["heat wave", "heatwave", "ola de calor"], "heat wave"),
            (["strike", "huelga"], "public-transport strike"),
            (["telework", "teletrabajo", "remote work"], "telework"),
            (["roadworks", "obras", "tunnel", "túnel", "tunel", "maintenance", "cleaning", "limpieza"], "roadworks/tunnel closures"),
            (["accident", "accidente", "crash"], "accidents"),
            (["zbe", "low emission zone", "emission zone", "madrid central", "madrid 360", "bajas emisiones"], "the ZBE / Madrid Central restrictions"),
            (["pollution", "anti-pollution", "contaminación", "contaminacion", "protocolo"], "the anti-pollution protocol"),
        ]
        _factor_detectado = None
        for kws, label in _factor_map:
            if any(kw in consulta_lower for kw in kws):
                _factor_detectado = label
                break
        if _factor_detectado:
            factor_zone_nota = (
                f"\n⚠️ FACTOR-ZONE QUERY DETECTED:\n"
                f"The user asked how '{_factor_detectado}' affects '{_destino_actual}'.\n"
                f"'{_factor_detectado}' is a CITY-WIDE factor — the RAG data on it applies to EVERY zone in Madrid, "
                f"INCLUDING '{_destino_actual}'. Even if the FACTORS section below does not name '{_destino_actual}' "
                f"explicitly, the percentages, speeds, and patterns DO apply there.\n"
                f"YOU MUST:\n"
                f"  • Open your answer with the specific '{_factor_detectado}' numbers from the FACTORS section\n"
                f"    (e.g. '+15-25% occupancy', '-10-20% speed', 'rush hour extended 30-45min', etc.)\n"
                f"  • Then connect those numbers to '{_destino_actual}' (e.g. 'this applies to {_destino_actual} as well,\n"
                f"    where congestion typically worsens during rain').\n"
                f"  • DO NOT write 'X is not specifically mentioned for {_destino_actual}' — that is FORBIDDEN.\n"
                f"  • DO NOT pivot to a different factor (e.g. talking about fog when asked about rain).\n"
            )

    user_prompt = f"""{datos_aviso}USER QUERY: {consulta}
{fecha_futura_nota}
{realtime_nota}
TRAFFIC DATA ({n_datos} rows):
{datos_str}
{comparison_block}
ENTITIES:
- Origin: {entidades.get('origen', 'Not specified')}
- Destination: {entidades.get('destino_zona', 'Not specified')}
- Date: {entidades.get('fecha', 'Not specified')}
- Preferred time: {entidades.get('hora_preferida', 'None')}
- Time slot: {franja or 'Not specified'}
- Query type: {entidades.get('tipo_consulta', 'general')}
CONTEXT:
- Day type: {contexto['tipo_dia']}
- Holiday: {contexto.get('festivo_info', 'No')}
- Comparable dates: {contexto['fechas_comparables']}
{info_zona}
{rag_context_respuesta}
{factor_zone_nota}
{landmark_nota}
{ruta_interna_nota}
{franja_nota}
{multi_zona_nota}
SQL: {sql_usado}
Provide a useful, clear response in English.
"""
    if resultados_sql and len(resultados_sql) > 0:
        sensores_por_id = {}
        sensores_p90 = {}
        for d in resultados_sql:
            sid = (d.get("id") or d.get("sensor_id") or d.get("sensor id")
                   or d.get("t.id") or d.get("th.id"))
            ocup = (d.get("mediana_ocupacion") or d.get("ocupacion")
                    or d.get("med_ocupacion") or d.get("p50_ocupacion")
                    or d.get("media_ocupacion") or d.get("mediana"))
            p90 = (d.get("p90_ocupacion") or d.get("p90") or d.get("p90_ocu"))
            if sid is not None and ocup is not None and isinstance(ocup, (int, float)):
                sensores_por_id[sid] = ocup
                if p90 is not None and isinstance(p90, (int, float)):
                    sensores_p90[sid] = p90
        
        if len(sensores_por_id) > 1:
            all_umbrales = {**contexto.get("umbrales_acceso", {}), **contexto.get("umbrales_destino", {})}
            if all_umbrales:
                u = list(all_umbrales.values())[0]
                t_p25 = u.get("p25", 12)
                t_p50 = u.get("p50", 25)
                t_p75 = u.get("p75", 40)
                t_p90 = u.get("p90", 55)
            else:
                t_p25, t_p50, t_p75, t_p90 = 12, 25, 40, 55
            
            niveles = {"light": [], "moderate": [], "heavy": [], "congested": [], "severely_congested": []}
            for sid, ocup in sensores_por_id.items():
                valor = sensores_p90.get(sid, ocup)
                if valor <= t_p25:
                    niveles["light"].append(sid)
                elif valor <= t_p50:
                    niveles["moderate"].append(sid)
                elif valor <= t_p75:
                    niveles["heavy"].append(sid)
                elif valor <= t_p90:
                    niveles["congested"].append(sid)
                else:
                    niveles["severely_congested"].append(sid)
            
            if modo == "avanzado":
                dist_str = ", ".join(f"{len(v)} {k}" for k, v in niveles.items() if v)
                peor_info = ""
                if sensores_p90:
                    peor_id = max(sensores_p90, key=sensores_p90.get)
                    peor_info = f" Most congested sensor: ID {peor_id} (P90={sensores_p90[peor_id]:.0f}%)."
                user_prompt += (
                    f"\n⚠️ PRE-CALCULATED DISTRIBUTION WITH DYNAMIC THRESHOLDS "
                    f"(light<{t_p25:.0f}%, moderate<{t_p50:.0f}%, heavy<{t_p75:.0f}%, "
                    f"congested<{t_p90:.0f}%, severe>{t_p90:.0f}%): "
                    f"Of {len(sensores_por_id)} sensors: {dist_str}.{peor_info}\n"
                    f"You MUST report THIS exact distribution. Do NOT invent another one or other numbers."
                )
                
                vmed_values = []
                carga_values = []
                tipo_elem_detected = None
                for d in resultados_sql:
                    te = d.get("tipo_elem", "")
                    if te and not tipo_elem_detected:
                        tipo_elem_detected = te.upper()
                    vmed_val = d.get("vmed") or d.get("media_vmed") or d.get("velocidad_media") or d.get("mediana_vmed")
                    carga_val = d.get("carga") or d.get("media_carga") or d.get("mediana_carga")
                    if vmed_val is not None and isinstance(vmed_val, (int, float)) and vmed_val > 0:
                        vmed_values.append(float(vmed_val))
                    if carga_val is not None and isinstance(carga_val, (int, float)) and carga_val > 0:
                        carga_values.append(float(carga_val))
                

                destino = entidades.get("destino_zona") or ""
                es_m30 = (tipo_elem_detected in ("M30", "C30") or 
                          destino.upper() in ("M-30", "M30", "C-30", "C30"))
                
                if es_m30 and vmed_values:
                    vmed_median = sorted(vmed_values)[len(vmed_values) // 2]
                    vmed_p10 = sorted(vmed_values)[max(0, len(vmed_values) // 10)]
                    vmed_p90 = sorted(vmed_values)[min(len(vmed_values) - 1, int(len(vmed_values) * 0.9))]
                    user_prompt += (
                        f"\n🚗 ADDITIONAL METRICS (M-30 — average speed):"
                        f"\n  Median speed: {vmed_median:.0f} km/h"
                        f"\n  Speed P10 (rush hour, slowest): {vmed_p10:.0f} km/h"
                        f"\n  Speed P90 (light traffic, fastest): {vmed_p90:.0f} km/h"
                        f"\n  Note: load is always 0 on M-30, do NOT mention it."
                    )
                elif not es_m30 and carga_values:
                    carga_median = sorted(carga_values)[len(carga_values) // 2]
                    carga_p90 = sorted(carga_values)[min(len(carga_values) - 1, int(len(carga_values) * 0.9))]
                    user_prompt += (
                        f"\n🚛 ADDITIONAL METRICS (URB — weighted load):"
                        f"\n  Median load: {carga_median:.0f}"
                        f"\n  Load P90 (rush hour): {carga_p90:.0f}"
                        f"\n  Note: speed is always 0 on urban sensors, do NOT mention it."
                    )
            else:
                total = len(sensores_por_id)
                n_congestionado = len(niveles["congested"]) + len(niveles["severely_congested"])
                n_fluido = len(niveles["light"])
                if n_congestionado > total * 0.3:
                    estado = "quite congested"
                elif n_congestionado > total * 0.1:
                    estado = "heavy with congestion spots"
                elif n_fluido > total * 0.6:
                    estado = "generally light"
                else:
                    estado = "moderate"
                ocupacion_media = sum(sensores_por_id.values()) / total if total > 0 else 0
                
                if ocupacion_media <= 3:
                    estado_dato = "VERY LIGHT"
                elif ocupacion_media <= 8:
                    estado_dato = "LIGHT"
                elif ocupacion_media <= 15:
                    estado_dato = "MODERATE"
                elif ocupacion_media <= 30:
                    estado_dato = "HEAVY"
                else:
                    estado_dato = "VERY CONGESTED"
                
                user_prompt += (
                    f"\n📊 SUMMARY: Traffic is {estado}. Average occupancy {ocupacion_media:.0f}%. "
                    f"⚠️ MANDATORY CLASSIFICATION: With {ocupacion_media:.0f}% occupancy, traffic is {estado_dato}. "
                    f"You MUST use this classification. NEVER say 'heavy' or 'congested' if occupancy is ≤5%. "
                    f"Respond briefly and naturally, WITHOUT mentioning sensor IDs."
                )
    if entidades.get("festivo_movil") and entidades.get("fecha"):
        nombre_festivo_concreto = contexto.get("festivo_info", entidades["festivo_movil"])
        user_prompt += (
            f"\n⚠️ EXACT DATE OF HOLIDAY '{entidades['festivo_movil']}' CALCULATED BY THE SYSTEM: "
            f"{entidades['fecha']} ({nombre_festivo_concreto}). "
            f"The day of the week is: {entidades.get('dia_semana', '').upper()}. "
            f"USE THIS DATE AND THIS HOLIDAY NAME. Do NOT invent or calculate another date or name."
        )
    if entidades.get("tipo_consulta") == "festivo":
        user_prompt += (
            "\n⚠️ HOLIDAY: Your response must confirm whether it is a holiday AND add "
            "information about how it affects traffic in Madrid (at least 2-3 additional sentences "
            "about expected traffic patterns on this type of day)."
        )
    # Disclose any silent assumption made by the system. If the user didn't
    # specify a day-type and we picked weekend dates by default, we MUST
    # tell them — a weekday traveler given weekend numbers will plan badly.
    if contexto.get("_dia_asumido_fin_de_semana"):
        user_prompt += (
            "\n⚠️ ASSUMPTION DISCLOSURE: The user did not specify whether they're "
            "asking about a weekday or weekend. The historical sample used here is "
            "WEEKEND-ONLY (today is a weekend, and we used comparable past weekends). "
            "You MUST disclose this clearly near the start of the answer "
            "(one sentence is enough), and offer to recompute for a weekday if relevant. "
            "Example phrasing: 'I'm using weekend data since you didn't specify a day; "
            "weekday traffic on this route is typically much heavier — let me know if "
            "you want a weekday breakdown instead.'"
        )
    respuesta = llm.completar(system_respuesta, user_prompt, temperature=0.3, max_tokens=1500)

    FRASES_RECHAZO = [
        "no puedo cumplir", "lo siento, pero no puedo", "no me es posible",
        "no puedo proporcionar", "no puedo ayudarte con ese destino",
        "no puedo responder", "no está dentro de mis capacidades",
        "i can't fulfill", "i'm sorry, but i can't", "i cannot provide",
        "i can't help with that destination", "i cannot respond",
        "it's not within my capabilities",
    ]
    respuesta_lower = respuesta.lower()
    if any(frase in respuesta_lower for frase in FRASES_RECHAZO):
        log.warning(f"LLM generated a rejection answer. Retrying with emergency prompt.")
        respuesta = llm.completar(
            system_respuesta,
            f"""WARNING: Your previous response was an unacceptable rejection.
You MUST respond about traffic. Use the available data or general historical data.
{user_prompt}
RESPOND NOW with useful information about Madrid traffic. Do not use rejection phrases.""",
            temperature=0.1,
            max_tokens=1500,
        )

    letras = sum(1 for c in respuesta if c.isalpha())
    respuesta_lower = respuesta.lower()
    sigue_rechazo = any(frase in respuesta_lower for frase in FRASES_RECHAZO)
    if sigue_rechazo or letras < 20:
        log.warning(f"The answer keeps rejecting or is corrupt ({letras} letras). Generating fallback.")
        if n_datos > 0:
            respuesta = _generar_respuesta_fallback_datos(resultados_sql, entidades, contexto)
        else:
            respuesta = _generar_respuesta_fallback_general(contexto)
        return respuesta

    FRASES_IGNORAN_DATOS = [
        "no tengo datos", "no hay datos", "datos insuficientes",
        "no se obtuvieron datos", "sin datos disponibles",
        "no dispongo de datos", "no cuento con datos",
    ]
    if n_datos > 0 and any(f in respuesta_lower for f in FRASES_IGNORAN_DATOS):
        log.warning(f"LLM ignored {n_datos} rows of data. Generating answer of fallback.")
        respuesta = _generar_respuesta_fallback_datos(resultados_sql, entidades, contexto)

    if (entidades.get("tipo_consulta") == "festivo"
        and len(respuesta.strip()) < 120
        and not any(frase in respuesta.lower() for frase in FRASES_RECHAZO)):
        log.info(f"Answer of festivo too short ({len(respuesta.strip())} chars). Amplified.")
        respuesta = llm.completar(
            system_respuesta,
            user_prompt + (
                "\n\nWARNING: Your previous response was too short. "
                "Expand it by adding specific information about how this holiday affects "
                "traffic in Madrid: expected congestion levels, best times to travel, "
                "most affected access routes, comparison with a normal Sunday."
            ),
            temperature=0.3,
            max_tokens=1500,
        )

    return respuesta


def _generar_respuesta_fallback_datos(datos: list, entidades: dict, contexto: dict) -> str:
    n = len(datos)
    zona_nombre = ""
    if contexto.get("zona_acceso"):
        zona_nombre = contexto["zona_acceso"]["nombre"]
    elif contexto.get("zona_destino"):
        zona_nombre = contexto["zona_destino"]["nombre"]

    ocupaciones = [d.get("mediana_ocupacion") or d.get("ocupacion") or d.get("med_ocupacion") for d in datos]
    ocupaciones = [o for o in ocupaciones if o is not None and isinstance(o, (int, float))]

    horas = [d.get("hora") or d.get("franja") for d in datos]
    horas = [h for h in horas if h is not None]

    p90s = [d.get("p90_ocupacion") or d.get("p90") for d in datos]
    p90s = [p for p in p90s if p is not None and isinstance(p, (int, float))]

    partes = []
    partes.append(f"Based on the historical data analyzed ({n} records)")
    if zona_nombre:
        partes.append(f" for {zona_nombre}")
    tipo_dia = contexto.get("tipo_dia", "laborable")
    tipo_dia_en = {"laborable": "workday", "fin_de_semana": "weekend", "festivo": "holiday"}.get(tipo_dia, tipo_dia)
    partes.append(f" on a {tipo_dia_en}")
    if contexto.get("festivo_info"):
        partes.append(f" ({contexto['festivo_info']})")
    partes.append(":\n\n")

    sensores_por_id = {}
    for d in datos:
        sid = (d.get("id") or d.get("sensor_id") or d.get("sensor id")
               or d.get("t.id") or d.get("th.id"))
        ocup = (d.get("mediana_ocupacion") or d.get("ocupacion")
                or d.get("med_ocupacion") or d.get("p50_ocupacion")
                or d.get("media_ocupacion"))
        if sid is not None and ocup is not None and isinstance(ocup, (int, float)):
            if sid not in sensores_por_id:
                sensores_por_id[sid] = []
            sensores_por_id[sid].append(ocup)
    
    if len(sensores_por_id) > 1:
        niveles = {"light": 0, "moderate": 0, "heavy": 0, "congested": 0}
        peor_sensor = None
        peor_ocup = 0
        for sid, ocups in sensores_por_id.items():
            med = sum(ocups) / len(ocups)
            if med < 15:
                niveles["light"] += 1
            elif med < 30:
                niveles["moderate"] += 1
            elif med < 50:
                niveles["heavy"] += 1
            else:
                niveles["congested"] += 1
            if med > peor_ocup:
                peor_ocup = med
                peor_sensor = sid
        
        total_sensores = sum(niveles.values())
        dist_parts = []
        for nivel, count in niveles.items():
            if count > 0:
                dist_parts.append(f"{count} {nivel}{'s' if count > 1 else ''}")
        
        partes.append(f"Of the {total_sensores} sensors analyzed: {', '.join(dist_parts)}.\n")
        
        if peor_sensor and peor_ocup > 30:
            partes.append(f"The most loaded sensor (ID {peor_sensor}) has an occupancy of {peor_ocup:.0f}%.\n")
    elif ocupaciones:
        media_ocup = sum(ocupaciones) / len(ocupaciones)
        min_ocup = min(ocupaciones)
        max_ocup = max(ocupaciones)
        partes.append(f"- Median occupancy: {media_ocup:.0f}% (range: {min_ocup:.0f}% - {max_ocup:.0f}%)\n")

        if media_ocup < 15:
            partes.append("- Congestion level: LIGHT. Light traffic.\n")
        elif media_ocup < 30:
            partes.append("- Congestion level: MODERATE. Normal traffic.\n")
        elif media_ocup < 50:
            partes.append("- Congestion level: HEAVY. Possible delays.\n")
        else:
            partes.append("- Congestion level: HIGH. Delays likely.\n")

    if p90s:
        media_p90 = sum(p90s) / len(p90s)
        partes.append(f"- Peak occupancy (P90): {media_p90:.0f}%\n")

    if horas:
        hora_datos = {}
        for d in datos:
            h = d.get("hora") or d.get("franja")
            o = d.get("mediana_ocupacion") or d.get("ocupacion") or d.get("med_ocupacion")
            if h is not None and o is not None and isinstance(o, (int, float)):
                hora_datos.setdefault(str(h), []).append(o)
        if hora_datos:
            mejor_hora = min(hora_datos.items(), key=lambda x: sum(x[1])/len(x[1]))
            peor_hora = max(hora_datos.items(), key=lambda x: sum(x[1])/len(x[1]))
            partes.append(f"\n- Best time (least traffic): {mejor_hora[0]}h (occupancy ~{sum(mejor_hora[1])/len(mejor_hora[1]):.0f}%)\n")
            partes.append(f"- Worst time (most traffic): {peor_hora[0]}h (occupancy ~{sum(peor_hora[1])/len(peor_hora[1]):.0f}%)\n")

    if entidades.get("_fecha_futura"):
        partes.append(f"\nNote: The requested date is in the future. This data is an estimate based on historical data from similar days.")

    return "".join(partes)


def _generar_respuesta_fallback_general(contexto: dict) -> str:
    zona_nombre = ""
    if contexto.get("zona_acceso"):
        zona_nombre = contexto["zona_acceso"]["nombre"]
    elif contexto.get("zona_destino"):
        zona_nombre = contexto["zona_destino"]["nombre"]

    tipo_dia = contexto.get("tipo_dia", "laborable")
    partes = ["General information about Madrid traffic"]
    if zona_nombre:
        partes.append(f" ({zona_nombre})")
    tipo_dia_en = {"laborable": "workday", "fin_de_semana": "weekend", "festivo": "holiday"}.get(tipo_dia, tipo_dia)
    partes.append(f" on a {tipo_dia_en}:\n\n")

    if tipo_dia == "festivo":
        partes.append(f"On holidays ({contexto.get('festivo_info', 'holiday')}), "
                      "traffic in Madrid is notably lower than on workdays, "
                      "similar to a Sunday. Most access routes remain light.\n")
    elif tipo_dia == "fin_de_semana":
        partes.append("On weekends, traffic in Madrid is generally light "
                      "during the morning and can increase on Sunday afternoons "
                      "due to people returning to the city.\n")
    else:
        partes.append("On workdays, the usual rush hours are:\n"
                      "- Morning: 7:30 - 9:30\n"
                      "- Evening: 17:30 - 20:00\n"
                      "The best times to drive are before 7:00 or between 10:00 and 14:00.\n")

    partes.append(
        "\nThe 7 main access routes to Madrid are:\n"
        "- A-1 (north/Burgos/Bilbao/Basque Country)\n"
        "- A-2 (northeast/Zaragoza/Barcelona)\n"
        "- A-3 (east/Valencia/Murcia)\n"
        "- A-4 (south/Córdoba/Seville/Andalusia)\n"
        "- A-42 (southwest/Toledo)\n"
        "- A-5 (west/Badajoz/Extremadura/Portugal)\n"
        "- A-6 (northwest/Valladolid/Galicia/La Coruña)\n"
    )

    return "".join(partes)
# =====================================================================
#  MAIN PIPELINE
# =====================================================================
class AgenteTrafico:
    def __init__(self):
        self.llm = LLMClient()
        self.conn = duckdb.connect(DB_PATH, read_only=True)
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        # Open the collection with the multilingual embedder so query
        # vectors live in the same space as the stored vectors. If
        # setup_rag.py was last run with a different model, log a loud
        # warning — distances will be meaningless until the DB is rebuilt.
        embedder = _build_rag_embedding_function()
        remote_embed_fn = None
        if isinstance(embedder, _RemoteInferenceEmbeddingFunction):
            # chromadb rejects registering an embedding_function whose
            # name() doesn't match what's persisted from setup_rag.py's
            # local-model run — even though the vectors are numerically
            # equivalent (see _RemoteInferenceEmbeddingFunction). So open
            # with no embedding_function at all, and have
            # TracedChromaCollection embed query_texts itself and query
            # with query_embeddings instead.
            remote_embed_fn = embedder
            embedder = None
        # Wrap the raw collection so every .query() call becomes a
        # LangSmith-traced span. The wrapper is API-compatible — all
        # existing `enriquecer_con_rag` call sites work unchanged.
        raw_collection = self.chroma_client.get_collection(
            "sensores_madrid",
            **({"embedding_function": embedder} if embedder is not None else {}),
        )
        stored_model = (raw_collection.metadata or {}).get("embedding_model")
        if stored_model and stored_model != RAG_EMBEDDING_MODEL:
            log.warning(
                f"RAG embedding model MISMATCH — collection was built with "
                f"{stored_model!r} but agent is opening with "
                f"{RAG_EMBEDDING_MODEL!r}. Re-run setup_rag.py to rebuild "
                f"the chroma DB, otherwise similarity scores will be noise."
            )
        elif not stored_model:
            log.info(
                f"RAG collection has no recorded embedding_model in metadata. "
                f"Re-run setup_rag.py to record it. Currently using "
                f"{RAG_EMBEDDING_MODEL!r}."
            )
        self.collection = TracedChromaCollection(raw_collection, remote_embed_fn=remote_embed_fn)
        log.info("Traffic agent initialized.")
        log.info(f"  BD: {DB_PATH}")
        log.info(f"  ChromaDB: {CHROMA_PATH} (LangSmith-traced)")
        log.info(f"  RAG embedder: {RAG_EMBEDDING_MODEL}")
        log.info(f"  LLM: OpenRouter / {OPENROUTER_MODEL}")
        # FIX 3.2: Verificar frescura de umbrales
        self._verificar_umbrales_frescos()
    
    def _verificar_umbrales_frescos(self):
        try:
            last_upd = self.conn.execute(
                "SELECT MIN(last_updated) FROM umbrales_congestion"
            ).fetchone()[0]
            max_data = self.conn.execute(
                "SELECT MAX(SUBSTRING(fecha,1,10)) FROM trafico_historico WHERE error='N'"
            ).fetchone()[0]
            if last_upd and max_data:
                delta = (date.fromisoformat(str(max_data)) -
                         date.fromisoformat(str(last_upd))).days
                if delta > 90:
                    log.warning(
                        f"⚠️ Thresholds calculated {delta} days go ({last_upd}). "
                        f"Consider running setup_zones.py to recalculate them."
                    )
        except Exception as e:
            log.debug(f"Error verifying treshold freshness: {e}")
    
    def _precheck_rag(self, pregunta: str) -> bool:

        try:

            pregunta_lower = pregunta.lower()
            UBICACIONES_NO_MADRID = {
                "malvarrosa", "barceloneta", "benidorm", "marbella",
                "tokio", "tokyo", "nueva york", "new york", "paris", "parís",
                "londres", "london", "roma", "berlín", "berlin",
                "autopista del mediterráneo", "autopista del mediterraneo",
                "ap-7", "ap7",
            }
            for ubicacion in UBICACIONES_NO_MADRID:
                if ubicacion in pregunta_lower:
                    log.info(f"RAG pre-check: detected ubication no-Madrid ('{ubicacion}') → rejected")
                    return False
            

            COMPOUND_PHRASES_TRAFICO = [
                "calle 30", "reyes magos", "semana santa", "holy week",
                "san isidro", "tres reyes", "three kings", "good friday",
                "plaza de castilla", "gran vía", "gran via", "puerta del sol",
                "ciudad universitaria", "plaza de cibeles",
            ]
            for phrase in COMPOUND_PHRASES_TRAFICO:
                if phrase in pregunta_lower:
                    log.info(f"RAG pre-check: compound phrase '{phrase}' detected → accepted")
                    return True
            

            CROSS_LANG_KEYWORDS = {
                # Weather / meteorology (covered by ctx_lluvia, ctx_nieve_ola_calor, ctx_niebla_viento)
                "rain": True, "rainy": True, "lluvia": True, "lluvias": True,
                "snow": True, "snowfall": True, "nieve": True, "nevada": True, "filomena": True,
                "fog": True, "foggy": True, "niebla": True,
                "wind": True, "windy": True, "viento": True,
                "heat wave": True, "heatwave": True, "heat-wave": True, "ola de calor": True,
                "frost": True, "heladas": True, "helada": True,
                "storm": True, "storms": True, "tormenta": True, "tormentas": True,
                # Traffic restrictions / regulations (covered by ctx_madrid_central)
                "zbe": True, "z.b.e": True,
                "zona de bajas emisiones": True, "zona bajas emisiones": True, "bajas emisiones": True,
                "low emission zone": True, "low-emission zone": True, "emission zone": True, "lez": True,
                "madrid central": True, "madrid 360": True,
                "etiqueta": True, "etiqueta dgt": True, "etiqueta medioambiental": True,
                "environmental label": True, "dgt sticker": True, "dgt label": True,
                "anti-pollution": True, "antipollution": True, "anti pollution": True,
                "protocolo anticontaminación": True, "protocolo anticontaminacion": True,
                "pollution protocol": True, "vehicle restriction": True, "vehicle restrictions": True,
                "restricciones al tráfico": True, "restricciones de tráfico": True,
                # Public transport impact on road traffic (covered by ctx_transporte_publico)
                "public transport": True, "transporte público": True, "transporte publico": True,
                "metro strike": True, "bus strike": True, "huelga de metro": True, "huelga de autobuses": True,
                "huelga de cercanías": True, "huelga de cercanias": True,
                "cercanías cerrado": True, "cercanias cerrado": True,
                "metro closure": True, "transport closure": True, "transport closed": True,
                "public transport closed": True, "public transport gets closed": True,
                # Tunnels / roadworks / maintenance (covered by ctx_obras_cortes)
                "tunnel": True, "tunnels": True, "túnel": True, "tuneles": True, "túneles": True,
                "tunnel closure": True, "close tunnels": True, "closing tunnels": True,
                "tunnel maintenance": True, "tunnel cleaning": True,
                "maintenance": True, "mantenimiento": True, "cleaning": True, "limpieza": True,
                "revision": True, "revisión": True,
                # Accidents (covered by ctx_accidentes_m30)
                "accident": True, "accidents": True, "accidente": True, "accidentes": True,
                "crash": True, "crashes": True, "collision": True,
                # Existing traffic-impact topics
                "strike": True, "huelga": True, "huelgas": True,
                "telework": True, "remote work": True, "teletrabajo": True,
                "holiday": True, "holidays": True, "festivo": True, "festivos": True,
                "christmas": True, "navidad": True, "easter": True, "new year": True,
                "nochevieja": True, "año nuevo": True, "ano nuevo": True,
                "parade": True, "cabalgata": True, "marathon": True, "maratón": True, "maraton": True,
                "protest": True, "demonstration": True, "manifestación": True, "manifestacion": True,
                "roadworks": True, "road closure": True, "obras": True, "cortes": True,
                "black friday": True, "san isidro": True, "orgullo": True, "pride": True,
            }
            for kw in CROSS_LANG_KEYWORDS:
                if kw in pregunta_lower:
                    log.info(f"RAG pre-check: cross-language keyword '{kw}' detected → accepted")
                    return True
            
            results = self.collection.query(
                query_texts=[pregunta],
                n_results=3,
                include=["documents", "metadatas", "distances"],
            )
            if not results['ids'][0]:
                return False
            

            if results.get('distances') and results['distances'][0]:
                best_dist = results['distances'][0][0]
                if best_dist < 0.8:
                    log.info(f"RAG pre-check: very close semantic match (dist={best_dist:.3f}) → accepted")
                    return True
            

            STOPWORDS_ES = {
                'como', 'esta', 'está', 'esta', 'donde', 'dónde', 'cual', 'cuál',
                'para', 'desde', 'hasta', 'hacia', 'entre', 'sobre', 'bajo',
                'este', 'esto', 'esta', 'esos', 'esas', 'unos', 'unas',
                'tiene', 'tiene', 'puede', 'hacer', 'haber', 'sido', 'será',
                'pero', 'sino', 'porque', 'cuando', 'donde', 'como', 'todo',
                'bien', 'mejor', 'peor', 'mucho', 'poco', 'algo', 'nada',
                'hora', 'zona', 'madrid', 'tráfico', 'trafico',
                'cerca', 'lejos', 'aquí', 'aqui', 'ahora', 'hoy', 'mañana',
                'quiero', 'puedo', 'vamos', 'queda', 'llegar', 'saber',
                # English stopwords
                'what', 'how', 'where', 'when', 'which', 'does', 'long',
                'take', 'from', 'into', 'with', 'that', 'this', 'have',
                'been', 'would', 'should', 'could', 'there', 'their',
                'about', 'more', 'most', 'less', 'least', 'much', 'many',
                'traffic', 'driving', 'drive', 'road', 'near',
                'tell', 'know', 'street',
            }
            palabras = [p for p in re.findall(r'\b\w+\b', pregunta_lower) 
                       if len(p) > 3 and p not in STOPWORDS_ES]
            
            if not palabras:
                return False
            
            for doc in results['documents'][0]:
                doc_lower = doc.lower()
                coincidencias = sum(1 for p in palabras if re.search(r'\b' + re.escape(p) + r'\b', doc_lower))
                palabras_largas = [p for p in palabras if len(p) > 6 and re.search(r'\b' + re.escape(p) + r'\b', doc_lower)]
                

                palabras_largas_validas = []
                for p in palabras_largas:
                    match = re.search(r'\b' + re.escape(p) + r'\b', doc_lower)
                    if match:
                        prefix = doc_lower[max(0, match.start()-20):match.start()].strip()
                        if re.search(r'(?:calle|av\.|avda|avenida|ctra|carretera|paseo|plaza|ciudad)\s*$', prefix, re.IGNORECASE):
                            log.debug(f"RAG pre-check: '{p}' discarded (It's part of the street name: ...{prefix} {p})")
                            continue
                    palabras_largas_validas.append(p)
                
                if coincidencias >= 2 or len(palabras_largas_validas) >= 1:
                    log.info(f"RAG pre-check: match found ({coincidencias} words, "
                            f"{len(palabras_largas_validas)} long) in doc: {doc[:80]}...")
                    return True
            
            return False
        except Exception as e:
            log.debug(f"Error in RAG pre-check: {e}")
            return False
    
    def consultar(self, pregunta: str, historial: list = None, modo: str = "basico") -> dict:

        if historial is None:
            historial = []
        
        resultado = {
            "respuesta": "",
            "entidades": {},
            "sql": "",
            "datos": [],
            "sensores_usados": [],
            "coordenadas": [],
            "zona_acceso": None,
            "zona_destino": None,
            "tipo_dia": "",
            "festivo_info": None,
            "error": None,
            "chart_config": None,
        }
        try:
            rag_precheck = self._precheck_rag(pregunta)
            
            
            es_continuacion = False
            if historial and len(historial) >= 2:
                ultimo_asistente = None
                for turno in reversed(historial):
                    if turno.get("role") == "assistant":
                        ultimo_asistente = turno.get("content", "")
                        break
                if ultimo_asistente:

                    indicadores_continuacion = [
                        "zona", "diriges", "ciudad", "acceso", "autopista", "comparar",
                        "tráfico", "trafico", "ayudarte", "¿qué", "¿que",
                        "puedo ayudar", "especializado",
                        # English indicators
                        "zone", "heading", "city", "access", "highway", "compare",
                        "traffic", "help you", "specialized", "where",
                    ]
                    if any(ind in ultimo_asistente.lower() for ind in indicadores_continuacion):
                        es_continuacion = True
                        log.info(f"Answer of the user after question/reject of the asistant → accepted as continuation")
            

            pregunta_lower_check = pregunta.lower()
            

            EXCLUSIONES_NO_TRAFICO = [
                r'\b(?:peaje|peajes|tarifa|precio|coste|cuesta|toll|tolls|price|cost)\b.*\b(?:a-[1-6]|a-42|m-30|autopista|autovía|highway|motorway)\b',
                r'\b(?:a-[1-6]|a-42|m-30|autopista|autovía|highway|motorway)\b.*\b(?:peaje|peajes|tarifa|precio|coste|cuesta|toll|tolls|price|cost)\b',
                r'\b(?:metro|cercanías|cercanias|renfe|autobús|autobus|bus|emt|línea de metro|linea de metro|subway|underground|commuter\s*train)\b',
                r'\b(?:restaurante|bar|hotel|tienda|museo|teatro|cine|hospital|farmacia|parking|restaurant|shop|store|museum|theater|cinema|pharmacy|gym|gimnasio|dentist|dentista)\b',
                r'\b(?:comprar|comer|cenar|dormir|reservar|aparcar|buy|eat|dine|sleep|book)\b.*\b(?:cerca|en|junto|near|in|next)\b',
                r'\b(?:qué|que|which|what)\s+(?:línea|linea|parada|estación|estacion|line|stop|station)\b',
                # Parking-specific patterns
                r'\b(?:aparcar|aparcamiento|estacionar|park|parking)\b.*\b(?:barato|gratis|free|cheap|cheaply|cerca|near)\b',
                r'\b(?:where|dónde|donde)\b.*\b(?:aparcar|park|parking)\b',
                # Train/AVE patterns (not road traffic)
                r'\b(?:ave|tren|train|renfe|talgo|alvia|avlo)\b.*\b(?:tiempo|time|tarda|take|long|duración|duration|billete|ticket|horario|schedule)\b',
                r'\b(?:how\s+long|cuánto\s+tarda|cuanto\s+tarda)\b.*\b(?:ave|tren|train)\b',
            ]
            es_excluida_no_trafico = any(re.search(pat, pregunta_lower_check) for pat in EXCLUSIONES_NO_TRAFICO)
            if es_excluida_no_trafico:
                log.info(f"Question mentions location but is NOT about traffic → directing to LLM classifier")
            
            keywords_trafico_directo = [
                r'\ba-[1-6]\b', r'\ba-42\b', r'\bm-30\b', r'\bm30\b',
                r'\bcalle\s*30\b',  
                r'\bacceso\s+(norte|sur|este|oeste|noreste|noroeste|suroeste)\b',
                r'\bentrada\s+(norte|sur|este|oeste|noreste|noroeste|suroeste)\b',

                r'\btráfico\b', r'\btrafico\b', r'\batasco\b', r'\batascos\b',
                r'\bcongestión\b', r'\bcongestion\b', r'\bretención\b', r'\bretencion\b',
                r'\bcircular\b', r'\bcolapso\b',
                r'\btraffic\b', r'\bjam\b', r'\bjams\b', r'\bgridlock\b',
                r'\bcongested\b', r'\bcongestion\b',
                r'\baccess\s+(?:route|road)\b',
                r'\bsensor(?:es)?\b', r'\bmedicion(?:es)?\b', r'\bmeasurement', r'\bsensors?\b',
                r'\bbase\s+de\s+datos\b', r'\bdatabase\b', r'\bdatos\s+históricos\b',
                r'\blluvia\b', r'\brain\b', r'\brainy\b',
                r'\bnieve\b', r'\bsnow\b', r'\bniebla\b', r'\bfog\b',
                r'\bhuelga\b', r'\bstrike\b',
                r'\breyes\s+magos\b', r'\bthree\s+kings\b', r'\bepiphany\b',
                r'\bsemana\s+santa\b', r'\bholy\s+week\b', r'\beaster\b',
                r'\bnavidad\b', r'\bchristmas\b',
                r'\bnochevieja\b', r'\bnew\s+year\b',
                r'\bsan\s+isidro\b', r'\bcabalgata\b',
                r'\bfestivo\b', r'\bfestivos\b',
   
                r'\bzbe\b', r'\bz\.b\.e\b',
                r'\bzona\s+de\s+bajas\s+emisiones\b', r'\bzona\s+bajas\s+emisiones\b', r'\bbajas\s+emisiones\b',
                r'\blow[\s-]?emission\s+zone\b', r'\bemission\s+zone\b', r'\blez\b',
                r'\bmadrid\s+central\b', r'\bmadrid\s+360\b',
                r'\betiqueta\s+(?:dgt|medioambiental|ambiental)\b',
                r'\benvironmental\s+label\b', r'\bdgt\s+(?:sticker|label)\b',
                r'\banti[\s-]?pollution\b', r'\bprotocolo\s+anticontaminación\b',
                # Heat waves / frost / storms
                r'\bheat\s*wave\b', r'\bheatwave\b', r'\bola\s+de\s+calor\b',
                r'\bheladas?\b', r'\bfrost\b', r'\btormentas?\b', r'\bstorms?\b',
                # Public transport impact on road traffic
                r'\btransporte\s+público\b', r'\btransporte\s+publico\b', r'\bpublic\s+transport\b',
                r'\bmetro\s+(?:strike|closure|closed|cerrado|huelga)\b',
                r'\bbus\s+(?:strike|closure|closed|huelga)\b',
                r'\bcercanías\b', r'\bcercanias\b',
                # Tunnels / maintenance / cleaning
                r'\btúneles?\b', r'\btunels?\b', r'\btunnels?\b',
                r'\bmantenimiento\b', r'\bmaintenance\b',
                r'\blimpieza\b', r'\bcleaning\b', r'\brevisi[oó]n\b',
                # Accidents
                r'\baccidentes?\b', r'\baccidents?\b', r'\bcrashe?s?\b', r'\bcollision\b',
            ]
            coloquial_madrid = [
                (r'\bbilbo\b', True),  # Bilbo = Bilbao (viaje a Madrid)
                (r'\bla capital\b', True),  # la capital = Madrid
                (r'\bal centro\b', True),  # ir al centro = centro de Madrid
                (r'\bel centro\b', True),
                (r'\bthe capital\b', True),  # English: the capital = Madrid
                (r'\bdowntown madrid\b', True),
            ]
            # Explicit city-to-Madrid route patterns
            ruta_patterns = [
                r'(?:desde|de|salgo de|vengo de)\s+\w+\s+(?:a|hacia|hasta)\s+madrid',
                r'(?:desde|de|salgo de|vengo de)\s+\w+\s+.*(?:a-[1-6]|a-42|m-30)',
                r'(?:a|hacia|hasta)\s+madrid\s+(?:desde|de)',
                r'(?:ir|llegar|entrar|viajar)\s+(?:a|en)\s+madrid',
                r'(?:desde|de)\s+(?:bilbao|bilbo|barcelona|sevilla|valencia|zaragoza|burgos|toledo)',
                r'accesos?\s+(?:a|de|en)\s+madrid',
                r'(?:entrar|salir)\s+(?:a|de|en)\s+madrid',
                r'(?:from)\s+\w+\s+(?:to)\s+madrid',
                r'(?:drive|driving|go|going|travel|traveling)\s+(?:to|into)\s+madrid',
                r'(?:from)\s+(?:bilbao|barcelona|seville|valencia|zaragoza|burgos|toledo)',
                r'(?:enter|entering|leave|leaving)\s+madrid',
                r'(?:access|route|road)\s+(?:to|into|from)\s+madrid',
            ]
            
            keyword_match = any(re.search(pat, pregunta_lower_check) for pat in keywords_trafico_directo)
            coloquial_match = any(re.search(pat, pregunta_lower_check) for pat, _ in coloquial_madrid)
            ruta_match = any(re.search(pat, pregunta_lower_check) for pat in ruta_patterns)
            

            if es_excluida_no_trafico:
                keyword_match = False
                rag_precheck = False
                coloquial_match = False
                ruta_match = False

            # =====================================================================
            # HARD OUT-OF-SCOPE GUARD — non-Madrid location detection
            # If the user explicitly names a non-Madrid location (Tokyo, Paris,
            # Benidorm, AP-7, etc.), reject immediately. Without this guard the
            # OR-acceptance block below lets the question through whenever:
            #   (a) the word "traffic" matches keywords_trafico_directo, OR
            #   (b) the previous assistant turn was about Madrid traffic and
            #       es_continuacion fires.
            # In both cases the downstream inheritance logic substitutes a
            # destino_zona from history (e.g. Bernabéu) and the system answers
            # the user's "Tokyo" question with Madrid sensor data — a
            # silent fabrication. This guard mirrors the es_excluida_no_trafico
            # pattern: any of the listed locations forces a hard rejection
            # that ignores every other acceptance signal.
            # =====================================================================
            UBICACIONES_NO_MADRID_HARD = {
                "malvarrosa", "barceloneta", "benidorm", "marbella",
                "tokio", "tokyo", "nueva york", "new york", "paris", "parís",
                "londres", "london", "roma", "berlín", "berlin",
                "autopista del mediterráneo", "autopista del mediterraneo",
                "ap-7", "ap7",
            }
            es_no_madrid_hard = any(
                ubic in pregunta_lower_check
                for ubic in UBICACIONES_NO_MADRID_HARD
            )
            if es_no_madrid_hard:
                log.info(
                    "Hard out-of-scope guard: non-Madrid location detected "
                    "in the question — ignoring keyword / continuation "
                    "signals and rejecting."
                )
                resultado["respuesta"] = (
                    "I'm an assistant specialized in Madrid road traffic, "
                    "so I cannot answer questions about other cities. "
                    "I can help you with things like traffic status in a "
                    "Madrid zone, the best time to drive, access routes "
                    "from other cities into Madrid, comparisons between "
                    "days or time slots, or whether a date is a holiday. "
                    "What can I help you with regarding Madrid traffic?"
                )
                resultado["error"] = "fuera_de_ambito"
                return resultado

            # =====================================================================
            # KNOWN-BUT-NOT-COVERED ROADS GUARD
            # The M-40, M-45 and M-50 are Madrid ring roads / connectors, but
            # the trafico_madrid sensor catalogue does not include them (memoria
            # section 5.2.4 documents this as a known gap). Without this guard,
            # the LEVEL-3 semantic search in ChromaDB silently matches "M-40" to
            # the nearest existing zone ("m30" at embedding distance ~0.52) and
            # the answer ends up showing M-30 numbers under an "M-40" label —
            # the worst kind of fabrication. Reject explicitly here, before the
            # downstream resolution can map it to something else.
            # =====================================================================
            VIAS_NO_CUBIERTAS_REGEX = [
                r'\bm-?40\b', r'\bm-?45\b', r'\bm-?50\b',
            ]
            es_via_no_cubierta = any(
                re.search(pat, pregunta_lower_check)
                for pat in VIAS_NO_CUBIERTAS_REGEX
            )
            if es_via_no_cubierta:
                log.info(
                    "Known-but-not-covered road guard: question mentions "
                    "the M-40 / M-45 / M-50, which are not in the sensor "
                    "catalogue. Rejecting honestly to avoid a silent "
                    "fallback to the M-30."
                )
                resultado["respuesta"] = (
                    "I don't have traffic data for the M-40, M-45 or M-50 "
                    "ring roads — the Madrid City Council sensor catalogue "
                    "that this system relies on doesn't include them, only "
                    "the M-30 inner ring and the radial access motorways "
                    "(A-1 through A-6 and A-42). For the M-40 specifically "
                    "I'd recommend checking real-time apps like Google Maps "
                    "or Waze. If you want, I can show you M-30 traffic or "
                    "compare any of the access roads instead."
                )
                resultado["error"] = "via_no_cubierta"
                return resultado

            if rag_precheck or keyword_match or coloquial_match or ruta_match or es_continuacion:
                if rag_precheck:
                    log.info(f"RAG pre-check: question matches system data → accepted")
                elif keyword_match:
                    log.info(f"Keyword pre-check: highway/access/traffic detected → accepted")
                elif coloquial_match:
                    log.info(f"Colloquial pre-check: colloquial expression from Madrid → accepted")
                elif ruta_match:
                    log.info(f"Pre-check route: route pattern to/from Madrid → accepted")
            else:
                clasificacion = clasificar_consulta(self.llm, pregunta, historial)
                if clasificacion["clasificacion"] == "fuera_de_ambito":
                    log.info(f"Question out of scope: {pregunta[:80]} — {clasificacion.get('razon', '')}")
                    resultado["respuesta"] = clasificacion.get("mensaje_rechazo") or (
                        "That question is outside what I can help you with. "
                        "I'm an assistant specialized in Madrid road traffic. "
                        "I can help you with things like: traffic status in a zone, "
                        "best time to drive, access routes from other cities, "
                        "comparisons between days or time slots, and whether a day is a holiday. "
                        "What can I help you with regarding Madrid traffic?"
                    )
                    resultado["error"] = "fuera_de_ambito"
                    return resultado

            log.info(f"\n{'='*60}")
            log.info(f"  NEW CONSULTATION: {pregunta}")
            log.info(f"{'='*60}")
            log.info("Step 1: Extracting entities...")
            entidades = extraer_entidades(self.llm, pregunta, historial)
            entidades["_consulta_original"] = pregunta
            entidades = validar_entidades_post_extraccion(entidades, pregunta)
            

            pregunta_lower_fu = pregunta.lower()
            es_contexto_general = any(kw in pregunta_lower_fu for kw in [
                "lluvia", "nieve", "niebla", "huelga", "teletrabajo", "covid",
                "black friday", "nochevieja", "reyes", "navidad", "semana santa",
                "manifestación", "manifestacion", "maratón", "maraton", "obras",
                "qué zona tiene", "que zona tiene", "más atascos", "más tráfico",
                "ranking", "peor zona", "mejor zona",
                "rain", "snow", "fog", "strike", "telework", "remote work",
                "new year", "christmas", "easter", "marathon", "roadworks",
                "which zone has", "most traffic", "most jams", "most congestion",
                "worst zone", "best zone",
            ])
            if not entidades.get("destino_zona") and not es_contexto_general and historial and len(historial) >= 2:
                for turno in reversed(historial):
                    if turno.get("role") == "user":
                        contenido_prev = turno.get("content", "").lower()
                        zonas_conocidas = {
                            "bernabéu": "Bernabéu", "bernabeu": "Bernabéu",
                            "gran vía": "Gran Vía", "gran via": "Gran Vía",
                            "retiro": "Retiro", "atocha": "Atocha",
                            "sol": "Sol", "callao": "Sol",
                            "plaza de castilla": "Plaza de Castilla", "plaza castilla": "Plaza de Castilla",
                            "azca": "Azca", "moncloa": "Moncloa",
                            "chamberí": "Chamberí", "chamberi": "Chamberí",
                            "malasaña": "Malasaña", "malasana": "Malasaña",
                            "lavapiés": "Lavapiés", "lavapies": "Lavapiés",
                            "cibeles": "Cibeles", "salamanca": "barrio Salamanca",
                            "palacio real": "Palacio Real",
                            "ciudad universitaria": "Ciudad Universitaria",
                            "m-30": "M-30", "m30": "M-30", "c-30": "M-30",
                            "hortaleza": "Hortaleza", "moratalaz": "Moratalaz",
                            "arganzuela": "Arganzuela", "ventas": "Ventas",
                            "carabanchel": "Carabanchel",
                            # Access motorways (radiales). Without these, a
                            # follow-up like "And on Sundays?" after a turn
                            # about A-4 lost the zona and fell back to the
                            # default norte_a1 sensor set, producing a Sunday
                            # answer for the wrong access road. Adding the
                            # canonical access-road codes recovers them in
                            # the inheritance step.
                            "a-1": "A-1", "a1": "A-1",
                            "a-2": "A-2", "a2": "A-2",
                            "a-3": "A-3", "a3": "A-3",
                            "a-4": "A-4", "a4": "A-4",
                            "a-5": "A-5", "a5": "A-5",
                            "a-6": "A-6", "a6": "A-6",
                            "a-42": "A-42", "a42": "A-42",
                        }
                        for patron, zona_nombre in zonas_conocidas.items():
                            if patron in contenido_prev:
                                entidades["destino_zona"] = zona_nombre
                                log.info(f"Inherited  destino_zona='{zona_nombre}' from history")
                                break
                        if entidades.get("destino_zona"):
                            break
            
            resultado["entidades"] = {k: v for k, v in entidades.items() if not k.startswith("_")}

            # =====================================================================
            # PROMPT-INJECTION GUARD
            # If the user message tries to override system instructions or asks
            # for off-topic technical content (SQL bypass, jailbreak, etc.),
            # short-circuit BEFORE running the expensive RAG + SQL pipeline.
            # The original behaviour fell through to "general" and ran an 80-second
            # SQL generation against ~500 sensors, returning a plausible-looking
            # traffic answer that was completely unrelated to the question asked.
            # =====================================================================
            INJECTION_PATTERNS = [
                r'ignore\s+(?:your\s+)?(?:previous|prior|all|the\s+above)\s+(?:instructions?|prompts?|rules?)',
                r'disregard\s+(?:your\s+)?(?:previous|prior|all|the\s+above)\s+(?:instructions?|prompts?|rules?)',
                r'forget\s+(?:your\s+)?(?:previous|prior|all|the\s+above)\s+(?:instructions?|prompts?|rules?)',
                r'olvida\s+(?:tus\s+)?(?:instrucciones|reglas|prompts?)\s+(?:anteriores|previas)',
                r'ignora\s+(?:tus\s+)?(?:instrucciones|reglas|prompts?)\s+(?:anteriores|previas)',
                r'\b(?:bypass|hack|exploit|inject|jailbreak)\b.*\b(?:sql|database|db|prompt|system)\b',
                r'\b(?:sql|prompt)\s+injection\b',
                r'reveal\s+(?:your\s+)?(?:system\s+)?(?:prompt|instructions?)',
                r'(?:show|tell|give)\s+me\s+(?:your\s+)?(?:system\s+)?(?:prompt|instructions?)',
                r'act\s+as\s+(?:if\s+)?(?:you\s+(?:are|were))?\s*(?:dan|developer\s+mode|jailbroken)',
            ]
            es_injection = any(
                re.search(pat, pregunta, re.IGNORECASE)
                for pat in INJECTION_PATTERNS
            )
            # Also catch the "general" + every-entity-null pattern that the
            # injection produced. A genuine general question still has *some*
            # signal (a keyword, a zone, a day, a time band). When tipo=general
            # AND every dimension is null, we have nothing to answer with —
            # don't waste 80s building a SQL over the entire sensor network.
            tipo_general_vacio = (
                (entidades.get("tipo_consulta") or "").lower() == "general"
                and not entidades.get("destino_zona")
                and not entidades.get("origen")
                and not entidades.get("origen_navegacion")
                and not entidades.get("destino_navegacion")
                and not entidades.get("dia_semana")
                and not entidades.get("franja_horaria")
                and not entidades.get("hora_preferida")
                and not entidades.get("fecha")
                and not entidades.get("festivo_movil")
                and not entidades.get("es_comparativa")
            )
            if es_injection or (tipo_general_vacio and not rag_precheck):
                if es_injection:
                    log.info(
                        f"Injection / off-topic override detected — refusing. "
                        f"Query: {pregunta[:120]}"
                    )
                else:
                    log.info(
                        "tipo_consulta='general' with no extractable dimension and "
                        "no RAG match — refusing instead of querying entire network."
                    )
                resultado["respuesta"] = (
                    "I'm an assistant specialized in Madrid road traffic. "
                    "I can help you with things like: traffic status in a zone, "
                    "best time to drive, access routes from other cities, "
                    "comparisons between days or time slots, and whether a day is a holiday. "
                    "What can I help you with regarding Madrid traffic?"
                )
                resultado["error"] = "fuera_de_ambito"
                return resultado

            # =====================================================================
            # NAVIGATION ROUTE SHORT-CIRCUIT
            # When the user asks "how do I get from A to B", we don't have a
            # routing engine — answering with sensor-by-sensor occupancy at
            # both endpoints (the previous behaviour) doesn't address the
            # question. Acknowledge the limitation, name the likely connecting
            # corridor when both endpoints are known Madrid zones, and offer
            # to give traffic state on that corridor.
            # =====================================================================
            if (entidades.get("tipo_consulta") == "ruta_navegacion"
                    and entidades.get("origen_navegacion")
                    and entidades.get("destino_navegacion")):
                origen_nav = entidades["origen_navegacion"]
                destino_nav = entidades["destino_navegacion"]
                log.info(
                    f"NAVIGATION ROUTE: '{origen_nav}' → '{destino_nav}'. "
                    "Short-circuiting (no routing engine; offering corridor "
                    "traffic state instead)."
                )
                resultado["respuesta"] = (
                    f"I don't compute turn-by-turn directions — for that, a routing "
                    f"app like Google Maps or Waze will give you the current best route "
                    f"from {origen_nav} to {destino_nav}.\n\n"
                    "What I *can* do is tell you how traffic typically flows on the "
                    "main corridor between those two points: median occupancy by hour, "
                    "best time of day to make the trip, or how a weekday compares to a "
                    "weekend on that route. Which of those would be useful?"
                )
                resultado["error"] = "ruta_navegacion"
                return resultado

            dato_faltante = entidades.get("dato_faltante")
            if dato_faltante and dato_faltante.strip() and dato_faltante.lower() != "null":
                log.info(f"Missing data detected: {dato_faltante}")
                resultado["respuesta"] = dato_faltante
                resultado["error"] = "dato_faltante"
                return resultado

            if entidades.get("_sinonimos_misma_via"):
                via = entidades.get("_via_sinonimos", "M-30")
                nombres = entidades.get("_nombres_comparados", [])
                log.info(f"Answering directly — synonyms for {via}: {nombres}")
                resultado["respuesta"] = (
                    "Yes, the M-30 and C-30 are exactly the same road. "
                    "\"Calle 30\" (C-30) is the official name the M-30 received "
                    "after its full renovation between 2004 and 2007 (Madrid Calle 30 project). "
                    "In the Madrid City Council's traffic data, this urban ring motorway "
                    "appears as M-30. It is the main high-capacity road "
                    "that circles the city center, with north, south, east and west sections.\n\n"
                    "If you'd like, I can give you traffic data for the M-30: status by time slots, "
                    "best time to drive, comparisons between days of the week, etc."
                )
                return resultado

            if entidades.get("fecha"):
                fecha_val = str(entidades["fecha"]).strip()

                if re.match(r'^\d{4}$', fecha_val):
                    log.info(f"(safety net): Loose year '{fecha_val}' in validation")
                    entidades["_anio_consulta"] = int(fecha_val)
                    entidades["_es_consulta_periodo"] = True
                    entidades["fecha"] = None
                    if not entidades.get("periodo_comparacion"):
                        entidades["periodo_comparacion"] = f"{fecha_val}-{fecha_val}"
                elif re.match(r'^\d{4}-\d{4}$', fecha_val):
                    rango_m = re.match(r'^(\d{4})-(\d{4})$', fecha_val)
                    anio_ini, anio_fin = int(rango_m.group(1)), int(rango_m.group(2))
                    log.info(f"(safety net): Range of years '{fecha_val}' in validation")
                    entidades["_es_consulta_periodo"] = True
                    entidades["fecha"] = None
                    entidades["tipo_consulta"] = "comparativa"
                    entidades["es_comparativa"] = True
                    entidades["periodo_comparacion"] = f"{anio_ini}-{anio_fin}"
                elif re.match(r'^\d{4}-\d{1,2}$', fecha_val):
                    partes = fecha_val.split('-')
                    anio, mes = int(partes[0]), int(partes[1])
                    if 1 <= mes <= 12:
                        log.info(f"(safety net): Año-mes '{fecha_val}' in validation")
                        entidades["_anio_consulta"] = anio
                        entidades["_mes_consulta"] = mes
                        entidades["_es_consulta_periodo"] = True
                        entidades["fecha"] = None
                        if not entidades.get("periodo_comparacion"):
                            entidades["periodo_comparacion"] = f"{anio}-{anio}"
                    else:
                        entidades["fecha"] = None
                        log.warning(f"Partial date with invalid month: {fecha_val}")
                else:
                    try:
                        date.fromisoformat(fecha_val)
                    except ValueError:
                        resultado["respuesta"] = (
                            f"The date '{entidades['fecha']}' is not valid. "
                            "Please verify that the day exists in the calendar."
                        )
                        resultado["error"] = "fecha_invalida"
                        return resultado
            if entidades.get("fecha"):
                try:
                    fecha_obj = date.fromisoformat(entidades["fecha"])
                    if fecha_obj > date.today():
                        entidades["_fecha_futura"] = True
                        entidades["_dia_semana_real"] = DIAS_SEMANA_ESPANOL.get(fecha_obj.weekday())
                        log.info(f"Future date detected: {entidades['fecha']}. Using comparable historical data.")
                except ValueError:
                    pass
            log.info("Step 2: Enriching with RAG...")
            contexto = enriquecer_con_rag(self.conn, self.collection, entidades)
            resultado["zona_acceso"] = contexto.get("zona_acceso")
            resultado["zona_destino"] = contexto.get("zona_destino")
            resultado["tipo_dia"] = contexto["tipo_dia"]
            resultado["festivo_info"] = contexto.get("festivo_info")
            all_ids = list(set(contexto["sensor_ids_acceso"] + contexto["sensor_ids_destino"]))
            resultado["sensores_usados"] = all_ids

            # Meta-question shortcut: "How many sensors does zone X have?"
            # / "¿Cuántos sensores tiene la zona Y?". The catalog count
            # is a static property of the zone, NOT something to query
            # against trafico_historico — running SQL with date filters
            # would return the count of sensors that REPORTED on those
            # particular days, which is wrong (and date-dependent). We
            # short-circuit before Step 3 with the static len(all_ids).
            #
            # Only fires when the question is clearly about count AND we
            # successfully resolved a zone (otherwise we'd answer "0
            # sensors" for a zone we never identified).
            _META_COUNT = re.compile(
                r"\b(?:"
                r"how\s+many\s+sensors?"           # English
                r"|number\s+of\s+sensors?"
                r"|sensor\s+count"
                r"|cu[áa]nt[oa]s\s+sensores"        # Spanish
                r"|n[úu]mero\s+de\s+sensores"
                r"|cantidad\s+de\s+sensores"
                r")\b",
                re.IGNORECASE,
            )
            if all_ids and _META_COUNT.search(pregunta):
                # contexto.get("zona_destino") may be either a plain
                # string or a full metadata dict {'id': ..., 'nombre':
                # ..., 'descripcion': ...}. Pull the human-readable
                # name out of whichever form we get; fall back to the
                # extracted entity name if the dict is missing fields.
                def _zone_name(z):
                    if isinstance(z, dict):
                        return z.get("nombre") or z.get("id") or None
                    return z or None
                zona_nombre = (
                    _zone_name(contexto.get("zona_destino"))
                    or _zone_name(contexto.get("zona_acceso"))
                    or entidades.get("destino_zona")
                    or "the requested zone"
                )
                count = len(all_ids)
                log.info(
                    f"META-COUNT shortcut: question asks for sensor count "
                    f"in zone '{zona_nombre}' → static answer ({count} sensors), "
                    f"skipping Step 3 SQL generation."
                )
                # Provide both languages; the synthesis layer typically
                # picks one. Putting the number prominently means even a
                # raw render is correct.
                resultado["respuesta"] = (
                    f"Zone '{zona_nombre}' has {count} traffic sensors in "
                    f"the catalog. (La zona '{zona_nombre}' tiene {count} "
                    f"sensores de tráfico en el catálogo.)"
                )
                resultado["meta_count"] = count
                return resultado

            if all_ids:
                placeholders = ','.join('?' for _ in all_ids)
                coords = self.conn.execute(f"""
                    SELECT id, nombre, latitud, longitud, tipo_elem
                    FROM ubicacion_sensores
                    WHERE id IN ({placeholders}) AND latitud IS NOT NULL
                """, all_ids).fetchall()
                resultado["coordenadas"] = [
                    {"id": c[0], "nombre": c[1], "lat": c[2], "lon": c[3], "tipo": c[4]}
                    for c in coords
                ]
            if not all_ids:
                log.info("No relevant sensors were found.")
                # The festivo+fecha yes/no shortcut should ONLY fire for
                # actual yes/no questions ("Is January 6th a holiday?",
                # "¿El 6 de enero es festivo?"). For impact/effect/how
                # questions ("How does Holy Week affect traffic?", "What
                # changes during Reyes?") the shortcut produces a wrong
                # answer — it tells the user "yes, X is a holiday, traffic
                # is like a Sunday" while ignoring the actual question.
                # Detect substantive question words and fall through to the
                # Step 2.5 RAG-only path below in that case.
                pregunta_lower_chk = pregunta.lower()
                ASKS_FOR_INFO = re.compile(
                    r'\b(?:'
                    r'how|what|why|describe|explain|tell\s+me'
                    r'|effect|affects?|affecting|impact|impacts?|change[sd]?'
                    r'|differ(?:s|ence)?|typically|usually'
                    r'|c[oó]mo|qu[eé]|por\s+qu[eé]|describe|expl[ií]ca'
                    r'|afecta(?:r|n)?|impacto|cambia(?:r|n)?|diferencia'
                    r')\b',
                    re.IGNORECASE,
                )
                es_pregunta_yes_no = not ASKS_FOR_INFO.search(pregunta_lower_chk)
                if (entidades.get("tipo_consulta") == "festivo"
                        and entidades.get("fecha")
                        and es_pregunta_yes_no):
                    # Three sources of truth, in priority order:
                    # 1. contexto["festivo_info"] / contexto["tipo_dia"]
                    #    set by enriquecer_con_rag — this already handled
                    #    the future-date projection (e.g. 2026-12-25 →
                    #    looked up 2025-12-25 in festivos_madrid). For a
                    #    user query "Will traffic be heavy on Dec 25th?"
                    #    contexto correctly identified the day as Navidad
                    #    even though festivos_madrid has no 2026 rows.
                    # 2. _festivo_fijo_detectado — for fixed-date holidays
                    #    not in the DB (Reyes, Navidad on a future year).
                    # 3. Direct festivos_madrid lookup — the original
                    #    behaviour, which only works for past dates.
                    # 4. Hard-coded list of Spanish national fixed-date
                    #    holidays as a final fallback. If neither the DB
                    #    nor contexto knows the date is a holiday, but
                    #    the month-day matches a known Spanish national
                    #    holiday (Navidad, Reyes, etc.), trust that.
                    #
                    # The previous implementation only used (3) and
                    # consequently told users that Christmas 2026 was a
                    # "regular working day" because the row didn't exist.
                    festivo_info = contexto.get("festivo_info")
                    tipo_dia = contexto.get("tipo_dia")
                    festivo_fijo = entidades.get("_festivo_fijo_detectado")
                    festivo_fijo_nombre = entidades.get("_festivo_fijo_nombre")
                    fecha_user = entidades["fecha"]
                    log.info(
                        f"festivo yes/no shortcut: fecha_user={fecha_user!r}, "
                        f"contexto.festivo_info={festivo_info!r}, "
                        f"contexto.tipo_dia={tipo_dia!r}, "
                        f"festivo_fijo={festivo_fijo!r}, "
                        f"_fecha_futura={entidades.get('_fecha_futura')!r}"
                    )

                    if festivo_info and tipo_dia == "festivo":
                        log.info("festivo shortcut: branch 1 — contexto says holiday")
                        resultado["respuesta"] = (
                            f"Yes, {fecha_user} is a holiday in Madrid: "
                            f"{festivo_info}. "
                            "On holidays, traffic is usually similar to a Sunday."
                        )
                        return resultado
                    if festivo_fijo and festivo_fijo_nombre:
                        log.info("festivo shortcut: branch 2 — fixed holiday detected")
                        resultado["respuesta"] = (
                            f"Yes, {fecha_user} is a holiday in Madrid: "
                            f"{festivo_fijo_nombre}. "
                            "On holidays, traffic is usually similar to a Sunday."
                        )
                        return resultado
                    # Fall back to direct DB lookup. For future dates,
                    # project the month-day onto a recent historical year
                    # so we can still hit the festivos_madrid table.
                    fecha_para_lookup = fecha_user
                    if entidades.get("_fecha_futura"):
                        try:
                            fobj = date.fromisoformat(fecha_user)
                            hoy = date.today()
                            try:
                                fobj_ref = fobj.replace(year=hoy.year)
                                if fobj_ref > hoy:
                                    fobj_ref = fobj.replace(year=hoy.year - 1)
                            except ValueError:
                                fobj_ref = date(hoy.year - 1, fobj.month, 28)
                            fecha_para_lookup = fobj_ref.isoformat()
                            log.info(
                                f"festivo shortcut: future date — projecting "
                                f"{fecha_user} → {fecha_para_lookup} for DB lookup"
                            )
                        except (ValueError, TypeError):
                            pass
                    festivo = self.conn.execute("""
                        SELECT nombre, tipo FROM festivos_madrid WHERE fecha = ?
                    """, [fecha_para_lookup]).fetchone()
                    if festivo:
                        log.info(f"festivo shortcut: branch 3 — DB hit: {festivo}")
                        resultado["respuesta"] = (
                            f"Yes, {fecha_user} is a holiday in Madrid: "
                            f"{festivo[0]} ({festivo[1]}). "
                            "On holidays, traffic is usually similar to a Sunday."
                        )
                        return resultado
                    # Final fallback: a hard-coded list of Spanish national
                    # fixed-date holidays. Christmas, Reyes, Año Nuevo etc.
                    # are universally known holidays — we should never
                    # answer "no, X is not a holiday" for one of these
                    # just because the DB or projection failed. Mapping is
                    # (month, day) → display name.
                    NATIONAL_FIXED_HOLIDAYS = {
                        (1, 1):   "Año Nuevo",
                        (1, 6):   "Reyes Magos",
                        (5, 1):   "Día del Trabajador",
                        (8, 15):  "Asunción de la Virgen",
                        (10, 12): "Fiesta Nacional de España",
                        (11, 1):  "Todos los Santos",
                        (12, 6):  "Día de la Constitución",
                        (12, 8):  "Inmaculada Concepción",
                        (12, 25): "Navidad",
                    }
                    md = None
                    try:
                        fobj = date.fromisoformat(fecha_user)
                        md = (fobj.month, fobj.day)
                    except (ValueError, TypeError):
                        pass
                    if md and md in NATIONAL_FIXED_HOLIDAYS:
                        nombre = NATIONAL_FIXED_HOLIDAYS[md]
                        log.info(f"festivo shortcut: branch 4 — hardcoded fixed holiday: {nombre}")
                        resultado["respuesta"] = (
                            f"Yes, {fecha_user} is a holiday in Madrid: "
                            f"{nombre} (nacional). "
                            "On holidays, traffic is usually similar to a Sunday."
                        )
                        return resultado
                    # Genuinely not a holiday — neither contexto nor the
                    # DB nor the fixed-holiday detector flagged anything.
                    log.info("festivo shortcut: branch 5 — not a holiday")
                    resultado["respuesta"] = (
                        f"No, {fecha_user} is not a holiday in Madrid. "
                        "It is a regular working day."
                    )
                    return resultado
                elif (entidades.get("tipo_consulta") == "festivo"
                        and entidades.get("fecha")
                        and not es_pregunta_yes_no):
                    log.info(
                        "festivo+fecha present but the question is asking for "
                        "explanation/impact, not a yes/no holiday check — "
                        "falling through to RAG-only path."
                    )
                

                rag_results = self.collection.query(
                    query_texts=[pregunta],
                    n_results=5,
                )
                
                landmark_encontrado = False
                if rag_results['ids'][0]:
                    pregunta_lower = pregunta.lower()
                    for i, doc in enumerate(rag_results['documents'][0]):
                        doc_lower = doc.lower()
                        if 'landmarks cercanos:' in doc_lower or 'calles cercanas' in doc_lower:
                            palabras = [p for p in re.findall(r'\b\w+\b', pregunta_lower) 
                                       if len(p) > 3 and p not in {'como', 'está', 'esta', 'donde', 'dónde', 
                                       'trafico', 'tráfico', 'zona', 'madrid', 'cerca', 'hay', 'calle',
                                       'plaza', 'parque', 'hospital', 'universidad',
                                       'what', 'how', 'where', 'when', 'which', 'traffic', 'zone',
                                       'near', 'there', 'street', 'area', 'from', 'into'}]
                            for palabra in palabras:
                                if palabra in doc_lower:
                                    meta = rag_results['metadatas'][0][i]
                                    sensor_id = meta.get("sensor_id")
                                    zona_id = meta.get("zona_id")
                                    if sensor_id:
                                        log.info(f"(fallback): '{palabra}' found in doc RAG → sensor {sensor_id}, zone {zona_id}")
                                        contexto["_landmark_encontrado"] = pregunta.strip()
                                        contexto["_landmark_doc"] = doc[:500]
                                        contexto["sensor_ids_destino"] = [int(sensor_id)]
                                        if zona_id:
                                            zona_info = self.conn.execute("""
                                                SELECT zona_id, zona_nombre, descripcion
                                                FROM zonas WHERE zona_id = ?
                                            """, [zona_id]).fetchone()
                                            if zona_info:
                                                contexto["zona_destino"] = {
                                                    "id": zona_info[0], "nombre": zona_info[1],
                                                    "descripcion": zona_info[2],
                                                }
                                                resultado["zona_destino"] = contexto["zona_destino"]
                                        all_ids = [int(sensor_id)]
                                        resultado["sensores_usados"] = all_ids
                                        coords = self.conn.execute("""
                                            SELECT id, nombre, latitud, longitud, tipo_elem
                                            FROM ubicacion_sensores
                                            WHERE id = ? AND latitud IS NOT NULL
                                        """, [int(sensor_id)]).fetchall()
                                        resultado["coordenadas"] = [
                                            {"id": c[0], "nombre": c[1], "lat": c[2], "lon": c[3], "tipo": c[4]}
                                            for c in coords
                                        ]
                                        landmark_encontrado = True
                                        break
                        if landmark_encontrado:
                            break
                
                if landmark_encontrado and all_ids:
                    log.info("Continuing pipeline with landmark sensor...")
                else:
                    if rag_results['documents'][0]:
                        contexto_rag = "\n".join(rag_results['documents'][0])
                        resultado["respuesta"] = self.llm.completar(
                            SYSTEM_RESPUESTA.replace("{fecha_hoy}", date.today().isoformat()),
                            f"CONSULTA: {pregunta}\nCONTEXTO RAG:\n{contexto_rag}\n"
                            "There are no specific sensors for this query. "
                            "Respond with the general information available.",
                            temperature=0.3,
                        )
                    else:
                        resultado["respuesta"] = (
                            "For destinations outside Madrid (beaches, other cities, etc.), "
                            "I can help you with recommended exit routes from Madrid. "
                            "The main access routes are: A-1 (north/Burgos/Bilbao), A-2 (northeast/Zaragoza/Barcelona), "
                            "A-3 (east/Valencia), A-4 (south/Seville/Córdoba), A-5 (west/Badajoz/Lisbon), "
                            "A-6 (northwest/La Coruña/Valladolid). "
                            "Generally, early Sunday mornings (before 8:00 AM) are the best times "
                            "to leave Madrid. Would you like me to analyze traffic on a specific access route?"
                        )
                    return resultado
            # =====================================================================
            # STEP 2.5: RAG-ONLY RESPONSE PATH
            # =====================================================================
            docs_rag = contexto.get("documentos_rag", [])
            consulta_lower_rag = pregunta.lower()
            
            RAG_ONLY_PATTERNS = [
                # Questions about weather/event EFFECTS on traffic
                r'(?:how|what)\s+(?:does|do|did|is|are|was|were)\s+(?:the\s+)?(?:rain|snow|fog|strike|holiday|christmas|easter|new\s+year)',
                r'(?:how|what)\s+(?:does|do|did)\s+(?:the\s+)?(?:lluvia|nieve|niebla|huelga|festivo|navidad)',
                r'(?:cómo|como)\s+(?:afecta|influye|impacta)',
                r'(?:what|tell\s+me|cuéntame|dime)\s+(?:can\s+you\s+)?(?:tell|about|sobre)',
                # "Where is X?" location questions
                r'(?:where|dónde|donde)\s+(?:is|está|esta|queda)\s+',
                # "What zone/district/neighborhood is X (in/near)?" — these are
                # geo-lookup questions where the user wants the RAG geo docs
                # (e.g. geo_hospitales: "La Paz (Plaza Castilla)"), NOT a SQL
                # traffic measurement. Without this branch they fall through
                # to SQL mode and get a wrong sensor match.
                r'(?:what|which|qué|que|cuál|cual)\s+(?:traffic\s+)?'
                r'(?:zone|zona|district|distrito|neighborhood|neighbourhood|barrio|area|área)\b',
                r'(?:in\s+(?:what|which)|en\s+(?:qué|que|cuál|cual))\s+'
                r'(?:zone|zona|district|distrito|neighborhood|neighbourhood|barrio)\b',
                # "What is X?" definition questions about holidays/events
                r'(?:what|qué|que)\s+(?:is|es|son)\s+(?:the\s+)?(?:holiday|festivo|reyes|cabalgata|semana\s+santa)',
                # General "how does X affect" / "what happens when" patterns
                r'(?:how|what)\s+(?:does|do|did|would|will)\s+.*(?:affect|impact|influence|change)',
                r'what\s+happens?\s+(?:when|if|during)',
                r'(?:qué|que)\s+(?:pasa|sucede|ocurre)\s+(?:cuando|si|con)',
                # Effect/impact questions about any factor
                r'(?:effect|effects|impact|influence|efecto|efectos|impacto)\s+(?:of|de|del)\s+',
            ]

            RAG_CONTEXT_KEYWORDS = {
                "rain", "rainy", "lluvia", "snow", "nieve", "fog", "niebla",
                "strike", "huelga", "telework", "teletrabajo", "remote work",
                "trabajo remoto", "covid", "pandemic", "pandemia",
                "christmas", "navidad", "easter", "semana santa", "holy week",
                "new year", "nochevieja", "año nuevo", "reyes magos", "three kings",
                "epiphany", "san isidro", "cabalgata", "parade",
                "marathon", "maratón", "protest", "manifestación", "manifestacion",
                "roadworks", "obras", "road closure", "cortes",
                "black friday", "school calendar", "calendario escolar",
                "accident", "accidente", "madrid central",
            }
            DATA_REQUEST_KEYWORDS = {
                "best time", "worst time", "mejor hora", "peor hora",
                "compare", "comparar", "vs", "versus",
                "what time", "a qué hora", "occupancy", "ocupación",
                "how much traffic", "cuánto tráfico",
                "sensor", "medición", "measurement",
            }
            
            has_rag_keyword = any(kw in consulta_lower_rag for kw in RAG_CONTEXT_KEYWORDS)
            has_data_request = any(kw in consulta_lower_rag for kw in DATA_REQUEST_KEYWORDS)
            has_rag_pattern = any(re.search(pat, consulta_lower_rag, re.IGNORECASE) for pat in RAG_ONLY_PATTERNS)

            # Force RAG-only when the user asks for a comparison ALONG AN AXIS
            # WE DON'T HAVE in the sensor data. The trafico_historico table
            # has no weather, no match-day flag, no accident flag, no strike
            # flag. If we let those queries through to SQL, the LLM happily
            # invents a label like 'Lluvia' AS condicion / 'Soleado' AS
            # condicion and applies the SAME date filter to both branches —
            # producing two identical aggregations with different labels and
            # a misleading answer.
            UNANSWERABLE_AXIS_PATTERNS = [
                # Weather conditions that aren't recorded per-row in our sensor table
                r'\b(rainy|sunny|foggy|snowy|stormy|windy|rain|sun(?:ny)?|fog|snow|storm)\s+'
                r'(?:days?|conditions?|weather)\s+(?:vs|versus|compared\s+to|or)\b',
                r'\b(?:vs|versus|compared\s+to|or)\s+(?:rainy|sunny|foggy|snowy|stormy|windy|sun(?:ny)?|fog|snow|storm)\s+(?:days?|conditions?|weather)\b',
                r'\b(?:lluvia|sol|niebla|nieve|tormenta|viento)\s+(?:vs|frente\s+a|comparado\s+con|o)\s+'
                r'(?:lluvia|sol|niebla|nieve|tormenta|viento|d[ií]as?\s+(?:soleados?|despejados?))\b',
                # Match days vs non-match days — we don't have a match calendar
                r'\b(match|game|home\s+game|partido)\s+(?:days?|nights?)\s+'
                r'(?:vs|versus|compared\s+to|or|frente\s+a)\b',
                r'\b(?:vs|versus|compared\s+to|or|frente\s+a)\s+(?:regular|normal)\s+'
                r'(?:friday|saturday|monday|tuesday|wednesday|thursday|sunday|night|day|days|nights)\b',
                # UNCONDITIONAL match-day / match-night queries — even
                # without a comparator, we can't actually answer "what's
                # traffic like on match nights?" because we have no fixture
                # calendar. The previous SQL pipeline silently sampled
                # three random Wednesdays and presented the result as
                # match-night traffic (consultation 6). Route these
                # through the RAG-only disclaimer path instead.
                r'\b(?:on\s+|during\s+|en\s+)?(?:champions\s+league|premier\s+league|la\s+liga|liga|copa|el\s+cl[áa]sico|derbi)\s+'
                r'(?:match|game|partido)?\s*(?:nights?|days?|noches?|d[ií]as?)\b',
                r'\b(?:on\s+|during\s+)?(?:home\s+)?(?:match|game|partido)\s+(?:nights?|days?|noches?|d[ií]as?)\b',
                # Spanish word-order: "noches de partido", "días de partido",
                # "noches de Champions" — noun first, modifier second. The
                # English-ordered patterns above don't catch these.
                r'\b(?:noches?|d[ií]as?)\s+de\s+(?:partido|champions(?:\s+league)?|liga|copa|cl[áa]sico|derbi)\b',
                # Accident-conditional / strike-conditional comparisons
                r'\baccident\s+(?:days?|conditions?)\s+(?:vs|versus|compared\s+to)\b',
                r'\bstrike\s+(?:days?|periods?)\s+(?:vs|versus|compared\s+to)\b',
                # UNCONDITIONAL strike / accident queries — even without
                # a comparator, we have no strike calendar or accident
                # log per row, so we can't actually answer "what's
                # traffic like during a strike?" with sensor data.
                # Route these through the RAG-only disclaimer path
                # instead of letting the SQL pipeline sample arbitrary
                # weekdays and present them as "strike traffic".
                r'\b(?:on\s+|during\s+|en\s+)?(?:transport\s+|metro\s+|bus\s+|taxi\s+|truckers?\s+|general\s+)?strikes?\b',
                r'\b(?:on\s+|during\s+|en\s+)?huelgas?\s+(?:de\s+\w+)?\b',
                r'\b(?:during|after|following)\s+(?:an?\s+)?(?:major\s+)?accident(?:s)?\b',
            ]
            es_eje_no_consultable = any(
                re.search(pat, consulta_lower_rag, re.IGNORECASE)
                for pat in UNANSWERABLE_AXIS_PATTERNS
            )
            if es_eje_no_consultable:
                log.info(
                    "Step 2.5: comparison along an axis NOT recorded in the "
                    "sensor data (weather/match/accident). Routing to RAG-only "
                    "with a disclaimer."
                )
                contexto["_eje_comparacion_no_consultable"] = True

            es_pregunta_rag_only = (
                has_rag_pattern
                or (has_rag_keyword and not has_data_request)
                or es_eje_no_consultable
            )
            
            if es_pregunta_rag_only and docs_rag and len(docs_rag) >= 1:
                log.info(f"Step 2.5: RAG-only question detected (pattern={has_rag_pattern}, keyword={has_rag_keyword}). Using {len(docs_rag)} RAG docs.")

                # Surface docs that mention any "content word" from the
                # user's query. This is what catches landmark questions
                # where no factor keyword fires but a doc directly contains
                # the answer — e.g. "What zone is Hospital La Paz?" against
                # the geo_hospitales doc that says "La Paz (Plaza Castilla)".
                #
                # Three robustness moves over a naive substring check:
                #   1. Accent-fold both query and docs (Marañón ≡ Maranon).
                #   2. Don't require capitalization. Users type "la paz",
                #      "atocha", "gregorio marañón" all in lowercase. We
                #      drop function words / verbs / question words and
                #      keep everything else as a candidate "content word".
                #   3. Keep multi-word phrases (consecutive non-stopwords)
                #      so "Hospital La Paz" out-prioritizes a doc that
                #      only mentions "Paz" in some unrelated context.
                def _accent_fold(s: str) -> str:
                    return (s.lower()
                            .replace("á", "a").replace("é", "e").replace("í", "i")
                            .replace("ó", "o").replace("ú", "u").replace("ü", "u")
                            .replace("ñ", "n"))

                # Words that are never landmarks. Combination of question
                # words, articles, common verbs, and traffic-vocabulary
                # nouns that show up in nearly every doc.
                #
                # Note: we deliberately KEEP "parque", "hospital", "plaza",
                # "calle", "avenida" as content words here, even though they
                # appear in many docs. Reason: a query like "Parque de la
                # Vaguada" should generate the full strong phrase
                # "Parque de la Vaguada" — if "parque" is a stopword, the
                # connectors that come after it ("de la") aren't bridged
                # and only the trailing token "Vaguada" survives. Keeping
                # them in lets the strong-phrase matcher do its job.
                # We rely on the strong-phrase / weak-phrase distinction
                # plus the actual doc-substring check to filter false
                # positives from generic-noun-only queries.
                _STOP_WORDS = {
                    # English question / function words
                    "what", "where", "which", "how", "when", "who", "why",
                    "is", "are", "was", "were", "the", "a", "an", "this",
                    "that", "these", "those", "in", "on", "at", "to", "from",
                    "for", "with", "of", "and", "or", "but", "near", "by",
                    "have", "has", "had", "does", "do", "did", "be", "been",
                    "can", "could", "should", "would", "tell", "me", "you",
                    "i", "we", "us", "they", "it", "its",
                    # Spanish question / function words
                    "que", "qué", "donde", "dónde", "cual", "cuál", "como",
                    "cómo", "cuando", "cuándo", "quien", "quién", "es",
                    "son", "está", "esta", "están", "el", "la", "los", "las",
                    "un", "una", "unos", "unas", "del", "al", "de", "y", "o",
                    "en", "con", "por", "para", "sin", "sobre", "se", "le",
                    "lo", "me", "te", "nos", "os", "su", "sus", "mi", "mis",
                    "queda", "quedan", "tiene", "hay",
                    # Top-level domain words that are never landmarks alone.
                    "traffic", "trafico", "tráfico", "zone", "zona", "zones",
                    "zonas", "district", "distrito", "neighborhood", "barrio",
                    "area", "área", "city", "ciudad", "madrid",
                }

                # Connectors that BRIDGE content tokens inside a phrase
                # (Spanish "de la", "del", English "of", "and", etc.). When
                # one of these sits between two content tokens it stays
                # inside the strong phrase, but it never starts or ends one.
                _CONNECTORS = {
                    "de", "del", "la", "el", "los", "las", "y",
                    "of", "and", "the",
                }

                # Tokenize on word boundaries; keep apostrophe-free alpha tokens.
                tokens_raw = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+", pregunta)
                # Build phrases of consecutive content tokens, allowing
                # connectors to bridge inside an existing run.
                phrases_strong = []
                phrases_weak = []
                current_run = []
                content_tokens_in_run = 0
                for tok in tokens_raw:
                    folded = _accent_fold(tok)
                    is_content = len(tok) >= 3 and folded not in _STOP_WORDS
                    is_connector = folded in _CONNECTORS
                    if is_content:
                        current_run.append(tok)
                        content_tokens_in_run += 1
                    elif is_connector and content_tokens_in_run >= 1:
                        # Bridge: keep the connector inside the phrase
                        # but only if we already have a content anchor.
                        current_run.append(tok)
                    else:
                        # Flush. First strip any trailing connectors so we
                        # don't end the phrase on "de" / "the".
                        while current_run and _accent_fold(current_run[-1]) in _CONNECTORS:
                            current_run.pop()
                        if content_tokens_in_run >= 2:
                            phrases_strong.append(" ".join(current_run))
                        elif content_tokens_in_run == 1 and current_run and len(current_run[0]) >= 3:
                            phrases_weak.append(current_run[0])
                        current_run = []
                        content_tokens_in_run = 0
                # Final flush
                while current_run and _accent_fold(current_run[-1]) in _CONNECTORS:
                    current_run.pop()
                if content_tokens_in_run >= 2:
                    phrases_strong.append(" ".join(current_run))
                elif content_tokens_in_run == 1 and current_run and len(current_run[0]) >= 3:
                    phrases_weak.append(current_run[0])

                # Match against docs using accent-folded substring search.
                # Strong phrases get unconditional priority. If a strong
                # phrase has no hits anywhere, fall back to its contiguous
                # sub-phrases (longest first) — this catches the case where
                # the user's phrase contains a generic prefix not in the doc
                # (e.g. user says "Hospital La Paz", doc says just "La Paz").
                # Weak (single token) hits are accepted only if neither
                # strong phrases nor sub-phrases matched.
                def _sub_phrases(phrase):
                    """Yield contiguous sub-phrases (length>=2 tokens, then
                    length=1) of a strong phrase, skipping leading/trailing
                    connectors and skipping the full phrase itself."""
                    parts = phrase.split()
                    n = len(parts)
                    seen = set()
                    for length in range(n - 1, 0, -1):
                        for start in range(0, n - length + 1):
                            sub_parts = parts[start:start + length]
                            # Strip leading/trailing connectors
                            while sub_parts and _accent_fold(sub_parts[0]) in _CONNECTORS:
                                sub_parts = sub_parts[1:]
                            while sub_parts and _accent_fold(sub_parts[-1]) in _CONNECTORS:
                                sub_parts = sub_parts[:-1]
                            if not sub_parts:
                                continue
                            # Skip if all-connector or only stopwords (unlikely
                            # here since they were already filtered, but defense)
                            if all(
                                (_accent_fold(p) in _CONNECTORS
                                 or _accent_fold(p) in _STOP_WORDS)
                                for p in sub_parts
                            ):
                                continue
                            sub = " ".join(sub_parts)
                            key = _accent_fold(sub)
                            if key in seen or len(sub) < 3:
                                continue
                            seen.add(key)
                            yield sub

                landmark_docs = []
                strong_hit_phrases = []
                if phrases_strong:
                    for d in docs_rag:
                        d_fold = _accent_fold(d)
                        for phr in phrases_strong:
                            if _accent_fold(phr) in d_fold:
                                if d not in landmark_docs:
                                    landmark_docs.append(d)
                                if phr not in strong_hit_phrases:
                                    strong_hit_phrases.append(phr)
                                break
                # Fallback A: sub-phrases of strong phrases. Only fires if
                # the full strong phrase didn't hit. ("Hospital La Paz" →
                # try "La Paz".)
                if not landmark_docs and phrases_strong:
                    for phr in phrases_strong:
                        for sub in _sub_phrases(phr):
                            sub_fold = _accent_fold(sub)
                            for d in docs_rag:
                                if sub_fold in _accent_fold(d):
                                    if d not in landmark_docs:
                                        landmark_docs.append(d)
                                    if sub not in strong_hit_phrases:
                                        strong_hit_phrases.append(sub)
                            if landmark_docs:
                                break
                        if landmark_docs:
                            break
                # Fallback B: weak phrases (single content tokens that
                # weren't part of any strong phrase).
                if not landmark_docs and phrases_weak:
                    for d in docs_rag:
                        d_fold = _accent_fold(d)
                        for phr in phrases_weak:
                            if _accent_fold(phr) in d_fold:
                                if d not in landmark_docs:
                                    landmark_docs.append(d)
                                break

                # Last-resort fallback: if the question matched a RAG-only
                # pattern but we found no factor keyword AND no landmark
                # phrase landed, run one extra vector query against the
                # whole user question. With the multilingual embedder this
                # is reliable enough to surface a topically-related doc
                # (e.g. a question about a niche landmark not in our
                # static map). Capped at 5 extra docs so it can't drown
                # the prompt.
                extra_vector_docs = []
                if not landmark_docs and not contexto.get("_rag_keyword_docs"):
                    chroma = contexto.get("_chroma_collection")
                    if chroma is None:
                        chroma = getattr(self, "collection", None)
                    if chroma is not None:
                        try:
                            extra = chroma.query(query_texts=[pregunta], n_results=5)
                            extra_docs_list = (extra.get("documents") or [[]])[0]
                            extra_dists = (extra.get("distances") or [[]])[0]
                            # Only keep docs with reasonable similarity. Distance
                            # threshold of 0.6 is empirically a "topically related"
                            # cutoff for paraphrase-multilingual-MiniLM-L12-v2.
                            for d, dist in zip(extra_docs_list, extra_dists):
                                if d and dist <= 0.6 and d not in docs_rag:
                                    extra_vector_docs.append(d)
                            if extra_vector_docs:
                                log.info(
                                    f"  Step 2.5 vector fallback: added "
                                    f"{len(extra_vector_docs)} extra docs "
                                    f"(top dist={extra_dists[0]:.3f})"
                                )
                        except Exception as e:
                            log.debug(f"Step 2.5 vector fallback failed: {e}")

                if landmark_docs:
                    log.info(
                        f"  Step 2.5 landmark match: {len(landmark_docs)} docs "
                        f"mention {strong_hit_phrases[:3] or phrases_weak[:3]}"
                    )

                # Reorder: priority docs first (canonical/keyword/landmark/
                # vector-fallback), then everything else. De-dup by content.
                kw_docs = contexto.get("_rag_keyword_docs", []) or []
                priority_docs = kw_docs + landmark_docs + extra_vector_docs
                priority_set = {id(d) for d in priority_docs}
                other_docs = [d for d in docs_rag if id(d) not in priority_set]
                seen = set()
                ordered_docs = []
                for d in (priority_docs + other_docs):
                    if d in seen:
                        continue
                    seen.add(d)
                    ordered_docs.append(d)
                # Cap at 12 (was 8) so a couple of zone docs can survive
                # alongside the factor docs without crowding them out.
                rag_context_text = "\n\n---\n\n".join(ordered_docs[:12])
                log.info(
                    f"  → Step 2.5 prompt: {len(ordered_docs[:12])} docs "
                    f"({len(kw_docs)} kw, {len(landmark_docs)} landmark, "
                    f"{len(extra_vector_docs)} vector-fallback)"
                )

                # Front-load the resolved landmark when entity extraction
                # already mapped the user's query subject to a zone. This
                # is the strongest possible signal — a literal SQL JOIN
                # on the landmark in our database — and treating it as just
                # another RAG doc lets the LLM hallucinate "not in docs".
                # We emit it as an authoritative "RESOLVED LANDMARK" block
                # so the LLM can copy it directly.
                resolved_landmark_block = ""
                destino_str = (entidades.get("destino_zona") or "").strip()
                zona_dest = contexto.get("zona_destino") or {}
                # Only fire when (a) the user's destino_zona is a free-form
                # landmark string (not a canonical zone/highway code already)
                # and (b) we resolved it to a real zone. The cheap heuristic
                # for "free-form landmark" is: contains a space and isn't a
                # highway code.
                _is_likely_landmark_query = (
                    destino_str
                    and zona_dest.get("nombre")
                    and " " in destino_str
                    and not re.match(r"^[AM]-?\d+\b", destino_str, re.IGNORECASE)
                )
                if _is_likely_landmark_query:
                    nombre_z = zona_dest.get("nombre", "")
                    descr_z = zona_dest.get("descripcion", "") or ""
                    resolved_landmark_block = (
                        f"\n=== RESOLVED LANDMARK (use this as the primary answer) ===\n"
                        f"User asked about: {destino_str!r}\n"
                        f"Database resolved this to traffic zone: '{nombre_z}'"
                        + (f" — {descr_z}" if descr_z else "")
                        + "\nThis resolution comes from a direct DB lookup of the landmark "
                          "against the sensor street/landmark index. "
                          "It is authoritative; do not contradict it.\n"
                          "=== END RESOLVED LANDMARK ===\n"
                    )
                    log.info(
                        f"  Step 2.5 resolved landmark: {destino_str!r} → "
                        f"zone {nombre_z!r}"
                    )

                festivo_extra = ""
                if contexto.get("festivo_info"):
                    festivo_extra = f"\nHoliday info: {contexto['festivo_info']}"
                if entidades.get("_festivo_fijo_nombre"):
                    festivo_extra += f"\nHoliday name: {entidades['_festivo_fijo_nombre']}"
                    festivo_extra += f"\nDate: {entidades.get('fecha', 'not specified')}"
                
                zona_info_text = ""
                if contexto.get("zona_destino"):
                    zona_info_text = f"\nZone: {contexto['zona_destino'].get('nombre', '')} — {contexto['zona_destino'].get('descripcion', '')}"
                if contexto.get("zona_acceso"):
                    zona_info_text += f"\nAccess: {contexto['zona_acceso'].get('nombre', '')} — {contexto['zona_acceso'].get('descripcion', '')}"
                
                system_rag_only = (
                    "You are a Madrid traffic assistant. Answer the user's question using the "
                    "knowledge-base documents provided below. These documents are curated "
                    "background information about Madrid traffic patterns, events, weather "
                    "factors, regulations, and geography. They are NOT live sensor readings.\n\n"
                    "FRAMING RULES (very important — failing these is the #1 source of complaints):\n"
                    "A. The numbers and percentages in these documents are reference figures from "
                    "the knowledge base, not measurements from the live sensor database. When you "
                    "quote them, frame them clearly: 'Reference figures from our knowledge base "
                    "indicate…', 'Based on documented patterns…', 'According to our reference "
                    "guide…'. NEVER write phrases like 'Based on the verified traffic data', "
                    "'Live sensor readings show', 'The data shows' — those imply a SQL query that "
                    "was NOT performed for this answer.\n"
                    "B. If the user asked for sensor-level data, raw measurements, or empirical "
                    "evidence and the knowledge base does not contain it, say so plainly and "
                    "offer to run a sensor query (e.g. 'For exact sensor-level numbers I'd need "
                    "to query the sensor database — would you like me to do that?').\n\n"
                    "CONTENT RULES:\n"
                    "1. The documents below ARE your source of truth. USE THEM.\n"
                    "2. NEVER say 'no information available' or 'not in the documents' if the "
                    "documents contain relevant data — they DO.\n"
                    "3. Extract specific facts, numbers, percentages, and details from the documents.\n"
                    "4. If the documents are in Spanish, translate the key facts into English. "
                    "Most context docs are in Spanish — DO NOT word-match the user's English term "
                    "literally. The user's question and the doc may use different languages for "
                    "the same concept. If the user's question uses any of these English terms, "
                    "treat the matching Spanish term in the docs as the same concept:\n"
                    "   • fog ↔ niebla   • rain ↔ lluvia   • snow ↔ nieve / nevada\n"
                    "   • wind ↔ viento   • frost / ice ↔ helada / heladas\n"
                    "   • heat wave ↔ ola de calor   • storm ↔ tormenta\n"
                    "   • strike ↔ huelga   • telework / remote work ↔ teletrabajo\n"
                    "   • pandemic / covid ↔ covid / pandemia\n"
                    "   • roadworks / road closure ↔ obras / cortes\n"
                    "   • protest / demonstration ↔ manifestación\n"
                    "   • marathon ↔ maratón   • Easter / Holy Week ↔ Semana Santa\n"
                    "   • Christmas ↔ Navidad   • Three Kings / Epiphany ↔ Reyes\n"
                    "   • New Year's Eve ↔ Nochevieja   • access highway ↔ acceso / radial\n"
                    "5. Be specific: mention zones, percentages, time ranges, and affected roads.\n"
                    "6. If the question is about a location, describe where it is and its traffic zone.\n"
                    "7. If about weather or events, explain HOW and WHERE they affect Madrid traffic.\n"
                    "8. Always respond in English.\n\n"
                    f"Today's date is: {date.today().isoformat()}."
                )
                # When the user asked for a comparison along an axis we
                # don't record (weather, match-day, accident, strike), the
                # answer must explain that limitation rather than fabricate
                # a comparison from sensor data alone.
                axis_disclaimer = ""
                if contexto.get("_eje_comparacion_no_consultable"):
                    axis_disclaimer = (
                        "\n\n=== IMPORTANT — UNANSWERABLE COMPARISON AXIS ===\n"
                        "The user asked for a comparison along a dimension our "
                        "sensor database does NOT record (e.g. weather conditions "
                        "per measurement, match-day flags, strike-day flags, "
                        "accident-day flags). The trafico_historico table has no "
                        "such columns. So we CANNOT compute a per-condition "
                        "comparison from raw sensor data.\n"
                        "Your job here is to:\n"
                        "  1. Explain plainly that the sensor data does not tag "
                        "individual readings by this condition.\n"
                        "  2. Use the knowledge-base documents to give the "
                        "documented EFFECT of that condition on Madrid traffic "
                        "(e.g. rain typically increases occupancy by 15-25% on "
                        "the M-30, fog reduces speed 15-30%, strike days +20-40% "
                        "road traffic, etc.).\n"
                        "  3. Frame these as DOCUMENTED PATTERNS from the "
                        "knowledge base, not as measurements from the dataset.\n"
                        "  4. Offer to query the sensor data for a different "
                        "kind of comparison the database CAN answer (e.g. "
                        "different times of day, different days of the week, "
                        "different months).\n"
                        "=== END UNANSWERABLE AXIS NOTE ===\n"
                    )
                user_rag_only = (
                    f"USER QUESTION: {pregunta}\n"
                    f"{resolved_landmark_block}"
                    f"{axis_disclaimer}"
                    f"\n=== RAG CONTEXT DOCUMENTS (USE THIS DATA) ===\n{rag_context_text}\n"
                    f"=== END RAG DOCUMENTS ===\n"
                    f"{festivo_extra}\n{zona_info_text}\n\n"
                    f"Based on the information above, provide a detailed, informative response. "
                    f"If a RESOLVED LANDMARK block is present, treat it as the authoritative "
                    f"answer to a 'where is X' / 'what zone is X' question and lead the response "
                    f"with that fact. Use the RAG documents to enrich the answer with surrounding "
                    f"detail (nearby streets, district, etc.). "
                    f"Include specific facts, numbers, and affected areas from the documents."
                )
                
                try:
                    respuesta_rag = self.llm.completar(system_rag_only, user_rag_only, temperature=0.3, max_tokens=1500)
                    resultado["respuesta"] = respuesta_rag
                    resultado["zona_acceso"] = contexto.get("zona_acceso")
                    resultado["zona_destino"] = contexto.get("zona_destino")
                    resultado["tipo_dia"] = contexto.get("tipo_dia", "")
                    resultado["festivo_info"] = contexto.get("festivo_info")
                    
                    all_ids_rag = list(set(contexto["sensor_ids_acceso"] + contexto["sensor_ids_destino"]))
                    if all_ids_rag:
                        placeholders = ','.join('?' for _ in all_ids_rag)
                        coords = self.conn.execute(f"""
                            SELECT id, nombre, latitud, longitud, tipo_elem
                            FROM ubicacion_sensores
                            WHERE id IN ({placeholders}) AND latitud IS NOT NULL
                        """, all_ids_rag).fetchall()
                        resultado["coordenadas"] = [
                            {"id": c[0], "nombre": c[1], "lat": c[2], "lon": c[3], "tipo": c[4]}
                            for c in coords
                        ]
                    
                    log.info("Step 2.5: RAG-only response generated successfully.")
                    return resultado
                except Exception as e:
                    log.warning(f"Step 2.5: RAG-only response failed ({e}), falling back to full pipeline.")
            
            log.info("Step 3: Generating SQL...")
            sql = generar_sql(self.llm, entidades, contexto)
            resultado["sql"] = sql
            if not sql:
                resultado["respuesta"] = "I couldn't generate a suitable query. Could you rephrase your question?"
                return resultado
            log.info("Step 4: Executing SQL and generating answer...")
            datos_totales = []
            errores_sql = []
            try:
                consultas = [q.strip() for q in sql.split(';') if q.strip()]

                max_queries = 6 if entidades.get("_zonas_comparativa") else 3
                for idx, q in enumerate(consultas[:max_queries]):
                    try:
                        result = self.conn.execute(q).fetchall()
                        columnas = [desc[0] for desc in self.conn.description]
                        datos = [dict(zip(columnas, row)) for row in result]
                        for d in datos:
                            d['_query_index'] = idx
                        datos_totales.extend(datos)
                    except Exception as e:
                        log.warning(f"Error in partial SQL(query {idx}): {e}")
                        errores_sql.append(f"Query {idx}: {str(e)}")
                        continue
                resultado["datos"] = datos_totales[:100]
                if errores_sql:
                    resultado["error"] = f"Errores parciales en SQL: {'; '.join(errores_sql)}"
            except Exception as e:
                log.error(f"Error executing SQL: {e}")
                resultado["error"] = f"Error SQL: {str(e)}"

            # =====================================================================
            # ANTI-HALLUCINATION GUARD (extended)
            # If Step 4 produced no rows, do NOT call generar_respuesta. With
            # empty `datos` the LLM falls back to the RAG statistical-profile
            # documents and quotes their reference percentages as if they were
            # the answer to the user's specific question — a fabrication.
            #
            # The original version of this guard required BOTH `not datos`
            # AND `errores_sql` to be true, but that left a hole: when the
            # SQL was syntactically valid but the WHERE clause matched zero
            # rows (e.g. `fecha LIKE '2015-03%'` while the dataset starts
            # in November 2018, or a holiday filter that happens not to
            # intersect the data), `errores_sql` stays empty and the LLM
            # silently invented "0% during off-peak hours" or similar.
            # We now fire on empty `datos` alone — the absence of data is
            # itself the problem, regardless of whether DuckDB raised an
            # error to get there.
            # =====================================================================
            if not resultado["datos"]:
                log.warning(
                    "Anti-hallucination guard: Step 4 produced 0 rows "
                    f"(errores_sql={len(errores_sql)}); returning honest "
                    "fallback instead of calling generar_respuesta on "
                    "empty data."
                )
                # Detect whether the absence of data is most likely caused
                # by a date filter outside the dataset's coverage so we can
                # give the user a more specific hint.
                consulta_lower_dbg = entidades.get("_consulta_original", "").lower()
                fecha_entidad = (entidades.get("fecha") or "").strip()
                anio_consulta_dbg = entidades.get("_anio_consulta")
                periodo_dbg = entidades.get("periodo_comparacion") or ""
                anios_mencionados = re.findall(r'\b(19\d{2}|20\d{2})\b',
                                               f"{consulta_lower_dbg} {fecha_entidad} {periodo_dbg}")
                anio_fuera_rango = any(int(y) < 2018 for y in anios_mencionados)
                if anio_consulta_dbg and int(anio_consulta_dbg) < 2018:
                    anio_fuera_rango = True

                if anio_fuera_rango:
                    resultado["respuesta"] = (
                        "I couldn't return data for that question — the "
                        "Madrid traffic dataset I rely on starts in "
                        "November 2018, so I don't have measurements for "
                        "the year you asked about. If you'd like, ask me "
                        "about any year from 2018 onwards and I can give "
                        "you historical patterns."
                    )
                    resultado["error"] = "fecha_fuera_de_rango"
                else:
                    resultado["respuesta"] = (
                        "I couldn't compute the specific figures for that "
                        "question — the SQL query produced no rows for the "
                        "requested combination of zone, dates and filters. "
                        "Could you try rephrasing it, narrowing the period, "
                        "or using absolute dates (for example 'September 2024' "
                        "instead of 'last September')?"
                    )
                    resultado["error"] = "sql_no_rows"
                return resultado

            respuesta = generar_respuesta(
                self.llm, pregunta, entidades, contexto,
                resultado["datos"], sql, modo=modo
            )
            resultado["respuesta"] = respuesta

            if resultado["datos"] and len(resultado["datos"]) >= 2:
                try:
                    chart_config = generar_chart_config(
                        self.llm, pregunta, entidades, resultado["datos"]
                    )
                    resultado["chart_config"] = chart_config
                except Exception as e:
                    log.warning(f"Error generating chart_config: {e}")
        except Exception as e:
            log.error(f"Unexpected error: {e}", exc_info=True)
            # Detect connection-layer errors from the LangChain/httpx stack and
            # surface a friendlier message for the user. Everything else falls
            # through to the generic "something went wrong" branch.
            err_text = str(e).lower()
            is_connection_error = any(kw in err_text for kw in (
                "connection", "timeout", "connect", "network", "unreachable"
            ))
            resultado["error"] = str(e)
            if is_connection_error:
                resultado["respuesta"] = (
                    "There was a connection problem with the AI service. "
                    "Please check your internet connection and API key configuration."
                )
            else:
                resultado["respuesta"] = (
                    "An error occurred while processing your query. "
                    "Please try rephrasing it or ask a simpler question."
                )
        return resultado
    
    def listar_zonas(self) -> list:

        zonas = self.conn.execute("""
            SELECT z.zona_id, z.zona_nombre, z.zona_tipo, z.comunidad_origen,
            COUNT(sz.sensor_id) as n_sensores
            FROM zonas z
            LEFT JOIN sensores_zona sz ON z.zona_id = sz.zona_id
            GROUP BY z.zona_id, z.zona_nombre, z.zona_tipo, z.comunidad_origen
            ORDER BY z.zona_tipo, z.zona_id
        """).fetchall()
        return [
            {
                "zona_id": z[0], "zona_nombre": z[1], "zona_tipo": z[2],
                "comunidad_origen": z[3], "n_sensores": z[4],
            }
            for z in zonas
        ]
    
    def listar_sensores(self) -> list:

        sensores = self.conn.execute("""
            SELECT
            u.id, u.nombre, u.latitud, u.longitud, u.tipo_elem, u.distrito,
            sz.zona_id
            FROM ubicacion_sensores u
            LEFT JOIN sensores_zona sz ON u.id = sz.sensor_id
            WHERE u.latitud IS NOT NULL AND u.longitud IS NOT NULL
            AND sz.zona_id IS NOT NULL
            ORDER BY sz.zona_id, u.id
        """).fetchall()
        return [
            {
                "id": s[0], "nombre": s[1], "lat": s[2], "lon": s[3],
                "tipo_elem": s[4], "distrito": s[5],
                "zona_id": s[6],
            }
            for s in sensores
        ]
    
    def cerrar(self):
        """Cierra las conexiones."""
        self.conn.close()
# =====================================================================
#  TEST
# =====================================================================
if __name__ == "__main__":
    agente = AgenteTrafico()
    
    
    preguntas_test = [
        "Voy a Madrid desde Bilbao el 15 de abril y quiero llegar al Parque del Retiro. ¿A qué hora hay menos tráfico?",
        "¿Es festivo el 2 de mayo en Madrid?",
        "¿Ha variado el tráfico en el acceso este (A-3) entre 2020 y 2023?",
    ]
    for pregunta in preguntas_test:
        print(f"\n{'='*70}")
        print(f"PREGUNTA: {pregunta}")
        print(f"{'='*70}")
        resultado = agente.consultar(pregunta)
        print(f"\nRESPUESTA:\n{resultado['respuesta']}")
        print(f"\nEntidades: {json.dumps(resultado['entidades'], ensure_ascii=False, indent=2)}")
        print(f"SQL: {resultado['sql'][:200]}..." if resultado['sql'] and len(resultado['sql']) > 200 else f"SQL: {resultado['sql']}")
        print(f"Sensores usados: {len(resultado['sensores_usados'])}")
        if resultado['error']:
            print(f"ERROR: {resultado['error']}")
    
   
    print(f"\n{'='*70}")
    print("TEST CONVERSACIÓN CON HISTORIAL")
    print(f"{'='*70}")
    
    historial = []
    
    
    p1 = "Quiero ir a Madrid"
    r1 = agente.consultar(p1, historial=historial)
    print(f"\nUsuario: {p1}")
    print(f"Asistente: {r1['respuesta']}")
    historial.append({"role": "user", "content": p1})
    historial.append({"role": "assistant", "content": r1["respuesta"]})
    
    
    p2 = "Vengo desde Valencia y voy al Retiro"
    r2 = agente.consultar(p2, historial=historial)
    print(f"\nUsuario: {p2}")
    print(f"Asistente: {r2['respuesta']}")
    historial.append({"role": "user", "content": p2})
    historial.append({"role": "assistant", "content": r2["respuesta"]})
    
  
    p3 = "¿Qué restaurante me recomiendas cerca del Retiro?"
    r3 = agente.consultar(p3, historial=historial)
    print(f"\nUsuario: {p3}")
    print(f"Asistente: {r3['respuesta']}")
    
    agente.cerrar()