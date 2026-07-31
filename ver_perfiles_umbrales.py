#!/usr/bin/env python3
"""Muestra los perfiles estadísticos y umbrales almacenados en ChromaDB."""

import os
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

import chromadb

CHROMA_PATH = os.environ.get("CHROMA_PATH", os.path.join(os.path.dirname(__file__), "data", "chroma_db"))

client = chromadb.PersistentClient(path=CHROMA_PATH)
col = client.get_collection("sensores_madrid")

# --- Perfiles estadísticos ---
perfiles = col.get(where={"tipo": "perfil_estadistico"}, include=["documents", "metadatas"])
print("=" * 80)
print(f"  PERFILES ESTADÍSTICOS ({len(perfiles['ids'])} documentos)")
print("=" * 80)
for i, (doc_id, texto, meta) in enumerate(zip(perfiles['ids'], perfiles['documents'], perfiles['metadatas'])):
    print(f"\n--- #{i+1} ID: {doc_id} | zona_id: {meta.get('zona_id', '?')} ---")
    print(texto)

# --- Umbrales ---
umbrales = col.get(where={"tipo": "umbral"}, include=["documents", "metadatas"])
print("\n" + "=" * 80)
print(f"  UMBRALES DE CONGESTIÓN ({len(umbrales['ids'])} documentos)")
print("=" * 80)
for i, (doc_id, texto, meta) in enumerate(zip(umbrales['ids'], umbrales['documents'], umbrales['metadatas'])):
    print(f"\n--- #{i+1} ID: {doc_id} | zona_id: {meta.get('zona_id', '?')} | tipo_elem: {meta.get('tipo_elem', '?')} ---")
    print(texto)
