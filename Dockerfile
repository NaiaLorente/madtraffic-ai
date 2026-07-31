# Use a standard Python image
FROM python:3.12-slim

# Set the working directory
WORKDIR /app

# Copy the requirements file first to take advantage of caching.
# requirements-app.txt is deliberately a subset of requirements.txt: only
# what app.py/agent.py actually import at runtime (no geopandas/shapely/etc,
# which are only used by offline data-prep scripts and would just add build
# fragility + image size here for no benefit).
COPY requirements-app.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements-app.txt

# Copy the rest of the application code
COPY . .

# Use the remote (HF Inference API) embedding backend instead of loading
# PyTorch + the model in-process — saves ~700MB+ RAM, which matters on
# memory-constrained free hosting tiers. Requires HF_TOKEN to be set at
# deploy time (a free, basic "Read" token — see README).
ENV RAG_EMBEDDING_BACKEND=remote

# Expose the default port (actual bound port is dynamic, see CMD)
EXPOSE 8000

# Fetch the pre-built DuckDB/ChromaDB data from the HF dataset if it isn't
# already baked into the image or mounted via a volume, then start the app.
# $PORT is injected by the host (Render, Cloud Run, ...); falls back to 8000
# for local/HF-Spaces-style runs where it isn't set.
CMD ["sh", "-c", "python fetch_data.py && uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]