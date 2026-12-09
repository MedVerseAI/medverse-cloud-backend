# MedVerse Cloud Backend

FastAPI + PostgreSQL (`pgvector`) backend for MedVerse VR, Web Viewer, and AI Tutor.

## Quick Start (Local Docker)

1. Copy the example environment file:
   ```bash
   cp .env.example .env
   ```

2. Start the API and PostgreSQL (`pgvector`) containers:
   ```bash
   docker compose up --build
   ```

3. Run database migrations (creates all tables):
   ```bash
   docker compose exec api alembic upgrade head
   ```

4. Seed `manifest.json` into the database:
   ```bash
   docker compose exec api python -m scripts.seed_manifest
   ```

5. Open in browser:
   - Health check: `http://localhost:8000/health`
   - Interactive API docs: `http://localhost:8000/docs`

## Run Tests
```bash
docker compose exec api pytest -v
```