#!/usr/bin/env bash
# Reproducible container smoke test for the Skill Lab public demo.
# Requires Docker; runs against an isolated disposable PostgreSQL container on
# a private Docker network and never publishes the database port to the host.
set -euo pipefail

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not available; cannot run the container smoke test." >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PROJECT="techstack-ci-smoke-$$"
IMAGE="${SMOKE_IMAGE:-techstack-ci-smoke:local}"
NETWORK="${PROJECT}-net"
DB_CONTAINER="${PROJECT}-db"
APP_CONTAINER="${PROJECT}-app"
HOST_PORT="${SMOKE_PORT:-18080}"
DATABASE_URL="postgresql+psycopg://techstack:techstack@db:5432/techstack"
MARKER="CI_SMOKE_SECRET_7f2b"
WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/techstack-ci-smoke.XXXXXX")"

cleanup() {
  docker rm -fv "$APP_CONTAINER" "$DB_CONTAINER" >/dev/null 2>&1 || true
  docker network rm "$NETWORK" >/dev/null 2>&1 || true
  rm -rf "$WORKDIR"
}
trap cleanup EXIT

echo "==> Building container image ($IMAGE)"
docker build -t "$IMAGE" "$REPO_ROOT"

echo "==> Starting isolated private database (no published host port)"
docker network create "$NETWORK" >/dev/null
docker run -d --name "$DB_CONTAINER" --network "$NETWORK" --network-alias db \
  -e POSTGRES_DB=techstack -e POSTGRES_USER=techstack -e POSTGRES_PASSWORD=techstack \
  pgvector/pgvector:pg16 >/dev/null
for _ in $(seq 1 60); do
  if docker exec "$DB_CONTAINER" pg_isready -h 127.0.0.1 -U techstack -d techstack >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
docker exec "$DB_CONTAINER" pg_isready -h 127.0.0.1 -U techstack -d techstack >/dev/null

run_app_cmd() {
  docker run --rm --network "$NETWORK" \
    -e TECHSTACK_DATABASE_URL="$DATABASE_URL" \
    -e TECHSTACK_CONFIG=config/boards.yaml \
    -e TECHSTACK_PUBLIC_DEMO=true \
    -e DEEPSEEK_API_KEY= \
    "$IMAGE" "$@"
}

echo "==> Applying migrations in the built image"
run_app_cmd alembic upgrade head
run_app_cmd alembic check

echo "==> Seeding demo twice; second run must be an idempotent no-op"
SEED_ONE="$WORKDIR/seed1.json"
SEED_TWO="$WORKDIR/seed2.json"
run_app_cmd techstack demo-seed --json > "$SEED_ONE"
run_app_cmd techstack demo-seed --json > "$SEED_TWO"
python3 - "$SEED_ONE" "$SEED_TWO" <<'PY'
import json, sys
one = json.load(open(sys.argv[1], encoding="utf-8"))
two = json.load(open(sys.argv[2], encoding="utf-8"))
assert one["already_seeded"] is False, one
assert two["already_seeded"] is True, two
assert one["snapshot"]["snapshot_id"] == two["snapshot"]["snapshot_id"]
assert one["snapshot"]["provenance"] == "synthetic_demo"
assert one["snapshot"]["fixture_id"] == "skilllab-demo-v1"
print("seed idempotency OK:", one["snapshot"]["snapshot_id"])
PY

echo "==> Starting public-demo container on 127.0.0.1:$HOST_PORT"
docker run -d --name "$APP_CONTAINER" --network "$NETWORK" \
  -p "127.0.0.1:${HOST_PORT}:8000" \
  -e TECHSTACK_DATABASE_URL="$DATABASE_URL" \
  -e TECHSTACK_CONFIG=config/boards.yaml \
  -e TECHSTACK_PUBLIC_DEMO=true \
  -e DEEPSEEK_API_KEY= \
  "$IMAGE" >/dev/null
BASE="http://127.0.0.1:${HOST_PORT}"
for _ in $(seq 1 60); do
  if curl -fsS "$BASE/healthz" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
curl -fsS "$BASE/healthz" >/dev/null

echo "==> Verifying synthetic provenance and POST-only private forms"
SEEDED="$(curl -fsS "$BASE/compare")"
grep -Fq "Synthetic demo snapshot" <<< "$SEEDED"
grep -Fq "skilllab-demo-v1" <<< "$SEEDED"
grep -Fq "not collected market data" <<< "$SEEDED"
COVERAGE="$(curl -fsS "$BASE/api/snapshots/1/coverage")"
python3 - "$COVERAGE" <<'PY'
import json, sys
body = json.loads(sys.argv[1])
assert body["synthetic"] is True
assert body["provenance_code"] == "synthetic_demo"
assert body["fixture_id"] == "skilllab-demo-v1"
print("coverage provenance OK")
PY

# Exercise the same URL-encoded forms used by a browser. Check the database
# snapshot and the built-in acceptance fixture independently.
curl -fsS -D "$WORKDIR/seeded_headers.txt" -o "$WORKDIR/seeded.html" \
  "$BASE/compare" --data-urlencode "snapshot_id=1" \
  --data-urlencode "reported=Python, SQL" \
  --data-urlencode "trial=Docker" --data-urlencode "trial=RAG"
grep -qi "^cache-control: no-store" "$WORKDIR/seeded_headers.txt"
grep -Fq "skilllab-demo-v1" "$WORKDIR/seeded.html"
grep -Fq "3 of 3" "$WORKDIR/seeded.html"
grep -Fq "2 of 2" "$WORKDIR/seeded.html"
grep -Fq "Changed posting IDs: 3, 4" "$WORKDIR/seeded.html"

SAMPLE_HEADERS="$WORKDIR/sample_headers.txt"
curl -fsS -D "$SAMPLE_HEADERS" -o "$WORKDIR/sample.html" \
  -X POST "$BASE/compare" \
  --data-urlencode "mode=sample" \
  --data-urlencode "reported=Python, SQL" \
  --data-urlencode "trial=Docker" \
  --data-urlencode "trial=RAG" \
  --data-urlencode "apply=1"
grep -qi "cache-control: no-store" "$SAMPLE_HEADERS"
if grep -qi "^location:" "$SAMPLE_HEADERS"; then
  echo "POST /compare returned an unexpected redirect" >&2
  exit 1
fi
grep -q "Sample mode." "$WORKDIR/sample.html"
grep -q "2 of 2" "$WORKDIR/sample.html"
grep -q "Changed posting IDs: A1, B1" "$WORKDIR/sample.html"

MARKER_HEADERS="$WORKDIR/learning_headers.txt"
curl -fsS -D "$MARKER_HEADERS" -o "$WORKDIR/learning.html" \
  -X POST "$BASE/learning" \
  --data-urlencode "skills=${MARKER}, SQL" \
  --data-urlencode "role=AI Engineer" \
  --data-urlencode "years=2"
grep -qi "cache-control: no-store" "$MARKER_HEADERS"
if grep -qi "^location:" "$MARKER_HEADERS"; then
  echo "POST /learning returned an unexpected redirect" >&2
  exit 1
fi
grep -q "Synthetic demo data." "$WORKDIR/learning.html"

echo "==> Checking captured container logs for personal input or query leaks"
docker logs "$APP_CONTAINER" > "$WORKDIR/container.log" 2>&1
python3 - "$WORKDIR/container.log" "$MARKER" <<'PY'
import sys
log = open(sys.argv[1], encoding="utf-8", errors="replace").read()
marker = sys.argv[2]
for needle in (marker, "reported=", "skills=", "q="):
    assert needle not in log, "private request data detected in container log"
print("container log privacy OK")
PY

echo "==> CI container smoke test passed"
