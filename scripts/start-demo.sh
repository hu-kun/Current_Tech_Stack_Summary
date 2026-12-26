#!/usr/bin/env bash
# One disposable, published facts database per boot. No TCP listener for PostgreSQL.
set -euo pipefail
umask 077
export TECHSTACK_CONFIG=config/us_boards.yaml TECHSTACK_PUBLIC_DEMO=false TECHSTACK_PUBLIC_FACTS=1
export DEEPSEEK_API_KEY="" TECHSTACK_EMBEDDING_BACKEND=hashing
export PYTHON_DOTENV_DISABLED=1
private_dir="$(mktemp -d /tmp/skill-lab.XXXXXXXX)"
export PGDATA="$private_dir/data"
export TECHSTACK_DATABASE_URL="postgresql+psycopg://postgres@/postgres?host=$private_dir"
export TECHSTACK_PROFILE="$private_dir/no-profile"
child=""
cleanup() {
  if [[ -n "$child" ]]; then
    kill -TERM "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
  fi
  pg_ctl -D "$PGDATA" -m fast -w stop >/dev/null 2>&1 || true
  rm -rf -- "$private_dir"
}
trap cleanup EXIT
trap 'exit 0' TERM INT
initdb --encoding=UTF8 --locale=C --auth-local=peer --auth-host=reject >/dev/null
cat >> "$PGDATA/postgresql.conf" <<EOF
listen_addresses = ''
unix_socket_directories = '$private_dir'
unix_socket_permissions = 0700
shared_buffers = '16MB'
max_connections = 24
work_mem = '1MB'
statement_timeout = '5s'
EOF
pg_ctl -D "$PGDATA" -l "$private_dir/pg.log" -w start
alembic upgrade head
python -m techstack.public_positions
export PGOPTIONS="-c default_transaction_read_only=on"
uvicorn techstack.web:app --host 0.0.0.0 --port "${PORT:-10000}" --no-access-log --limit-concurrency 16 &
child=$!
wait "$child"
