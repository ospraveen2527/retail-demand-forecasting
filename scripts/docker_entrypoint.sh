#!/usr/bin/env sh
set -e
if [ ! -f models/bundle.joblib ]; then
  echo "No model bundle found - building one (data -> features -> bundle)..."
  python scripts/run_pipeline.py serve
fi
exec "$@"
