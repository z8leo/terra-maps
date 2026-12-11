#!/usr/bin/env bash
# Build the Rust engine to WASM and generate JS bindings into web/pkg.
# Installs wasm-bindgen-cli automatically, matching the wasm-bindgen version
# Cargo resolved (the CLI and the library must be the exact same version).
set -euo pipefail
cd "$(dirname "$0")"
PROFILE=${1:-release}

rustup target add wasm32-unknown-unknown >/dev/null 2>&1 || true
cargo build -p alp-web --target wasm32-unknown-unknown --profile "$PROFILE"

WB_VERSION=$(cargo metadata --format-version 1 --locked 2>/dev/null \
  | python3 -c 'import json,sys; print(next(p["version"] for p in json.load(sys.stdin)["packages"] if p["name"]=="wasm-bindgen"))')
if [ "$(wasm-bindgen --version 2>/dev/null | awk '{print $2}')" != "$WB_VERSION" ]; then
  echo "Installing wasm-bindgen-cli $WB_VERSION (must match the wasm-bindgen crate)..."
  cargo install wasm-bindgen-cli --version "$WB_VERSION" --locked
fi

DIR=$([ "$PROFILE" = dev ] && echo debug || echo "$PROFILE")
wasm-bindgen --target web --no-typescript --out-dir web/pkg "target/wasm32-unknown-unknown/$DIR/alp_web.wasm"
ls -la web/pkg
