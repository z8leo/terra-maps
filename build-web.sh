#!/usr/bin/env bash
# Build the Rust engine to WASM and generate JS bindings into web/pkg.
set -euo pipefail
cd "$(dirname "$0")"
PROFILE=${1:-release}
cargo build -p alp-web --target wasm32-unknown-unknown --profile "$PROFILE"
DIR=$([ "$PROFILE" = dev ] && echo debug || echo "$PROFILE")
wasm-bindgen --target web --no-typescript --out-dir web/pkg "target/wasm32-unknown-unknown/$DIR/alp_web.wasm"
ls -la web/pkg
