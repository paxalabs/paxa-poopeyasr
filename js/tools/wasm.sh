#!/bin/sh
# Builds wasm/kernels.c into src/kernels.ts, the module as base64. Needs
# a clang with the wasm32 target (Homebrew's llvm; Apple's has none) and
# a wasm linker: LLD=wasm-ld, or rust-lld from a Rust toolchain.
set -eu
cd "$(dirname "$0")/.."
CLANG=${CLANG:-clang}
LLD=${LLD:-wasm-ld}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"$CLANG" --target=wasm32 -O3 -msimd128 -ffreestanding -nostdlib -Wall -Werror -c wasm/kernels.c -o "$tmp/kernels.o"
case "$LLD" in *rust-lld) flavor="-flavor wasm" ;; *) flavor="" ;; esac
# shellcheck disable=SC2086
"$LLD" $flavor --no-entry --import-memory --stack-first -z stack-size=65536 --export=__heap_base \
  --strip-debug "$tmp/kernels.o" -o "$tmp/kernels.wasm"
{
  echo "// Built from wasm/kernels.c by tools/wasm.sh; do not edit."
  printf 'export const KERNELS: string = "%s";\n' "$(base64 < "$tmp/kernels.wasm" | tr -d '\n')"
} > src/kernels.ts
wc -c < "$tmp/kernels.wasm"
