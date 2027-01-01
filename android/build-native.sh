#!/bin/bash

set -euo pipefail
unset CDPATH

abs_path() {
    local p="$1"
    if [[ "$p" == /* ]]; then
        printf '%s\n' "$p"
    else
        printf '%s/%s\n' "$(pwd -P)" "$p"
    fi
}

readonly ROOT_DIRECTORY="$(cd -P -- "$(dirname "$0")/.." && pwd -P)"
readonly OUTPUT_DIRECTORY="$(abs_path "${1:?usage: build-native.sh OUTPUT_DIRECTORY [arm64-v8a|x86_64 ...]}")"
shift
if [[ "$#" -gt 0 ]]; then
    readonly ABIS=("$@")
else
    readonly ABIS=(arm64-v8a x86_64)
fi
readonly RAW_NDK_DIRECTORY="${ANDROID_NDK_ROOT:-${ANDROID_NDK_HOME:-}}"
readonly NDK_API_LEVEL=35
readonly EXPECTED_RUST_VERSION="${RUNEVOX_RUST_VERSION:-1.101.0}"
# Check and build with the same compiler, including rustup directory overrides.
readonly BUILD_RUSTC="${RUSTC:-${CARGO_BUILD_RUSTC:-rustc}}"

if [[ "$EXPECTED_RUST_VERSION" != "any" ]]; then
    if ! ACTUAL_RUST_VERSION="$(cd -P -- "$ROOT_DIRECTORY" && "$BUILD_RUSTC" --version | awk '{print $2}')"; then
        echo "cannot check $BUILD_RUSTC (set RUSTC or install Rust $EXPECTED_RUST_VERSION)" >&2
        exit 1
    fi
    if [[ "$ACTUAL_RUST_VERSION" != "$EXPECTED_RUST_VERSION" ]]; then
        echo "expected rustc $EXPECTED_RUST_VERSION, found ${ACTUAL_RUST_VERSION:-unknown} (override with RUNEVOX_RUST_VERSION)" >&2
        exit 1
    fi
fi

if [[ -z "$RAW_NDK_DIRECTORY" ]]; then
    echo "ANDROID_NDK_ROOT or ANDROID_NDK_HOME must identify the Android NDK" >&2
    exit 1
fi
readonly NDK_DIRECTORY="$(abs_path "$RAW_NDK_DIRECTORY")"

case "$(uname -s)-$(uname -m)" in
    Linux-x86_64)
        readonly NDK_HOST=linux-x86_64
        ;;
    Darwin-x86_64|Darwin-arm64)
        readonly NDK_HOST=darwin-x86_64
        ;;
    *)
        echo "unsupported Android NDK build host" >&2
        exit 1
        ;;
esac

readonly TOOLCHAIN="$NDK_DIRECTORY/toolchains/llvm/prebuilt/$NDK_HOST/bin"
readonly MANIFEST="$ROOT_DIRECTORY/Cargo.toml"
if [[ -n "${CARGO_TARGET_DIR:-}" ]]; then
    readonly TARGET_DIRECTORY="$(abs_path "$CARGO_TARGET_DIR")"
else
    readonly TARGET_DIRECTORY="$ROOT_DIRECTORY/target"
fi

# Use CARGO_ENCODED_RUSTFLAGS (0x1f-separated) so an inherited empty/custom
# CARGO_ENCODED_RUSTFLAGS cannot override path sanitization, and paths containing
# spaces remain intact as single arguments. Remap CARGO_HOME explicitly too so
# registry sources outside $HOME never leak host paths.
# Put more specific prefixes (ROOT_DIRECTORY, EFFECTIVE_CARGO_HOME) after HOME
# because rustc applies the last matching --remap-path-prefix rule. Canonicalize
# CARGO_HOME first so a relative CARGO_HOME also remaps its absolute registry path.
RAW_CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}"
if [[ -d "$RAW_CARGO_HOME" ]]; then
    EFFECTIVE_CARGO_HOME="$(cd -P -- "$RAW_CARGO_HOME" && pwd -P)"
else
    EFFECTIVE_CARGO_HOME="$(abs_path "$RAW_CARGO_HOME")"
fi
readonly EFFECTIVE_CARGO_HOME
ENCODED_RUSTFLAGS="$(printf '%s\x1f%s\x1f%s\x1f%s\x1f%s\x1f%s\x1f%s\x1f%s\x1f%s' \
    "--remap-path-prefix=$HOME=/build" \
    "--remap-path-prefix=$EFFECTIVE_CARGO_HOME=/cargo" \
    "--remap-path-prefix=$ROOT_DIRECTORY=/src" \
    "-C" \
    "strip=symbols" \
    "-C" \
    "link-arg=-Wl,-z,max-page-size=16384" \
    "-C" \
    "link-arg=-Wl,-z,common-page-size=16384")"
readonly ENCODED_RUSTFLAGS

build_abi() {
    local abi="$1"
    local rust_target
    local linker_var
    local clang_prefix

    case "$abi" in
        arm64-v8a)
            rust_target="aarch64-linux-android"
            linker_var="CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER"
            clang_prefix="aarch64-linux-android"
            ;;
        x86_64)
            rust_target="x86_64-linux-android"
            linker_var="CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER"
            clang_prefix="x86_64-linux-android"
            ;;
        *)
            echo "unsupported Android ABI: $abi (expected arm64-v8a or x86_64)" >&2
            exit 1
            ;;
    esac

    (
        cd -P -- "$ROOT_DIRECTORY"
        env "$linker_var=$TOOLCHAIN/${clang_prefix}${NDK_API_LEVEL}-clang" \
            RUSTC="$BUILD_RUSTC" \
            CARGO_HOME="$EFFECTIVE_CARGO_HOME" \
            CARGO_ENCODED_RUSTFLAGS="$ENCODED_RUSTFLAGS" \
            cargo build \
            --manifest-path "$MANIFEST" \
            --target-dir "$TARGET_DIRECTORY" \
            --release \
            --locked \
            --package runevox-android \
            --target "$rust_target"
    )

    local out_dir="$OUTPUT_DIRECTORY/$abi"
    local out_lib="$out_dir/librunevox_android.so"
    mkdir -p "$out_dir"
    # Downstream distributions of librunevox_android.so must package LICENSE and CREDITS
    # from the repository root alongside the binary (e.g. under APK assets/licenses/).
    install -m 755 \
        "$TARGET_DIRECTORY/$rust_target/release/librunevox_android.so" \
        "$out_lib"

    "$TOOLCHAIN/llvm-strip" --strip-all "$out_lib"

    # Verify 16 KB ELF LOAD segment alignment required for Android 15+ 16 KB page-size devices.
    local bad_align
    bad_align="$("$TOOLCHAIN/llvm-readelf" -lW "$out_lib" \
        | awk '$1 == "LOAD" && $NF != "0x4000" { print }')"
    if [[ -n "$bad_align" ]]; then
        echo "error: $out_lib does not have 16 KB (0x4000) LOAD alignment:" >&2
        echo "$bad_align" >&2
        exit 1
    fi
}

for abi in "${ABIS[@]}"; do
    build_abi "$abi"
done
