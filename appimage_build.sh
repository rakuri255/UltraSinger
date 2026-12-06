#!/usr/bin/env bash
#
# Build a self-contained UltraSinger AppImage.
#
# The AppImage bundles:
#   - a relocatable CPython (python-build-standalone, fetched by uv)
#   - every Python dependency, pinned exactly as in uv.lock
#   - PyTorch (CUDA 12.8 build by default, or CPU-only with --cpu)
#   - static ffmpeg/ffprobe builds (unless --no-ffmpeg)
#   - the UltraSinger sources from src/
#
# Output: dist/UltraSinger_<version>-<arch>.AppImage
#     or: dist/UltraSinger_<version>-cpu-<arch>.AppImage   (with --cpu)
#
# Only curl, tar, xz, sha256sum and a C compiler (for packages that ship
# only as source) are needed on the build machine; uv and appimagetool are
# downloaded into the build directory if they are not already available.

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

VARIANT="cuda"
BUNDLE_FFMPEG=1
CLEAN=0
SMOKE_TEST=1
BUILD_DIR="$PROJECT_DIR/build/appimage"
OUT_DIR="$PROJECT_DIR/dist"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
ARCH="$(uname -m)"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --cpu               Bundle CPU-only PyTorch (much smaller AppImage)
  --cuda              Bundle CUDA 12.8 PyTorch (default)
  --no-ffmpeg         Do not bundle ffmpeg; use the host's ffmpeg at runtime
  --python VERSION    Python version to bundle (default: $PYTHON_VERSION)
  --build-dir DIR     Working directory (default: build/appimage)
  --output-dir DIR    Where the AppImage is written (default: dist)
  --no-test           Skip the smoke test of the assembled AppDir
  --clean             Delete the build directory (including download and
                      package caches) before building
  -h, --help          Show this help

Environment:
  FFMPEG_TARBALL      Override the BtbN FFmpeg-Builds tarball name
                      (default: the newest ffmpeg-nX.Y-latest-*-gpl release)
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --cpu)        VARIANT="cpu" ;;
        --cuda)       VARIANT="cuda" ;;
        --no-ffmpeg)  BUNDLE_FFMPEG=0 ;;
        --python)     PYTHON_VERSION="${2:?--python needs a version}"; shift ;;
        --build-dir)  BUILD_DIR="$(realpath -m "${2:?--build-dir needs a directory}")"; shift ;;
        --output-dir) OUT_DIR="$(realpath -m "${2:?--output-dir needs a directory}")"; shift ;;
        --no-test)    SMOKE_TEST=0 ;;
        --clean)      CLEAN=1 ;;
        -h|--help)    usage; exit 0 ;;
        *)            echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

log()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31mError:\033[0m %s\n' "$*" >&2; exit 1; }
warn() { printf '\033[1;33mWarning:\033[0m %s\n' "$*" >&2; }

for tool in curl tar xz sha256sum; do
    command -v "$tool" >/dev/null || die "'$tool' is required but not installed."
done

case "$ARCH" in
    x86_64)  FFMPEG_ARCH="linux64" ;;
    aarch64) FFMPEG_ARCH="linuxarm64" ;;
    *)       die "Unsupported architecture: $ARCH" ;;
esac

# --- Version --------------------------------------------------------------
VERSION="$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' "$PROJECT_DIR/pyproject.toml" | head -n1)"
[ -n "$VERSION" ] || die "Could not read the version from pyproject.toml"

SETTINGS_VERSION="$(sed -n 's/^ *APP_VERSION: *str *= *"\([^"]*\)".*/\1/p' "$PROJECT_DIR/src/Settings.py" | head -n1)"
if [ -n "$SETTINGS_VERSION" ] && [ "$SETTINGS_VERSION" != "$VERSION" ]; then
    warn "pyproject.toml says $VERSION but src/Settings.py APP_VERSION says $SETTINGS_VERSION; using $VERSION."
fi

if [ "$VARIANT" = "cpu" ]; then
    APPIMAGE_NAME="UltraSinger_${VERSION}-cpu-${ARCH}.AppImage"
else
    APPIMAGE_NAME="UltraSinger_${VERSION}-${ARCH}.AppImage"
fi
OUTPUT="$OUT_DIR/$APPIMAGE_NAME"

# --- Build directories ----------------------------------------------------
if [ "$CLEAN" = 1 ]; then
    log "Removing $BUILD_DIR"
    rm -rf "$BUILD_DIR"
fi

DOWNLOADS="$BUILD_DIR/downloads"
TOOLS="$BUILD_DIR/tools"
APPDIR="$BUILD_DIR/UltraSinger.AppDir"
mkdir -p "$DOWNLOADS" "$TOOLS" "$OUT_DIR" "$BUILD_DIR/tmp"

# Keep every temporary and cached file inside the build directory: the
# CUDA build handles several GB, more than a small /tmp can hold.
export TMPDIR="$BUILD_DIR/tmp"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$BUILD_DIR/cache/uv}"
export UV_PYTHON_INSTALL_DIR="$BUILD_DIR/cache/python"
export UV_LINK_MODE=copy
export UV_PYTHON_PREFERENCE=only-managed
export UV_NO_PROGRESS=1

echo "UltraSinger version : $VERSION"
echo "Variant             : $VARIANT"
echo "Architecture        : $ARCH"
echo "Python              : $PYTHON_VERSION"
echo "Bundle ffmpeg       : $([ "$BUNDLE_FFMPEG" = 1 ] && echo yes || echo no)"
echo "Build directory     : $BUILD_DIR"
echo "Output              : $OUTPUT"

# --- uv -------------------------------------------------------------------
if command -v uv >/dev/null; then
    UV="$(command -v uv)"
elif [ -x "$TOOLS/uv/uv" ]; then
    UV="$TOOLS/uv/uv"
else
    log "Installing uv into $TOOLS/uv"
    curl -LsSf https://astral.sh/uv/install.sh \
        | env UV_INSTALL_DIR="$TOOLS/uv" UV_NO_MODIFY_PATH=1 sh
    UV="$TOOLS/uv/uv"
fi
"$UV" --version

# --- appimagetool and the AppImage runtime ---------------------------------
APPIMAGETOOL="$TOOLS/appimagetool-$ARCH.AppImage"
RUNTIME="$TOOLS/runtime-$ARCH"
if [ ! -x "$APPIMAGETOOL" ]; then
    log "Downloading appimagetool"
    curl -fL --retry 3 -o "$APPIMAGETOOL.part" \
        "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-$ARCH.AppImage"
    chmod +x "$APPIMAGETOOL.part"
    mv "$APPIMAGETOOL.part" "$APPIMAGETOOL"
fi
if [ ! -f "$RUNTIME" ]; then
    log "Downloading AppImage runtime"
    curl -fL --retry 3 -o "$RUNTIME.part" \
        "https://github.com/AppImage/type2-runtime/releases/download/continuous/runtime-$ARCH"
    mv "$RUNTIME.part" "$RUNTIME"
fi

# --- Fresh AppDir ---------------------------------------------------------
log "Preparing $APPDIR"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" \
         "$APPDIR/usr/share/ultrasinger" \
         "$APPDIR/usr/share/doc/ultrasinger" \
         "$APPDIR/usr/share/applications" \
         "$APPDIR/usr/share/icons/hicolor/scalable/apps"

# --- Relocatable Python ---------------------------------------------------
log "Fetching standalone Python $PYTHON_VERSION"
"$UV" python install "$PYTHON_VERSION"
# Look in the build's own install dir rather than asking 'uv python find',
# which would prefer a project .venv (possibly built on the system Python).
PY_SRC_PREFIX="$(find "$UV_PYTHON_INSTALL_DIR" -mindepth 1 -maxdepth 1 -type d \
    -name "cpython-${PYTHON_VERSION}*-linux-${ARCH}-gnu" | sort -V | tail -n1)"
[ -n "$PY_SRC_PREFIX" ] && [ -x "$PY_SRC_PREFIX/bin/python3" ] \
    || die "Could not find the standalone Python $PYTHON_VERSION in $UV_PYTHON_INSTALL_DIR"

cp -a "$PY_SRC_PREFIX/." "$APPDIR/usr/python/"
PY="$APPDIR/usr/python/bin/python3"
PY_MM="$("$PY" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
PY_STDLIB="$APPDIR/usr/python/lib/python$PY_MM"
# This interpreter is private to the AppImage; let uv install into it.
rm -f "$PY_STDLIB/EXTERNALLY-MANAGED"
# Drop CPython's own test suite (unused, ~30 MB).
rm -rf "$PY_STDLIB/test" "$PY_STDLIB/idlelib/idle_test"
echo "Bundled $("$PY" --version) from $PY_SRC_PREFIX"

# --- Python dependencies (exactly as locked) ------------------------------
log "Exporting locked requirements from uv.lock"
REQS="$BUILD_DIR/requirements.txt"
"$UV" export --project "$PROJECT_DIR" --locked --no-dev --extra linux \
    --no-emit-project --no-hashes --no-annotate --no-header \
    --output-file "$REQS" >/dev/null \
    || die "uv export failed. If pyproject.toml changed, run 'uv lock' first."

if [ "$VARIANT" = "cpu" ]; then
    TORCH_PINS="$(grep -oE '^(torch|torchaudio|torchvision)==[^ ;]+' "$REQS" || true)"
    [ -n "$TORCH_PINS" ] || die "Could not find torch pins in the exported requirements"
    # Leave out the CUDA build of torch and everything that only it needs.
    grep -vE '^(torch|torchaudio|torchvision|triton|nvidia-[A-Za-z0-9_.-]+)==' "$REQS" > "$REQS.cpu"
    mv "$REQS.cpu" "$REQS"
fi

log "Installing $(grep -c '^[A-Za-z0-9]' "$REQS") locked packages"
# --no-deps: the exported list is already the complete, resolved closure.
"$UV" pip install --python "$PY" --no-deps --compile-bytecode -r "$REQS"

if [ "$VARIANT" = "cpu" ]; then
    log "Installing CPU-only PyTorch ($(echo $TORCH_PINS))"
    # shellcheck disable=SC2086 # intentional word splitting of the pins
    "$UV" pip install --python "$PY" --no-deps --compile-bytecode \
        --index-url https://download.pytorch.org/whl/cpu $TORCH_PINS
fi

"$PY" - "$VARIANT" <<'EOF'
import sys, torch
variant = sys.argv[1]
print(f"PyTorch {torch.__version__}, CUDA build: {torch.version.cuda}")
if variant == "cuda" and not torch.version.cuda:
    sys.exit("Expected a CUDA build of PyTorch")
if variant == "cpu" and torch.version.cuda:
    sys.exit("Expected a CPU-only build of PyTorch")
EOF

# Console scripts were written with absolute shebangs pointing into the build
# directory. Point them at whichever python3 is first on PATH, which AppRun
# makes the bundled one.
log "Making console scripts relocatable"
APPDIR_PY_RE="$(printf '%s' "$APPDIR/usr/python/bin/python" | sed 's/[][\.*^$|/]/\\&/g')"
grep -rlIF "$APPDIR" "$APPDIR/usr/python/bin" 2>/dev/null | while read -r script; do
    sed -i \
        -e "1s|^#!${APPDIR_PY_RE}[0-9.]*\$|#!/usr/bin/env python3|" \
        -e "s|\"${APPDIR_PY_RE}[0-9.]*\"|python3|g" \
        "$script"
done

# --- ffmpeg ---------------------------------------------------------------
if [ "$BUNDLE_FFMPEG" = 1 ]; then
    log "Fetching static ffmpeg"
    FFMPEG_BASE="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest"
    curl -fsSL --retry 3 -o "$DOWNLOADS/ffmpeg-checksums.sha256" "$FFMPEG_BASE/checksums.sha256"
    if [ -z "${FFMPEG_TARBALL:-}" ]; then
        FFMPEG_TARBALL="$(grep -oE "ffmpeg-n[0-9.]+-latest-${FFMPEG_ARCH}-gpl-[0-9.]+\.tar\.xz" \
            "$DOWNLOADS/ffmpeg-checksums.sha256" | sort -V | tail -n1)"
    fi
    [ -n "$FFMPEG_TARBALL" ] || die "No ffmpeg release build found for $FFMPEG_ARCH"
    FFMPEG_SHA="$(awk -v f="$FFMPEG_TARBALL" '$2 == f {print $1}' "$DOWNLOADS/ffmpeg-checksums.sha256")"
    [ -n "$FFMPEG_SHA" ] || die "No checksum published for $FFMPEG_TARBALL"

    # The 'latest' builds are refreshed regularly: reuse a cached tarball
    # only while it still matches the published checksum.
    if ! echo "$FFMPEG_SHA  $DOWNLOADS/$FFMPEG_TARBALL" | sha256sum -c --status 2>/dev/null; then
        echo "Downloading $FFMPEG_TARBALL"
        curl -fL --retry 3 -o "$DOWNLOADS/$FFMPEG_TARBALL" "$FFMPEG_BASE/$FFMPEG_TARBALL"
        echo "$FFMPEG_SHA  $DOWNLOADS/$FFMPEG_TARBALL" | sha256sum -c - \
            || die "Checksum mismatch for $FFMPEG_TARBALL"
    fi

    FFMPEG_DIR="${FFMPEG_TARBALL%.tar.xz}"
    rm -rf "$BUILD_DIR/ffmpeg"
    mkdir -p "$BUILD_DIR/ffmpeg"
    tar -xJf "$DOWNLOADS/$FFMPEG_TARBALL" -C "$BUILD_DIR/ffmpeg"
    install -m 755 "$BUILD_DIR/ffmpeg/$FFMPEG_DIR/bin/ffmpeg"  "$APPDIR/usr/bin/ffmpeg"
    install -m 755 "$BUILD_DIR/ffmpeg/$FFMPEG_DIR/bin/ffprobe" "$APPDIR/usr/bin/ffprobe"
    mkdir -p "$APPDIR/usr/share/doc/ffmpeg"
    cp "$BUILD_DIR/ffmpeg/$FFMPEG_DIR/LICENSE.txt" "$APPDIR/usr/share/doc/ffmpeg/" 2>/dev/null || true
    echo "$FFMPEG_TARBALL" > "$APPDIR/usr/share/doc/ffmpeg/SOURCE"
    "$APPDIR/usr/bin/ffmpeg" -hide_banner -version | head -n1
fi

# --- UltraSinger itself ---------------------------------------------------
log "Copying UltraSinger sources"
tar -C "$PROJECT_DIR" \
    --exclude='__pycache__' --exclude='*.pyc' --exclude='*~' --exclude='*.orig' \
    --exclude='src/output' \
    -cf - src | tar -C "$APPDIR/usr/share/ultrasinger" -xf -
"$PY" -m compileall -q "$APPDIR/usr/share/ultrasinger/src"
for doc in LICENSE README.md ReleaseNotes.md; do
    [ -f "$PROJECT_DIR/$doc" ] && cp "$PROJECT_DIR/$doc" "$APPDIR/usr/share/doc/ultrasinger/"
done
echo "$VERSION ($VARIANT)" > "$APPDIR/usr/share/ultrasinger/VERSION"

# --- AppRun ---------------------------------------------------------------
cat > "$APPDIR/AppRun" <<'EOF'
#!/bin/sh
# UltraSinger AppImage entry point.
# The working directory is left alone, so relative paths and the default
# output folder behave as they do when running src/UltraSinger.py directly.
HERE="$(dirname "$(readlink -f "$0")")"

export PATH="$HERE/usr/bin:$HERE/usr/python/bin:$PATH"
export PYTHONNOUSERSITE=1          # ignore ~/.local site-packages
export PYTHONDONTWRITEBYTECODE=1   # the AppImage is read-only
unset PYTHONHOME PYTHONPATH

# Use the host's CA bundle for HTTPS (YouTube, model downloads); fall back to
# certifi's bundle shipped inside the AppImage.
if [ -z "${SSL_CERT_FILE:-}" ]; then
    for ca in /etc/ssl/certs/ca-certificates.crt \
              /etc/pki/tls/certs/ca-bundle.crt \
              /etc/ssl/ca-bundle.pem \
              /etc/ssl/cert.pem; do
        if [ -r "$ca" ]; then SSL_CERT_FILE="$ca"; break; fi
    done
    if [ -z "${SSL_CERT_FILE:-}" ]; then
        SSL_CERT_FILE="$(ls "$HERE"/usr/python/lib/python3*/site-packages/certifi/cacert.pem 2>/dev/null | head -n1)"
    fi
    [ -n "$SSL_CERT_FILE" ] && export SSL_CERT_FILE
fi

exec "$HERE/usr/python/bin/python3" "$HERE/usr/share/ultrasinger/src/UltraSinger.py" "$@"
EOF
chmod 755 "$APPDIR/AppRun"
ln -s ../../AppRun "$APPDIR/usr/bin/UltraSinger"

# --- Desktop entry and icon -----------------------------------------------
cat > "$APPDIR/ultrasinger.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=UltraSinger
GenericName=Karaoke Song Creator
Comment=Create UltraStar karaoke files from audio files
Exec=UltraSinger --interactive
Icon=ultrasinger
Terminal=true
Categories=AudioVideo;Audio;
X-AppImage-Version=$VERSION
EOF
cp "$APPDIR/ultrasinger.desktop" "$APPDIR/usr/share/applications/"

cat > "$APPDIR/ultrasinger.svg" <<'EOF'
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <rect width="256" height="256" rx="48" fill="#1b2a4a"/>
  <rect x="100" y="40" width="56" height="104" rx="28" fill="#f5c542"/>
  <path d="M76 116v8a52 52 0 0 0 104 0v-8" fill="none" stroke="#f5c542" stroke-width="12" stroke-linecap="round"/>
  <path d="M128 176v32M96 212h64" stroke="#f5c542" stroke-width="12" stroke-linecap="round"/>
</svg>
EOF
cp "$APPDIR/ultrasinger.svg" "$APPDIR/usr/share/icons/hicolor/scalable/apps/"
ln -s ultrasinger.svg "$APPDIR/.DirIcon"

# --- Smoke test -----------------------------------------------------------
if [ "$SMOKE_TEST" = 1 ]; then
    log "Smoke test: UltraSinger -h"
    # -h only prints help, but only after every module has been imported,
    # so a missing dependency fails here.
    if ! (cd "$BUILD_DIR/tmp" && env -i HOME="$HOME" PATH=/usr/bin:/bin \
            "$APPDIR/AppRun" -h > "$BUILD_DIR/smoke-test.log" 2>&1); then
        cat "$BUILD_DIR/smoke-test.log" >&2
        die "Smoke test failed (log: $BUILD_DIR/smoke-test.log)"
    fi
    grep -m1 "UltraSinger Version" "$BUILD_DIR/smoke-test.log" || true
fi

# --- Build the AppImage ---------------------------------------------------
log "Building $APPIMAGE_NAME (this takes a while for multi-GB bundles)"
rm -f "$OUTPUT"
ARCH="$ARCH" APPIMAGE_EXTRACT_AND_RUN=1 "$APPIMAGETOOL" \
    --no-appstream --runtime-file "$RUNTIME" \
    "$APPDIR" "$OUTPUT"
chmod 755 "$OUTPUT"

log "Done"
echo "AppImage: $OUTPUT ($(du -h "$OUTPUT" | cut -f1))"
echo
echo "Run it like:"
echo "  $OUTPUT -i 'https://youtu.be/...'"
echo "  $OUTPUT -i song.mp3 -o /path/to/output"
echo "  $OUTPUT --interactive"
