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
# Needed on the build machine: bash 4+, GNU coreutils/findutils/grep/sed,
# awk, tar, xz, curl, and a C compiler with libc headers (some dependencies,
# e.g. pyhyphen, are only published as source). Roughly 30 GB of free disk
# (10 GB with --cpu). uv, Python, ffmpeg and appimagetool are downloaded into
# the build directory; nothing is installed system-wide and sudo is not used.

# Checked with POSIX syntax only, so 'sh appimage_build.sh' fails cleanly.
if [ -z "${BASH_VERSION:-}" ]; then
    echo "Error: run this script with bash, e.g. ./appimage_build.sh" >&2
    exit 1
fi

set -Eeuo pipefail
shopt -s inherit_errexit 2>/dev/null || true

# --- Output helpers -------------------------------------------------------
if [ -t 1 ]; then C_LOG=$'\033[1;36m'; C_LOG_END=$'\033[0m'; else C_LOG=""; C_LOG_END=""; fi
if [ -t 2 ]; then C_ERR=$'\033[1;31m'; C_WARN=$'\033[1;33m'; C_END=$'\033[0m'; else C_ERR=""; C_WARN=""; C_END=""; fi

log()  { printf '\n%s==> %s%s\n' "$C_LOG" "$*" "$C_LOG_END"; }
warn() { printf '%sWarning:%s %s\n' "$C_WARN" "$C_END" "$*" >&2; }
die()  { printf '%sError:%s %s\n' "$C_ERR" "$C_END" "$*" >&2; exit 1; }

# Any failure that is not handled explicitly is still reported, with the
# line and the command, before the script exits.
# shellcheck disable=SC2317,SC2329 # invoked via trap
on_error() {
    local status=$1 line=$2 cmd=$3
    # Inside a subshell or command substitution: let the parent report it.
    [ "$BASH_SUBSHELL" -eq 0 ] || exit "$status"
    printf '%sError:%s command failed with exit status %s at line %s:\n    %s\n' \
        "$C_ERR" "$C_END" "$status" "$line" "$cmd" >&2
    exit "$status"
}
trap 'on_error $? $LINENO "$BASH_COMMAND"' ERR

CLEANUP_FILES=()
# shellcheck disable=SC2317,SC2329 # invoked via trap
cleanup() {
    local status=$?
    if [ "${#CLEANUP_FILES[@]}" -gt 0 ]; then
        rm -f -- "${CLEANUP_FILES[@]}" 2>/dev/null || true
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'printf "\n" >&2; warn "Interrupted."; exit 130' INT TERM

# --- Required tools (checked before anything uses them) -------------------
[ "${BASH_VERSINFO[0]}" -ge 4 ] || die "bash 4 or newer is required (found $BASH_VERSION)."

MISSING=()
for tool in curl tar xz sha256sum sed grep awk find xargs sort head tail cut tr od \
            du df stat install readlink realpath cp mv rm ln chmod mkdir uname id ls env; do
    command -v "$tool" >/dev/null 2>&1 || MISSING+=("$tool")
done
[ "${#MISSING[@]}" -eq 0 ] \
    || die "Required tools are missing: ${MISSING[*]}. Install them with your package manager."
printf '1\n' | sort -V >/dev/null 2>&1 \
    || die "'sort -V' is not supported; GNU coreutils is required."

# --- Options --------------------------------------------------------------
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

VARIANT="cuda"
BUNDLE_FFMPEG=1
CLEAN=0
SMOKE_TEST=1
BUILD_DIR="$PROJECT_DIR/build/appimage"
OUT_DIR="$PROJECT_DIR/dist"
PY_REQUEST="3.12"
UV_PIN="0.13.13"   # uv version installed when no recent-enough uv is on PATH

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --cpu               Bundle CPU-only PyTorch (much smaller AppImage)
  --cuda              Bundle CUDA 12.8 PyTorch (default; x86_64 only)
  --no-ffmpeg         Do not bundle ffmpeg; use the host's ffmpeg at runtime
  --python VERSION    Python version to bundle (default: $PY_REQUEST)
  --build-dir DIR     Working directory (default: build/appimage)
  --output-dir DIR    Where the AppImage is written (default: dist)
  --no-test           Skip the smoke test of the assembled AppDir
  --clean             Empty the build directory (including download and
                      package caches) before building
  -h, --help          Show this help

Environment:
  FFMPEG_TARBALL      Override the BtbN FFmpeg-Builds tarball name
                      (default: the newest ffmpeg-nX.Y-latest-*-gpl release)
  MIN_FREE_GB         Override the free-disk-space requirement (0 disables)
  CC, CXX             C/C++ compiler used for packages built from source
EOF
}

need_arg() {
    if [ $# -lt 2 ] || [ -z "$2" ]; then die "Option $1 needs a value."; fi
}

while [ $# -gt 0 ]; do
    case "$1" in
        --cpu)        VARIANT="cpu" ;;
        --cuda)       VARIANT="cuda" ;;
        --no-ffmpeg)  BUNDLE_FFMPEG=0 ;;
        --python)     need_arg "$@"; PY_REQUEST="$2"; shift ;;
        --build-dir)  need_arg "$@"; BUILD_DIR="$2"; shift ;;
        --output-dir) need_arg "$@"; OUT_DIR="$2"; shift ;;
        --no-test)    SMOKE_TEST=0 ;;
        --clean)      CLEAN=1 ;;
        -h|--help)    usage; exit 0 ;;
        *)            printf 'Unknown option: %s\n\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

# Resolve symlinks in the default paths too, so the checks below compare real
# locations.
BUILD_DIR="$(realpath -m -- "$BUILD_DIR")"
OUT_DIR="$(realpath -m -- "$OUT_DIR")"

[ "$(id -u)" -ne 0 ] || warn "Running as root: the build directory will be owned by root."

# --- Project sanity -------------------------------------------------------
for f in pyproject.toml uv.lock src/UltraSinger.py; do
    [ -f "$PROJECT_DIR/$f" ] || die "$PROJECT_DIR/$f not found; is this the UltraSinger project?"
done

ARCH="$(uname -m)"
case "$ARCH" in
    x86_64)  FFMPEG_ARCH="linux64" ;;
    aarch64) FFMPEG_ARCH="linuxarm64" ;;
    *)       die "Unsupported architecture: $ARCH (x86_64 and aarch64 are supported)." ;;
esac
if [ "$VARIANT" = "cuda" ] && [ "$ARCH" != "x86_64" ]; then
    die "The CUDA build is only available for x86_64. Use --cpu on $ARCH."
fi

# --- Versions -------------------------------------------------------------
VERSION="$(sed -n '/^\[project\]/,/^\[/{s/^version[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p}' \
    "$PROJECT_DIR/pyproject.toml" | head -n1)"
[ -n "$VERSION" ] || die "Could not read the version from the [project] section of pyproject.toml."
[[ $VERSION =~ ^[A-Za-z0-9._+-]+$ ]] || die "Unexpected characters in the version: '$VERSION'."

SETTINGS_VERSION="$(sed -n 's/^[[:space:]]*APP_VERSION:[[:space:]]*str[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' \
    "$PROJECT_DIR/src/Settings.py" 2>/dev/null | head -n1 || true)"
if [ -n "$SETTINGS_VERSION" ] && [ "$SETTINGS_VERSION" != "$VERSION" ]; then
    warn "pyproject.toml says $VERSION but src/Settings.py APP_VERSION says $SETTINGS_VERSION; using $VERSION."
fi

[[ $PY_REQUEST =~ ^3\.([0-9]+)(\.[0-9]+)?$ ]] \
    || die "--python must look like 3.12 or 3.12.7 (got '$PY_REQUEST')."
PY_REQ_MINOR="${BASH_REMATCH[1]}"
REQUIRES_PYTHON="$(sed -n 's/^requires-python[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' \
    "$PROJECT_DIR/pyproject.toml" | head -n1)"
RE_LOWER='>=[[:space:]]*3\.([0-9]+)'
RE_UPPER='<[[:space:]]*3\.([0-9]+)'
if [[ $REQUIRES_PYTHON =~ $RE_LOWER ]] && [ "$PY_REQ_MINOR" -lt "${BASH_REMATCH[1]}" ]; then
    die "Python $PY_REQUEST does not satisfy requires-python '$REQUIRES_PYTHON'."
fi
if [[ $REQUIRES_PYTHON =~ $RE_UPPER ]] && [ "$PY_REQ_MINOR" -ge "${BASH_REMATCH[1]}" ]; then
    die "Python $PY_REQUEST does not satisfy requires-python '$REQUIRES_PYTHON'."
fi

if [ "$VARIANT" = "cpu" ]; then
    APPIMAGE_NAME="UltraSinger_${VERSION}-cpu-${ARCH}.AppImage"
else
    APPIMAGE_NAME="UltraSinger_${VERSION}-${ARCH}.AppImage"
fi
OUTPUT="$OUT_DIR/$APPIMAGE_NAME"

# --- Build directory safety -----------------------------------------------
case "$BUILD_DIR/" in
    "$PROJECT_DIR/src/"*) die "--build-dir must not be inside src/ (it would be bundled into the AppImage)." ;;
esac
case "$PROJECT_DIR/" in
    "$BUILD_DIR/"*) die "--build-dir must not be the project directory or one of its parents." ;;
esac
case "$OUT_DIR/" in
    "$PROJECT_DIR/src/"*) die "--output-dir must not be inside src/ (it would be bundled into the next AppImage)." ;;
    "$BUILD_DIR/"*) die "--output-dir must not be the build directory or inside it (its contents are deleted by builds and --clean)." ;;
esac

# The build directory is wiped and rewritten in places, so only use one that
# this script created (it leaves a marker file; older versions of the script
# did not, but always created UltraSinger.AppDir) or that is empty.
MARKER="$BUILD_DIR/.ultrasinger-appimage-build"
if [ -e "$BUILD_DIR" ]; then
    [ -d "$BUILD_DIR" ] || die "$BUILD_DIR exists and is not a directory."
    if [ ! -e "$MARKER" ] && [ ! -d "$BUILD_DIR/UltraSinger.AppDir" ] \
        && [ -n "$(find "$BUILD_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
        die "$BUILD_DIR is not empty and was not created by this script; choose another --build-dir."
    fi
fi

mkdir -p -- "$BUILD_DIR" "$OUT_DIR" 2>/dev/null \
    || die "Cannot create $BUILD_DIR or $OUT_DIR."
[ -w "$BUILD_DIR" ] || die "$BUILD_DIR is not writable."
[ -w "$OUT_DIR" ]   || die "$OUT_DIR is not writable."
: > "$MARKER"

# Only one build per build directory at a time. Taken before anything in the
# directory is deleted.
LOCK="$BUILD_DIR/.lock"
if command -v flock >/dev/null 2>&1; then
    exec 9>"$LOCK"
    flock -n 9 || die "Another build is already using $BUILD_DIR."
fi

if [ "$CLEAN" = 1 ]; then
    log "Emptying $BUILD_DIR"
    # The lock file must survive: if it were deleted, another build could
    # create and lock a new one while this build still holds the old one. The
    # marker stays so that an interrupted --clean can be run again.
    find "$BUILD_DIR" -mindepth 1 -maxdepth 1 \
        ! -name "${LOCK##*/}" ! -name "${MARKER##*/}" \
        -exec rm -rf -- {} +
fi

DOWNLOADS="$BUILD_DIR/downloads"
TOOLS="$BUILD_DIR/tools"
APPDIR="$BUILD_DIR/UltraSinger.AppDir"
mkdir -p "$DOWNLOADS" "$TOOLS" "$BUILD_DIR/tmp"

# Keep every temporary and cached file inside the build directory: the
# CUDA build handles several GB, more than a small /tmp can hold.
export TMPDIR="$BUILD_DIR/tmp"

# Binaries are run from the build directory, so it must allow execution.
printf '#!/bin/sh\nexit 0\n' > "$TMPDIR/exec-test"
chmod +x "$TMPDIR/exec-test"
"$TMPDIR/exec-test" 2>/dev/null \
    || die "Cannot run programs from $BUILD_DIR (noexec mount?); choose another --build-dir."

# --- Disk space -----------------------------------------------------------
free_gb() { df -Pk -- "$1" | awk 'NR == 2 { print int($4 / 1048576) }'; }
if [ "$VARIANT" = "cuda" ]; then NEED_GB=30; IMAGE_GB=6; else NEED_GB=10; IMAGE_GB=2; fi
if [ -d "$BUILD_DIR/cache" ]; then
    # Caches from an earlier build already hold part of what is needed.
    CACHED_GB="$(du -sk -- "$BUILD_DIR/cache" | awk '{ print int($1 / 1048576) }')"
    NEED_GB=$(( NEED_GB - CACHED_GB > 8 ? NEED_GB - CACHED_GB : 8 ))
fi
if [ -n "${MIN_FREE_GB:-}" ]; then
    [[ $MIN_FREE_GB =~ ^[0-9]+$ ]] || die "MIN_FREE_GB must be a whole number of GB (got '$MIN_FREE_GB')."
    NEED_GB="$MIN_FREE_GB"; IMAGE_GB="$MIN_FREE_GB"
fi
HAVE_GB="$(free_gb "$BUILD_DIR")"
if [ "$HAVE_GB" -lt "$NEED_GB" ]; then
    die "Only ${HAVE_GB} GB free for $BUILD_DIR; the $VARIANT build needs about ${NEED_GB} GB. \
Free some space, use --build-dir on another disk, or set MIN_FREE_GB=0 to skip this check."
fi
if [ "$(stat -c %d -- "$OUT_DIR")" != "$(stat -c %d -- "$BUILD_DIR")" ] \
    && [ "$(free_gb "$OUT_DIR")" -lt "$IMAGE_GB" ]; then
    die "Not enough free space in $OUT_DIR for the AppImage (about ${IMAGE_GB} GB)."
fi

# --- C compiler -----------------------------------------------------------
export CC="${CC:-cc}"
command -v "${CC%% *}" >/dev/null 2>&1 \
    || die "No C compiler ('$CC') found. Some dependencies are built from source. Install one: \
Debian/Ubuntu: build-essential; Fedora: gcc; Arch: base-devel; openSUSE: gcc."
printf 'int main(void) { return 0; }\n' > "$TMPDIR/cc-test.c"
read -r -a CC_CMD <<< "$CC"   # CC may include flags, e.g. "gcc -m64"
"${CC_CMD[@]}" "$TMPDIR/cc-test.c" -o "$TMPDIR/cc-test" >/dev/null 2>&1 \
    || die "The C compiler '$CC' cannot build a test program; are the C library headers \
installed? (Debian/Ubuntu: build-essential / libc6-dev)"
if [ -z "${CXX:-}" ] && command -v c++ >/dev/null 2>&1; then export CXX=c++; fi

# --- Environment hygiene ----------------------------------------------------
# Settings from the caller's shell must not leak into the bundled Python.
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE VIRTUAL_ENV CONDA_PREFIX \
      UV_PYTHON UV_SYSTEM_PYTHON UV_PROJECT_ENVIRONMENT
export PYTHONNOUSERSITE=1

export UV_CACHE_DIR="${UV_CACHE_DIR:-$BUILD_DIR/cache/uv}"
export UV_PYTHON_INSTALL_DIR="$BUILD_DIR/cache/python"
# Do not add python3.x links to ~/.local/bin.
export UV_PYTHON_INSTALL_BIN=0
export UV_PYTHON_BIN_DIR="$BUILD_DIR/cache/python-bin"
export UV_LINK_MODE=copy

echo "UltraSinger version : $VERSION"
echo "Variant             : $VARIANT"
echo "Architecture        : $ARCH"
echo "Python              : $PY_REQUEST"
if [ "$BUNDLE_FFMPEG" = 1 ]; then echo "Bundle ffmpeg       : yes"; else echo "Bundle ffmpeg       : no"; fi
echo "Build directory     : $BUILD_DIR"
echo "Output              : $OUTPUT"

# --- Downloads ------------------------------------------------------------
download() {
    local url=$1 dest=$2
    CLEANUP_FILES+=("$dest.part")
    curl -fL --retry 3 --retry-delay 5 --connect-timeout 30 -o "$dest.part" "$url" \
        || die "Download failed: $url"
    mv -f -- "$dest.part" "$dest"
}

is_elf() { [ "$(od -An -tx1 -N4 -- "$1" 2>/dev/null | tr -d ' \n')" = "7f454c46" ]; }

# --- uv -------------------------------------------------------------------
uv_recent_enough() {
    local found
    found="$("$1" --version 2>/dev/null | awk '{ print $2 }')" || return 1
    [ -n "$found" ] || return 1
    [ "$(printf '%s\n%s\n' "$UV_PIN" "$found" | sort -V | head -n1)" = "$UV_PIN" ]
}

UV=""
if command -v uv >/dev/null 2>&1 && uv_recent_enough "$(command -v uv)"; then
    UV="$(command -v uv)"
else
    for candidate in "$TOOLS/uv/uv" "$TOOLS/uv/bin/uv"; do
        if [ -x "$candidate" ] && uv_recent_enough "$candidate"; then UV="$candidate"; break; fi
    done
fi
if [ -z "$UV" ]; then
    log "Installing uv $UV_PIN into $TOOLS/uv"
    rm -rf -- "$TOOLS/uv"
    download "https://astral.sh/uv/$UV_PIN/install.sh" "$TOOLS/uv-install.sh"
    # Unmanaged install: no shell profile or PATH changes.
    env UV_UNMANAGED_INSTALL="$TOOLS/uv" UV_NO_MODIFY_PATH=1 sh "$TOOLS/uv-install.sh" \
        || die "The uv installer failed (see output above)."
    for candidate in "$TOOLS/uv/uv" "$TOOLS/uv/bin/uv"; do
        if [ -x "$candidate" ]; then UV="$candidate"; break; fi
    done
    [ -n "$UV" ] || die "The uv installer finished, but no uv binary was found under $TOOLS/uv."
    uv_recent_enough "$UV" || die "The installed uv is older than $UV_PIN."
fi
echo "Using $("$UV" --version) ($UV)"

# --- appimagetool and the AppImage runtime ---------------------------------
APPIMAGETOOL="$TOOLS/appimagetool-$ARCH.AppImage"
RUNTIME="$TOOLS/runtime-$ARCH"
if ! is_elf "$APPIMAGETOOL"; then
    log "Downloading appimagetool"
    download "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-$ARCH.AppImage" \
        "$APPIMAGETOOL"
    is_elf "$APPIMAGETOOL" || { rm -f -- "$APPIMAGETOOL"; die "The downloaded appimagetool is not a program."; }
fi
chmod +x "$APPIMAGETOOL"
if ! is_elf "$RUNTIME"; then
    log "Downloading AppImage runtime"
    download "https://github.com/AppImage/type2-runtime/releases/download/continuous/runtime-$ARCH" "$RUNTIME"
    is_elf "$RUNTIME" || { rm -f -- "$RUNTIME"; die "The downloaded AppImage runtime is not a program."; }
fi
# Check now that appimagetool runs here, rather than after the long install.
# Extract-and-run mode means FUSE is not needed on the build machine.
if ! TOOL_OUT="$(APPIMAGE_EXTRACT_AND_RUN=1 "$APPIMAGETOOL" --version 2>&1)"; then
    die "appimagetool does not run on this machine:
$TOOL_OUT"
fi

# --- Fresh AppDir ---------------------------------------------------------
log "Preparing $APPDIR"
rm -rf -- "$APPDIR"
mkdir -p "$APPDIR/usr/bin" \
         "$APPDIR/usr/python" \
         "$APPDIR/usr/share/ultrasinger" \
         "$APPDIR/usr/share/doc/ultrasinger" \
         "$APPDIR/usr/share/applications" \
         "$APPDIR/usr/share/icons/hicolor/scalable/apps"

# --- Relocatable Python ---------------------------------------------------
log "Fetching standalone Python $PY_REQUEST"
"$UV" python install "$PY_REQUEST" || die "uv could not install Python $PY_REQUEST (see output above)."
# Look in the build's own install dir rather than asking 'uv python find',
# which would prefer a project .venv (possibly built on the system Python).
# Variants such as +freethreaded or +debug are skipped.
PY_SRC_PREFIX="$(find "$UV_PYTHON_INSTALL_DIR" -mindepth 1 -maxdepth 1 -type d \
    -name "cpython-${PY_REQUEST}*-linux-${ARCH}-gnu" ! -name '*+*' 2>/dev/null \
    | sort -V | tail -n1 || true)"
if [ -z "$PY_SRC_PREFIX" ] || [ ! -x "$PY_SRC_PREFIX/bin/python3" ]; then
    die "Could not find the standalone Python $PY_REQUEST in $UV_PYTHON_INSTALL_DIR."
fi

cp -a -- "$PY_SRC_PREFIX/." "$APPDIR/usr/python/"
PY="$APPDIR/usr/python/bin/python3"
PY_MM="$("$PY" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')" \
    || die "The copied Python interpreter does not run."
[ "$PY_MM" = "3.$PY_REQ_MINOR" ] || die "Expected Python 3.$PY_REQ_MINOR but got $PY_MM."
PY_STDLIB="$APPDIR/usr/python/lib/python$PY_MM"
# This interpreter is private to the AppImage; let uv install into it.
rm -f -- "$PY_STDLIB/EXTERNALLY-MANAGED"
# Drop CPython's own test suite (unused, ~30 MB).
rm -rf -- "$PY_STDLIB/test" "$PY_STDLIB/idlelib/idle_test"
echo "Bundled $("$PY" --version) from $PY_SRC_PREFIX"

# --- Python dependencies (exactly as locked) ------------------------------
log "Exporting locked requirements from uv.lock"
REQS="$BUILD_DIR/requirements.txt"
"$UV" export --project "$PROJECT_DIR" --locked --no-dev --extra linux \
    --no-emit-project --no-hashes --no-annotate --no-header \
    --output-file "$REQS" >/dev/null \
    || die "uv export failed (see output above). If pyproject.toml changed since uv.lock was written, run 'uv lock'."

if [ "$VARIANT" = "cpu" ]; then
    TORCH_PINS="$(grep -oE '^(torch|torchaudio|torchvision)==[^ ;]+' "$REQS" || true)"
    [ -n "$TORCH_PINS" ] || die "Could not find torch pins in the exported requirements."
    # Leave out the CUDA build of torch and everything that only it needs.
    { grep -vE '^(torch|torchaudio|torchvision|triton|nvidia-[A-Za-z0-9_.-]+)==' "$REQS" || true; } > "$REQS.cpu"
    mv -f -- "$REQS.cpu" "$REQS"
fi

PKG_COUNT="$(grep -c '^[A-Za-z0-9]' "$REQS" || true)"
[ "${PKG_COUNT:-0}" -gt 0 ] || die "No packages found in the exported requirements ($REQS)."

log "Installing $PKG_COUNT locked packages"
# --no-deps: the exported list is already the complete, resolved closure.
"$UV" pip install --python "$PY" --no-deps --compile-bytecode -r "$REQS" \
    || die "Installing the locked packages failed (see output above)."

if [ "$VARIANT" = "cpu" ]; then
    log "Installing CPU-only PyTorch (${TORCH_PINS//$'\n'/ })"
    # shellcheck disable=SC2086 # intentional word splitting of the pins
    "$UV" pip install --python "$PY" --no-deps --compile-bytecode \
        --default-index https://download.pytorch.org/whl/cpu $TORCH_PINS \
        || die "Installing CPU-only PyTorch failed (see output above)."
fi

"$PY" - "$VARIANT" <<'EOF' || die "The bundled PyTorch is not the expected build (see above)."
import sys, torch
variant = sys.argv[1]
print(f"PyTorch {torch.__version__}, CUDA build: {torch.version.cuda}")
if variant == "cuda" and not torch.version.cuda:
    sys.exit("Expected a CUDA build of PyTorch")
if variant == "cpu" and torch.version.cuda:
    sys.exit("Expected a CPU-only build of PyTorch")
EOF

if grep -q '^deno==' "$REQS" && [ ! -x "$APPDIR/usr/python/bin/deno" ]; then
    warn "The deno executable was not found in the bundle; yt-dlp may fail on YouTube downloads."
fi

# Console scripts were written with absolute shebangs pointing into the build
# directory. Point them at whichever python3 is first on PATH, which AppRun
# makes the bundled one.
log "Making console scripts relocatable"
"$PY" - "$APPDIR/usr/python/bin" <<'EOF' || die "Making console scripts relocatable failed."
import os, re, sys
bindir = sys.argv[1]
interp = (re.escape(os.path.join(bindir, "python")) + r"[0-9.]*").encode()
shebang = re.compile(rb"^#!" + interp + rb"\n")  # "#!/abs/path/python3.12"
quoted = re.compile(rb'"' + interp + rb'"')      # long-path form: exec "/abs/path/python3"
for name in sorted(os.listdir(bindir)):
    path = os.path.join(bindir, name)
    if os.path.islink(path) or not os.path.isfile(path):
        continue
    with open(path, "rb") as f:
        data = f.read()
    if not data.startswith(b"#!"):
        continue  # a binary, e.g. deno
    new = quoted.sub(b"python3", shebang.sub(b"#!/usr/bin/env python3\n", data, count=1))
    if new != data:
        with open(path, "wb") as f:
            f.write(new)
EOF

# --- ffmpeg ---------------------------------------------------------------
if [ "$BUNDLE_FFMPEG" = 1 ]; then
    log "Fetching static ffmpeg"
    FFMPEG_BASE="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest"
    download "$FFMPEG_BASE/checksums.sha256" "$DOWNLOADS/ffmpeg-checksums.sha256"
    if [ -z "${FFMPEG_TARBALL:-}" ]; then
        FFMPEG_TARBALL="$(grep -oE "ffmpeg-n[0-9.]+-latest-${FFMPEG_ARCH}-gpl-[0-9.]+\.tar\.xz" \
            "$DOWNLOADS/ffmpeg-checksums.sha256" | sort -V | tail -n1 || true)"
    fi
    [ -n "$FFMPEG_TARBALL" ] || die "No ffmpeg release build for $FFMPEG_ARCH is listed in $FFMPEG_BASE/checksums.sha256."
    [[ $FFMPEG_TARBALL != */* ]] || die "FFMPEG_TARBALL must be a file name, not a path."
    FFMPEG_SHA="$(awk -v f="$FFMPEG_TARBALL" '$2 == f { print $1 }' "$DOWNLOADS/ffmpeg-checksums.sha256")"
    [ -n "$FFMPEG_SHA" ] || die "No checksum is published for $FFMPEG_TARBALL."

    # The 'latest' builds are refreshed regularly: reuse a cached tarball
    # only while it still matches the published checksum.
    if ! echo "$FFMPEG_SHA  $DOWNLOADS/$FFMPEG_TARBALL" | sha256sum -c --status 2>/dev/null; then
        echo "Downloading $FFMPEG_TARBALL"
        download "$FFMPEG_BASE/$FFMPEG_TARBALL" "$DOWNLOADS/$FFMPEG_TARBALL"
        echo "$FFMPEG_SHA  $DOWNLOADS/$FFMPEG_TARBALL" | sha256sum -c --status \
            || { rm -f -- "$DOWNLOADS/$FFMPEG_TARBALL"; die "Checksum mismatch for $FFMPEG_TARBALL."; }
    fi

    rm -rf -- "$BUILD_DIR/ffmpeg"
    mkdir -p "$BUILD_DIR/ffmpeg"
    tar -xJf "$DOWNLOADS/$FFMPEG_TARBALL" -C "$BUILD_DIR/ffmpeg" \
        || die "Could not unpack $FFMPEG_TARBALL."
    FFMPEG_BIN="$(find "$BUILD_DIR/ffmpeg" -type f -path '*/bin/ffmpeg' -print -quit)"
    FFPROBE_BIN="$(find "$BUILD_DIR/ffmpeg" -type f -path '*/bin/ffprobe' -print -quit)"
    if [ -z "$FFMPEG_BIN" ] || [ -z "$FFPROBE_BIN" ]; then
        die "$FFMPEG_TARBALL does not contain bin/ffmpeg and bin/ffprobe."
    fi
    install -m 755 "$FFMPEG_BIN"  "$APPDIR/usr/bin/ffmpeg"
    install -m 755 "$FFPROBE_BIN" "$APPDIR/usr/bin/ffprobe"
    mkdir -p "$APPDIR/usr/share/doc/ffmpeg"
    FFMPEG_LICENSE="$(find "$BUILD_DIR/ffmpeg" -maxdepth 2 -type f -name 'LICENSE*' -print -quit)"
    if [ -n "$FFMPEG_LICENSE" ]; then
        cp -- "$FFMPEG_LICENSE" "$APPDIR/usr/share/doc/ffmpeg/"
    else
        warn "No licence file found in $FFMPEG_TARBALL."
    fi
    echo "$FFMPEG_TARBALL" > "$APPDIR/usr/share/doc/ffmpeg/SOURCE"
    FFMPEG_VERSION="$("$APPDIR/usr/bin/ffmpeg" -hide_banner -version 2>&1)" \
        || die "The bundled ffmpeg does not run on this machine:
$FFMPEG_VERSION"
    echo "${FFMPEG_VERSION%%$'\n'*}"
fi

# --- UltraSinger itself ---------------------------------------------------
log "Copying UltraSinger sources"
DEST_SHARE="$APPDIR/usr/share/ultrasinger"
GIT_TOP=""
if command -v git >/dev/null 2>&1; then
    GIT_TOP="$(git -C "$PROJECT_DIR" rev-parse --show-toplevel 2>/dev/null || true)"
fi
if [ -n "$GIT_TOP" ] && [ "$(realpath -- "$GIT_TOP")" = "$PROJECT_DIR" ]; then
    # Tracked files only (with their working-tree content), so stray output,
    # caches and editor backups in src/ are never bundled.
    UNTRACKED="$(git -C "$PROJECT_DIR" ls-files --others --exclude-standard -- src || true)"
    if [ -n "$UNTRACKED" ]; then
        warn "Untracked files in src/ are not bundled (git add them to include them):"
        printf '    %s\n' "${UNTRACKED//$'\n'/$'\n'    }" >&2
    fi
    git -C "$PROJECT_DIR" ls-files -z -- src \
        | ( cd "$PROJECT_DIR" && while IFS= read -r -d '' f; do
                if [ -e "$f" ]; then printf '%s\0' "$f"; fi
            done ) \
        | tar -C "$PROJECT_DIR" --null -T - -cf - \
        | tar -C "$DEST_SHARE" -xf - \
        || die "Copying the sources failed."
else
    tar -C "$PROJECT_DIR" \
        --exclude='__pycache__' --exclude='*.pyc' --exclude='*~' --exclude='*.orig' \
        --exclude='src/output' --exclude='test_input' --exclude='test_output' \
        -cf - src | tar -C "$DEST_SHARE" -xf - \
        || die "Copying the sources failed."
fi
[ -f "$DEST_SHARE/src/UltraSinger.py" ] || die "src/UltraSinger.py is missing from the bundle."
"$PY" -m compileall -q "$DEST_SHARE/src" >/dev/null \
    || die "Byte-compiling the UltraSinger sources failed (syntax error?)."
for doc in LICENSE README.md ReleaseNotes.md; do
    if [ -f "$PROJECT_DIR/$doc" ]; then cp -- "$PROJECT_DIR/$doc" "$APPDIR/usr/share/doc/ultrasinger/"; fi
done
echo "$VERSION ($VARIANT)" > "$DEST_SHARE/VERSION"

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
        for ca in "$HERE"/usr/python/lib/python3*/site-packages/certifi/cacert.pem; do
            if [ -r "$ca" ]; then SSL_CERT_FILE="$ca"; break; fi
        done
    fi
    if [ -n "${SSL_CERT_FILE:-}" ]; then export SSL_CERT_FILE; fi
fi

# UltraSinger itself only understands -h; accept the usual help spellings,
# including the Windows-style ones, too. Arguments after "--" are passed
# through untouched.
end_of_options=0
for arg do
    shift
    if [ "$end_of_options" = 0 ]; then
        case "$arg" in
            --) end_of_options=1 ;;
            --help|-help|-\?|/\?|/h|/help) arg=-h ;;
        esac
    fi
    set -- "$@" "$arg"
done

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
    # so a missing dependency fails here. A throwaway HOME keeps any caches
    # the imports create out of the real one.
    SMOKE_HOME="$TMPDIR/smoke-home"
    rm -rf -- "$SMOKE_HOME"
    mkdir -p "$SMOKE_HOME"
    if ! (cd "$SMOKE_HOME" && env -i HOME="$SMOKE_HOME" PATH=/usr/bin:/bin LANG=C.UTF-8 \
            "$APPDIR/AppRun" -h > "$BUILD_DIR/smoke-test.log" 2>&1); then
        cat "$BUILD_DIR/smoke-test.log" >&2
        die "Smoke test failed (log: $BUILD_DIR/smoke-test.log)."
    fi
    grep -q "UltraSinger Version" "$BUILD_DIR/smoke-test.log" \
        || die "Smoke test did not print the UltraSinger version (log: $BUILD_DIR/smoke-test.log)."
    echo "OK"
fi

# --- Portability report ---------------------------------------------------
log "Checking the minimum glibc the AppImage needs"
GLIBC_NEEDED="$(find "$APPDIR" -type f \( -name '*.so' -o -name '*.so.*' -o -perm -u+x \) -print0 \
    | xargs -0 grep -aoh 'GLIBC_2\.[0-9][0-9]*' 2>/dev/null | sort -uV | tail -n1 || true)"
if [ -n "$GLIBC_NEEDED" ]; then
    echo "Needs ${GLIBC_NEEDED/GLIBC_/glibc }"
    if [ "$(printf '%s\n%s\n' "GLIBC_2.28" "$GLIBC_NEEDED" | sort -V | tail -n1)" != "GLIBC_2.28" ]; then
        warn "Something in the bundle needs ${GLIBC_NEEDED/GLIBC_/glibc } (newer than 2.28), probably a \
package compiled from source on this machine. The AppImage will not run on older distributions."
    fi
fi

# --- Build the AppImage ---------------------------------------------------
log "Building $APPIMAGE_NAME (this takes a while for multi-GB bundles)"
# Build next to the AppDir and move into place only on success, so a failed
# build never replaces an existing AppImage. The output directory may be on
# another filesystem, where mv has to copy: copy to a temporary name there
# first, so that the last step is always an atomic rename.
TMP_OUT="$BUILD_DIR/$APPIMAGE_NAME"
PUBLISH_TMP="$OUT_DIR/.$APPIMAGE_NAME.$$.part"
CLEANUP_FILES+=("$TMP_OUT" "$PUBLISH_TMP")
rm -f -- "$TMP_OUT"
ARCH="$ARCH" APPIMAGE_EXTRACT_AND_RUN=1 "$APPIMAGETOOL" \
    --no-appstream --runtime-file "$RUNTIME" \
    "$APPDIR" "$TMP_OUT" \
    || die "appimagetool failed (see output above)."
[ -s "$TMP_OUT" ] || die "appimagetool did not produce $TMP_OUT."
chmod 755 "$TMP_OUT"
mv -f -- "$TMP_OUT" "$PUBLISH_TMP" || die "Could not copy the AppImage to $OUT_DIR."
mv -f -- "$PUBLISH_TMP" "$OUTPUT"

log "Done"
echo "AppImage: $OUTPUT ($(du -h -- "$OUTPUT" | cut -f1))"
echo
echo "Run it like:"
echo "  $OUTPUT -i 'https://youtu.be/...'"
echo "  $OUTPUT -i song.mp3 -o /path/to/output"
echo "  $OUTPUT --interactive"
