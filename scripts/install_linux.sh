#!/bin/bash
# LumaViewPro Linux install script
# Installs system dependencies, creates a venv, and installs Python packages.
# A Basler or IDS camera needs its maker's SDK installed separately.
#
# Usage:
#   bash scripts/install_linux.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
VENV_DIR="$PROJECT_DIR/venv"

MIN_MAJOR=3
MIN_MINOR=12
MAX_MINOR=13

# --- Install system dependencies ---
# Beside Python, the system libraries Qt loads to open the window and PySide6's
# wheel does not carry: OpenGL, fonts, the keyboard, and X11 or Wayland.
echo "Checking system dependencies..."

if command -v apt-get &> /dev/null; then
    echo "Detected apt package manager (Debian/Ubuntu)"
    sudo apt-get update
    sudo apt-get install -y python3 python3-pip python3-venv \
        libegl1 libgl1 libdbus-1-3 libfontconfig1 libfreetype6 libglib2.0-0 \
        libx11-6 libx11-xcb1 libxkbcommon0 libxkbcommon-x11-0 \
        libxcb-cursor0 libxcb-glx0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
        libxcb-randr0 libxcb-render0 libxcb-render-util0 libxcb-shape0 libxcb-shm0 \
        libxcb-sync1 libxcb-util1 libxcb-xfixes0 libxcb-xkb1 \
        libwayland-client0 libwayland-cursor0 libwayland-egl1
elif command -v dnf &> /dev/null; then
    echo "Detected dnf package manager (Fedora/RHEL)"
    sudo dnf install -y python3 python3-pip \
        libglvnd-egl libglvnd-glx dbus-libs fontconfig freetype glib2 \
        libX11 libX11-xcb libxkbcommon libxkbcommon-x11 libxcb \
        xcb-util xcb-util-cursor xcb-util-image xcb-util-keysyms xcb-util-renderutil \
        xcb-util-wm libwayland-client libwayland-cursor libwayland-egl
elif command -v pacman &> /dev/null; then
    echo "Detected pacman package manager (Arch)"
    sudo pacman -S --needed python python-pip \
        libglvnd mesa dbus fontconfig freetype2 glib2 \
        libx11 libxkbcommon libxkbcommon-x11 libxcb \
        xcb-util xcb-util-cursor xcb-util-image xcb-util-keysyms xcb-util-renderutil \
        xcb-util-wm wayland
else
    echo "Warning: Could not detect package manager."
    echo "Please ensure Python 3.12 or 3.13 and Qt 6's system libraries (OpenGL, xkbcommon, libxcb-cursor and the other xcb libraries) are installed."
fi

# --- Check Python version ---
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 not found after install attempt."
    exit 1
fi

PY_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
PY_MAJOR=$(python3 -c "import sys; print(sys.version_info.major)")
PY_MINOR=$(python3 -c "import sys; print(sys.version_info.minor)")

if [ "$PY_MAJOR" -ne "$MIN_MAJOR" ] || [ "$PY_MINOR" -lt "$MIN_MINOR" ] || [ "$PY_MINOR" -gt "$MAX_MINOR" ]; then
    echo "Error: Python $PY_VERSION found, but LumaViewPro requires Python 3.12 or 3.13."
    echo "You may need to install a newer Python version from your package manager or https://www.python.org/downloads/"
    exit 1
fi

echo "Found Python $PY_VERSION"

# --- Create virtual environment ---
if [ -d "$VENV_DIR" ]; then
    echo "Virtual environment already exists at $VENV_DIR"
    echo "Updating dependencies..."
else
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
fi

# --- Install dependencies ---
echo "Installing dependencies in virtual environment..."
"$VENV_DIR/bin/pip" install --upgrade pip
"$VENV_DIR/bin/pip" install -r "$PROJECT_DIR/requirements.txt"
"$VENV_DIR/bin/python" "$PROJECT_DIR/scripts/install_lumascope_pth.py"

# --- USB permissions ---
if ! groups | grep -q dialout; then
    echo ""
    echo "Adding $USER to dialout group for USB serial access..."
    sudo usermod -a -G dialout "$USER"
    echo "You will need to log out and back in for this to take effect."
fi

# --- Create run scripts ---
cat > "$PROJECT_DIR/run.sh" << 'RUNEOF'
#!/bin/bash
cd "$(dirname "$0")"
"./venv/bin/python" lumaviewpro_qt.py "$@"
RUNEOF
chmod +x "$PROJECT_DIR/run.sh"

cat > "$PROJECT_DIR/run_simulate.sh" << 'RUNEOF'
#!/bin/bash
cd "$(dirname "$0")"
"./venv/bin/python" lumaviewpro_qt.py --simulate "$@"
RUNEOF
chmod +x "$PROJECT_DIR/run_simulate.sh"

echo ""
echo "========================================="
echo " LumaViewPro installation complete!"
echo "========================================="
echo ""
echo "  To run LumaViewPro:"
echo "    ./run.sh"
echo "    or: venv/bin/python lumaviewpro_qt.py"
echo ""
echo "  To run in simulate mode (no hardware):"
echo "    ./run_simulate.sh"
echo "    or: venv/bin/python lumaviewpro_qt.py --simulate"
echo ""
echo "  For a scope with a Basler or IDS camera, install that camera's SDK separately:"
echo "    Basler pylon: https://docs.baslerweb.com/pylon-software-suite"
echo "    IDS peak:     https://en.ids-imaging.com/ids-peak.html"
echo "  The simulator and a Classic scope need no camera SDK."
