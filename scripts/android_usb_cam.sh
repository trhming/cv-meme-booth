#!/usr/bin/env bash
# Option C: Android 12+ as a Linux USB webcam via scrcpy >= 2.5 and v4l2loopback
# Automatically detects these Linux distributions:
#   - Arch / CachyOS / Manjaro / EndeavourOS (pacman and matching kernel headers)
#   - Ubuntu / Debian / Mint / Pop!_OS (apt-get for adb/v4l2loopback and the latest scrcpy binary)
#   - Fedora / Nobara (RPM Fusion Free + COPR zeno/scrcpy + akmod-v4l2loopback)
#   - RHEL / Rocky / AlmaLinux / CentOS (EPEL, RPM Fusion Free EL and the latest scrcpy binary)
#   - openSUSE (zypper), Void (xbps-install), Alpine (apk)
#
# Usage:
#   ./scripts/android_usb_cam.sh              # Install as needed, front camera 1280x720 -> /dev/video10
#   ./scripts/android_usb_cam.sh --install    # Only install dependencies and load v4l2loopback
#   ./scripts/android_usb_cam.sh back 1920x1080 10
set -euo pipefail

INSTALL_ONLY=0
if [ "${1:-}" = "--install" ]; then
    INSTALL_ONLY=1
    shift
fi

FACING="${1:-front}"
SIZE="${2:-1280x720}"
VIDEO_NR="${3:-10}"
SINK="/dev/video${VIDEO_NR}"

echo "=== Meme Booth — Android USB Virtual Camera (Linux) ==="

find_modern_scrcpy() {
    local cand
    for cand in /usr/local/bin/scrcpy "$(command -v scrcpy 2>/dev/null || true)"; do
        [ -x "$cand" ] || continue
        local ver
        ver="$("$cand" --version 2>&1 | awk 'tolower($1)=="scrcpy"{gsub(/^v/,"",$2); print $2; exit}')"
        local maj min
        maj="${ver%%.*}"
        min="$(echo "$ver" | cut -d. -f2)"
        if [ -n "$maj" ] && [ -n "$min" ] && { [ "$maj" -gt 2 ] || { [ "$maj" -eq 2 ] && [ "$min" -ge 5 ]; }; }; then
            echo "$cand"
            return 0
        fi
    done
    return 1
}

install_prebuilt_scrcpy() {
    if [ "$(uname -m)" != "x86_64" ]; then
        echo "[!] On $(uname -m), install scrcpy >= 2.5 from https://github.com/Genymobile/scrcpy"
        return 1
    fi
    echo "[*] Downloading the latest Linux x86_64 build of scrcpy from GitHub Releases (Genymobile/scrcpy)..."
    sudo python3 -c "
import json, os, shutil, tarfile, tempfile, urllib.request
rel = json.loads(urllib.request.urlopen('https://api.github.com/repos/Genymobile/scrcpy/releases/latest', timeout=25).read())
asset = next(x for x in rel['assets'] if 'linux-x86_64' in x['name'] and x['name'].endswith('.tar.gz'))
d = tempfile.mkdtemp()
p = os.path.join(d, asset['name'])
urllib.request.urlretrieve(asset['browser_download_url'], p)
tarfile.open(p, 'r:gz').extractall(d)
src = next(os.path.join(d, x) for x in os.listdir(d) if x.startswith('scrcpy-linux'))
dst = '/usr/local/lib/scrcpy'
shutil.rmtree(dst, ignore_errors=True)
shutil.copytree(src, dst)
if os.path.lexists('/usr/local/bin/scrcpy'):
    os.remove('/usr/local/bin/scrcpy')
os.symlink(os.path.join(dst, 'scrcpy'), '/usr/local/bin/scrcpy')
shutil.rmtree(d, ignore_errors=True)
print('[OK] Installed', asset['name'], '-> /usr/local/bin/scrcpy')
"
}

install_missing_packages() {
    local kver
    kver="$(uname -r)"
    local need_headers=0
    [ ! -d "/lib/modules/${kver}/build" ] && need_headers=1

    local distro_id=""
    local id_like=""
    local pretty="Linux"
    if [ -f /etc/os-release ]; then
        # shellcheck disable=SC1091
        source /etc/os-release
        distro_id="${ID:-}"
        id_like="${ID_LIKE:-}"
        pretty="${PRETTY_NAME:-Linux}"
    fi
    local tokens=" ${distro_id,,} ${id_like,,} "

    echo "[*] Detected ${pretty} (kernel ${kver})"

    if [[ "$tokens" == *" arch "* || "$tokens" == *" cachyos "* || "$tokens" == *" manjaro "* || "$tokens" == *" endeavouros "* || "$tokens" == *" garuda "* ]] || command -v pacman >/dev/null 2>&1; then
        local pkgs=(scrcpy android-tools v4l2loopback-dkms)
        if [ "$need_headers" -eq 1 ]; then
            case "${kver,,}" in
                *manjaro*)
                    local mj mn
                    mj="${kver%%.*}"
                    mn="$(echo "$kver" | cut -d. -f2)"
                    pkgs+=("linux${mj}${mn}-headers")
                    ;;
                *cachyos*) pkgs+=(linux-cachyos-headers) ;;
                *zen*) pkgs+=(linux-zen-headers) ;;
                *lts*) pkgs+=(linux-lts-headers) ;;
                *hardened*) pkgs+=(linux-hardened-headers) ;;
                *) pkgs+=(linux-headers) ;;
            esac
        fi
        echo "[*] Installing via pacman: ${pkgs[*]}"
        sudo pacman -S --needed --noconfirm "${pkgs[@]}"
    elif [[ "$tokens" == *" ubuntu "* || "$tokens" == *" debian "* || "$tokens" == *" linuxmint "* || "$tokens" == *" pop "* || "$tokens" == *" kali "* ]] || command -v apt-get >/dev/null 2>&1; then
        local pkgs=(adb v4l2loopback-dkms v4l2loopback-utils)
        [ "$need_headers" -eq 1 ] && pkgs+=("linux-headers-${kver}")
        echo "[*] Installing via apt-get: ${pkgs[*]}"
        sudo apt-get update
        sudo apt-get install -y "${pkgs[@]}"
        if ! find_modern_scrcpy >/dev/null 2>&1; then
            install_prebuilt_scrcpy
        fi
    elif [[ "${distro_id,,}" == "fedora" || "${distro_id,,}" == "nobara" ]]; then
        local pkgs=(android-tools scrcpy akmod-v4l2loopback v4l2loopback)
        [ "$need_headers" -eq 1 ] && pkgs+=(kernel-devel)
        echo "[*] Enabling RPM Fusion Free and COPR zeno/scrcpy, then installing via dnf: ${pkgs[*]}"
        sudo dnf install -y "https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm" || true
        sudo dnf copr enable -y zeno/scrcpy
        sudo dnf install -y "${pkgs[@]}"
        command -v akmods >/dev/null 2>&1 && sudo akmods --force || true
    elif [[ "$tokens" == *" rhel "* || "$tokens" == *" centos "* || "$tokens" == *" rocky "* || "$tokens" == *" almalinux "* ]] || command -v dnf >/dev/null 2>&1; then
        local pkgs=(android-tools akmod-v4l2loopback v4l2loopback)
        [ "$need_headers" -eq 1 ] && pkgs+=(kernel-devel)
        echo "[*] Enabling EPEL and RPM Fusion Free EL, then installing via dnf: ${pkgs[*]}"
        sudo dnf install -y epel-release
        sudo dnf install -y "https://mirrors.rpmfusion.org/free/el/rpmfusion-free-release-$(rpm -E %rhel).noarch.rpm" || true
        sudo dnf install -y "${pkgs[@]}"
        command -v akmods >/dev/null 2>&1 && sudo akmods --force || true
        if ! find_modern_scrcpy >/dev/null 2>&1; then
            install_prebuilt_scrcpy
        fi
    elif [[ "$tokens" == *" suse "* || "$tokens" == *" opensuse"* ]] || command -v zypper >/dev/null 2>&1; then
        echo "[*] Installing via zypper: scrcpy android-tools v4l2loopback-kmp-default"
        sudo zypper --non-interactive install scrcpy android-tools v4l2loopback-kmp-default
    elif command -v xbps-install >/dev/null 2>&1; then
        echo "[*] Installing via xbps-install: scrcpy android-tools v4l2loopback"
        sudo xbps-install -Sy scrcpy android-tools v4l2loopback
    elif command -v apk >/dev/null 2>&1; then
        echo "[*] Installing via apk: scrcpy android-tools v4l2loopback"
        sudo apk add scrcpy android-tools v4l2loopback
    else
        echo "[!] Could not detect the package manager for ${pretty}."
        echo "    Install scrcpy (>=2.5), android-tools (or adb) and v4l2loopback-dkms manually."
        exit 1
    fi
}

NEED_PKG=0
if ! command -v adb >/dev/null 2>&1 || ! find_modern_scrcpy >/dev/null 2>&1; then
    NEED_PKG=1
elif ! modinfo v4l2loopback >/dev/null 2>&1; then
    NEED_PKG=1
fi

if [ "$NEED_PKG" -eq 1 ]; then
    install_missing_packages
fi

if [ ! -e "$SINK" ]; then
    echo "[*] Loading the v4l2loopback kernel module for $SINK..."
    sudo modprobe v4l2loopback devices=1 video_nr="$VIDEO_NR" card_label="Android USB Cam" exclusive_caps=1
fi

if [ "$INSTALL_ONLY" -eq 1 ]; then
    echo "[OK] Installed scrcpy (>=2.5) and adb. Virtual camera ready at $SINK!"
    exit 0
fi

SCRCPY_BIN="$(find_modern_scrcpy)"
serials=()
models=()
while read -r serial state details; do
    [[ "$state" == device ]] || continue
    case "$serial" in *:*|emulator-*|*._adb-tls-connect.*) continue ;; esac
    model=Android
    if [[ "$details" =~ (^|[[:space:]])model:([^[:space:]]+) ]]; then
        model="${BASH_REMATCH[2]//_/ }"
        [[ "$model" != *"$serial"* ]] || model=Android
    fi
    serials+=("$serial")
    models+=("$model")
done < <(adb devices -l)

if (( ${#serials[@]} == 0 )); then
    echo "[!] No Android device connected via USB debugging."
    echo "    1. Enable USB debugging on your Android 12+ phone."
    echo "    2. Connect the USB cable and tap Allow on your phone."
    exit 1
fi

choice=1
if (( ${#serials[@]} > 1 )); then
    echo "Choose an Android phone:"
    for i in "${!models[@]}"; do
        printf '  %d. %s\n' "$((i + 1))" "${models[i]}"
    done
    if ! read -r -p "Phone number: " choice || ! [[ "$choice" =~ ^[1-9][0-9]*$ ]] || (( choice > ${#serials[@]} )); then
        echo "[!] Select a valid phone number." >&2
        exit 1
    fi
fi

echo "[ok] Streaming the Android camera ($FACING, $SIZE) -> $SINK ..."
echo "     Open Meme Booth and select 'Android USB Cam ($SINK)' in the Camera menu."
exec "$SCRCPY_BIN" \
    --serial="${serials[choice - 1]}" \
    --video-source=camera \
    --camera-facing="$FACING" \
    --camera-size="$SIZE" \
    --no-audio \
    --no-playback \
    --no-window \
    --v4l2-sink="$SINK"
