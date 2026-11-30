#!/bin/bash
# linuxdeploy input plugin for the Linux AppImage, installed by release.yml as
# ~/.cache/tauri/linuxdeploy-plugin-gtk.sh next to Tauri's own GTK plugin
# (saved there as tauri-gtk-plugin.sh). It runs Tauri's plugin,
# then removes the bundled libwayland-* libraries.
#
# The AppImage is built on Ubuntu 22.04. The host's Mesa EGL loads the
# libwayland it was built against, and the older bundled copy shadows it, so
# WebKit aborts with "Could not create default EGL display: EGL_BAD_PARAMETER"
# on current distributions such as Fedora 43. Every distribution that ships
# GTK 3 also ships libwayland, so the host copy is always there.
set -euo pipefail

"$(dirname "$0")/tauri-gtk-plugin.sh" "$@"

appdir=""
while [ $# -gt 0 ]; do
    case "$1" in
        --appdir) appdir="$2"; shift 2 ;;
        --appdir=*) appdir="${1#--appdir=}"; shift ;;
        *) shift ;;
    esac
done

if [ -n "$appdir" ]; then
    rm -fv "$appdir"/usr/lib/libwayland-*.so*
fi
