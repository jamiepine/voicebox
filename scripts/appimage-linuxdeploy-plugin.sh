#!/bin/bash
# linuxdeploy input plugin wrapper for the Linux AppImage. release.yml installs
# it in ~/.cache/tauri as linuxdeploy-plugin-gtk.sh and
# linuxdeploy-plugin-gstreamer.sh, in front of Tauri's own plugins (saved
# there as tauri-linuxdeploy-plugin-gtk.sh and
# tauri-linuxdeploy-plugin-gstreamer.sh). It runs the Tauri plugin of the
# same name, then removes the bundled libwayland-* libraries. Both plugins
# need it: the GStreamer plugin reruns linuxdeploy, which bundles libwayland
# again after the GTK plugin removed it.
#
# The AppImage is built on Ubuntu 22.04. The host's Mesa EGL loads the
# libwayland it was built against, and the older bundled copy shadows it, so
# WebKit aborts with "Could not create default EGL display: EGL_BAD_PARAMETER"
# on current distributions such as Fedora 43. Every distribution that ships
# GTK 3 also ships libwayland, so the host copy is always there.
set -euo pipefail

"$(dirname "$0")/tauri-$(basename "$0")" "$@"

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
