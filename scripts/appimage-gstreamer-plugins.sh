#!/bin/bash
# Collects the GStreamer plugins the Linux AppImage bundles into one directory,
# for linuxdeploy's GStreamer plugin (bundle.linux.appimage.bundleMediaFramework)
# to copy through GSTREAMER_PLUGINS_DIR.
#
# The AppImage bundles libgstreamer from the Ubuntu 22.04 build host, and its
# AppRun points GST_PLUGIN_SYSTEM_PATH_1_0 at the AppImage alone, so WebKit's
# <audio> and Web Audio find only the plugins bundled here. Without them every
# distribution logs "GStreamer element autoaudiosink not found" and plays no
# audio. Bundling a matching set keeps GStreamer self-contained: host plugins
# built for a newer GStreamer (Fedora, Arch) are never loaded into the old core.
#
# The list covers playback (WAV, MP3, FLAC, Ogg, Opus, MP4 containers), Web
# Audio decoding, output through PulseAudio (PipeWire's pulse server) or ALSA,
# and MediaRecorder's audio/webm;codecs=opus capture. Everything else is left
# out to keep the bundle small and its dependency set predictable.
#
# Usage: appimage-gstreamer-plugins.sh <output-dir> [<system-plugin-dir>]
set -euo pipefail

out="${1:?usage: $0 <output-dir> [<system-plugin-dir>]}"
src="${2:-/usr/lib/$(uname -m)-linux-gnu/gstreamer-1.0}"

plugins=(
    coreelements app playback typefindfunctions pbtypes gio rawparse
    audioconvert audioresample audiorate audiomixer volume audiofx interleave
    autodetect pulseaudio alsa
    wavparse audioparsers id3demux apetag flac mpg123 ogg opus vorbis isomp4
    matroska encoding
)

rm -rf "$out"
mkdir -p "$out"
for name in "${plugins[@]}"; do
    file="$src/libgst$name.so"
    if [ ! -f "$file" ]; then
        echo "Missing GStreamer plugin $file" >&2
        exit 1
    fi
    ln -s "$file" "$out/"
done
echo "Collected ${#plugins[@]} GStreamer plugins in $out"
