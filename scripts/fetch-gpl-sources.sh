#!/usr/bin/env bash
# Download the exact source of the GPL-3.0 components bundled in the sidecar and
# pack them into one archive for the GitHub release (GPL-3.0 section 6).
# Usage: scripts/fetch-gpl-sources.sh <version> [output-dir]
#
# The pins live in legal/gpl-source-pins.env; scripts/check-gpl-pins.py fails
# each release build when the resolved packages differ from them.
set -euo pipefail

version="${1:?usage: fetch-gpl-sources.sh <version> [output-dir]}"
out="${2:-release-assets}"
out="$(mkdir -p "$out" && cd "$out" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work" || true' EXIT
dest="$work/gpl-sources-${version}"
mkdir -p "$dest"

# shellcheck source=../legal/gpl-source-pins.env
source "$(dirname "$0")/../legal/gpl-source-pins.env"

fetch() {
  curl --fail --silent --show-error --location --retry 3 "$1" -o "$dest/$2"
  [ -s "$dest/$2" ] || { echo "empty download: $2" >&2; exit 1; }
}

# pedalboard vendors JUCE and other dependencies as submodules, which GitHub's
# archive endpoint leaves out, so clone recursively and pack the tree.
git -c url."https://github.com/".insteadOf=git@github.com: clone --quiet --depth 1 --branch "$PEDALBOARD_TAG" --recurse-submodules --shallow-submodules \
  https://github.com/spotify/pedalboard.git "$work/pedalboard-${PEDALBOARD_TAG#v}"
tar -C "$work" --exclude=.git -czf "$dest/pedalboard-${PEDALBOARD_TAG#v}.tar.gz" "pedalboard-${PEDALBOARD_TAG#v}"
rm -rf "$work/pedalboard-${PEDALBOARD_TAG#v}" || true

fetch "https://github.com/espeak-ng/espeak-ng/archive/refs/tags/${ESPEAK_NG_TAG}.tar.gz" "espeak-ng-${ESPEAK_NG_TAG}.tar.gz"
fetch "https://github.com/csukuangfj/espeak-ng/archive/${ESPEAK_NG_FORK_COMMIT}.tar.gz" "espeak-ng-csukuangfj-${ESPEAK_NG_FORK_COMMIT:0:12}.tar.gz"
fetch "https://github.com/csukuangfj/piper-phonemize/archive/refs/tags/${PIPER_PHONEMIZE_TAG}.tar.gz" "piper-phonemize-${PIPER_PHONEMIZE_TAG#v}.tar.gz"

pypi_sdist() {
  local name="$1" ver="$2" url
  url="$(curl --fail --silent --location "https://pypi.org/pypi/${name}/${ver}/json" |
    python3 -c 'import json,sys; print(next(u["url"] for u in json.load(sys.stdin)["urls"] if u["packagetype"] == "sdist"))')"
  fetch "$url" "$(basename "$url")"
}
pypi_sdist phonemizer-fork "$PHONEMIZER_FORK_VERSION"
pypi_sdist pykakasi "$PYKAKASI_VERSION"

cp "$(dirname "$0")/../legal/GPL-3.0.txt" "$dest/GPL-3.0.txt"
cat > "$dest/README.txt" <<README
Source of the GPL-3.0 components bundled in Voicebox ${version}.
See SOURCE_OFFER.md and THIRD_PARTY_NOTICES.md in the Voicebox repository.

pedalboard-${PEDALBOARD_TAG#v}.tar.gz          pedalboard ${PEDALBOARD_TAG} with its submodules
espeak-ng-${ESPEAK_NG_TAG}.tar.gz               espeak-ng ${ESPEAK_NG_TAG} (bundled by espeakng-loader)
espeak-ng-csukuangfj-*.tar.gz            espeak-ng fork statically linked into piper_phonemize
piper-phonemize-${PIPER_PHONEMIZE_TAG#v}.tar.gz           piper_phonemize ${PIPER_PHONEMIZE_TAG}
phonemizer_fork-${PHONEMIZER_FORK_VERSION}.tar.gz      phonemizer-fork ${PHONEMIZER_FORK_VERSION}
pykakasi-${PYKAKASI_VERSION}.tar.gz               pykakasi ${PYKAKASI_VERSION}
README

tar -C "$work" -czf "$out/gpl-sources-${version}.tar.gz" "gpl-sources-${version}"
ls -l "$out/gpl-sources-${version}.tar.gz"
