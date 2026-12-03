# Source offer

Voicebox's own source code is MIT licensed. The installers and server archives
that we distribute bundle GPL-3.0 components, so those binaries are distributed
under the GNU General Public License, version 3 (the full text is in
`GPL-3.0.txt`, next to this file).

The GPL-3.0 components are:

- pedalboard 0.9.20 (GPL-3.0, Spotify)
- espeak-ng 1.52.0 (GPL-3.0-or-later), bundled by espeakng-loader
- the csukuangfj fork of espeak-ng (GPL-3.0-or-later, commit ed530aa11304), statically linked into piper_phonemize
- phonemizer-fork (GPL-3.0)
- pykakasi (GPL-3.0-or-later)
- piper_phonemize (GPL-3.0)

`THIRD_PARTY_NOTICES.md` lists every bundled third-party package with its
version and licence.
The desktop app also ships `ffmpeg` and `ffprobe` as separate LGPL executables;
their versions, licences and source archives are listed there under "FFmpeg
sidecars in the desktop app", and `FFMPEG-NOTICE.txt` in the app's resource
folder (`Contents/Resources` on macOS, the install folder on Windows and Linux)
records how they were built.

## Where to get the source

The Corresponding Source for every release is public:

1. **Voicebox:** the source code for a release is the repository at the matching
   tag, https://github.com/jamiepine/voicebox, with the build scripts
   `backend/build_binary.py`, `backend/voicebox-server.spec` and
   `.github/workflows/release.yml`.
2. **The GPL-3.0 components:** the exact source archives we bundled are attached
   to the same GitHub release as `gpl-sources-<version>.tar.gz` (individual
   files are named after the component and its version).

Both are free of charge. If you cannot reach either location, open an issue at
https://github.com/jamiepine/voicebox/issues or write to the maintainers and we
will send you the source. This offer is valid for at least three years from the
date of each release.
