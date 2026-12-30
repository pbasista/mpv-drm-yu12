# mpv DRM YU12

Stock [mpv](https://mpv.io/) cannot scan out planar YUV 4:2:0 (YU12) with its
direct DRM video output. This fork targets Linux devices whose
display controller supports YU12, such as Raspberry Pi systems with the VC4
driver. It can copy matching decoded frames directly into YU12 display buffers
without converting them to RGB, and use the display controller to scale the
image where supported. This reduces CPU work for playback directly from a
console, without a desktop compositor.

The fork also adds hardware-scaled photo panning and an opt-in color metadata
correction for Broadcom H.264 hardware decoding. The Arch Linux ARM package
installs `/usr/bin/mpv-drm-yu12` alongside system mpv; it does not replace it or
provide libmpv or any services.

## Install on Arch Linux ARM (aarch64)

Download the binary package and `SHA256SUMS` from the same
[release](https://github.com/pbasista/mpv-drm-yu12/releases), then run in that directory:

```sh
pkg=mpv-drm-yu12-0.42.0-15-aarch64.pkg.tar.zst
awk -v pkg="$pkg" '$2 == pkg' SHA256SUMS | sha256sum --check - &&
  sudo pacman -U "./$pkg"
```

Keep the system fully updated; if a rolling-library upgrade changes an ABI
required by this build, use a newer release or rebuild against the new libraries.
To remove it, run `sudo pacman -R mpv-drm-yu12`; this leaves system mpv untouched.

## Run from a console

On a Linux virtual console with access to the DRM device, run:

```sh
mpv-drm-yu12 --no-config --vo=drm --drm-format=yu12 /path/to/local-video.mp4
```

The selected KMS plane must support YU12 (`DRM_FORMAT_YUV420`), and the display
mode must have even width and height. Omit `--drm-format=yu12` to use the normal
DRM output format if the device does not support YU12. This option selects the
output format, not a decoder.

On a system using the Broadcom `bcm2835-codec` driver, add
`--hwdec-v4l2-bcm2835-color=yes` to prefer declared H.264 color metadata over
driver defaults. The option only applies when mpv is already using FFmpeg's
`h264_v4l2m2m` hardware decoder; it does not enable hardware decoding.

## Photo commands

These mpv input commands require an active, configured `--vo=drm --drm-format=yu12`
output. A loaded photo is shown only when there is no current video frame.
Use `--idle --force-window=immediate` to start the output without a video, and
`--input-ipc-server=/path/to/socket` to send commands over
[mpv JSON IPC](https://mpv.io/manual/stable/#json-ipc), for example:

```json
{"command":["drm-photo-load","/absolute/path/photo.bgra",1280,720,960,720,0,0]}
```

| Command | Arguments and effect |
| --- | --- |
| `drm-photo-load` | `path atlas_w atlas_h w h x y`: Load a raw, tightly packed BGRA atlas from an absolute path. The file needs at least 64 padding bytes after the pixels. Atlas dimensions must be even and between 2 and 2048 pixels. The initial crop (`w`, `h`, `x`, `y`) must be even and fit the atlas. The DRM plane scales the crop to the display. |
| `drm-photo-move` | `x y`: Move the crop to even coordinates within the atlas, preserving its size and stopping any pan. |
| `drm-photo-pan` | `elapsed_ms interval_ms reverse held`: Pan between opposite crop positions. Times are nonnegative; a positive interval is the duration of a one-way pan, and zero uses a 40-second round trip. `reverse` and `held` are `0` or `1`; `held=1` fixes the position at the supplied elapsed time. |
| `drm-photo-clear` | Remove the loaded photo and stop its pan. |

## Optional scanout integration

- `MPV_DRM_SCANOUT_CPU`: Zero-based CPU index for the DRM lookahead copy
  thread, if used. Affinity is best effort and limited to CPUs already allowed
  by the process.
- `MPV_DRM_SCANOUT_V1`: Absolute path to a pre-created, 64-byte regular file
  owned by the user running mpv, with mode `0600`. On YU12 output, a local
  capture client can use the file to request a lease on the completed video
  scanout and its OSD planes. It carries DRM framebuffer IDs, not pixel data;
  the capture client needs its own appropriate DRM access. Photo scanout is
  not published through this interface.

The lease record contains sixteen little-endian atomic 32-bit words. Its first
six are state, magic (`0x314d5244`, bytes `DRM1`), primary framebuffer ID,
display width, display height, and OSD band count. The two remaining groups
each contain an OSD framebuffer ID, x, y, width, and height. The low two bits
of state mean idle (`0`), requested (`1`), ready (`2`), or revoked (`3`); the
upper bits are a ticket advanced only by the client. A single client requests
a fresh ticket from idle and captures only after an acquire load sees its ticket
ready. After capture, release by comparing and exchanging that ready state to
idle with the same ticket. If the exchange fails, discard the capture rather than
overwriting the new state. mpv rearms a revoked lease after an eligible video
page flip.

## Build and test

On an up-to-date native Arch Linux ARM aarch64 installation, install `base-devel`,
then from this checkout run `makepkg` as a regular user:

```sh
sudo pacman -Syu --needed base-devel
makepkg --syncdeps --cleanbuild --check PKGEXT=.pkg.tar.zst
```

For CI, preinstall `base-devel`, `meson`, `ninja`, `python`, `alsa-lib`, `ffmpeg`,
`glibc`, `libass`, `libdisplay-info`, `libdrm`, `libglvnd`, `libjpeg-turbo`,
`libplacebo` (at least 7.387.0), `luajit`, `mesa`, and `zlib`. Omit `--syncdeps`
on the runner. The package check exercises the YU12 and decoder option parsers,
the DRM photo commands, and a one-frame headless decode and JPEG output. It does
not require a DRM, V4L2, or ALSA device.

## Source and licenses

This branch is based on [mpv master at 26d96d4092](https://github.com/mpv-player/mpv/tree/26d96d4092fd89037b14eb8cf6d873bda23e0a05).
`PKGBUILD` builds the checked-out sources without fetching another copy of mpv.
The compiled program is distributed under GPL version 3; see
[NOTICE](NOTICE) for licensing and attribution. Installed license texts and
notices are under `/usr/share/licenses/mpv-drm-yu12/`.

The `*.src.tar.gz` release asset includes the complete source tree, licenses
and build recipe. Extract it and run `makepkg` as above to rebuild the package.
For a new upstream version or ABI rebuild, update the package version and use
a new release tag rather than replacing published binaries.
