pkgname=mpv-drm-yu12
pkgver=0.42.0
pkgrel=15
pkgdesc='Standalone mpv for direct DRM/KMS playback with planar YUV420 scanout'
arch=('aarch64')
url='https://github.com/pbasista/mpv-drm-yu12'
license=('GPL-3.0-only')
depends=('alsa-lib' 'ffmpeg' 'glibc' 'libass' 'libdisplay-info' 'libdrm' 'libglvnd'
         'libjpeg-turbo' 'libplacebo>=7.387.0' 'luajit' 'mesa' 'zlib')
makedepends=('meson' 'ninja' 'python')
options=('!debug')
# The checkout and release source archive contain the complete fork.
source=()

build() {
  meson setup build "$startdir" --buildtype=release --wrap-mode=nodownload --auto-features=disabled \
    -Dbuild-date=false -Dlibmpv=false -Dlua=luajit -Dalsa=enabled -Ddrm=enabled \
    -Degl=enabled -Dgbm=enabled -Degl-drm=enabled -Dgl=enabled -Djpeg=enabled \
    -Dzlib=enabled -Diconv=enabled
  meson compile -C build mpv:executable
}

check() (
  export LC_ALL=C
  local commands name tmp
  commands=$(build/mpv --no-config --drm-format=yu12 --hwdec-v4l2-bcm2835-color=yes \
    --input-cmdlist)
  for name in drm-photo-load drm-photo-move drm-photo-pan drm-photo-clear; do
    if ! grep -Eq "^${name}([[:space:]]|$)" <<< "$commands"; then
      printf 'Missing mpv input command: %s\n' "$name" >&2
      exit 1
    fi
  done

  # Decode a synthetic frame and write it through the JPEG image output without DRM.
  tmp=$(mktemp -d)
  trap 'rm -rf -- "$tmp"' EXIT
  printf 'P6\n2 2\n255\n\xff\x00\x00\x00\xff\x00\x00\x00\xff\xff\xff\xff' > "$tmp/frame.ppm"
  build/mpv --no-config --no-audio --vo=image --vo-image-format=jpg \
    --vo-image-outdir="$tmp/out" --frames=1 "$tmp/frame.ppm"
  if [[ $(head -c 3 -- "$tmp/out/00000001.jpg") != $'\xff\xd8\xff' ]]; then
    printf 'mpv did not write the expected JPEG frame\n' >&2
    exit 1
  fi
)

package() {
  # makepkg resolves these to the built ELF's ABI versions. Only list libraries
  # whose Arch Linux ARM providers publish compatible SONAME dependencies.
  depends+=('libasound.so' 'libavcodec.so' 'libavfilter.so' 'libavformat.so'
            'libavutil.so' 'libswresample.so' 'libswscale.so' 'libass.so'
            'libdisplay-info.so' 'libEGL.so' 'libjpeg.so' 'libplacebo.so' 'libz.so')
  install -Dm755 build/mpv "$pkgdir/usr/bin/$pkgname"
  cd "$startdir"
  install -Dm644 -t "$pkgdir/usr/share/licenses/$pkgname" Copyright LICENSE.GPL LICENSE.LGPL \
    NOTICE LICENSE.EUPL-1.2 LICENSE.GPL-3.0
}