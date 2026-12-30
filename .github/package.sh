#!/usr/bin/env bash
# Run inside the disposable ARM64 build container only.
set -euo pipefail
[[ $(uname -m) == aarch64 && -d /out && -f /source/PKGBUILD ]]
pacman-key --init
pacman-key --populate archlinuxarm
printf '%s\n' 'Server = https://de3.mirror.archlinuxarm.org/aarch64/$repo' \
    'Server = https://mirrors.dotsrc.org/archlinuxarm/aarch64/$repo' > /etc/pacman.d/mirrorlist
# Docker may not expose Landlock. Keep package signatures and the alpm download user.
pacman -Syu --disable-sandbox-filesystem --noconfirm --needed base-devel meson ninja python alsa-lib ffmpeg glibc libass libdisplay-info libdrm libglvnd libjpeg-turbo libplacebo luajit mesa zlib

useradd --create-home builder
cd /home/builder
# Build the same source tree we distribute, without the checkout's Git metadata.
tar -C /source --exclude=./.git -cf - . | tar -xf -
chown -R builder:builder .
# Arch Linux ARM defaults to xz. Keep the release format independent of that default.
printf '%s\n' 'PKGEXT=.pkg.tar.zst' 'SRCEXT=.src.tar.gz' >> /etc/makepkg.conf
runuser -u builder -- makepkg --cleanbuild --clean --check --noconfirm
name=$(pacman -Qp ./*.pkg.tar.zst | tr ' ' '-')
tar -C /source --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$SOURCE_DATE_EPOCH" \
    --exclude=./.git --transform="s,^\\.,$name," -czf "$PWD/$name.src.tar.gz" .

# Test the package transaction too: makepkg alone cannot verify dependency resolution.
pacman -U --noconfirm ./*.pkg.tar.zst
runuser -u builder -- mpv-drm-yu12 --no-config --version
runuser -u builder -- mpv-drm-yu12 --no-config --drm-format=help | grep -w yu12
cp -- ./*.pkg.tar.zst ./*.src.tar.gz /out/
cd /out
sha256sum -- *.pkg.tar.zst *.src.tar.gz > SHA256SUMS
