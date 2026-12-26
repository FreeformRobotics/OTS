#!/usr/bin/env bash
# Downloads the released weights and the public test images into $DATA_DIR (default /data).
# Interrupted downloads continue. SKIP_SUN=1 leaves out SUN RGB-D (6.9 GB).
set -euo pipefail
D="${DATA_DIR:-/data}"
mkdir -p "$D/dl/ckpt"
drive() {
    [ -s "$D/dl/ckpt/$2" ] && return
    curl -fsSL -o "$D/dl/ckpt/$2.part" \
        "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t"
    mv "$D/dl/ckpt/$2.part" "$D/dl/ckpt/$2"
}
web() {
    [ -e "$D/dl/$2.done" ] && return
    echo "downloading $2"
    for _ in $(seq 30); do    # the servers may be slow or close the connection: continue where it stopped
        if curl -fsSL --speed-limit 20000 --speed-time 60 -C - -o "$D/dl/$2" "$1"; then
            touch "$D/dl/$2.done"
            return
        fi
        sleep 10
    done
    echo "could not download $1; run the script again to continue" >&2
    return 1
}
drive 1bqsHonVa1UZMBsokC8GfoQd7aWW9Ncn5 encoder_epoch_20.pth
drive 1GgdQN2OmA7Xz7Q5xGcUG0eg4kowYIkIs decoder_epoch_20.pth
drive 1zF6QjT5cAhRWo5ZEl3RoiE7ysVO2xQK- resnet50_7.pth.tar
drive 1pFi0wyf31LjQiQRFE7qjMTFulRpwNbT7 resnet50_14.pth.tar
(cd "$D/dl/ckpt" && sha256sum -c /ots/docker/weights.sha256)
web http://data.csail.mit.edu/places/places365/val_256.tar val_256.tar
web http://data.csail.mit.edu/places/places365/filelist_places365-standard.tar filelist_places365-standard.tar
if [ -z "${SKIP_SUN:-}" ]; then
    web https://rgbd.cs.princeton.edu/data/SUNRGBD.zip SUNRGBD.zip
    web https://rgbd.cs.princeton.edu/data/SUNRGBDtoolbox.zip SUNRGBDtoolbox.zip
fi
python docker/prepare_data.py
