#!/bin/bash

# ***** 5th DNS Challenge at ICASSP 2023*****
# Noise data which is used in both tracks
# Also download the impulse response data

# All compressed noises files are ~39 GB
# -------------------------------------------------------------
# -------------------------------------------------------------
# The directory structure of the unpacked data is:
# +-- noise_fullband

BLOB_NAMES=(
    "noise_fullband/datasets_fullband.noise_fullband.audioset_000.tar.bz2"
    "noise_fullband/datasets_fullband.noise_fullband.audioset_001.tar.bz2"
    "noise_fullband/datasets_fullband.noise_fullband.audioset_002.tar.bz2"
    "noise_fullband/datasets_fullband.noise_fullband.audioset_003.tar.bz2"
    "noise_fullband/datasets_fullband.noise_fullband.audioset_004.tar.bz2"
    "noise_fullband/datasets_fullband.noise_fullband.audioset_005.tar.bz2"
    "noise_fullband/datasets_fullband.noise_fullband.audioset_006.tar.bz2"

    "noise_fullband/datasets_fullband.noise_fullband.freesound_000.tar.bz2"
    "noise_fullband/datasets_fullband.noise_fullband.freesound_001.tar.bz2"

    "datasets_fullband.impulse_responses_000.tar.bz2"
)

###############################################################

AZURE_URL="https://dnschallengepublic.blob.core.windows.net/dns5archive/V5_training_dataset"

OUTPUT_PATH="./"

# 创建必要的目录
mkdir -p "$OUTPUT_PATH/noise_fullband"

for BLOB in "${BLOB_NAMES[@]}"
do
    URL="$AZURE_URL/$BLOB"
    echo "=================================================="
    echo "Downloading: $BLOB"
    echo "From URL: $URL"

    # 获取文件大小
    echo "Checking file info..."
    curl -s -I "$URL" | grep -i "content-length" | head -n 1

    # 确定保存路径
    if [[ $BLOB == *"noise_fullband/"* ]]; then
        # 保存到 noise_fullband 子目录
        SAVE_PATH="$OUTPUT_PATH/$BLOB"
    else
        # 保存到根目录
        SAVE_PATH="$OUTPUT_PATH/$(basename "$BLOB")"
    fi

    echo "Saving to: $SAVE_PATH"

    # 下载文件
    echo "Starting download..."
    curl -L "$URL" -o "$SAVE_PATH"

    if [ $? -eq 0 ]; then
        # 计算文件大小
        if [ -f "$SAVE_PATH" ]; then
            FILESIZE=$(stat -c%s "$SAVE_PATH" 2>/dev/null || stat -f%z "$SAVE_PATH" 2>/dev/null)
            FILESIZE_MB=$((FILESIZE / 1024 / 1024))
            echo "✓ Download complete: ${FILESIZE_MB} MB"
        else
            echo "✓ Download complete"
        fi
    else
        echo "✗ Download failed!"
    fi

    echo ""
done

echo "=================================================="
echo "All downloads completed!"
echo "Downloaded files:"
ls -lh "$OUTPUT_PATH"/*.tar.bz2 2>/dev/null || echo "No .tar.bz2 files in root directory"
ls -lh "$OUTPUT_PATH/noise_fullband"/*.tar.bz2 2>/dev/null || echo "No .tar.bz2 files in noise_fullband directory"