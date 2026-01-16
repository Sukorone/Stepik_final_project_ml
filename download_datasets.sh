#!/bin/bash
# Скрипт для скачивания датасетов из оригинального репозитория pytorch-CycleGAN-and-pix2pix
# Основан на оригинальном скрипте из репозитория

FILE=$1

if [[ $FILE != "ae_photos" && $FILE != "apple2orange" && $FILE != "summer2winter_yosemite" &&  $FILE != "horse2zebra" && $FILE != "monet2photo" && $FILE != "cezanne2photo" && $FILE != "ukiyoe2photo" && $FILE != "vangogh2photo" && $FILE != "maps" && $FILE != "cityscapes" && $FILE != "facades" && $FILE != "iphone2dslr_flower" ]]; then
    echo "Available datasets are: apple2orange, summer2winter_yosemite, horse2zebra, monet2photo, cezanne2photo, ukiyoe2photo, vangogh2photo, maps, cityscapes, facades, iphone2dslr_flower, ae_photos"
    echo ""
    echo "Для Pix2Pix рекомендуются:"
    echo "  - facades (400 изображений)"
    echo "  - maps (1096 изображений) ✓ больше 500!"
    exit 1
fi

if [[ $FILE == "cityscapes" ]]; then
    echo "Due to license issue, we cannot provide the Cityscapes dataset from our repository."
    echo "Please download the Cityscapes dataset from https://cityscapes-dataset.com"
    exit 1
fi

URL=https://efrosgans.eecs.berkeley.edu/cyclegan/datasets/$FILE.zip
ZIP_FILE=./datasets/$FILE.zip
TARGET_DIR=./datasets/$FILE/

echo "Downloading dataset: $FILE"
echo "URL: $URL"
echo ""

mkdir -p ./datasets

# Используем curl для скачивания (macOS обычно не имеет wget)
if command -v curl &> /dev/null; then
    echo "Скачиваю $FILE.zip..."
    curl -L -o "$ZIP_FILE" "$URL"
elif command -v wget &> /dev/null; then
    echo "Скачиваю $FILE.zip..."
    wget -N "$URL" -O "$ZIP_FILE"
else
    echo "Error: Need curl or wget to download dataset"
    exit 1
fi

if [ ! -f "$ZIP_FILE" ]; then
    echo "Error: Failed to download $FILE.zip"
    exit 1
fi

echo "Распаковываю..."
mkdir -p "$TARGET_DIR"
unzip -q "$ZIP_FILE" -d ./datasets/
rm "$ZIP_FILE"

# Проверяем количество изображений
if [ -d "$TARGET_DIR/train" ]; then
    COUNT=$(find "$TARGET_DIR/train" -type f \( -name "*.jpg" -o -name "*.png" \) 2>/dev/null | wc -l | xargs)
    echo "✓ Датасет $FILE готов!"
    echo "  - Изображений в train: $COUNT"
elif [ -d "$TARGET_DIR" ]; then
    # Проверяем общее количество файлов
    COUNT=$(find "$TARGET_DIR" -type f \( -name "*.jpg" -o -name "*.png" \) 2>/dev/null | wc -l | xargs)
    echo "✓ Датасет $FILE готов!"
    echo "  - Всего изображений: $COUNT"
fi

echo ""
echo "Датасет находится в: $TARGET_DIR"
echo ""
echo "Для обучения используйте:"
echo "  python3 train.py --dataroot $TARGET_DIR --name ${FILE}_pix2pix --model pix2pix --netG unet_256 --direction AtoB --lambda_L1 100 --dataset_mode aligned --norm batch --batch_size 1 --niter 50 --niter_decay 50"
