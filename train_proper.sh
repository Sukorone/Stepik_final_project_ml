#!/bin/bash
# Скрипт для обучения модели стилизации геоданных
# Перевод между форматами представления: Карты ↔ Спутниковые снимки

# Параметры по умолчанию (можно изменить)
DATAROOT=${1:-"./datasets/test_dataset"}
NAME=${2:-"pix2pix_50epochs"}
BATCH_SIZE=${3:-1}
NITER=${4:-50}
NITER_DECAY=${5:-50}

echo "Запуск обучения с параметрами:"
echo "  - Датасет: $DATAROOT"
echo "  - Имя эксперимента: $NAME"
echo "  - Batch size: $BATCH_SIZE"
echo "  - Эпохи (niter): $NITER"
echo "  - Эпохи decay (niter_decay): $NITER_DECAY"
echo "  - Всего эпох: $((NITER + NITER_DECAY))"
echo ""

python3 train.py \
    --dataroot "$DATAROOT" \
    --name "$NAME" \
    --model pix2pix \
    --netG unet_256 \
    --direction AtoB \
    --lambda_L1 100 \
    --dataset_mode aligned \
    --norm batch \
    --batch_size "$BATCH_SIZE" \
    --niter "$NITER" \
    --niter_decay "$NITER_DECAY" \
    --save_epoch_freq 10 \
    --display_id -1 \
    --no_html \
    --print_freq 100 \
    --gpu_ids -1

