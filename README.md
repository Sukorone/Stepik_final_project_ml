# Стилизация геоданных: Перевод между форматами представления

Проект стилизации геоданных с использованием Pix2Pix GAN. Реализация перевода между различными форматами представления геоданных: карты ↔ спутниковые снимки.

## Описание проекта

Этот проект реализует архитектуру Pix2Pix для задачи стилизации геоданных - перевода между различными форматами представления геоданных:
- **Карты → Спутниковые снимки**: Преобразование схематических карт в фотореалистичные спутниковые изображения
- **Спутниковые снимки → Карты**: Автоматическая генерация карт из спутниковых снимков

Проект относится к блоку **"Изображения со спутников и geodata"** с элементами **"Стилизация изображений"**.

Проект включает:

- **Обучение модели**: Полный цикл обучения Pix2Pix с сохранением чекпоинтов
- **Инференс**: Генерация результатов из обученной модели
- **Streamlit приложение**: Веб-интерфейс для интерактивного использования
- **Docker контейнеризация**: Готовая контейнеризация для развертывания
- **Тесты**: Набор тестов для моделей, датасетов и инференса

## Структура проекта

```
project/
├── models/               # Модели Pix2Pix
│   ├── networks.py       # Generator, Discriminator
│   ├── base_model.py     # Базовый класс модели
│   └── pix2pix_model.py  # Реализация Pix2Pix
├── data/                 # Загрузка данных
│   ├── base_dataset.py
│   └── pix2pix_dataset.py
├── options/              # Параметры обучения и тестирования
│   ├── base_options.py
│   ├── train_options.py
│   └── test_options.py
├── util/                 # Утилиты
│   ├── util.py
│   ├── visualizer.py
│   └── html.py
├── tests/                # Тесты
│   ├── test_model.py
│   ├── test_inference.py
│   └── test_data_loader.py
├── train.py              # Скрипт обучения
├── test.py               # Скрипт тестирования
├── inference.py          # Скрипт инференса
├── app.py                # Streamlit приложение
├── Dockerfile            # Docker контейнер
├── docker-compose.yml    # Docker Compose
├── requirements.txt      # Зависимости
└── README.md             # Документация
```

## Установка

### Требования

- Python 3.8+
- CUDA (опционально, для GPU)
- Docker (опционально)

### Установка зависимостей

```bash
pip install -r requirements.txt
```

### Предварительная настройка

1. Клонируйте репозиторий:
```bash
git clone <repository-url>
cd Stepik_final_project_ml
```

2. Установите зависимости:
```bash
pip install -r requirements.txt
```

3. Подготовьте датасет:
   - **Рекомендуется**: Используйте готовый датасет maps (содержит ~2192 изображения в каждой категории)
   - Скачайте датасет: `./download_datasets.sh maps`
   - Структура: `trainA/` - спутниковые снимки, `trainB/` - карты (парные изображения)
   - Для Pix2Pix: изображения должны быть в формате A|B (два изображения рядом) или в отдельных папках trainA/trainB

## Использование

### Обучение модели

Для обучения модели используйте скрипт `train.py`:

```bash
python train.py --dataroot ./datasets/your_dataset --name experiment_name --model pix2pix --netG unet_256 --direction AtoB --lambda_L1 100 --dataset_mode aligned --norm batch --batch_size 1 --niter 100 --niter_decay 100
```

**Основные параметры:**
- `--dataroot`: путь к датасету
- `--name`: имя эксперимента (создаст папку в checkpoints/)
- `--model`: тип модели (pix2pix)
- `--netG`: архитектура генератора (unet_256, unet_128)
- `--batch_size`: размер батча (по умолчанию 1)
- `--niter`: количество эпох с начальной learning rate
- `--niter_decay`: количество эпох для decay learning rate

**Пример:**
```bash
python train.py --dataroot ./datasets/facades --name facades_pix2pix --model pix2pix --netG unet_256 --direction BtoA --lambda_L1 100
```

### Тестирование модели

Для тестирования обученной модели:

```bash
python test.py --dataroot ./datasets/your_dataset --name experiment_name --model pix2pix --netG unet_256 --direction AtoB --dataset_mode aligned --norm batch --epoch latest
```

Результаты будут сохранены в `results/experiment_name/`.

### Инференс

Для генерации результатов на одном изображении:

```bash
python inference.py --checkpoint_dir ./checkpoints/experiment_name --input ./path/to/input/image.jpg --output ./path/to/output/image.jpg --epoch latest
```

### Streamlit приложение

Запустите Streamlit приложение:

```bash
streamlit run app.py
```

Откройте браузер и перейдите по адресу `http://localhost:8501`.

**Интерфейс позволяет:**
1. Выбрать модель из checkpoint directory (по умолчанию: `checkpoints/maps_pix2pix_30epochs`)
2. Выбрать направление перевода:
   - **AtoB** (Спутник → Карта) - ✅ модель обучена
   - **BtoA** (Карта → Спутник) - ⚠️ модель не обучена
3. Загрузить изображение (формат A|B или просто входное изображение)
4. Генерировать результат преобразования
5. Скачать результат

**Для использования со спутниковыми снимками:**
- Выберите направление: **AtoB**
- Загрузите спутниковый снимок
- Получите сгенерированную карту

## Docker

### Сборка образа

```bash
docker build -t pix2pix-app .
```

### Запуск контейнера

```bash
docker-compose up
```

Или напрямую:

```bash
docker run -p 8501:8501 -v $(pwd)/checkpoints:/app/checkpoints pix2pix-app
```

### Docker Compose

Используйте `docker-compose.yml` для удобного управления:

```bash
docker-compose up -d
docker-compose down
```

## Тестирование

Запустите тесты:

```bash
pytest tests/
```

Или конкретный тест:

```bash
pytest tests/test_model.py -v
pytest tests/test_inference.py -v
pytest tests/test_data_loader.py -v
```

## Линтеры

### Black (форматирование)

```bash
black .
```

### Flake8 (проверка стиля)

```bash
flake8 .
```

### Pre-commit hooks

Установите pre-commit hooks:

```bash
pre-commit install
```

Запустите проверку:

```bash
pre-commit run --all-files
```

## Структура датасета

Для Pix2Pix (aligned dataset mode) - датасет maps:

```
datasets/
└── maps/
    ├── trainA/    # Спутниковые снимки (1096 файлов)
    │   ├── 1000_A.jpg
    │   ├── 1001_A.jpg
    │   └── ...
    ├── trainB/    # Карты (1096 файлов, парные с trainA)
    │   ├── 1000_B.jpg
    │   ├── 1001_B.jpg
    │   └── ...
    ├── valA/      # Валидационные спутниковые снимки
    ├── valB/      # Валидационные карты
    ├── testA/     # Тестовые спутниковые снимки
    └── testB/     # Тестовые карты
```

**Формат изображений в датасете maps:**
- **trainA/ (A)**: Спутниковые снимки (фотореалистичное представление)
- **trainB/ (B)**: Карты (схематичное представление геоданных)

**Направление перевода:**
- `--direction AtoB`: **Спутниковый снимок → Карта** (✅ обучено в `maps_pix2pix_30epochs`)
- `--direction BtoA`: Карта → Спутниковый снимок (⚠️ не обучено)

## Параметры обучения

Основные гиперпараметры:

- **Learning rate**: 0.0002 (по умолчанию)
- **Beta1**: 0.5 (для Adam optimizer)
- **Lambda L1**: 100.0 (вес L1 loss)
- **Batch size**: 1 (по умолчанию, зависит от GPU памяти)
- **Epochs**: настраивается через `--niter` и `--niter_decay`

## Примеры использования

### Обучение на датасете maps (стилизация геоданных)

**Скачивание датасета:**
```bash
./download_datasets.sh maps
```

**Обучение модели для перевода Спутниковый снимок → Карта (AtoB):**
```bash
python3 train.py \
    --dataroot ./datasets/maps \
    --name maps_pix2pix_30epochs \
    --model pix2pix \
    --netG unet_256 \
    --direction AtoB \
    --lambda_L1 100 \
    --dataset_mode aligned \
    --norm batch \
    --batch_size 1 \
    --niter 30 \
    --niter_decay 0 \
    --save_epoch_freq 5 \
    --display_id -1 \
    --no_html \
    --print_freq 100 \
    --gpu_ids 0
```

**Важно:** В датасете maps:
- `trainA/` = спутниковые снимки
- `trainB/` = карты
- Поэтому `--direction AtoB` = Спутник → Карта ✅

**Обучение в обратном направлении (BtoA = Карта → Спутник) потребует отдельного обучения:**
```bash
python3 train.py \
    --dataroot ./datasets/maps \
    --name maps_pix2pix_BtoA \
    --model pix2pix \
    --netG unet_256 \
    --direction BtoA \
    --lambda_L1 100 \
    --dataset_mode aligned \
    --norm batch \
    --batch_size 1 \
    --niter 30 \
    --niter_decay 0 \
    --save_epoch_freq 5 \
    --gpu_ids 0
```

### Инференс после обучения

```bash
python inference.py \
    --checkpoint_dir ./checkpoints/facades_pix2pix \
    --input ./test_image.jpg \
    --output ./result.jpg \
    --epoch latest
```

## Устранение неполадок

### Ошибка загрузки модели

Убедитесь, что:
- Checkpoint directory содержит файлы модели (например, `latest_net_G.pth`)
- Путь к checkpoint directory указан правильно
- Эпоха существует в checkpoint directory

### Ошибка загрузки датасета

Убедитесь, что:
- Структура датасета соответствует требуемому формату
- Изображения имеют правильный формат (A|B для aligned dataset)
- Путь к датасету указан правильно

### Проблемы с памятью GPU

- Уменьшите `batch_size`
- Используйте меньшую архитектуру (`unet_128` вместо `unet_256`)
- Используйте CPU (укажите `--gpu_ids -1`)

## Лицензия

Этот проект основан на реализации [pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix).

## Авторы

Проект создан в рамках финального задания курса.

## Благодарности

- [junyanz/pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) - оригинальная реализация
- [Streamlit](https://streamlit.io/) - веб-фреймворк

