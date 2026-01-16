import streamlit as st
import torch
from PIL import Image
import torchvision.transforms as transforms
import os
import numpy as np
from models import create_model
from util import util


@st.cache_resource
def load_model(checkpoint_dir, epoch='latest', direction='AtoB'):
    """Load trained model for inference."""
    class Opt:
        def __init__(self):
            self.model = 'pix2pix'
            self.netG = 'unet_256'
            self.input_nc = 3
            self.output_nc = 3
            self.ngf = 64
            self.norm = 'batch'
            self.no_dropout = True
            self.init_type = 'normal'
            self.init_gain = 0.02
            self.direction = direction  # Важно: передаем direction
            # Разделяем путь: если checkpoint_dir уже указывает на директорию с чекпоинтами,
            # то checkpoints_dir должен быть родительской, а name - именем директории
            ckpt_path = checkpoint_dir.rstrip('/')
            if os.path.basename(os.path.dirname(ckpt_path)) == 'checkpoints':
                # Формат: checkpoints/maps_pix2pix_30epochs
                self.checkpoints_dir = os.path.dirname(ckpt_path)
                self.name = os.path.basename(ckpt_path)
            else:
                # Формат: checkpoints/maps_pix2pix_30epochs или просто maps_pix2pix_30epochs
                self.checkpoints_dir = 'checkpoints'
                self.name = os.path.basename(ckpt_path) if 'checkpoints' not in ckpt_path else ckpt_path.split('checkpoints/')[-1]
            self.isTrain = False
            # Поддержка MPS (Apple Silicon) и CUDA
            if torch.cuda.is_available():
                self.gpu_ids = [0]
                self.device = torch.device('cuda:0')
            elif torch.backends.mps.is_available():
                self.gpu_ids = [0]  # Для MPS используем индекс 0
                self.device = torch.device('mps')
            else:
                self.gpu_ids = []
                self.device = torch.device('cpu')
            self.epoch = epoch
            self.continue_train = True
            self.load_iter = 0
            self.verbose = False

    opt = Opt()
    model = create_model(opt)
    model.setup(opt)
    model.eval()
    return model, opt


def preprocess_image(image, size=256):
    """Preprocess image for model input."""
    transform = transforms.Compose([
        transforms.Resize([size, size], Image.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    if isinstance(image, Image.Image):
        image = image.convert('RGB')
    else:
        image = Image.open(image).convert('RGB')
    
    image_tensor = transform(image).unsqueeze(0)
    return image_tensor


def generate_image(model, input_tensor, device):
    """Generate output image from input tensor."""
    input_tensor = input_tensor.to(device)
    
    with torch.no_grad():
        fake = model.netG(input_tensor)
        fake_image = util.tensor2im(fake)
    
    return fake_image


st.set_page_config(page_title="Стилизация геоданных", page_icon="🗺️", layout="wide")

st.title("🗺️ Стилизация геоданных: Перевод между форматами")
st.markdown("**Перевод между форматами представления геоданных:** Карты ↔ Спутниковые снимки")
st.markdown("Используется Pix2Pix GAN для преобразования схематических карт в фотореалистичные спутниковые изображения и обратно.")

checkpoint_dir = st.sidebar.text_input(
    "Checkpoint Directory",
    value="checkpoints/maps_pix2pix_30epochs",
    help="Path to directory containing trained model checkpoints"
)

epoch = st.sidebar.selectbox(
    "Epoch to Load",
    options=['latest', '1', '5', '10', '20', '50', '100'],
    index=0,
    help="Which epoch checkpoint to load"
)

if not os.path.exists(checkpoint_dir):
    st.error(f"❌ Checkpoint directory not found: {checkpoint_dir}")
    st.info("Please provide a valid checkpoint directory path. The directory should contain model checkpoints.")
    st.stop()

# Загружаем модель после выбора direction (будет перезагружена при изменении)
# ВАЖНО: В датасете maps trainA = СПУТНИК, trainB = КАРТА
direction = st.sidebar.selectbox(
    "Направление перевода:",
    options=['AtoB', 'BtoA'],
    index=0,
    help="AtoB: Спутник → Карта (модель обучена!), BtoA: Карта → Спутник (не обучено!)"
)

model = None
opt = None

try:
    with st.spinner("Loading model..."):
        model, opt = load_model(checkpoint_dir, epoch=epoch, direction=direction)
    st.success("✅ Model loaded successfully!")
    if direction == 'AtoB':
        st.success(f"✅ **Отлично!** Модель обучена на направлении **AtoB** (Спутник → Карта). Это именно то, что вам нужно!")
    else:
        st.warning(f"⚠️ **Внимание:** Модель НЕ обучена на направлении **BtoA** (Карта → Спутник). Результат будет неточным. Используйте AtoB!")
except Exception as e:
    st.error(f"❌ Error loading model: {str(e)}")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.info("""
**Формат изображений:**
- **AtoB (Спутник → Карта)** - рекомендовано! ✅
  - Загрузите спутниковый снимок (может быть отдельным файлом)
  - Или формат A|B: A (слева) = спутник, B (справа) = карта
  
- **BtoA (Карта → Спутник)** - модель НЕ обучена ⚠️
  - Не будет работать корректно
""")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📤 Загрузить геоданные")
    uploaded_file = st.file_uploader(
        "Выберите файл изображения (формат A|B)",
        type=['png', 'jpg', 'jpeg'],
        help="Загрузите изображение в формате A|B: карта (слева) | спутниковый снимок (справа)"
    )
    

with col2:
    if uploaded_file is not None:
        st.subheader("👀 Предпросмотр")
        input_image = Image.open(uploaded_file).convert('RGB')
        st.image(input_image, caption="Загруженное изображение (A|B)", use_container_width=True)
        
        width, height = input_image.size
        if width >= height * 1.8:
            w2 = width // 2
            img_A = input_image.crop((0, 0, w2, height))
            img_B = input_image.crop((w2, 0, width, height))
            
            if direction == 'AtoB':
                st.image([img_A, img_B], caption=["Вход: Спутник (A)", "Цель: Карта (B)"], width=200)
            else:
                st.image([img_B, img_A], caption=["Вход: Карта (B)", "Цель: Спутник (A)"], width=200)
        else:
            st.warning("⚠️ Изображение не в формате A|B (должно быть широким). Используется как входное изображение.")

if uploaded_file is not None:
    if st.button("🚀 Преобразовать геоданные", type="primary", use_container_width=True):
        with st.spinner("Обработка геоданных... Это может занять несколько секунд."):
            try:
                input_image = Image.open(uploaded_file).convert('RGB')
                width, height = input_image.size
                
                if width >= height * 1.8:
                    w2 = width // 2
                    if direction == 'AtoB':
                        img_input = input_image.crop((0, 0, w2, height))  # Спутник (A в датасете)
                        img_target = input_image.crop((w2, 0, width, height))  # Карта (B в датасете)
                        input_label = "Спутниковый снимок (A)"
                        output_label = "Карта"
                        target_label = "Ожидаемая карта (B)"
                    else:
                        img_input = input_image.crop((w2, 0, width, height))  # Карта (B в датасете)
                        img_target = input_image.crop((0, 0, w2, height))  # Спутник (A в датасете)
                        input_label = "Карта (B)"
                        output_label = "Спутниковый снимок"
                        target_label = "Ожидаемый спутник (A)"
                else:
                    img_input = input_image
                    img_target = None
                    input_label = "Входное изображение"
                    output_label = "Результат преобразования"
                    target_label = None
                
                # Определяем размер изображения (по умолчанию 256 для unet_256)
                image_size = 256
                input_tensor = preprocess_image(img_input, size=image_size)
                output_image = generate_image(model, input_tensor, opt.device)
                
                st.success("✅ Преобразование геоданных завершено!")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.subheader(f"Вход ({input_label})")
                    st.image(img_input, use_container_width=True)
                
                with col2:
                    st.subheader(f"Результат: {output_label}")
                    st.image(output_image, use_container_width=True)
                
                with col3:
                    if img_target is not None:
                        st.subheader(f"Цель ({target_label})")
                        st.image(img_target, use_container_width=True)
                
                output_pil = Image.fromarray(output_image)
                
                st.download_button(
                    label="📥 Download Result",
                    data=output_pil.tobytes(),
                    file_name="pix2pix_result.png",
                    mime="image/png"
                )
                
            except Exception as e:
                st.error(f"❌ Error during style transfer: {str(e)}")
                st.exception(e)

st.markdown("---")
st.markdown("### 📝 Инструкция")

st.markdown("""
**Приложение для стилизации геоданных: Перевод между форматами представления**

1. **Подготовка данных**: 
   - Используйте датасет maps или свой датасет
   - Формат изображений: A|B (карта слева, спутник справа)

2. **Обучение модели**: 
   - Запустите обучение на датасете maps
   - Укажите направление: AtoB (карта→спутник) или BtoA (спутник→карта)

3. **Использование**: 
   - Загрузите модель из checkpoint directory
   - Выберите направление перевода
   - Загрузите изображение геоданных
   - Получите результат стилизации

**Применение:**
- Генерация спутниковых снимков из карт
- Автоматическая генерация карт из спутниковых изображений
- Стилизация геоданных для визуализации

**Блоки:** "Изображения со спутников и geodata" + "Стилизация изображений"
""")

