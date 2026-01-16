#!/usr/bin/env python3
"""Скрипт для просмотра изображений из датасета maps"""

import os
from PIL import Image

def view_dataset_examples():
    """Показывает примеры изображений из датасета"""
    base_dir = "datasets/maps"
    trainA_dir = f"{base_dir}/trainA"
    trainB_dir = f"{base_dir}/trainB"
    
    if not os.path.exists(trainA_dir):
        print(f"❌ Папка {trainA_dir} не найдена!")
        print("Скачайте датасет сначала.")
        return
    
    # Находим примеры
    files_A = sorted([f for f in os.listdir(trainA_dir) if f.endswith('.jpg')])[:5]
    
    print("=" * 70)
    print("🖼️  ПРИМЕРЫ ИЗ ДАТАСЕТА MAPS")
    print("=" * 70)
    print()
    
    for idx, filename_A in enumerate(files_A, 1):
        filepath_A = os.path.join(trainA_dir, filename_A)
        filename_B = filename_A.replace('_A.jpg', '_B.jpg')
        filepath_B = os.path.join(trainB_dir, filename_B)
        
        if os.path.exists(filepath_A):
            img_A = Image.open(filepath_A)
            print(f"\n{idx}. 📄 {filename_A}")
            print(f"   Размер: {img_A.size[0]}x{img_A.size[1]} px")
            print(f"   Путь: {filepath_A}")
            
            # Открываем изображение A (карта)
            print(f"   → Открываю карту (A)...")
            img_A.show()
            
            # Показываем парный файл B
            if os.path.exists(filepath_B):
                img_B = Image.open(filepath_B)
                print(f"   → Открываю спутниковый снимок (B)...")
                img_B.show()
                print(f"   ✅ Парный файл: {filename_B}")
            else:
                print(f"   ⚠️  Парный файл {filename_B} не найден")
            
            input("\n   Нажмите Enter для следующего примера...")
    
    print("\n" + "=" * 70)
    print("✅ Просмотр завершен!")
    print("=" * 70)


def list_dataset_info():
    """Выводит информацию о датасете"""
    base_dir = "datasets/maps"
    
    print("=" * 70)
    print("📊 ИНФОРМАЦИЯ О ДАТАСЕТЕ")
    print("=" * 70)
    print()
    
    splits = ['train', 'val', 'test']
    domains = ['A', 'B']
    
    total = 0
    for split in splits:
        for domain in domains:
            dir_path = f"{base_dir}/{split}{domain}"
            if os.path.exists(dir_path):
                files = [f for f in os.listdir(dir_path) if f.endswith(('.jpg', '.png'))]
                count = len(files)
                total += count
                domain_name = "КАРТЫ" if domain == 'A' else "СПУТНИК"
                print(f"  {split}{domain}/ ({domain_name}): {count} файлов")
    
    print()
    print(f"  Всего изображений: {total}")
    print()
    print("=" * 70)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--info":
        list_dataset_info()
    else:
        print("Использование:")
        print("  python3 view_dataset.py          - просмотр примеров")
        print("  python3 view_dataset.py --info   - информация о датасете")
        print()
        
        choice = input("Показать примеры? (y/n): ").lower()
        if choice == 'y':
            view_dataset_examples()
        else:
            list_dataset_info()

