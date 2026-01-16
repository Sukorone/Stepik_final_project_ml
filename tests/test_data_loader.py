import torch
import pytest
import sys
import os
import tempfile
import shutil
from PIL import Image
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.pix2pix_dataset import Pix2PixDataset
from data.base_dataset import make_dataset


class TestPix2PixDataset:
    @pytest.fixture
    def temp_dataset_dir(self):
        """Create a temporary dataset directory with test images."""
        temp_dir = tempfile.mkdtemp()
        train_dir = os.path.join(temp_dir, 'train')
        os.makedirs(train_dir)
        
        for i in range(5):
            img = Image.new('RGB', (512, 256), color=(i * 50, 100, 150))
            img_path = os.path.join(train_dir, f'test_{i}.png')
            img.save(img_path)
        
        yield temp_dir
        
        shutil.rmtree(temp_dir)

    def test_dataset_creation(self, temp_dataset_dir):
        """Test dataset creation."""
        class Opt:
            def __init__(self, dataroot, phase='train'):
                self.dataroot = dataroot
                self.phase = phase
                self.load_size = 286
                self.crop_size = 256
                self.preprocess = 'resize_and_crop'
                self.no_flip = False
                self.max_dataset_size = float("inf")
                self.resize_or_crop = 'resize_and_crop'
        
        opt = Opt(temp_dataset_dir)
        dataset = Pix2PixDataset(opt)
        
        assert dataset is not None
        assert len(dataset) > 0

    def test_dataset_getitem(self, temp_dataset_dir):
        """Test dataset __getitem__ method."""
        class Opt:
            def __init__(self, dataroot, phase='train'):
                self.dataroot = dataroot
                self.phase = phase
                self.load_size = 286
                self.crop_size = 256
                self.preprocess = 'resize_and_crop'
                self.no_flip = False
                self.max_dataset_size = float("inf")
                self.resize_or_crop = 'resize_and_crop'
                self.input_nc = 3
                self.output_nc = 3
        
        opt = Opt(temp_dataset_dir)
        dataset = Pix2PixDataset(opt)
        
        if len(dataset) > 0:
            sample = dataset[0]
            
            assert 'A' in sample
            assert 'B' in sample
            assert 'A_paths' in sample
            assert 'B_paths' in sample
            
            assert isinstance(sample['A'], torch.Tensor)
            assert isinstance(sample['B'], torch.Tensor)
            assert sample['A'].shape[0] == 3
            assert sample['B'].shape[0] == 3

    def test_make_dataset(self, temp_dataset_dir):
        """Test make_dataset function."""
        train_dir = os.path.join(temp_dataset_dir, 'train')
        images = make_dataset(train_dir)
        
        assert len(images) == 5
        assert all(os.path.exists(img) for img in images)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

