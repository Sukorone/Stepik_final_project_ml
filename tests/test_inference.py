import torch
import pytest
import sys
import os
import tempfile
import shutil
from PIL import Image
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from inference import preprocess_image, generate_image


class TestInference:
    @pytest.fixture
    def test_image(self):
        """Create a test image."""
        img = Image.new('RGB', (256, 256), color=(100, 150, 200))
        temp_dir = tempfile.mkdtemp()
        img_path = os.path.join(temp_dir, 'test.png')
        img.save(img_path)
        
        yield img_path
        
        shutil.rmtree(temp_dir)

    @pytest.fixture
    def test_generator(self):
        """Create a test generator."""
        from models.networks import define_G
        
        input_nc = 3
        output_nc = 3
        ngf = 64
        
        netG = define_G(input_nc, output_nc, ngf, 'unet_256', 'batch', False, 'normal', 0.02, [])
        netG.eval()
        
        return netG

    def test_preprocess_image(self, test_image):
        """Test image preprocessing."""
        input_tensor, original_size = preprocess_image(test_image, size=256)
        
        assert isinstance(input_tensor, torch.Tensor)
        assert input_tensor.shape == (1, 3, 256, 256)
        assert input_tensor.min() >= -1.0
        assert input_tensor.max() <= 1.0

    def test_preprocess_pil_image(self):
        """Test PIL image preprocessing."""
        img = Image.new('RGB', (256, 256), color=(100, 150, 200))
        input_tensor, original_size = preprocess_image(img, size=256)
        
        assert isinstance(input_tensor, torch.Tensor)
        assert input_tensor.shape == (1, 3, 256, 256)

    def test_generate_image(self, test_generator):
        """Test image generation."""
        device = torch.device('cpu')
        test_input = torch.randn(1, 3, 256, 256)
        
        class Model:
            def __init__(self, netG):
                self.netG = netG
        
        model = Model(test_generator)
        output_image = generate_image(model, test_input, device)
        
        assert isinstance(output_image, np.ndarray)
        assert len(output_image.shape) == 3
        assert output_image.shape[2] == 3
        assert output_image.min() >= 0
        assert output_image.max() <= 255

    def test_inference_end_to_end(self, test_image, test_generator):
        """Test end-to-end inference pipeline."""
        device = torch.device('cpu')
        
        input_tensor, original_size = preprocess_image(test_image, size=256)
        
        class Model:
            def __init__(self, netG):
                self.netG = netG
        
        model = Model(test_generator)
        output_image = generate_image(model, input_tensor, device)
        
        assert output_image is not None
        assert isinstance(output_image, np.ndarray)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

