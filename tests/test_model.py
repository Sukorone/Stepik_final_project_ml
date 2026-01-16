import torch
import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.networks import define_G, define_D
from models.pix2pix_model import Pix2PixModel


class TestGenerator:
    def test_unet_256_generator(self):
        """Test U-Net 256 generator creation."""
        input_nc = 3
        output_nc = 3
        ngf = 64
        
        netG = define_G(input_nc, output_nc, ngf, 'unet_256', 'batch', False, 'normal', 0.02, [])
        
        assert netG is not None
        assert isinstance(netG, torch.nn.Module)
        
        test_input = torch.randn(1, input_nc, 256, 256)
        output = netG(test_input)
        
        assert output.shape == (1, output_nc, 256, 256)
        assert output.min() >= -1.0
        assert output.max() <= 1.0

    def test_unet_128_generator(self):
        """Test U-Net 128 generator creation."""
        input_nc = 3
        output_nc = 3
        ngf = 64
        
        netG = define_G(input_nc, output_nc, ngf, 'unet_128', 'batch', False, 'normal', 0.02, [])
        
        assert netG is not None
        
        test_input = torch.randn(1, input_nc, 128, 128)
        output = netG(test_input)
        
        assert output.shape == (1, output_nc, 128, 128)


class TestDiscriminator:
    def test_basic_discriminator(self):
        """Test PatchGAN discriminator creation."""
        input_nc = 6
        ndf = 64
        
        netD = define_D(input_nc, ndf, 'basic', 3, 'batch', 'normal', 0.02, [])
        
        assert netD is not None
        assert isinstance(netD, torch.nn.Module)
        
        test_input = torch.randn(1, input_nc, 256, 256)
        output = netD(test_input)
        
        assert output.shape[0] == 1
        assert output.shape[1] == 1

    def test_pixel_discriminator(self):
        """Test pixel discriminator creation."""
        input_nc = 6
        ndf = 64
        
        netD = define_D(input_nc, ndf, 'pixel', 3, 'batch', 'normal', 0.02, [])
        
        assert netD is not None
        
        test_input = torch.randn(1, input_nc, 256, 256)
        output = netD(test_input)
        
        assert output.shape[0] == 1
        assert output.shape[1] == 1


class TestPix2PixModel:
    def test_model_creation(self):
        """Test Pix2Pix model creation with minimal options."""
        class Opt:
            def __init__(self):
                self.model = 'pix2pix'
                self.netG = 'unet_256'
                self.input_nc = 3
                self.output_nc = 3
                self.ngf = 64
                self.ndf = 64
                self.netD = 'basic'
                self.n_layers_D = 3
                self.norm = 'batch'
                self.no_dropout = True
                self.init_type = 'normal'
                self.init_gain = 0.02
                self.gpu_ids = []
                self.device = torch.device('cpu')
                self.checkpoints_dir = './checkpoints'
                self.name = 'test'
                self.isTrain = True
                self.direction = 'AtoB'
                self.gan_mode = 'vanilla'
                self.lambda_L1 = 100.0
                self.lr = 0.0002
                self.beta1 = 0.5
        
        opt = Opt()
        model = Pix2PixModel(opt)
        
        assert model is not None
        assert hasattr(model, 'netG')
        assert hasattr(model, 'netD')
        assert hasattr(model, 'criterionGAN')
        assert hasattr(model, 'criterionL1')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

