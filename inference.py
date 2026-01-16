import os
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from models import create_model
from util import util


def load_model(checkpoint_dir, model_name='pix2pix', epoch='latest', gpu_ids=[]):
    """Load a trained model for inference.

    Parameters:
        checkpoint_dir (str): directory containing checkpoints
        model_name (str): name of the model
        epoch (str): epoch to load ('latest' or epoch number)
        gpu_ids (list): list of gpu ids

    Returns:
        model: loaded model in eval mode
    """
    class Opt:
        def __init__(self):
            self.model = model_name
            self.netG = 'unet_256'
            self.input_nc = 3
            self.output_nc = 3
            self.ngf = 64
            self.norm = 'batch'
            self.no_dropout = True
            self.init_type = 'normal'
            self.init_gain = 0.02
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
            if gpu_ids and torch.cuda.is_available():
                self.gpu_ids = gpu_ids
                self.device = torch.device('cuda:{}'.format(gpu_ids[0]))
            elif gpu_ids and torch.backends.mps.is_available():
                self.gpu_ids = gpu_ids
                self.device = torch.device('mps')
            else:
                self.gpu_ids = []
                self.device = torch.device('cpu')
            self.crop_size = 256  # Размер для unet_256
            self.epoch = epoch
            self.continue_train = True
            self.load_iter = 0
            self.verbose = False

    opt = Opt()
    model = create_model(opt)
    model.setup(opt)
    model.eval()
    return model, opt


def preprocess_image(image_path, size=256):
    """Preprocess an image for inference.

    Parameters:
        image_path (str): path to input image
        size (int): target size for preprocessing

    Returns:
        tensor: preprocessed image tensor
    """
    transform = transforms.Compose([
        transforms.Resize([size, size], Image.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)
    return image_tensor, image.size


def generate_image(model, input_tensor, device):
    """Generate output image from input tensor.

    Parameters:
        model: trained model
        input_tensor: preprocessed input image tensor
        device: torch device

    Returns:
        numpy array: generated image
    """
    input_tensor = input_tensor.to(device)
    
    with torch.no_grad():
        fake = model.netG(input_tensor)
        fake_image = util.tensor2im(fake)
    
    return fake_image


def save_image(image_array, output_path):
    """Save generated image to disk.

    Parameters:
        image_array (numpy array): image array
        output_path (str): path to save image
    """
    util.save_image(image_array, output_path)


def inference_single_image(model, opt, input_path, output_path=None):
    """Perform inference on a single image.

    Parameters:
        model: trained model
        opt: options
        input_path (str): path to input image
        output_path (str): path to save output image (optional)

    Returns:
        numpy array: generated image
    """
    input_tensor, original_size = preprocess_image(input_path, opt.crop_size)
    output_image = generate_image(model, input_tensor, opt.device)
    
    if output_path:
        save_image(output_image, output_path)
    
    return output_image


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Pix2Pix Inference')
    parser.add_argument('--checkpoint_dir', type=str, required=True, help='path to checkpoint directory')
    parser.add_argument('--input', type=str, required=True, help='path to input image')
    parser.add_argument('--output', type=str, default=None, help='path to save output image')
    parser.add_argument('--epoch', type=str, default='latest', help='epoch to load')
    parser.add_argument('--gpu_ids', type=str, default='', help='gpu ids: e.g. 0 0,1,2, 0,2. use -1 for CPU')
    
    args = parser.parse_args()
    
    gpu_ids = []
    if args.gpu_ids:
        gpu_ids = [int(id) for id in args.gpu_ids.split(',') if int(id) >= 0]
    
    model, opt = load_model(args.checkpoint_dir, epoch=args.epoch, gpu_ids=gpu_ids)
    output_image = inference_single_image(model, opt, args.input, args.output)
    
    if args.output:
        print(f'Output saved to {args.output}')
    else:
        print('Inference completed')

