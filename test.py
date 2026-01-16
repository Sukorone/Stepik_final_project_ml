import os
from options.test_options import TestOptions
from data import create_dataset
from models import create_model
from util import util


if __name__ == '__main__':
    opt = TestOptions().parse()
    opt.num_threads = 0
    opt.batch_size = 1
    opt.serial_batches = True
    opt.no_flip = True
    opt.display_id = -1
    dataset = create_dataset(opt)
    model = create_model(opt)
    model.setup(opt)
    model.eval()

    os.makedirs(os.path.join(opt.results_dir, opt.name), exist_ok=True)

    for i, data in enumerate(dataset):
        if i >= opt.how_many:
            break
        model.set_input(data)
        model.test()
        visuals = model.get_current_visuals()
        img_path = model.get_image_paths()
        print('processing (%04d)-th image... %s' % (i, img_path))
        for label, im_data in visuals.items():
            im = util.tensor2im(im_data)
            image_name = '%s_%s.png' % (os.path.basename(img_path[0]).split('.')[0], label)
            save_path = os.path.join(opt.results_dir, opt.name, '%04d_%s' % (i, image_name))
            util.save_image(im, save_path, aspect_ratio=opt.aspect_ratio)

