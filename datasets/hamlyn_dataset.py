from __future__ import absolute_import, division, print_function

import glob
import os
import random
import numpy as np
from PIL import Image  # using pillow-simd for increased speed
from PIL import ImageFile

import torch.utils.data as data
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES=True

def pil_loader(path):
    # open path as file to avoid ResourceWarning
    # (https://github.com/python-pillow/Pillow/issues/835)
    with open(path, 'rb') as f:
        with Image.open(f) as img:
            return img.convert('RGB')
class HamlynDataset(data.Dataset):
    """Superclass for monocular dataloaders

    Args:
        data_path
        filenames
        height
        width
        frame_idxs
        num_scales
        is_train
        img_ext
    """
    def __init__(self,
                 data_path,
                 height,
                 width,
                 frame_idxs,
                 num_scales,
                 is_train=False):
        super(HamlynDataset, self).__init__()

        self.data_path = data_path
        self.height = height
        self.width = width
        self.num_scales = num_scales
        self.interp = Image.LANCZOS

        self.frame_idxs = frame_idxs

        self.is_train = is_train

        self.loader = pil_loader
        self.to_tensor = transforms.ToTensor()

        # We need to specify augmentations differently in newer versions of torchvision.
        # We first try the newer tuple version; if this fails we fall back to scalars
        try:
            self.brightness = (0.8, 1.2)
            self.contrast = (0.8, 1.2)
            self.saturation = (0.8, 1.2)
            self.hue = (-0.1, 0.1)
            transforms.transforms.ColorJitter(self.brightness,self.contrast,self.saturation,self.hue)
        except TypeError:
            self.brightness = 0.2
            self.contrast = 0.2
            self.saturation = 0.2
            self.hue = 0.1

        self.resize = {}
        for i in range(self.num_scales):
            s = 2 ** i
            self.resize[i] = transforms.Resize((self.height // s, self.width // s),
                                               interpolation=self.interp)
        
        self.long_rectified_files = ["rectified14", "rectified14", "rectified14", "rectified14"]
        self.scans = []
        # Only directories: a stray archive (e.g. rectified14.zip) sitting next to the sequences
        # used to enter this list, and int(path[-2:]) on it would raise. Some sequences are
        # extracted one level deeper (rectified06/rectified06/image01/...), so descend when
        # image01 is not directly inside; without this they hold no scan and vanish silently.
        self.rectified_files = []
        for entry in sorted(os.listdir(self.data_path)):
            d = os.path.join(self.data_path, entry)
            if not os.path.isdir(d):
                continue
            if not os.path.isdir(os.path.join(d, "image01")):
                nested = os.path.join(d, entry)
                if os.path.isdir(os.path.join(nested, "image01")):
                    d = nested
                else:
                    print("[hamlyn] {} has no image01 directory, skipped".format(entry))
                    continue
            self.rectified_files.append(d)
        self.long_rectified_files = self.rectified_files[7:]
        self.sequence_len = np.zeros([len(self.rectified_files)])
        for i, rectified_file in enumerate(self.rectified_files):
            image01_paths = os.path.join(rectified_file, "image01", "*.jpg")
            seq_image01_paths = glob.glob(image01_paths)
            seq_image01_paths.sort()
            for seq_image01_path in seq_image01_paths:
                filename = os.path.basename(seq_image01_path)
                seq_image02_path = os.path.join(rectified_file, "image02", filename)
                seq_depth01_path = os.path.join(rectified_file, "depth01", filename[:-4]+".png")
                seq_depth02_path = os.path.join(rectified_file, "depth02", filename[:-4]+".png")
                
                if os.path.exists(seq_image01_path) and os.path.exists(seq_image02_path) and os.path.exists(seq_depth01_path) and os.path.exists(seq_depth02_path):
                    sequence = int(rectified_file[-2:])
                    self.sequence_len[i] += 1
                    self.scans.append(
                        {
                            "image01": seq_image01_path,
                            "image02": seq_image02_path,
                            "depth01": seq_depth01_path,
                            "depth02": seq_depth02_path,
                            "sequence": sequence,
                            "index":int(filename[:-4]),
                            "length": len(seq_image01_paths),
                        })
        print("Prepared Hamlyn dataset with %d sets of left & right images, left & right depths." % (len(self.scans)))
        self.box = (180, 0, 590, 288)
    def __len__(self):
        return len(self.scans)
    def preprocess(self, inputs, color_aug):
        """Resize colour images to the required scales and augment if required

        We create the color_aug object in advance and apply the same augmentation to all
        images in this item. This ensures that all images input to the pose network receive the
        same augmentation.
        """
        for k in list(inputs):
            if "color" in k:
                n, im, i = k
                for i in range(self.num_scales):
                    inputs[(n, im, i)] = self.resize[i](inputs[(n, im, i - 1)])

        for k in list(inputs):
            f = inputs[k]
            if "color" in k:
                n, im, i = k
                inputs[(n, im, i)] = self.to_tensor(f)
                inputs[(n + "_aug", im, i)] = self.to_tensor(color_aug(f))
    def get_color(self, path, do_flip):
        color = self.loader(path)
        
        if do_flip:
            color = color.transpose(Image.FLIP_LEFT_RIGHT)

        return color

    def get_depth(self, path, do_flip):

        # int32: recent Pillow opens the 16-bit PNG as uint16, which torch cannot collate
        depth_gt = np.array(Image.open(path)).astype(np.int32)
        if do_flip:
            depth_gt = np.fliplr(depth_gt)

        return depth_gt
    def __getitem__(self, index):
        """Returns a single training item from the dataset as a dictionary.

        Values correspond to torch tensors.
        Keys in the dictionary are either strings or tuples:

            ("color", <frame_id>, <scale>)          for raw colour images,
            ("color_aug", <frame_id>, <scale>)      for augmented colour images,
            ("K", scale) or ("inv_K", scale)        for camera intrinsics,
            "stereo_T"                              for camera extrinsics, and
            "depth_gt"                              for ground truth depth maps.

        <frame_id> is either:
            an integer (e.g. 0, -1, or 1) representing the temporal step relative to 'index',
        or
            "s" for the opposite image in the stereo pair.

        <scale> is an integer representing the scale of the image relative to the fullsize image:
            -1      images at native resolution as loaded from disk
            0       images resized to (self.width,      self.height     )
            1       images resized to (self.width // 2, self.height // 2)
            2       images resized to (self.width // 4, self.height // 4)
            3       images resized to (self.width // 8, self.height // 8)
        """
        scan = self.scans[index]
        sequence = scan["sequence"]
        inputs = {}

        inputs["sequence"] = scan["sequence"]
        inputs["index"] = scan["index"]
        
        do_color_aug = self.is_train and random.random() > 0.5
        do_flip = self.is_train and random.random() > 0.5

        inputs[("color", 0, 0)] = self.get_color(scan["image01"], do_flip)
        inputs["depth_gt"] = self.get_depth(scan["depth01"], do_flip)
        
        if sequence > 13:
            inputs[("color", 0, 0)] = inputs[("color", 0, 0)].crop(self.box)
            inputs["depth_gt"] = inputs["depth_gt"][:,180:590]
        inputs[("color", 0, 0)] = self.resize[0](inputs[("color", 0, 0)])
        inputs[("color", 0, 0)] = self.to_tensor(inputs[("color", 0, 0)])
        
        return inputs
# if __name__ == "__main__":
#     ds = HamlynDataset(data_path='/mnt/data-hdd2/Beilei/Dataset/Hamlyn', height=256, width=320, frame_idxs=[0, -1, 1], num_scales=4, is_train=True)
    
#     test = ds[0]


from .mono_dataset import MonoDataset


class HamlynTrainDataset(MonoDataset):
    """Hamlyn for self-supervised training, in the split-file format of the SCARED loader.

    A line of the split file is "<sequence folder> <frame index> l", e.g. "rectified08 1234 l";
    the frame is <data_path>/rectified08[/rectified08]/image01/0000001234.jpg (left view) and its
    temporal neighbours are frame index +-1 (tools/make_hamlyn_splits.py only lists frames that
    have both). Sequences above 13 are cropped to the endoscope's field of view, as at test time.
    The intrinsics below are a placeholder: the grid trains with --learn_intrinsics True.
    """

    def __init__(self, *args, **kwargs):
        super(HamlynTrainDataset, self).__init__(*args, **kwargs)
        self.K = np.array([[0.82, 0, 0.5, 0],
                           [0, 1.02, 0.5, 0],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]], dtype=np.float32)
        self.box = (180, 0, 590, 288)
        self._dirs = {}

    def check_depth(self):
        return False

    def sequence_dir(self, folder):
        if folder not in self._dirs:
            d = os.path.join(self.data_path, folder)
            if not os.path.isdir(os.path.join(d, "image01")):
                d = os.path.join(d, folder)     # extracted one level deeper
            self._dirs[folder] = d
        return self._dirs[folder]

    def get_image_path(self, folder, frame_index, side):
        return os.path.join(self.sequence_dir(folder), "image01",
                            "{:010d}{}".format(frame_index, self.img_ext))

    def get_color(self, folder, frame_index, side, do_flip):
        color = self.loader(self.get_image_path(folder, frame_index, side))
        if int(folder[-2:]) > 13:
            color = color.crop(self.box)
        if do_flip:
            color = color.transpose(Image.FLIP_LEFT_RIGHT)
        return color
