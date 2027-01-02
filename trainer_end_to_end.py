from __future__ import absolute_import, division, print_function

import shutil
import time
import json
import datasets
from datasets.scared_dataset import SCAREDRAWDataset
import models.encoders as encoders
import models.decoders as decoders
import models.endodac as endodac
#import models.hadepth as hadepth
import numpy as np
import cv2
import torch
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
import kornia

from utils.utils import *
from utils.layers import *
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
import wandb
from models.resnet_depth import ResnetDepth
from models.monovit_depth import MonoViTDepth

_DEPTH_COLORMAP = plt.get_cmap('plasma', 256)  # for plotting

splits_dir = os.path.join(os.path.dirname(__file__), "splits")

class Trainer:
    def __init__(self, options):
        self.opt = options
        self.log_path = os.path.join(self.opt.log_dir, self.opt.model_name)

        # wandb is started here (not at import) so evaluation scripts can import the
        # trainer, and --wandb_mode disabled/offline works for grid runs.
        wandb.init(project="EndoDAC_IIL", entity="cv_inside", mode=self.opt.wandb_mode,
                   name=self.opt.model_name, config=vars(self.opt))

        # checking height and width are multiples of 32
        assert self.opt.height % 32 == 0, "'height' must be a multiple of 32"
        assert self.opt.width % 32 == 0, "'width' must be a multiple of 32"

        self.models = {}  # 字典
        self.parameters_to_train = []  # 列表
        self.parameters_to_train_0 = []

        self.device = torch.device("cpu" if self.opt.no_cuda else "cuda")

        self.num_scales = len(self.opt.scales)  # 4
        self.num_input_frames = len(self.opt.frame_ids)  # 3
        self.num_pose_frames = 2 if self.opt.pose_model_input == "pairs" else self.num_input_frames  # 2

        assert self.opt.frame_ids[0] == 0, "frame_ids must start with 0"

        self.use_pose_net = not (self.opt.use_stereo and self.opt.frame_ids == [0])

        if self.opt.use_stereo:
            self.opt.frame_ids.append("s")

        if self.opt.depth_backbone == "endodac":
            self.models["depth_model"] = endodac.endodac(
                backbone_size = "base", r=self.opt.lora_rank, lora_type=self.opt.lora_type,
                image_shape=(224,280), pretrained_path=self.opt.pretrained_path,
                residual_block_indexes=self.opt.residual_block_indexes,
                include_cls_token=self.opt.include_cls_token,
                backbone_weights=self.opt.backbone_weights, da3_weights=self.opt.da3_weights,
                train_depth_head=self.opt.train_depth_head)
        elif self.opt.depth_backbone == "monovit":
            # MonoViT (Zhao et al., 3DV'22): MPViT-small + the HR nested decoder, trained here
            # from scratch under the same recipe as every other backbone.
            variant = getattr(self.opt, "mpvit_variant", "small")
            mpvit_weights = self.opt.mpvit_weights
            if mpvit_weights in ("random", "none", "scratch"):
                # deliberate random init: what the submission's MonoIIT row was trained with, since
                # its mpvit_small() takes no `pretrained` argument and loads no checkpoint
                mpvit_weights = None
            elif mpvit_weights is None:
                mpvit_weights = os.path.join(self.opt.pretrained_path, "mpvit_{}.pth".format(variant))
            self.models["depth_model"] = MonoViTDepth(
                scales=self.opt.scales, pretrained_weights=mpvit_weights, variant=variant)
        else:
            # CVIU ablation control: the same losses on a ResNet-18 U-Net (monodepth2 architecture)
            self.models["depth_model"] = ResnetDepth(
                self.opt.num_layers, self.opt.weights_init == "pretrained", self.opt.scales)
        self.models["depth_model"].to(self.device)
        # Every depth-model parameter goes to the optimizer, not only those trainable right
        # now: mark_only_part_as_trainable() switches DV-LoRA from lora_A/lora_B to
        # lora_U/lora_V after --warm_up_step, and Adam skips parameters whose grad is None.
        self.parameters_to_train += list(self.models["depth_model"].parameters())

        # Optical Flow Encoder
        """self.models["position_encoder"] = encoders.ResnetEncoder(
            self.opt.num_layers, self.opt.weights_init == "pretrained", num_input_images=2)  # 18
        self.models["position_encoder"].to(self.device)
        self.parameters_to_train_0 += list(self.models["position_encoder"].parameters())"""

        # Optical Flow Decoder
        """self.models["position"] = decoders.PositionDecoder(
            self.models["position_encoder"].num_ch_enc, self.opt.scales)
        self.models["position"].to(self.device)
        self.parameters_to_train_0 += list(self.models["position"].parameters())"""

        # Appearance Flow Encoder
        """self.models["transform_encoder"] = encoders.ResnetEncoder(
            self.opt.num_layers, self.opt.weights_init == "pretrained", num_input_images=2)  # 18
        self.models["transform_encoder"].to(self.device)
        self.parameters_to_train += list(self.models["transform_encoder"].parameters())"""
        
        #Appearance Flow Decoder
        """self.models["transform"] = decoders.TransformDecoder(
            self.models["transform_encoder"].num_ch_enc, self.opt.scales)
        self.models["transform"].to(self.device)
        self.parameters_to_train += list(self.models["transform"].parameters())"""

        if self.use_pose_net:

            if self.opt.pose_model_type == "separate_resnet":
                self.models["pose_encoder"] = encoders.ResnetEncoder(
                    self.opt.num_layers,
                    self.opt.weights_init == "pretrained",
                    num_input_images=self.num_pose_frames)
                self.models["pose_encoder"].to(self.device)
                self.parameters_to_train += list(self.models["pose_encoder"].parameters())

                self.models["pose"] = decoders.PoseDecoder(
                    self.models["pose_encoder"].num_ch_enc,
                    num_input_features=1,
                    num_frames_to_predict_for=2)

                # Illumination calibration of the warped source (CVIU ablation, --illum_calib):
                # local = spatially varying affine (LightingDecoder), global = one affine pair
                # per image (GlobalLightingHead), none = no lighting model at all.
                if self.opt.illum_calib == "local":
                    self.models["lighting"] = decoders.LightingDecoder(self.models["pose_encoder"].num_ch_enc, self.opt.scales)
                elif self.opt.illum_calib == "global":
                    self.models["lighting"] = decoders.GlobalLightingHead(self.models["pose_encoder"].num_ch_enc, self.opt.scales)
                elif self.opt.illum_calib == "basis":
                    # the affine model of Eq. (1) restricted to a polynomial field: one family
                    # whose degree 0 is the global model and whose limit is the dense one
                    self.models["lighting"] = decoders.BasisLightingHead(
                        self.models["pose_encoder"].num_ch_enc, self.opt.scales,
                        degree=self.opt.illum_basis_degree,
                        grid=(self.opt.height, self.opt.width))
                if "lighting" in self.models:
                    self.models["lighting"].to(self.device)
                    self.parameters_to_train += list(self.models["lighting"].parameters())

            elif self.opt.pose_model_type == "shared":
                self.models["pose"] = decoders.PoseDecoder(
                    self.models["encoder"].num_ch_enc, self.num_pose_frames)

            elif self.opt.pose_model_type == "posecnn":
                self.models["pose"] = decoders.PoseCNN(
                    self.num_input_frames if self.opt.pose_model_input == "all" else 2)

            self.models["pose"].to(self.device)
            self.parameters_to_train += list(self.models["pose"].parameters())
            
            if self.opt.learn_intrinsics:
                self.models['intrinsics_head'] = decoders.IntrinsicsHead(self.models["pose_encoder"].num_ch_enc)
                self.models['intrinsics_head'].to(self.device)
                self.parameters_to_train += list(self.models['intrinsics_head'].parameters())

        if self.opt.predictive_mask:
            assert self.opt.disable_automasking, \
                "When using predictive_mask, please disable automasking with --disable_automasking"

            # Our implementation of the predictive masking baseline has the the same architecture
            # as our depth decoder. We predict a separate mask for each source frame.
            self.models["predictive_mask"] = decoders.DepthDecoder(
                self.models["encoder"].num_ch_enc, self.opt.scales,
                num_output_channels=(len(self.opt.frame_ids) - 1))
            self.models["predictive_mask"].to(self.device)
            self.parameters_to_train += list(self.models["predictive_mask"].parameters())

        if self.opt.depth_lr is not None:
            # two groups: the depth network at --depth_lr, everything else at --learning_rate
            depth_ids = {id(p) for p in self.models["depth_model"].parameters()}
            groups = [{"params": [p for p in self.parameters_to_train if id(p) in depth_ids],
                       "lr": self.opt.depth_lr},
                      {"params": [p for p in self.parameters_to_train if id(p) not in depth_ids],
                       "lr": self.opt.learning_rate}]
            print("Depth network trains at lr {}, the pose/lighting heads at {}".format(
                self.opt.depth_lr, self.opt.learning_rate))
        else:
            groups = self.parameters_to_train
        self.model_optimizer = optim.Adam(groups, self.opt.learning_rate)
        self.model_lr_scheduler = optim.lr_scheduler.StepLR(
            self.model_optimizer, self.opt.scheduler_step_size, 0.1)
        """self.model_optimizer_0 = optim.Adam(self.parameters_to_train_0, 1e-4)
        self.model_lr_scheduler_0 = optim.lr_scheduler.StepLR(
            self.model_optimizer_0, self.opt.scheduler_step_size, 0.1)"""

        if self.opt.load_weights_folder is not None:
            self.load_model()

        print("Training model named:\n  ", self.opt.model_name)
        print("Models and tensorboard events files are saved to:\n  ", self.opt.log_dir)
        print("Training is using:\n  ", self.device)

        # data
        from datasets.hamlyn_dataset import HamlynTrainDataset
        datasets_dict = {"endovis": SCAREDRAWDataset, "hamlyn": HamlynTrainDataset}
        self.dataset = datasets_dict[self.opt.dataset]
        # The end-of-epoch evaluation runs on the SCARED test split with its exported ground
        # truth. Other training sets have neither, so they skip it and keep weights_last only.
        self.epoch_eval = self.opt.dataset == "endovis"

        fpath = os.path.join(os.path.dirname(__file__), "splits", self.opt.split, "{}_files.txt")
        train_filenames = readlines(fpath.format("train"))
        val_filenames = readlines(fpath.format("val"))
        test_filenames = readlines(fpath.format("test")) if self.epoch_eval else []
        img_ext = '.jpg'  

        num_train_samples = len(train_filenames)
        self.num_total_steps = num_train_samples // self.opt.batch_size * self.opt.num_epochs

        train_dataset = self.dataset(
            self.opt.data_path, train_filenames, self.opt.height, self.opt.width,
            self.opt.frame_ids, 4, is_train=True, img_ext=img_ext)
        # only the training split augments, so this is the only loader it matters for
        train_dataset.consistent_color_aug = self.opt.color_aug_consistent
        self.train_loader = DataLoader(
            train_dataset, self.opt.batch_size, True,
            num_workers=self.opt.num_workers, pin_memory=True, drop_last=True)
        val_dataset = self.dataset(
            self.opt.data_path, val_filenames, self.opt.height, self.opt.width,
            self.opt.frame_ids, 4, is_train=False, img_ext=img_ext)
        self.val_loader = DataLoader(
            val_dataset, self.opt.batch_size, False,
            num_workers=1, pin_memory=True, drop_last=True)
        test_dataset = []
        if self.epoch_eval:
            test_dataset = self.dataset(
                self.opt.data_path, test_filenames, self.opt.height, self.opt.width,
                self.opt.frame_ids, 4, is_train=False, img_ext=img_ext)
            self.test_loader = DataLoader(
                test_dataset, 1, False,
                num_workers=1, pin_memory=True, drop_last=True)
        self.val_iter = iter(self.val_loader)

        self.writers = {}
        for mode in ["train", "val"]:
            self.writers[mode] = SummaryWriter(os.path.join(self.log_path, mode))

        if not self.opt.no_ssim:
            self.ssim = SSIM()
            self.ssim.to(self.device)

        if self.opt.iif_loss == "ssim":
            # separate instance so --no_ssim does not disable the IIF branch
            self.iif_ssim = SSIM()
            self.iif_ssim.to(self.device)

        self.spatial_transform = SpatialTransformer((self.opt.height, self.opt.width))
        self.spatial_transform.to(self.device)

        self.get_occu_mask_backward = get_occu_mask_backward((self.opt.height, self.opt.width))
        self.get_occu_mask_backward.to(self.device)

        self.get_occu_mask_bidirection = get_occu_mask_bidirection((self.opt.height, self.opt.width))
        self.get_occu_mask_bidirection.to(self.device)

        self.backproject_depth = {}
        self.project_3d = {}
        #self.position_depth = {}
        
        for scale in self.opt.scales:
            h = self.opt.height // (2 ** scale)
            w = self.opt.width // (2 ** scale)

            self.backproject_depth[scale] = BackprojectDepth(self.opt.batch_size, h, w)
            self.backproject_depth[scale].to(self.device)

            self.project_3d[scale] = Project3D(self.opt.batch_size, h, w)
            self.project_3d[scale].to(self.device)

            #self.position_depth[scale] = optical_flow((h, w), self.opt.batch_size, h, w)
            #self.position_depth[scale].to(self.device)

        self.depth_metric_names = [
            "de/abs_rel", "de/sq_rel", "de/rmse", "de/log_rmse", "da/a1", "da/a2", "da/a3"]

        if self.epoch_eval:
            gt_path = os.path.join(splits_dir, self.opt.eval_split, "gt_depths.npz")
            self.gt_depths = np.load(gt_path, fix_imports=True, encoding='latin1')["data"]
        
        print("Using split:\n  ", self.opt.split)
        print("There are {:d} training items, {:d} validation items and {:d} testing items\n".format(
            len(train_dataset), len(val_dataset), len(test_dataset)))

        self.save_opts()
        Total_params = 0
        Trainable_params = 0
        NonTrainable_params = 0
        for name, param in self.models["depth_model"].named_parameters():
            mulValue = np.prod(param.size())
            Total_params += mulValue
            if param.requires_grad == False:
                NonTrainable_params += mulValue
                # print(name)
            else:
                Trainable_params += mulValue


        print(f'Total params: {Total_params}')
        print(f'Trainable params: {Trainable_params}')
        print(f'Non-trainable params: {NonTrainable_params}')
        print(f'Trainable params ratio: {100 * Trainable_params / Total_params}%')

    def set_train_0(self):
        """Convert all models to training mode
        """
        """for param in self.models["position_encoder"].parameters():
            param.requires_grad = True
        for param in self.models["position"].parameters():
            param.requires_grad = True"""

        for param in self.models["depth_model"].parameters():
            param.requires_grad = False
        for param in self.models["pose_encoder"].parameters():
            param.requires_grad = False
        for param in self.models["pose"].parameters():
            param.requires_grad = False
        """for param in self.models["transform_encoder"].parameters():
            param.requires_grad = False"""
        """for param in self.models["transform"].parameters():
            param.requires_grad = False"""
        if self.opt.learn_intrinsics:
            for param in self.models["intrinsics_head"].parameters():
                param.requires_grad = False
            
        #self.models["position_encoder"].train()
        #self.models["position"].train()

        self.models["depth_model"].eval()
        self.models["pose_encoder"].eval()
        self.models["pose"].eval()
        #self.models["transform_encoder"].eval()
        #self.models["transform"].eval()
        if self.opt.learn_intrinsics:
            self.models["intrinsics_head"].eval()

    def set_train(self):
        """Convert all models to training mode
        """
        """for param in self.models["position_encoder"].parameters():
            param.requires_grad = False
        for param in self.models["position"].parameters():
            param.requires_grad = False"""

        for name, param in self.models["depth_model"].named_parameters():
            if "seed_" not in name:
                param.requires_grad = True
        if self.opt.depth_backbone == "endodac":
            warm_up = self.step < self.opt.warm_up_step
            if self.step == self.opt.warm_up_step:
                print("Warm-up finished at step {}: DV-LoRA now trains lora_U/lora_V (lora_A/lora_B frozen)".format(self.step))
            endodac.mark_only_part_as_trainable(self.models["depth_model"], warm_up=warm_up)
            if getattr(self.models["depth_model"], "train_depth_head", False):
                for param in self.models["depth_model"].depth_head.parameters():
                    param.requires_grad = True
        for param in self.models["pose_encoder"].parameters():
            param.requires_grad = True
        for param in self.models["pose"].parameters():
            param.requires_grad = True
        """for param in self.models["transform_encoder"].parameters():
            param.requires_grad = True"""
        """for param in self.models["transform"].parameters():
            param.requires_grad = True"""
        if "lighting" in self.models:
            for param in self.models["lighting"].parameters():
                param.requires_grad = True
        
        if self.opt.learn_intrinsics:
            for param in self.models["intrinsics_head"].parameters():
                param.requires_grad = True

        #self.models["position_encoder"].eval()
        #self.models["position"].eval()

        self.models["depth_model"].train()
        self.models["pose_encoder"].train()
        self.models["pose"].train()
        if "lighting" in self.models:
            self.models["lighting"].train()
        #self.models["transform_encoder"].train()
        #self.models["transform"].train()
        if self.opt.learn_intrinsics:
            self.models["intrinsics_head"].train()

    def set_eval(self):
        """Convert all models to testing/evaluation mode
        """
        self.models["depth_model"].eval()
        #self.models["transform_encoder"].eval()
        #self.models["transform"].eval()
        self.models["pose_encoder"].eval()
        self.models["pose"].eval()
        if self.opt.learn_intrinsics:
            self.models["intrinsics_head"].eval()


    def _iif_descriptors(self, img):
        """Descriptors of img at every pooling factor of --iif_scales (a list, one per scale)."""
        out = []
        for k in getattr(self.opt, "iif_scales", [1]):
            x = img if k == 1 else F.avg_pool2d(img, k)
            out.append(get_multichannel_invariant_features(
                x, eps=self.opt.iif_eps, channels=getattr(self.opt, "iif_channels", ["gray"]),
                chroma_delta=getattr(self.opt, "iif_chroma_delta", 0.02)))
        return out

    def get_illumination_invariant_loss(self, pred, target=None, features_t=None):
        """Illumination-invariant loss on Robinson descriptors, (B,1,H,W) in [0,1].

        `features_t` lets the caller pass the precomputed target descriptors (the list returned
        by _iif_descriptors) so they are not recomputed for every scale / frame. With several
        --iif_scales the per-scale loss maps are upsampled to full resolution and averaged.
        """
        if features_t is None:
            features_t = self._iif_descriptors(target)
        features_p = self._iif_descriptors(pred)
        total = 0
        for fp, ft in zip(features_p, features_t):
            if self.opt.iif_loss == "l2":
                d = get_illumination_invariant_l2(fp, ft)
            else:  # "ssim": kept as an ablation; its ratio form is concave in the descriptor error
                d = self.iif_ssim(fp, ft).mean(1, True)
            if d.shape[-2:] != pred.shape[-2:]:
                d = F.interpolate(d, size=pred.shape[-2:], mode="bilinear", align_corners=False)
            total = total + d
        return total / len(features_p)

    def get_highlight_mask(self, image):
        """
        Compute highlight mask as defined in HADepth (Eq. 6–8).

        Args:
            image : (B,3,H,W) RGB in [0,1]

        Returns:
            mask  : (B,1,H,W)
                    1 = non-highlight
                    0 = highlight
        """

        # RGB -> HSV (GPU)
        hsv = kornia.color.rgb_to_hsv(image)

        S = hsv[:, 1:2, :, :]  # saturation
        V = hsv[:, 2:3, :, :]  # brightness

        # Per-image statistics
        S_mean = S.mean(dim=[2, 3], keepdim=True)
        V_mean = V.mean(dim=[2, 3], keepdim=True)

        # Paper thresholds (Eq. 7–8)
        S_hard = 0.1
        V_hard = 0.9

        S_tau = torch.minimum(
            S_mean - 0.2,
            torch.tensor(S_hard, device=image.device)
        )

        V_tau = torch.maximum(
            V_mean + 0.2,
            torch.tensor(V_hard, device=image.device)
        )

        # Clamp for numerical safety
        S_tau = torch.clamp(S_tau, min=0.0)
        V_tau = torch.clamp(V_tau, max=1.0)

        # Highlight condition (Eq. 6)
        highlight = (S < S_tau) & (V > V_tau)

        mask = torch.ones_like(S)
        mask[highlight] = 0.0

        return mask

    def compute_highlight_aware_loss(self, pred, target, reprojection_loss_mask, alpha=0.85):
        """Highlight-aware photometric loss (HADepth Eq. 9-11), masked as a whole.

        The per-pixel map alpha*SSIM + (1-alpha)*L1 is averaged over the pixels that
        are both automask-valid and non-specular. Masking only the L1 term (as
        before) left 85% of the loss unmasked, which silently disabled both the
        highlight handling and monodepth2's automasking.

        Args:
            pred   : synthesized image I_{s->t} (B,3,H,W)
            target : target image I_t (B,3,H,W)
            reprojection_loss_mask : automask, 1 = supervise (B,1,H,W)
            alpha  : SSIM weight

        Returns:
            loss : scalar, mean over the supervised pixels of the batch
            highlight_mask : (B,1,H,W), 1 = non-highlight, 0 = highlight. It does
                             not include the automask; callers combine the two.
        """
        highlight_mask = self.get_highlight_mask(target)
        mask = highlight_mask * reprojection_loss_mask

        ssim_map = kornia.losses.ssim_loss(
            pred, target, window_size=7, reduction='none').mean(1, True)  # (B,1,H,W)
        l1_map = torch.abs(pred - target).mean(1, True)                   # (B,1,H,W)
        photo_map = alpha * ssim_map + (1 - alpha) * l1_map

        loss = (photo_map * mask).sum() / (mask.sum() + 1e-6)
        return loss, highlight_mask


    def train(self):
        """Run the entire training pipeline
        """
        self.epoch = 0
        self.step = 0
        self.start_time = time.time()
        # --epoch_checkpoints: improved keeps a weights_<epoch> folder for every epoch that lowers
        # the test RMSE (up to 20 folders, ~11 GB per Depth Anything run), best keeps only the most
        # recent of them, none keeps no epoch folder. weights_last is written every epoch regardless.
        keep = getattr(self.opt, "epoch_checkpoints", "improved")
        previous = None
        for self.epoch in range(self.opt.num_epochs):
            self.run_epoch()
            improved = False
            if not self.epoch_eval:
                pass
            elif self.epoch == 0:
                rmse, a1 = self.run_epoch_eval()
                improved = True
            else:
                rmse_new, a1_new = self.run_epoch_eval()
                if rmse_new < rmse:
                    rmse = rmse_new
                    # a1 = a1_new
                    improved = True
            if improved and keep != "none":
                self.save_model(mode='epoch')
                current = os.path.join(self.log_path, "models", "weights_{}".format(self.epoch))
                # the new folder is complete before the one it supersedes is removed
                if keep == "best" and previous is not None and previous != current:
                    shutil.rmtree(previous, ignore_errors=True)
                previous = current
            self.save_model(mode='last')
        # completion marker, so an orchestrator can tell a finished run from an interrupted one
        with open(os.path.join(self.log_path, "train_complete.txt"), "w") as f:
            f.write("epochs {}\n".format(self.opt.num_epochs))

    def run_epoch(self):
        """Run a single epoch of training and validation
        """

        print("Training")

        for batch_idx, inputs in enumerate(self.train_loader):

            before_op_time = time.time()

            # position
            """
            self.set_train_0()
            _, losses_0 = self.process_batch_0(inputs)
            self.model_optimizer_0.zero_grad()
            losses_0["loss"].backward()
            self.model_optimizer_0.step()"""

            # depth, pose, transform
            self.set_train()
            outputs, losses = self.process_batch(inputs)
            self.model_optimizer.zero_grad()
            losses["loss"].backward()
            self.model_optimizer.step()
            
            duration = time.time() - before_op_time

            phase = batch_idx % self.opt.log_frequency == 0

            if phase:

                self.log_time(batch_idx, duration, losses["loss"].cpu().data)
                self.log("train", inputs, outputs, losses)
                self.val()

            self.step += 1
            
        self.model_lr_scheduler.step()
        #self.model_lr_scheduler_0.step()

    def run_epoch_eval(self):
        """Run a single epoch of evaluation
        """

        print("Evaluating")
        MIN_DEPTH = 1e-3
        MAX_DEPTH = 150
        
        self.set_eval()
        pred_depths = []
        for batch_idx, inputs in enumerate(self.test_loader):
            input_color = inputs[("color", 0, 0)].cuda()

            if self.opt.post_process:
                # Post-processed results require each image to have two forward passes
                input_color = torch.cat((input_color, torch.flip(input_color, [3])), 0)

            # output = self.models["depth"](self.models["encoder"](input_color))
            output = self.models["depth_model"](input_color)
            _, pred_depth = disp_to_depth(output[("disp", 0)], self.opt.min_depth, self.opt.max_depth)
            pred_depth = pred_depth[:, 0].cpu().detach().numpy()
            pred_depths.append(pred_depth)
            
        pred_depths = np.concatenate(pred_depths)
        
        errors = []
        ratios = []
        
        for i in range(pred_depths.shape[0]):
            gt_depth = self.gt_depths[i]
            gt_height, gt_width = gt_depth.shape[:2]

            pred_depth = pred_depths[i]
            pred_depth = cv2.resize(pred_depth, (gt_width, gt_height))
            
            mask = np.logical_and(gt_depth > MIN_DEPTH, gt_depth < MAX_DEPTH)
            pred_depth = pred_depth[mask]
            gt_depth = gt_depth[mask]

            pred_depth *= self.opt.pred_depth_scale_factor
            # print(pred_depth.max(), pred_depth.min())
            if not self.opt.disable_median_scaling:
                ratio = np.median(gt_depth) / np.median(pred_depth)
                ratios.append(ratio)
                pred_depth *= ratio

            pred_depth[pred_depth < MIN_DEPTH] = MIN_DEPTH
            pred_depth[pred_depth > MAX_DEPTH] = MAX_DEPTH
            
            errors.append(compute_errors(gt_depth, pred_depth))
        if not self.opt.disable_median_scaling:
            ratios = np.array(ratios)
            med = np.median(ratios)
            print(" Scaling ratios | med: {:0.3f} | std: {:0.3f}".format(med, np.std(ratios / med)))

        mean_errors = np.array(errors).mean(0)

        writer = self.writers["train"]
        for i in range(len(mean_errors)):
            writer.add_scalar(self.depth_metric_names[i], mean_errors[i], self.epoch)
        print("\n  " + ("{:>8} | " * 7).format("abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3"))
        print(("&{: 8.3f}  " * 7).format(*mean_errors.tolist()) + "\\\\")
        
        self.set_train()
        
        return mean_errors[2], mean_errors[4]

    def process_batch_0(self, inputs):
        """Pass a minibatch through the network and generate images and losses
        """
        for key, ipt in inputs.items():
            inputs[key] = ipt.to(self.device)

        outputs = {}
        outputs.update(self.predict_poses_0(inputs))
        losses = self.compute_losses_0(inputs, outputs)

        return outputs, losses

    def predict_poses(self, inputs):
        """Predict poses between input frames for monocular sequences.
        """
        outputs = {}
        if self.num_pose_frames == 2:
            pose_feats = {f_i: inputs["color_aug", f_i, 0] for f_i in self.opt.frame_ids}

            for f_i in self.opt.frame_ids[1:]:

                if f_i != "s":

                    inputs_all = [pose_feats[f_i], pose_feats[0]]
                    #inputs_all_reverse = [pose_feats[0], pose_feats[f_i]]
                    pose_inputs = [self.models["pose_encoder"](torch.cat(inputs_all, 1))]
                    
                    # Original
                    #axisangle, translation = self.models["pose"](pose_inputs)

                    axisangle, translation, intermediate_feature = self.models["pose"](pose_inputs)

                    if self.opt.learn_intrinsics:
                        cam_K = self.models['intrinsics_head'](
                        intermediate_feature, self.opt.width, self.opt.height)
                        inv_K = torch.inverse(cam_K)
                        outputs[('K', 0)] = cam_K
                        outputs[('inv_K', 0)] = inv_K

                    outputs[("axisangle", 0, f_i)] = axisangle
                    outputs[("translation", 0, f_i)] = translation

                    # Invert the matrix if the frame id is negative
                    outputs[("cam_T_cam", 0, f_i)] = transformation_from_parameters(
                        axisangle[:, 0], translation[:, 0])
                    
                    if "lighting" in self.models:
                        outputs_lighting = self.models["lighting"](pose_inputs[0])
                    else:
                        # --illum_calib none: identity calibration (c=1, b=0); the (B,1,1,1)
                        # maps are broadcast to full resolution by the interpolation below
                        ones = torch.ones(pose_inputs[0][-1].shape[0], 1, 1, 1, device=self.device)
                        outputs_lighting = {}
                        for scale in self.opt.scales:
                            outputs_lighting[("contrast", scale)] = ones
                            outputs_lighting[("brightness", scale)] = torch.zeros_like(ones)
                    
                    #Lighting      
                    for scale in self.opt.scales:
                        outputs["b_"+str(scale)+"_"+str(f_i)] = outputs_lighting[("brightness", scale)]
                        outputs["c_"+str(scale)+"_"+str(f_i)] = outputs_lighting[("contrast", scale)] 

            #Lighting
            for f_i in self.opt.frame_ids[1:]:
                for scale in self.opt.scales:
                    outputs[("bh",scale, f_i)] = F.interpolate(outputs["b_"+str(scale)+"_"+str(f_i)], [self.opt.height, self.opt.width], mode="bilinear", align_corners=False)
                    outputs[("ch",scale, f_i)] = F.interpolate(outputs["c_"+str(scale)+"_"+str(f_i)], [self.opt.height, self.opt.width], mode="bilinear", align_corners=False)
                                
                
        return outputs
    
    def compute_loss_masks(self, reprojection_loss, identity_reprojection_loss, inputs):
        """ Compute loss masks for each of standard reprojection and depth hint
        reprojection"""

        if identity_reprojection_loss is None:
            # we are not using automasking - standard reprojection loss applied to all pixels
            reprojection_loss_mask = torch.ones_like(reprojection_loss)

        else:
            # we are using automasking
            #print(reprojection_loss.shape)
            #print(identity_reprojection_loss.shape)
            all_losses = torch.cat([reprojection_loss, identity_reprojection_loss], dim=1)
            idxs = torch.argmin(all_losses, dim=1, keepdim=True)
            reprojection_loss_mask = (idxs == 0).float()           
            
        return reprojection_loss_mask

    def compute_losses(self, inputs, outputs):

        losses = {}
        total_loss = 0

        use_iif = self.opt.illumination_invariant > 0
        # target is the same for every scale / frame: compute its descriptor once
        features_t = self._iif_descriptors(inputs[("color", 0, 0)]) if use_iif else None
        # weight of the photometric term: 1 during the warm-up, --photometric_weight afterwards
        iif_automask = use_iif and getattr(self.opt, "automask", "photometric") == "iif"
        w_photo = getattr(self.opt, "photometric_weight", 1.0)
        if self.epoch < getattr(self.opt, "photometric_warmup_epochs", 0):
            w_photo = 1.0


        for scale in self.opt.scales:
            loss = 0
            loss_reprojection = 0
            loss_ilumination_invariant = 0
            loss_calib = 0
            iif_coverage = 0

            if self.opt.v1_multiscale:
                source_scale = scale
            else:
                source_scale = 0

            disp = outputs[("disp", scale)]
            color = inputs[("color", 0, scale)]
            source_frames = self.opt.frame_ids[1:]
            if getattr(self.opt, "reprojection", "avg") == "min":
                # Monodepth2 (Godard et al., 2019, sec. 3.2): per-pixel minimum of the photometric
                # error over the source frames and over their unwarped copies (auto-masking), then
                # the mean over all pixels. The noise breaks the ties of static regions.
                assert not use_iif and self.opt.photometric == "standard" and self.opt.calib_supervision <= 0, \
                    "--reprojection min is the plain Monodepth2 loss: no II loss, highlight term or calibration supervision"
                target = inputs[("color", 0, 0)]
                warped = torch.cat([self.compute_reprojection_loss(
                    outputs[("color_refined", f, scale)], target) for f in source_frames], 1)
                unwarped = torch.cat([self.compute_reprojection_loss(
                    inputs[("color", f, source_scale)], target) for f in source_frames], 1)
                unwarped = unwarped + torch.randn(unwarped.shape, device=unwarped.device) * 0.00001
                to_optimise, _ = torch.min(torch.cat([unwarped, warped], 1), dim=1)
                # the factor 2 cancels the division by the number of source frames below
                loss_reprojection = 2.0 * to_optimise.mean()
                source_frames = []

            #Losses & compute mask
            for frame_id in source_frames:
                # Mask
                target = inputs[("color", 0, 0)]
                pred = outputs[("color", frame_id, scale)]                

                if iif_automask:
                    # automask on the descriptor distance: a pixel is kept when warping the
                    # source brings its descriptor closer to the target's than leaving it in place
                    with torch.no_grad():
                        rep = self.get_illumination_invariant_loss(pred, features_t=features_t)
                        rep_identity = self.get_illumination_invariant_loss(
                            inputs[("color", frame_id, source_scale)], features_t=features_t)
                else:
                    rep = self.compute_reprojection_loss(pred, target)

                    pred = inputs[("color", frame_id, source_scale)]
                    rep_identity = self.compute_reprojection_loss(pred, target)

                reprojection_loss_mask = self.compute_loss_masks(rep,rep_identity,target)

                # Photometric loss on the illumination-corrected warp, averaged over the
                # automask-valid pixels. "highlight" (HADepth) additionally drops specular
                # pixels from both its SSIM and L1 terms; "standard" is monodepth2's SSIM+L1.
                pred = outputs[("color_refined", frame_id, scale)]
                if self.opt.photometric == "highlight":
                    loss_photo, highlight_mask = self.compute_highlight_aware_loss(pred, target, reprojection_loss_mask)
                else:
                    photo_map = self.compute_reprojection_loss(pred, target)
                    loss_photo = (photo_map * reprojection_loss_mask).sum() / (reprojection_loss_mask.sum() + 1e-6)
                    highlight_mask = torch.ones_like(reprojection_loss_mask)
                loss_reprojection += loss_photo

                if use_iif:
                    # Illumination-invariant loss. The Robinson descriptor at a pixel mixes
                    # its 3x3 neighbourhood, so supervise only pixels whose whole support is
                    # automask-valid and non-specular (3x3 erosion of the joint mask).
                    iif_mask = get_feature_oclution_mask(reprojection_loss_mask * highlight_mask)
                    iif_coverage += iif_mask.mean().detach()
                    # On the RAW warp, not on the calibrated one. The descriptor is invariant to
                    # a constant (c, b) only; the local calibration field varies over a few
                    # pixels, so on `color_refined` the lighting head could lower this loss by
                    # itself, without the depth moving (audit of 2026-11-25: with the geometry
                    # fixed, optimising the field alone took it from 0.257 to 0.063).
                    loss_ilumination_invariant += (self.get_illumination_invariant_loss(
                        outputs[("color", frame_id, scale)], features_t=features_t) * iif_mask).sum() / (iif_mask.sum() + 1e-6)

                if self.opt.calib_supervision > 0 and "lighting" in self.models:
                    # supervise the calibration with the affine pair that best explains the warp:
                    # SSIM and L1 constrain (c, b) too weakly for it to track illumination
                    light = self.models["lighting"]
                    loss_calib += calibration_supervision_loss(
                        outputs[("ch", scale, frame_id)], outputs[("bh", scale, frame_id)],
                        outputs[("color", frame_id, scale)], target,
                        reprojection_loss_mask * highlight_mask,
                        patch=self.opt.calib_patch,
                        alpha=getattr(light, "alpha", 0.10), beta=getattr(light, "beta", 0.05),
                        blur=getattr(light, "_gaussian_blur_depthwise", None))
 
            
            loss += w_photo * loss_reprojection / 2.0
            loss += self.opt.illumination_invariant * loss_ilumination_invariant / 2.0
            if self.opt.calib_supervision > 0:
                loss += self.opt.calib_supervision * loss_calib / 2.0
                losses["loss_calib/{}".format(scale)] = loss_calib / 2.0
            losses["iif_mask_coverage/{}".format(scale)] = iif_coverage / (len(self.opt.frame_ids) - 1)
            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-7)
            smooth_loss = get_smooth_loss(norm_disp, color)

            loss += self.opt.disparity_smoothness * smooth_loss / (2 ** scale)
            total_loss += loss
            losses["loss/{}".format(scale)] = loss

        total_loss /= self.num_scales
        losses["loss"] = total_loss
        return losses


    def process_batch(self, inputs):
        """Pass a minibatch through the network and generate images and losses
        """
        for key, ipt in inputs.items():
            inputs[key] = ipt.to(self.device)
        outputs = self.models["depth_model"](inputs["color_aug", 0, 0])

        if self.use_pose_net:
            outputs.update(self.predict_poses(inputs))

        self.generate_images_pred(inputs, outputs)
        losses = self.compute_losses(inputs, outputs)

        return outputs, losses

    def predict_poses__(self, inputs, disps):
        """Predict poses between input frames for monocular sequences.
        """
        outputs = {}
        if self.num_pose_frames == 2:
            pose_feats = {f_i: inputs["color_aug", f_i, 0] for f_i in self.opt.frame_ids}
                
            for f_i in self.opt.frame_ids[1:]:

                if f_i != "s":
                    
                    inputs_all = [pose_feats[f_i], pose_feats[0]]
                    inputs_all_reverse = [pose_feats[0], pose_feats[f_i]]

                    # position
                    """position_inputs = self.models["position_encoder"](torch.cat(inputs_all, 1))
                    position_inputs_reverse = self.models["position_encoder"](torch.cat(inputs_all_reverse, 1))
                    outputs_0 = self.models["position"](position_inputs)
                    outputs_1 = self.models["position"](position_inputs_reverse)"""

                    for scale in self.opt.scales:

                        outputs[("position", scale, f_i)] = outputs_0[("position", scale)]
                        outputs[("position", "high", scale, f_i)] = F.interpolate(
                            outputs[("position", scale, f_i)], [self.opt.height, self.opt.width], mode="bilinear", align_corners=True)
                        outputs[("registration", scale, f_i)] = self.spatial_transform(inputs[("color", f_i, 0)], outputs[("position", "high", scale, f_i)])
                    
                        outputs[("position_reverse", scale, f_i)] = outputs_1[("position", scale)]
                        outputs[("position_reverse", "high", scale, f_i)] = F.interpolate(
                            outputs[("position_reverse", scale, f_i)], [self.opt.height, self.opt.width], mode="bilinear", align_corners=True)
                        outputs[("occu_mask_backward", scale, f_i)],  outputs[("occu_map_backward", scale, f_i)]= self.get_occu_mask_backward(outputs[("position_reverse", "high", scale, f_i)])
                        outputs[("occu_map_bidirection", scale, f_i)] = self.get_occu_mask_bidirection(outputs[("position", "high", scale, f_i)],
                                                                                                          outputs[("position_reverse", "high", scale, f_i)])

                    # transform
                    transform_input = [outputs[("registration", 0, f_i)], inputs[("color", 0, 0)]]
                    transform_inputs = self.models["transform_encoder"](torch.cat(transform_input, 1))
                    outputs_2 = self.models["transform"](transform_inputs)

                    for scale in self.opt.scales:

                        outputs[("transform", scale, f_i)] = outputs_2[("transform", scale)]
                        outputs[("transform", "high", scale, f_i)] = F.interpolate(
                            outputs[("transform", scale, f_i)], [self.opt.height, self.opt.width], mode="bilinear", align_corners=True)
                        outputs[("refined", scale, f_i)] = (outputs[("transform", "high", scale, f_i)] * outputs[("occu_mask_backward", 0, f_i)].detach()  + inputs[("color", 0, 0)])
                        outputs[("refined", scale, f_i)] = torch.clamp(outputs[("refined", scale, f_i)], min=0.0, max=1.0)
                        # outputs[("grad_refined", scale, f_i)] = get_gradmap(outputs[("refined", scale, f_i)])
                                                                                            

                    # pose
                    pose_inputs = [self.models["pose_encoder"](torch.cat(inputs_all, 1))]
                    axisangle, translation, intermediate_feature = self.models["pose"](pose_inputs)

                    if self.opt.learn_intrinsics:
                        cam_K = self.models['intrinsics_head'](
                        intermediate_feature, self.opt.width, self.opt.height)
                        inv_K = torch.inverse(cam_K)
                        outputs[('K', 0)] = cam_K
                        outputs[('inv_K', 0)] = inv_K
                    
                    outputs[("axisangle", 0, f_i)] = axisangle
                    outputs[("translation", 0, f_i)] = translation
                    outputs[("cam_T_cam", 0, f_i)] = transformation_from_parameters(
                        axisangle[:, 0], translation[:, 0])
                    
        return outputs

    def generate_images_pred(self, inputs, outputs):
        """Generate the warped (reprojected) color images for a minibatch.
        Generated images are saved into the `outputs` dictionary.
        """
        for scale in self.opt.scales:
            
            disp = outputs[("disp", scale)]
            if self.opt.v1_multiscale:
                source_scale = scale
            else:
                disp = F.interpolate(
                    disp, [self.opt.height, self.opt.width], mode="bilinear", align_corners=True)

            _, depth = disp_to_depth(disp, self.opt.min_depth, self.opt.max_depth)

            outputs[("depth", 0, scale)] = depth

            source_scale = 0
            if not self.opt.learn_intrinsics:
                cam_K = inputs[("K", source_scale)]
                inv_K = inputs[("inv_K", source_scale)]
            else:
                cam_K = outputs[('K', source_scale)]
                inv_K = outputs[('inv_K', source_scale)]
                # if self.step % (self.opt.log_frequency*5) == 0:
                #     print("predicted K:", cam_K[0])
                #     print("true K:", inputs[("K", 0)][0] )
            for i, frame_id in enumerate(self.opt.frame_ids[1:]):

                if frame_id == "s":
                    T = inputs["stereo_T"]
                else:
                    T = outputs[("cam_T_cam", 0, frame_id)]

                # from the authors of https://arxiv.org/abs/1712.00175
                if self.opt.pose_model_type == "posecnn":

                    axisangle = outputs[("axisangle", 0, frame_id)]
                    translation = outputs[("translation", 0, frame_id)]

                    inv_depth = 1 / depth
                    mean_inv_depth = inv_depth.mean(3, True).mean(2, True)

                    T = transformation_from_parameters(
                        axisangle[:, 0], translation[:, 0] * mean_inv_depth[:, 0], frame_id < 0)

                cam_points = self.backproject_depth[source_scale](
                    depth, inv_K)
                pix_coords = self.project_3d[source_scale](
                    cam_points, cam_K, T)

                outputs[("sample", frame_id, scale)] = pix_coords

                outputs[("color", frame_id, scale)] = F.grid_sample(
                    inputs[("color", frame_id, source_scale)],
                    outputs[("sample", frame_id, scale)],
                    padding_mode="border",
                    align_corners=True)

                outputs[("color_refined", frame_id, scale)] = outputs[("ch",scale, frame_id)] * outputs[("color", frame_id, scale)] + outputs[("bh", scale, frame_id)]

    def compute_reprojection_loss(self, pred, target):

        abs_diff = torch.abs(target - pred)
        l1_loss = abs_diff.mean(1, True)

        if self.opt.no_ssim:
            reprojection_loss = l1_loss
        else:
            ssim_loss = self.ssim(pred, target).mean(1, True)
            reprojection_loss = 0.85 * ssim_loss + 0.15 * l1_loss

        return reprojection_loss

    def compute_losses__(self, inputs, outputs):

        losses = {}
        total_loss = 0

        for scale in self.opt.scales:
            
            loss = 0
            loss_reprojection = 0
            loss_transform = 0
            loss_cvt = 0

            disp = outputs[("disp", scale)]
            color = inputs[("color", 0, scale)]

            for frame_id in self.opt.frame_ids[1:]:
                
                occu_mask_backward = outputs[("occu_mask_backward", 0, frame_id)].detach()
                
                loss_reprojection += (
                    self.compute_reprojection_loss(outputs[("color", frame_id, scale)], outputs[("refined", scale, frame_id)]) * occu_mask_backward).sum() / occu_mask_backward.sum()  
                loss_transform += (
                    torch.abs(outputs[("refined", scale, frame_id)] - outputs[("registration", 0, frame_id)].detach()).mean(1, True) * occu_mask_backward).sum() / occu_mask_backward.sum()
                loss_cvt += get_smooth_bright(
                    outputs[("transform", "high", scale, frame_id)], inputs[("color", 0, 0)], outputs[("registration", scale, frame_id)].detach(), occu_mask_backward)

            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-7)
            smooth_loss = get_smooth_loss(norm_disp, color)

            loss += loss_reprojection / 2.0
            loss += self.opt.transform_constraint * (loss_transform / 2.0)
            loss += self.opt.transform_smoothness * (loss_cvt / 2.0) 
            loss += self.opt.disparity_smoothness * smooth_loss / (2 ** scale)

            total_loss += loss
            losses["loss/{}".format(scale)] = loss

        total_loss /= self.num_scales
        losses["loss"] = total_loss
        return losses
    
    def val(self):
        """Validate the model on a single minibatch
        """
        self.set_eval()
        try:
            inputs = next(self.val_iter)
        except StopIteration:
            self.val_iter = iter(self.val_loader)
            inputs = next(self.val_iter)

        with torch.no_grad():
            outputs, losses = self.process_batch_val(inputs)
            self.log("val", inputs, outputs, losses)
            del inputs, outputs, losses

        self.set_train()

    def process_batch_val(self, inputs):
        """Pass a minibatch through the network and generate images and losses
        """
        for key, ipt in inputs.items():
            inputs[key] = ipt.to(self.device)
        outputs = self.models["depth_model"](inputs["color_aug", 0, 0])

        if self.use_pose_net:
            outputs.update(self.predict_poses(inputs))

        self.generate_images_pred(inputs, outputs)
        losses = self.compute_losses(inputs, outputs)

        return outputs, losses

    def compute_losses_val(self, inputs, outputs):
        """Compute the reprojection, perception_loss and smoothness losses for a minibatch
        """
        losses = {}
        total_loss = 0

        for scale in self.opt.scales:

            loss = 0
            registration_losses = []

            target = inputs[("color", 0, 0)]

            for frame_id in self.opt.frame_ids[1:]:
                registration_losses.append(
                    ncc_loss(outputs[("registration", scale, frame_id)].mean(1, True), target.mean(1, True)))

            registration_losses = torch.cat(registration_losses, 1)
            registration_losses, idxs_registration = torch.min(registration_losses, dim=1)

            loss += registration_losses.mean()
            total_loss += loss
            losses["loss/{}".format(scale)] = loss

        total_loss /= self.num_scales
        losses["loss"] = -1 * total_loss

        return losses

    def log_time(self, batch_idx, duration, loss):
        """Print a logging statement to the terminal
        """
        samples_per_sec = self.opt.batch_size / duration
        time_sofar = time.time() - self.start_time
        training_time_left = (
            self.num_total_steps / self.step - 1.0) * time_sofar if self.step > 0 else 0
        print_string = "epoch {:>3} | batch {:>6} | examples/s: {:5.1f}" + \
            " | loss: {:.5f} | time elapsed: {} | time left: {}"
        print(print_string.format(self.epoch, batch_idx, samples_per_sec, loss,
                                  sec_to_hm_str(time_sofar), sec_to_hm_str(training_time_left)))

    def log(self, mode, inputs, outputs, losses):
            """Write an event to the tensorboard events file
            """
            #writer = self.writers[mode]
            for l, v in losses.items():
                wandb.log({mode+"{}".format(l):v},step =self.step)

            for j in range(min(4, self.opt.batch_size)):  # write a maxmimum of four images
                s = 0  # log only max scale
                for frame_id in self.opt.frame_ids:

                    wandb.log({ "color_{}_{}/{}".format(frame_id, s, j): wandb.Image(inputs[("color", frame_id, s)][j].data)},step=self.step)
                    
                    if s == 0 and frame_id != 0:
                        wandb.log({"color_pred_{}_{}/{}".format(frame_id, s, j): wandb.Image(outputs[("color", frame_id, s)][j].data)},step=self.step)
                        wandb.log({"color_pred_refined_{}_{}/{}".format(frame_id, s, j): wandb.Image(outputs[("color_refined", frame_id,s)][j].data)},step=self.step)
                        wandb.log({"contrast_{}_{}/{}".format(frame_id, s, j): wandb.Image(outputs[("ch",s, frame_id)][j].data)},step=self.step)
                        wandb.log({"brightness_{}_{}/{}".format(frame_id, s, j): wandb.Image(outputs[("bh",s, frame_id)][j].data)},step=self.step)
                disp = self.colormap(outputs[("disp", s)][j, 0])
                wandb.log({"disp_multi_{}/{}".format(s, j): wandb.Image(disp.transpose(1, 2, 0))},step=self.step)

    def save_opts(self):
        """Save options to disk so we know what we ran this experiment with
        """
        models_dir = os.path.join(self.log_path, "models")
        if not os.path.exists(models_dir):
            os.makedirs(models_dir)
        to_save = self.opt.__dict__.copy()

        with open(os.path.join(models_dir, 'opt.json'), 'w') as f:
            json.dump(to_save, f, indent=2)

    def colormap(self, inputs, normalize=True, torch_transpose=True):
        if isinstance(inputs, torch.Tensor):
            inputs = inputs.detach().cpu().numpy()

        vis = inputs
        if normalize:
            ma = float(vis.max())
            mi = float(vis.min())
            d = ma - mi if ma != mi else 1e5
            # Invert: closer points (lower depth) = lighter, farther points (higher depth) = darker
            vis = (ma - vis) / d

        if vis.ndim == 4:
            vis = vis.transpose([0, 2, 3, 1])
            vis = _DEPTH_COLORMAP(vis)
            vis = vis[:, :, :, 0, :3]
            if torch_transpose:
                vis = vis.transpose(0, 3, 1, 2)
        elif vis.ndim == 3:
            vis = _DEPTH_COLORMAP(vis)
            vis = vis[:, :, :, :3]
            if torch_transpose:
                vis = vis.transpose(0, 3, 1, 2)
        elif vis.ndim == 2:
            vis = _DEPTH_COLORMAP(vis)
            vis = vis[..., :3]
            if torch_transpose:
                vis = vis.transpose(2, 0, 1)

        return vis

    def save_model(self, mode='epoch'):
        """Save model weights to disk
        """
        if mode == 'epoch':
            save_folder = os.path.join(self.log_path, "models", "weights_{}".format(self.epoch))
        elif mode == 'last':
            save_folder = os.path.join(self.log_path, "models", "weights_last")
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)

        for model_name, model in self.models.items():
            save_path = os.path.join(save_folder, "{}.pth".format(model_name))
            to_save = model.state_dict()
            if model_name == 'depth_model':
                # save the sizes - these are needed at prediction time
                to_save['height'] = self.opt.height
                to_save['width'] = self.opt.width
                to_save['use_stereo'] = self.opt.use_stereo
            torch.save(to_save, save_path)

        save_path = os.path.join(save_folder, "{}.pth".format("adam"))
        torch.save(self.model_optimizer.state_dict(), save_path)

    def load_model(self):
        """Load model(s) from disk
        """
        self.opt.load_weights_folder = os.path.expanduser(self.opt.load_weights_folder)

        assert os.path.isdir(self.opt.load_weights_folder), \
            "Cannot find folder {}".format(self.opt.load_weights_folder)
        print("loading model from folder {}".format(self.opt.load_weights_folder))

        for n in self.opt.models_to_load:
            print("Loading {} weights...".format(n))
            path = os.path.join(self.opt.load_weights_folder, "{}.pth".format(n))
            model_dict = self.models[n].state_dict()
            pretrained_dict = torch.load(path)
            pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
            model_dict.update(pretrained_dict)
            self.models[n].load_state_dict(model_dict)

        # loading adam state
        # optimizer_load_path = os.path.join(self.opt.load_weights_folder, "adam.pth")
        # if os.path.isfile(optimizer_load_path):
            # print("Loading Adam weights")
            # optimizer_dict = torch.load(optimizer_load_path)
            # self.model_optimizer.load_state_dict(optimizer_dict)
        # else:
        print("Adam is randomly initialized")

