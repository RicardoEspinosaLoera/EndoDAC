from __future__ import absolute_import, division, print_function

import os
import argparse

file_dir = os.path.dirname(__file__)  # the directory that options.py resides in

def str2bool(v):
     if isinstance(v, bool):
          return v
     if v.lower() in ('yes', 'true', 't', 'y', '1'):
          return True
     elif v.lower() in ('no', 'false', 'f', 'n', '0'):
          return False
     else:
          raise argparse.ArgumentTypeError('Boolean value expected.')

class MonodepthOptions:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description="Monodepthv2 options")

        # PATHS
        self.parser.add_argument("--data_path",
                                 type=str,
                                 help="path to the training data",
                                 default=os.path.join(file_dir, "endovis_data"))
        self.parser.add_argument("--log_dir",
                                 type=str,
                                 help="log directory",
                                 default=os.path.join(os.path.expanduser("~"), "tmp"))

        # Model options
        self.parser.add_argument("--pretrained_path",
                                 type=str,
                                 help="pretrained weights path",
                                 default=os.path.join(file_dir, "pretrained_model"))


        self.parser.add_argument("--lora_type",
                                 type=str,
                                 help="which lora type use for the model",
                                 choices=["lora", "dvlora", "none", "flora", "dora"],
                                 default="dvlora")
                                 # Mine dvlora
        
        self.parser.add_argument("--lora_rank",
                                 type=int,
                                 help="the rank of lora",
                                 default=4)
        self.parser.add_argument("--warm_up_step",
                                 type=int,
                                 help="warm up step",
                                 default=20000)
        self.parser.add_argument("--residual_block_indexes",
                                 nargs="*",
                                 type=int,
                                 help="indexes for residual blocks in vitendodepth encoder",
                                 default=[2,5,8,11])
        self.parser.add_argument("--include_cls_token",
                                 type=str2bool,
                                 help="includes the cls token in the transformer blocks",
                                 default=True)
        self.parser.add_argument("--learn_intrinsics",
                                 type=str2bool,
                                 help="learn the camera intrinsics with a seperate decoder",
                                 default=True)
        # TRAINING options
        self.parser.add_argument("--model_name",
                                 type=str,
                                 help="the name of the folder to save the model in",
                                 default="endodac_model")
        self.parser.add_argument("--split",
                                 type=str,
                                 help="which training split to use: a folder of splits/ holding "
                                      "train_files.txt and val_files.txt (endovis, hamlyn_fA, ...)",
                                 default="endovis")
        self.parser.add_argument("--num_layers",
                                 type=int,
                                 help="number of resnet layers",
                                 default=18,
                                 choices=[18, 34, 50, 101, 152])
        self.parser.add_argument("--dataset",
                                 type=str,
                                 help="dataset to train on",
                                 default="endovis",
                                 choices=["endovis", "hamlyn"])
        self.parser.add_argument("--png",
                                 help="if set, trains from raw KITTI png files (instead of jpgs)",
                                 action="store_true")
        self.parser.add_argument("--height",
                                 type=int,
                                 help="input image height",
                                 default=256)
        self.parser.add_argument("--width",
                                 type=int,
                                 help="input image width",
                                 default=320)
        self.parser.add_argument("--disparity_smoothness",
                                 type=float,
                                 help="disparity smoothness weight",
                                 default=1e-3)
        self.parser.add_argument("--position_smoothness",
                                 type=float,
                                 help="registration smoothness weight",
                                 default=1e-3)
        self.parser.add_argument("--transform_constraint",
                                 type=float,
                                 help="transform constraint weight",
                                 default=0.01)
        self.parser.add_argument("--transform_smoothness",
                                 type=float,
                                 help="transform smoothness weight",
                                 default=0.01)
        self.parser.add_argument("--scales",
                                 nargs="+",
                                 type=int,
                                 help="scales used in the loss",
                                 default=[0, 1, 2, 3])
        self.parser.add_argument("--min_depth",
                                 type=float,
                                 help="minimum depth",
                                 default=0.1)
        self.parser.add_argument("--max_depth",
                                 type=float,
                                 help="maximum depth",
                                 default=150.0)
        self.parser.add_argument("--use_stereo",
                                 help="if set, uses stereo pair for training",
                                 action="store_true")
        self.parser.add_argument("--frame_ids",
                                 nargs="+",
                                 type=int,
                                 help="frames to load",
                                 default=[0, -1, 1])

        # OPTIMIZATION options
        self.parser.add_argument("--batch_size",
                                 type=int,
                                 help="batch size",
                                 default=8)
        self.parser.add_argument("--learning_rate",
                                 type=float,
                                 help="learning rate",
                                 default=1e-4)
        self.parser.add_argument("--num_epochs",
                                 type=int,
                                 help="number of epochs",
                                 default=20)
        self.parser.add_argument("--scheduler_step_size",
                                 type=int,
                                 help="step size of the scheduler",
                                 default=10)

        # ABLATION options
        self.parser.add_argument("--v1_multiscale",
                                 help="if set, uses monodepth v1 multiscale",
                                 action="store_true")
        self.parser.add_argument("--avg_reprojection",
                                 help="if set, uses average reprojection loss",
                                 action="store_true")
        self.parser.add_argument("--reprojection",
                                 choices=["avg", "min"],
                                 default="avg",
                                 help="avg: the photometric error of each source frame is averaged over its "
                                      "own automask and the two frames are averaged (AF-SfMLearner, every run "
                                      "so far). min: per-pixel minimum over the source frames and their "
                                      "unwarped copies, averaged over all pixels, as in Monodepth2. min is "
                                      "for the plain photometric loss only")
        self.parser.add_argument("--disable_automasking",
                                 help="if set, doesn't do auto-masking",
                                 action="store_true")
        self.parser.add_argument("--predictive_mask",
                                 help="if set, uses a predictive masking scheme as in Zhou et al",
                                 action="store_true")
        self.parser.add_argument("--no_ssim",
                                 help="if set, disables ssim in the loss",
                                 action="store_true")
        self.parser.add_argument("--weights_init",
                                 type=str,
                                 help="pretrained or scratch",
                                 default="pretrained",
                                 choices=["pretrained", "scratch"])
        self.parser.add_argument("--pose_model_input",
                                 type=str,
                                 help="how many images the pose network gets",
                                 default="pairs",
                                 choices=["pairs", "all"])
        self.parser.add_argument("--pose_model_type",
                                 type=str,
                                 help="normal or shared",
                                 default="separate_resnet",
                                 choices=["posecnn", "separate_resnet", "shared"])

        # SYSTEM options
        self.parser.add_argument("--no_cuda",
                                 help="if set disables CUDA",
                                 action="store_true")
        self.parser.add_argument("--num_workers",
                                 type=int,
                                 help="number of dataloader workers",
                                 default=8)

        # LOADING options
        self.parser.add_argument("--load_weights_folder",
                                 type=str,
                                 help="name of model to load")
        self.parser.add_argument("--models_to_load",
                                 nargs="+",
                                 type=str,
                                 help="models to load",
                                 default=["position_encoder", "position"])

        # LOGGING options
        self.parser.add_argument("--log_frequency",
                                 type=int,
                                 help="number of batches between each tensorboard log",
                                 default=400)
        self.parser.add_argument("--save_frequency",
                                 type=int,
                                 help="number of epochs between each save",
                                 default=1)

        # EVALUATION options
        self.parser.add_argument("--model_type",
                                 type=str,
                                 help="which model type to use for evaluation",
                                 choices=["endodac", "hadepth", "afsfm", "endosfml", "monovit"],
                                 default="endodac")
        self.parser.add_argument("--eval_stereo",
                                 help="if set evaluates in stereo mode",
                                 action="store_true")
        self.parser.add_argument("--eval_mono",
                                 help="if set evaluates in mono mode",
                                 action="store_true")
        self.parser.add_argument("--disable_median_scaling",
                                 help="if set disables median scaling in evaluation",
                                 action="store_true")
        self.parser.add_argument("--pred_depth_scale_factor",
                                 help="if set multiplies predictions by this number",
                                 type=float,
                                 default=1)
        self.parser.add_argument("--ext_disp_to_eval",
                                 type=str,
                                 help="optional path to a .npy disparities file to evaluate")
        self.parser.add_argument("--eval_split",
                                 type=str,
                                 default="endovis",
                                 choices=[
                                    "hamlyn", "c3vd", "endovis"],
                                 help="which split to run eval on")
        self.parser.add_argument("--save_pred_disps",
                                 help="if set saves predicted disparities",
                                 action="store_true")
        self.parser.add_argument("--visualize_depth",
                                 help="if set saves visualized depth map",
                                 action="store_true")
        self.parser.add_argument("--no_eval",
                                 help="if set disables evaluation",
                                 action="store_true")
        self.parser.add_argument("--eval_eigen_to_benchmark",
                                 help="if set assume we are loading eigen results from npy but "
                                      "we want to evaluate using the new benchmark.",
                                 action="store_true")
        self.parser.add_argument("--eval_out_dir",
                                 help="if set will output the disparities to this folder",
                                 type=str)
        self.parser.add_argument("--post_process",
                                 help="if set will perform the flipping post processing "
                                      "from the original monodepth paper",
                                 action="store_true")
        self.parser.add_argument("--illumination_invariant",
                                   type=float,
                                   help="illumination invariant weight",
                                   default=0.1)
        self.parser.add_argument("--iif_loss",
                                 type=str,
                                 help="comparator for the illumination invariant descriptors: "
                                      "l2 (0.25*||u_p-u_t||^2, linear gradient) or ssim (ablation)",
                                 choices=["l2", "ssim"],
                                 default="l2")
        self.parser.add_argument("--iif_eps",
                                 type=float,
                                 help="additive floor on the descriptor norm; gates textureless pixels",
                                 default=1e-4)
        self.parser.add_argument("--iif_scales",
                                 nargs="+",
                                 type=int,
                                 default=[1],
                                 help="pooling factors at which the illumination invariant descriptor "
                                      "is computed; [1] is the single-scale 3x3 descriptor, [1, 2, 4] "
                                      "adds effective supports of 6 and 12 px, which widens the basin "
                                      "of convergence when the II loss has to supervise on its own")
        self.parser.add_argument("--iif_channels",
                                 nargs="+",
                                 default=["gray"],
                                 choices=["gray", "chroma"],
                                 help="images the descriptor is computed on: the grayscale image and/or "
                                      "the log-chromaticity channels log(R/G), log(B/G), which are "
                                      "invariant to spatially varying multiplicative shading and keep "
                                      "the colour texture that smooth regions show in no other way")
        self.parser.add_argument("--iif_chroma_delta",
                                 type=float,
                                 default=0.02,
                                 help="offset added to R, G, B before the log ratios; damps dark-pixel noise")
        self.parser.add_argument("--photometric_weight",
                                 type=float,
                                 default=1.0,
                                 help="weight of the photometric loss L_PML; 0 trains on the "
                                      "illumination invariant loss alone (the automask is still "
                                      "computed from the photometric error, without gradient, unless --automask iif)")
        self.parser.add_argument("--automask",
                                 type=str,
                                 default="photometric",
                                 choices=["photometric", "iif"],
                                 help="error the automask compares between the warped and the unwarped "
                                      "source: the photometric error (monodepth2) or the illumination "
                                      "invariant descriptor distance, which makes training with "
                                      "--photometric_weight 0 free of any photometric quantity")
        self.parser.add_argument("--photometric_warmup_epochs",
                                 type=int,
                                 default=0,
                                 help="epochs trained with photometric weight 1 before "
                                      "--photometric_weight applies")

        # EVALUATION options
        self.parser.add_argument("--save_recon",
                                 help="if set saves reconstruction files",
                                 action="store_true")

        # CVIU revision switches (see CVIU_REVISION_PLAN.md); defaults reproduce MonoIIF
        self.parser.add_argument("--illum_calib",
                                 type=str,
                                 choices=["none", "global", "local", "basis"],
                                 default="local",
                                 help="illumination calibration of the warped source: none, "
                                      "one affine (c, b) pair per image (global), the spatially "
                                      "varying LightingDecoder maps (local), or a polynomial "
                                      "field of degree --illum_basis_degree (basis), which "
                                      "interpolates between the two: degree 0 IS the global model")
        self.parser.add_argument("--illum_basis_degree",
                                 type=int,
                                 default=1,
                                 help="polynomial degree of --illum_calib basis; the field has "
                                      "(d+1)(d+2)/2 terms, so 0 -> 1 (global), 1 -> 3 (linear "
                                      "gradient), 2 -> 6 (vignetting), 3 -> 10. Default 1 from the "
                                      "capacity curve of CVIU_REVISION_PLAN.md section 14a: against "
                                      "degree 2 it ties on SCARED and Hamlyn and wins on C3VD "
                                      "(-0.0105 [-0.0173,-0.0035], 6/7), and it is the best absolute "
                                      "point of the family on SCARED and C3VD")
        self.parser.add_argument("--photometric",
                                 type=str,
                                 choices=["highlight", "standard"],
                                 default="highlight",
                                 help="photometric loss: HADepth highlight-aware SSIM+L1 or "
                                      "monodepth2 SSIM+L1, both averaged over automask-valid pixels")
        self.parser.add_argument("--depth_backbone",
                                 type=str,
                                 choices=["endodac", "resnet18", "monovit"],
                                 default="endodac",
                                 help="depth network: Depth Anything + DV-LoRA (endodac), the "
                                      "ResNet-18 U-Net of monodepth2, or MonoViT's MPViT-small "
                                      "encoder with its HR decoder")
        self.parser.add_argument("--depth_lr",
                                 type=float,
                                 default=None,
                                 help="learning rate of the depth network only; default (None) puts "
                                      "it in the single --learning_rate group with the pose and "
                                      "lighting heads. MonoViT's published recipe halves it for the "
                                      "MPViT encoder (5e-5 against 1e-4)")
        self.parser.add_argument("--mpvit_variant",
                                 type=str,
                                 choices=["small", "xsmall"],
                                 default="small",
                                 help="MPViT encoder size for --depth_backbone monovit. MonoViT is "
                                      "published on small (22.6M); the submission's MonoIIT row was "
                                      "trained on xsmall (10.3M). They have different channel widths "
                                      "([64,128,216,288,288] vs [64,128,192,256,256]), so the "
                                      "checkpoint of one cannot be loaded into the other")
        self.parser.add_argument("--mpvit_weights",
                                 type=str,
                                 default=None,
                                 help="ImageNet MPViT-small checkpoint for --depth_backbone monovit "
                                      "(default <pretrained_path>/mpvit_small.pth); without it the "
                                      "encoder starts from random weights, which is NOT MonoViT as "
                                      "published")
        self.parser.add_argument("--backbone_weights",
                                 type=str,
                                 choices=["da1", "da3", "none"],
                                 default="da1",
                                 help="foundation model of the ViT-B encoder: Depth Anything v1 "
                                      "(pretrained_model/depth_anything_vitb14.pth), Depth Anything 3 "
                                      "(DA3-Base encoder + its own DPT neck, ported in models/endodac/"
                                      "da3_vit.py), or random init")
        self.parser.add_argument("--da3_weights",
                                 type=str,
                                 default=None,
                                 help="DA3-Base model.safetensors (default <pretrained_path>/da3_base.safetensors); "
                                      "https://huggingface.co/depth-anything/DA3-BASE/resolve/main/model.safetensors")
        self.parser.add_argument("--train_depth_head",
                                 type=str2bool,
                                 default=False,
                                 help="train the whole DPT head instead of only the conv_depth heads "
                                      "(always on with --backbone_weights none, whose DA v1 neck does not "
                                      "match a random encoder)")
        self.parser.add_argument("--calib_supervision",
                                 type=float,
                                 default=0.0,
                                 help="weight of the loss that pushes the predicted illumination "
                                      "calibration towards its per-patch least-squares fit; 0 disables it "
                                      "(the photometric terms constrain c and b only weakly)")
        self.parser.add_argument("--calib_patch",
                                 type=int,
                                 default=16,
                                 help="patch size of that least-squares fit")
        self.parser.add_argument("--epoch_checkpoints",
                                 type=str,
                                 choices=["improved", "best", "none"],
                                 default="improved",
                                 help="which weights_<epoch> folders a run keeps besides weights_last "
                                      "(always written, every epoch): improved = one per epoch that "
                                      "lowers the test RMSE (the behaviour of every earlier run, up to "
                                      "20 folders), best = only the latest of them, none = no epoch "
                                      "folder at all. Evaluating with --checkpoint best needs improved "
                                      "or best; --checkpoint last needs none of them")
        self.parser.add_argument("--color_aug_consistent",
                                 type=str2bool,
                                 default=True,
                                 help="apply the SAME colour jitter to every frame of an item "
                                      "(default since 2026-11-25). False reproduces the codebase "
                                      "every run trained before that date used, where "
                                      "transforms.ColorJitter re-samples per call and each frame "
                                      "gets a different jitter, which turns the photometric "
                                      "relation the pose and lighting heads read into noise (see "
                                      "datasets/mono_dataset.py)")
        self.parser.add_argument("--seed",
                                 type=int,
                                 help="random seed for training",
                                 default=314)
        self.parser.add_argument("--wandb_mode",
                                 type=str,
                                 choices=["online", "offline", "disabled"],
                                 default="online",
                                 help="wandb logging mode for the trainer")
    def parse(self):
        self.options = self.parser.parse_args()
        return self.options
