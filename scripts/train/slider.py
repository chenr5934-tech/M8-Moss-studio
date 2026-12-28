"""Train a generic concept slider LoRA (paired captions -> fit -> ComfyUI export).

Launched by the panel (`scripts/train/slider.py` with a generated config.py) or by hand:

    kogine run scripts/train/slider.py --config <run>/config.py
"""

from kohakumoss.slider.runner import run_slider
from kohakumoss_common.knobs import check_script

WEIGHTS = ""  # MOSS pipeline directory (transformer/ + text_encoder/ + vae/)
SLIDER_STAGE = "all"  # "all" | "data" | "train" | "export"
SLIDER_DATA_MODE = "custom"  # "custom" | "pairs"
SLIDER_SCENE_FILE = ""  # custom sample description JSON / JSONL (mode="custom")
SLIDER_PAIRS_DIR = ""  # prepared pairs dir to import (mode="pairs")
SLIDER_SCENE_LIMIT = 0  # cap scene count; 0 = all
SLIDER_WORK_DIR = "datasets/slider"  # prepared pairs + captions cache
SLIDER_GEN_SIZE = (448, 576)  # (width, height) of paired target images
SLIDER_GEN_STEPS = 13  # paired sampler steps
SLIDER_GEN_CFG = 3.0  # paired sampler CFG
SLIDER_GEN_SEED = 19622  # paired sampler start seed
SLIDER_LR = 0.00018  # attention LoRA learning rate
SLIDER_TEXT_LR = 0.029  # text projection coefficient learning rate
SLIDER_EPOCHS = 12  # epochs over the pair list
SLIDER_RANK = 16  # attention LoRA rank
SLIDER_INIT = 0.86  # initial text projection strength
SLIDER_STRENGTHS = "1"  # comma-separated signed strengths sampled per step
SLIDER_LAYERS = "2,5,8,11,14,17,20,23,26,29,32,35,38"  # blocks with q/k/v/o factors
SLIDER_GRAD_CLIP = 0.45  # gradient clip norm
SLIDER_WEIGHT_DECAY = 0.009  # AdamW weight decay
SLIDER_SEED = 740  # training seed
SLIDER_SAVE_EVERY = 180  # checkpoint every N steps; 0 = final only
SLIDER_RESUME = ""  # checkpoint to continue from / export from
SLIDER_PARENT = ""  # parent checkpoint for the expanded stage (copies factors)
SLIDER_BASE_PRECISION = "auto"  # "auto" | "bf16" | "int8"
SLIDER_AXIS_NAME = "Custom"  # concept axis name written into export metadata
SLIDER_POS_LABEL = "\u6b63\u7aef"  # positive endpoint label (e.g. young / happy)
SLIDER_NEG_LABEL = "\u8d1f\u7aef"  # negative endpoint label (e.g. old / sad)
SLIDER_EXPORT_DIR = "outputs/lora"  # folder collecting the exported LoRA
SLIDER_EXPORT_NAME = "MOSS_Image_Base_Slider"  # exported LoRA name
SLIDER_CALIBRATE = False  # optional empty-caption + output-head calibration
SLIDER_TEXT_GAIN = 1.0  # text projection gain
SLIDER_JOINT_GAIN = 1.0  # attention joint gain
SLIDER_QK = 1.0  # extra gain on q / k
SLIDER_EARLY = 1.0  # extra gain on blocks <= 8
SLIDER_BLANK = 3.25  # empty-caption gain
SLIDER_TAIL = 0.5  # empty-caption tail blend
SLIDER_AMBIENT_GAIN = 2.47  # output-head modulation gain
SLIDER_BEND = -0.41  # large-strength curvature term
SLIDER_LATE = 0.036  # late-step ambient term
SLIDER_COLOR = 0.8  # colour axis mixing (1 = full latent direction)
SLIDER_DELAY = 0.0  # fade-in delay of the ambient gain
SLIDER_START = 0.0  # ambient gain before the delay
SLIDER_EXPORT_DTYPE = "fp16"  # "fp16" | "bf16" | "fp32"
SLIDER_PREVIEW = True  # render multi-strength preview groups after export
SLIDER_PREVIEW_PROMPTS = "A person standing in a simple outdoor scene, detailed illustration"  # blank-line separated prompts; one prompt x seed = one group
SLIDER_PREVIEW_SEEDS = (0,)  # fixed seeds (comma separated in configs)
SLIDER_PREVIEW_STRENGTHS = "-4,-2,0,2,4"  # LoRA model strengths; 0 = base model
SLIDER_PREVIEW_SIZE = "512,768"  # preview image width,height
SLIDER_PREVIEW_STEPS = 26  # sampler steps per preview
SLIDER_PREVIEW_CFG = 3.0  # CFG for preview sampling
SLIDER_OUT_DIR = "runs/slider"  # run root (checkpoints, metrics, log)
SLIDER_RUN_NAME = ""  # run folder name; empty = timestamp


def main():
    return run_slider(check_script(globals()))


if __name__ == "__main__":
    raise SystemExit(main())
