"""Offline text-embedding cache pass: every caption variant of every row + empty prompt.

    kogine run scripts/data/cache_text.py --config configs/data/kohya/kohya_style.py \
        --set TEXT_ENCODER_KWARGS='{"path": "<weights>/base/text_encoder"}'

TEXT_ENCODER is a dotted factory returning an EncodeText callable; the default,
`kohakumoss.encoders.text_encoder`, loads the real Qwen3.5 weights at
TEXT_ENCODER_KWARGS["path"] on the GPU, placed by `plan` (TextEncoderPlan fields; an
unset memory is "auto", the fastest placement that fits; e.g. {"memory": "cpu"} for a
host-only pass), with `device` and `dtype`; TEXT_ENCODE's dtype / precision /
quant_group / fp8_recipe (the train config's, through use_config) fill the plan
fields the kwargs leave unset, so the pass computes what the run keys on. The encoder's `encoder_id` must equal
TEXT_ENCODER_ID (a stand-in encoder cannot write under the real id); its compute spec
(`encoder_spec`: dtype / precision) enters the cache keys as TEXT_ENCODER_SPEC, so a
run computing differently does not read these entries. ENCODE_BATCH captions go through
one encoder pass. Captions are rendered with the same CAPTION template,
CAPTION_VARIANTS and SEED as training.
"""

import logging
import sys

from tqdm.auto import tqdm

from kohakumoss.encoders.specs import text_encoder_kwargs
from kohakumoss.training.knobs import KNOWN as TRAIN_KNOBS
from kohakumoss_common.knobs import check_script, siblings
from kohakumoss_common.log import get_logger, setup
from kohakumoss_data.cache.build import build_text
from kohakumoss_data.dataset import MossDataset
from kohakumoss_data.scripting import build_encoder, data_config

log = get_logger("scripts.cache_text")

# ===================== DATA =====================
DATASETS = []
CAPTION = {"template": "tags", "keep": ["artist"], "shuffle": True, "tag_dropout": 0.0}
CAPTION_VARIANTS = 4
CACHE_DIR = ""
CACHE_DTYPE = "bf16"  # "bf16" | "fp16" | "fp32" | "fp8"
TEXT_ENCODER_ID = "qwen3.5-9b"
SEED = 0

# ===================== ENCODER =====================
TEXT_ENCODER = "kohakumoss.encoders.text_encoder"
# `solo`: this process is the only thing on the card, so the small-card guard that
# keeps the encoder on the host for the DiT step does not apply here. The memory
# budget still decides -- a plan that does not fit falls back to the host.
# `pinned=False`: on WDDM the pinned copy of a 9B encoder is charged against the
# device, and `cudaStreamCreate` fails with OOM before the first pass (measured: the
# same plan placed `stream` on an 8 GB card and encoded 0.17 s/caption instead of
# 10.8 s on the host).
TEXT_ENCODER_KWARGS = {
    "path": "",
    "device": "cuda",
    "plan": {"solo": True, "pinned": False},
}
TEXT_ENCODE = (
    {}
)  # the train config's TEXT_ENCODE: its dtype / precision fields fill the plan
ENCODE_BATCH = 512
HOST_BATCH = 16

def _batch(encode) -> int:
    """How many captions one encode call takes.

    A chunk pads every caption to the longest one in it, and attention cost grows
    with that length squared, so 512 captions on the host is all memory and no speed
    (measured: 16.7 GB resident, minutes per chunk). On a card the same 512 is just a
    few more kernel launches, which is why the two numbers differ."""
    device = getattr(getattr(encode, "placement", None), "device", None)
    return HOST_BATCH if getattr(device, "type", "") == "cpu" else ENCODE_BATCH


def main() -> None:
    setup()
    check_script(globals(), accept=TRAIN_KNOBS | siblings(__file__))
    encode = build_encoder(TEXT_ENCODER, text_encoder_kwargs(globals()))
    spec = getattr(encode, "encoder_spec", "")
    cfg = data_config(
        globals(), latent_cache="off", text_cache="offline", text_encoder_spec=spec
    )
    dataset = MossDataset(cfg)
    quiet = not logging.getLogger("kohakumoss").isEnabledFor(logging.INFO)
    bar = tqdm(unit="caption", file=sys.stderr, disable=quiet)

    def progress(n: int) -> None:
        bar.update(n - bar.n)

    # The count is only known after the cache is consulted, so the bar starts
    # without a denominator and gets one here.
    def on_total(total: int) -> None:
        bar.reset(total=total)

    n = build_text(dataset, encode, _batch(encode), progress, on_total)
    bar.close()
    log.info(f"wrote {n} embeddings to {cfg.cache_dir}")


if __name__ == "__main__":
    main()
