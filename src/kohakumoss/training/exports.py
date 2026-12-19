"""Which export files a run writes - the upstream spelling translated.

Upstream (KohakuMossTrainer main) names the same choice two ways:

* ``SAVE_FORMAT`` (``comfy`` | ``hf`` | ``both`` | ``none``) plus ``SAVE_MERGED``
  and ``SAVE_FUSED_QKV`` - the older convenience knobs, and
* ``EXPORT_FORMATS`` (``comfy`` | ``lycoris`` | ``merged`` | ``diffusers``) - the
  list this build's exporter takes.

An ``EXPORT_FORMATS`` of ``None`` means "translate the upstream knobs"; any list,
including an empty one (write nothing), wins over them.
"""

SAVE_KINDS = {
    "comfy": ("comfy",),
    "hf": ("lycoris",),
    "both": ("comfy", "lycoris"),
    "none": (),
}

__all__ = ["SAVE_KINDS", "exported_formats"]


def exported_formats(k: dict) -> tuple[str, ...]:
    """The formats to write: ``EXPORT_FORMATS`` when the config sets it, else the
    ``SAVE_FORMAT`` / ``SAVE_MERGED`` translation."""
    formats = k.get("EXPORT_FORMATS")
    if formats is not None:
        return tuple(formats)
    kinds = list(SAVE_KINDS.get(k.get("SAVE_FORMAT") or "both", ("comfy", "lycoris")))
    if k.get("SAVE_MERGED"):
        kinds += ["merged" if kind == "comfy" else "diffusers" for kind in kinds]
    return tuple(kinds)
