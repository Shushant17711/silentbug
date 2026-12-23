"""Real architectures to test silentbug on, chosen by rule rather than by hand.

* timm: for every model family (one Python module in timm), the smallest model that
  trains at a small image size
* transformers: every causal language model and every text classifier, built from its own
  config class with the sizes turned down

All models are randomly initialised and unmodified. An entry that cannot be built or run
without silentbug is skipped and listed as skipped, so the denominator is visible.
"""

from __future__ import annotations

import pathlib
import warnings

import torch

warnings.filterwarnings("ignore")

MAX_PARAMS = 8_000_000
SHRINK = {
    "vocab_size": 128, "hidden_size": 32, "d_model": 32, "n_embd": 32, "dim": 32, "embedding_size": 32,
    "num_hidden_layers": 2, "n_layer": 2, "n_layers": 2, "num_layers": 2, "encoder_layers": 2, "decoder_layers": 2,
    "num_attention_heads": 4, "n_head": 4, "n_heads": 4, "num_heads": 4, "num_key_value_heads": 4, "head_dim": 8,
    "encoder_attention_heads": 4, "decoder_attention_heads": 4, "intermediate_size": 64, "n_inner": 64, "ffn_dim": 64,
    "encoder_ffn_dim": 64, "decoder_ffn_dim": 64, "hidden_dim": 64, "max_position_embeddings": 64, "n_positions": 64,
    "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
}


def timm_names() -> list[str]:
    """Cached in timm_models.txt because counting parameters of every timm model takes minutes."""
    cache = pathlib.Path(__file__).with_name("timm_models.txt")
    if cache.exists():
        return cache.read_text().split()
    import timm

    names = []
    for module in timm.list_modules():
        best = None
        for name in timm.list_models(module=module):
            try:
                with torch.device("meta"):
                    n = sum(p.numel() for p in timm.create_model(name, num_classes=10).parameters())
            except Exception:
                continue
            if n <= MAX_PARAMS and (best is None or n < best[0]):
                best = (n, name)
        if best:
            names.append("timm:" + best[1])
    cache.write_text("\n".join(names) + "\n")
    return names


def hf_names() -> list[str]:
    from transformers.models.auto import modeling_auto as m

    lm = [f"hf-lm:{k}" for k in m.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES]
    return lm + [f"hf-cls:{k}" for k in m.MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES]


def held_out_names() -> list[str]:
    """Model heads that were not looked at while the broadcast rule was being fixed."""
    from transformers.models.auto import modeling_auto as m

    names = [f"hf-mlm:{k}" for k in m.MODEL_FOR_MASKED_LM_MAPPING_NAMES]
    return names + [f"hf-s2s:{k}" for k in m.MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES]


def build(name: str, seed: int = 0):
    """Return (model, forward) where forward(model) gives (logits, integer targets)."""
    torch.manual_seed(seed)
    kind, arch = name.split(":", 1)
    if kind == "timm":
        import timm

        for size in (96, 128, 224, 256):
            try:
                model = timm.create_model(arch, num_classes=10, img_size=size)
            except TypeError:
                model = timm.create_model(arch, num_classes=10)
            x, y = torch.randn(4, 3, size, size), torch.randint(0, 10, (4,))
            try:
                with torch.no_grad():
                    model(x)
            except Exception:
                continue

            def forward(m):
                out = m(x)
                return (out[0] if isinstance(out, (tuple, list)) else out), y

            return model.train(), forward
        raise RuntimeError("no image size worked")

    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForMaskedLM
    from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification

    cfg = AutoConfig.for_model(arch)
    for k, v in SHRINK.items():
        if isinstance(getattr(cfg, k, None), int) and not isinstance(getattr(cfg, k), bool):
            try:
                setattr(cfg, k, v)
            except Exception:
                pass
    if getattr(cfg, "pad_token_id", 0) is None:
        cfg.pad_token_id = 0  # classifiers refuse batches without one
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:2]
    ids = torch.randint(3, 128, (4, 12))
    cls = {"hf-lm": AutoModelForCausalLM, "hf-cls": AutoModelForSequenceClassification,
           "hf-mlm": AutoModelForMaskedLM, "hf-s2s": AutoModelForSeq2SeqLM}[kind]
    with torch.device("meta"):  # count first, so a config that ignored SHRINK never allocates memory
        if sum(p.numel() for p in cls.from_config(cfg).parameters()) > MAX_PARAMS:
            raise RuntimeError("too large even when shrunk")
    if kind == "hf-lm":
        cfg.is_decoder = True
        cfg.use_cache = False
        model = AutoModelForCausalLM.from_config(cfg)

        def forward(m):
            logits = m(input_ids=ids).logits
            return logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)
    elif kind in ("hf-mlm", "hf-s2s"):
        model = cls.from_config(cfg)
        extra = {"decoder_input_ids": ids} if kind == "hf-s2s" else {}

        def forward(m):
            logits = m(input_ids=ids, **extra).logits
            return logits.reshape(-1, logits.shape[-1]), ids[:, : logits.shape[1]].reshape(-1)
    else:
        cfg.num_labels = 3
        model = AutoModelForSequenceClassification.from_config(cfg)
        y = torch.randint(0, 3, (4,))

        def forward(m):
            return m(input_ids=ids).logits, y

    return model.float().train(), forward
