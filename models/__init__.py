"""DiT-family architectures. ``DiT_models_text`` maps every ``--model`` name to its constructor."""

from .audio_dit import AudioDiT, AudioDiT_models
from .dit import DiT_models
from .dit_text import DiT_models_text as _dit_text_models
from .dit_text import HybridDiT_models
from .dit_variants import EnhancedDiT_models, SuperiorViT_models

DiT_models_text: dict = {
    **_dit_text_models,
    **EnhancedDiT_models,
    **HybridDiT_models,
    **SuperiorViT_models,
}

__all__ = ["AudioDiT", "AudioDiT_models", "DiT_models", "DiT_models_text"]
