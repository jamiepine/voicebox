"""ZONOS3-Mini (Zyphra), the transformers port, vendored from Zyphra/ZONOS3-Mini-hf.

The model repo ships this code as ``trust_remote_code``; Voicebox imports the
pinned copy instead. Regenerate with ``python scripts/sync-zonos3-mini.py``.
Licences: see NOTICE and licenses/ in this directory (MIT code with Apache-2.0
and BSD-2-Clause parts). The weights are Apache-2.0.
"""

from .configuration_zonos3 import Zonos3MiniConfig
from .modeling_zonos3 import Zonos3MiniForTextToSpeech

__all__ = ["Zonos3MiniConfig", "Zonos3MiniForTextToSpeech"]
