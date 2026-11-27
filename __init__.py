"""ComfyUI-Yue2-Cover: Voice-Preserving Song Cover Custom Node for ComfyUI.

Based on Ornn8/yue2-cover (Apache-2.0) and integrated natively with ComfyUI's
official YuE2 and SheetSage2 nodes.
"""

from pathlib import Path
import sys

if __package__:
    from .yue2_cover_plugin.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
else:
    _root = str(Path(__file__).resolve().parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from yue2_cover_plugin.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
