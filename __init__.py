from .facemesh_node import (
    NODE_CLASS_MAPPINGS as _insightface_nodes,
    NODE_DISPLAY_NAME_MAPPINGS as _insightface_names,
)
from .tddfa_node import (
    NODE_CLASS_MAPPINGS as _tddfa_nodes,
    NODE_DISPLAY_NAME_MAPPINGS as _tddfa_names,
)
from .facealignment_node import (
    NODE_CLASS_MAPPINGS as _fa_nodes,
    NODE_DISPLAY_NAME_MAPPINGS as _fa_names,
)
from .mediapipe_node import (
    NODE_CLASS_MAPPINGS as _mp_nodes,
    NODE_DISPLAY_NAME_MAPPINGS as _mp_names,
)

NODE_CLASS_MAPPINGS = {**_insightface_nodes, **_tddfa_nodes, **_fa_nodes, **_mp_nodes}
NODE_DISPLAY_NAME_MAPPINGS = {**_insightface_names, **_tddfa_names, **_fa_names, **_mp_names}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
