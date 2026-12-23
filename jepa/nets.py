"""Compatibility re-exports for the modular JEPA package."""
from jepa.model import (
    ActionConditionedJEPA,
    ActionDynamicsPredictor,
    FRAME_GAP,
    FRAME_STACK,
    IMG_SIZE,
    NUM_ACTIONS,
    PatchViTEncoder,
    SpatialJEPAPredictor,
    TaskHeads,
    ema_decay_schedule,
    metric_values,
    patch_vicreg_loss,
)

# Backwards-compatible aliases
JointWorldModel = ActionConditionedJEPA
VisualEncoder = PatchViTEncoder
embedding_regularization = patch_vicreg_loss

__all__ = [
    'ActionConditionedJEPA',
    'ActionDynamicsPredictor',
    'FRAME_GAP',
    'FRAME_STACK',
    'IMG_SIZE',
    'JointWorldModel',
    'NUM_ACTIONS',
    'PatchViTEncoder',
    'SpatialJEPAPredictor',
    'TaskHeads',
    'VisualEncoder',
    'ema_decay_schedule',
    'embedding_regularization',
    'metric_values',
    'patch_vicreg_loss',
]
