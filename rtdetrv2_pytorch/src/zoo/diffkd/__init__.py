"""DiffKD for low-light detection: RT-DETR student + Light Condition Encoder, Retinexformer teacher.

Ported from DiffKD-Yolo (models/modules/diffkd.py, models/modules/lce.py, models/teachers/retinexformer.py).
"""

from .rtdetr_lce import RTDETRLCE
from .distiller import DiffKDDistiller
