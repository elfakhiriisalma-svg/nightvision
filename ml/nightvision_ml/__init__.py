"""NightVision ML package.

Importing this package must stay cheap and must NOT import torch: the backend uses
``nightvision_ml.classical`` and ``nightvision_ml.illumination`` without PyTorch installed.
Modules that need torch import it themselves.
"""

__version__ = "0.1.0"
