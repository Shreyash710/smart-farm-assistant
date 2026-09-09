# Model capacity experiment

Not run. Selecting a larger model without the available CUDA runtime would
produce an uncontrolled CPU experiment and could not satisfy the 4GB VRAM
constraint. A single YOLO11s candidate should be evaluated after a CUDA
environment is available.
