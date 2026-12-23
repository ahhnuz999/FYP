import sys
import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN

print("=== DEEPFAKE FYP ENVIRONMENT CHECK ===")
print("Python:", sys.version.split()[0])
print("NumPy:", np.__version__)
print("OpenCV:", cv2.__version__)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("GPU: Not detected by PyTorch; CPU mode will be used.")

print("MTCNN: import successful")
print("Environment check finished.")
