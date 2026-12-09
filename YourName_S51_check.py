# 1. Input: Python, the packages, and the saved camera frame
import sys, platform, time
import cv2, torch, ultralytics, pandas
from ultralytics import YOLO

print("Python", sys.version.split()[0], "on", platform.system(), platform.machine())
print("OpenCV", cv2.__version__, "| ultralytics", ultralytics.__version__,
      "| pandas", pandas.__version__)
frame = cv2.imread("data/session_05_01_frame.jpg")
model = YOLO("yolo11n.pt")

# 2. Process: run the model once to warm up, then time 10 runs
model(frame, verbose=False)
start = time.time()
for i in range(10):
    model(frame, verbose=False)
ms = (time.time() - start) / 10 * 1000

# 3. Output: the graphics chip and the speed of this computer
print("GPU: NVIDIA", torch.cuda.is_available(), "| Apple", torch.backends.mps.is_available())
print(f"One frame: {ms:.0f} ms, about {1000 / ms:.0f} frames per second")
