# 1. Input: one frame from the live camera, and the YOLO model
import os, certifi
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"ca_file;{certifi.where()}"
import cv2
from ultralytics import YOLO

URL = "https://tcnvr5.taichung.gov.tw/dc887d45"  # Taiwan Blvd / Liming Rd
camera = cv2.VideoCapture(URL)
ok, frame = camera.read()
camera.release()
model = YOLO("yolo11n.pt")

# 2. Process: find the cars in this one frame (class 2 = car)
result = model(frame, classes=[1,2,3,5,7], verbose=False)[0]

# 3. Output: what arrived, and the picture with boxes; press any key
print("Frame arrived:", ok, "| size:", frame.shape)
cv2.imshow("One frame", result.plot())
cv2.waitKey(0)
cv2.destroyAllWindows()