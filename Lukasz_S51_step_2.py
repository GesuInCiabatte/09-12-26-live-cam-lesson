# 1. Input: the live camera and the YOLO model
import os, certifi
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"ca_file;{certifi.where()}"
import cv2
from ultralytics import YOLO

URL = "https://tcnvr5.taichung.gov.tw/dc887d45"  # Taiwan Blvd / Liming Rd
camera = cv2.VideoCapture(URL)
model = YOLO("yolo11n.pt")

# 2. Process: find the cars in every frame (class 2 = car)
while True:
    ok, frame = camera.read()
    if not ok:  # the stream closes about every 30 seconds
        camera = cv2.VideoCapture(URL)  # so open it again
        continue
    result = model(frame, classes=[0,1,2,3,4,5,6,7], verbose=False)[0]

    # 3. Output: show the boxes in a window; press q to stop
    cv2.imshow("Taichung traffic camera", result.plot())
    if cv2.waitKey(1) == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()