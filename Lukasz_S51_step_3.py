# 1. Input: the live camera, the YOLO model, and a counter
import os, certifi
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"ca_file;{certifi.where()}"
import cv2
from ultralytics import YOLO

URL = "https://tcnvr5.taichung.gov.tw/dc887d45"  # Taiwan Blvd / Liming Rd
camera = cv2.VideoCapture(URL)
model = YOLO("yolo11n.pt")
count = 0  # how many frames so far

# 2. Process: find the cars and add 1 to the counter
while True:
    ok, frame = camera.read()
    if not ok:  # the stream closes about every 30 seconds
        camera = cv2.VideoCapture(URL)  # so open it again
        continue
    result = model(frame, classes=[2,3,4,5,6,7], verbose=False)[0]
    count = count + 1
    cars = len(result.boxes)
    motorcycles = 
    trucks = 
#add cars and motorcycle and trucks counter
    # 3. Output: write the number on the picture, then show it
    picture = result.plot()
    cv2.putText(picture, f"Cars: {cars}", (20, 340),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 4)
    cv2.imshow("Taichung traffic camera", picture)
    if cv2.waitKey(1) == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()