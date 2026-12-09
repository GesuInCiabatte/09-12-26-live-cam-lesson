# 1. Input: the saved camera frame and the YOLO model
import cv2
from ultralytics import YOLO
frame = cv2.imread("data/session_05_01_frame.jpg")
model = YOLO("yolo11n.pt")

# 2. Process: find the cars and count the boxes
result = model(frame, classes=[2], verbose=False)[0]
cars = len(result.boxes)

# 3. Output: print the count, write it on the picture, and save it
print("Cars:", cars)
picture = result.plot()
cv2.putText(picture, f"Cars: {cars}", (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
cv2.imwrite("cars_count.jpg", picture)
print("Saved: cars_count.jpg")