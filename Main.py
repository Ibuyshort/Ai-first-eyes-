import cv2
from ultralytics import YOLO
import torch
from transformers import pipeline

# Load real-time object detection
model = YOLO("yolov8n.pt")

# Load image-to-text
captioner = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base-pretrained")

cap = cv2.VideoCapture(0) # 0 for default camera

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect objects
    results = model(frame)[0]
    boxes = results.boxes.xyxy.cpu()
    labels = results.boxes.cls.cpu()
    names = results.names

    # Caption the whole frame
    caption = captioner(frame)[0] # Print to me
    print(caption)

    # Draw on frame
    annotated = results.plot()

    # Show
    cv2.imshow("Eyes", annotated)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
