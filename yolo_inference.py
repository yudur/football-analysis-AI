from ultralytics import YOLO

model = YOLO("models/yolov8l")

results = model.predict("input_videos/test (15).mp4", save=True)
print(results[0])

print("---------------------------------------------------")

for box in results[0].boxes:
    print(box)
