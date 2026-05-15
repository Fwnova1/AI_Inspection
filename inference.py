from ultralytics import YOLO

# Load trained model
model = YOLO("C:/Users/admin/Desktop/Asd_project/runs/classify/train4/weights/best.pt")

# Predict image
results = model.predict(
    source="C:/Users/admin/Downloads/Tomato_je.jpg",
    imgsz=224
)

# Get prediction
result = results[0]

# Class names
names = result.names

# Predicted class index
top1 = result.probs.top1

# Confidence
confidence = result.probs.top1conf.item()

# Print results
print("Prediction:", names[top1])
print("Confidence:", round(confidence * 100, 2), "%")