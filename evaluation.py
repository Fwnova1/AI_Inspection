from ultralytics import YOLO
from sklearn.metrics import classification_report, confusion_matrix
import os

model = YOLO("C:/Users/admin/Desktop/Asd_project/runs/classify/train4/weights/best.pt")

val_dir = "dataset/val"

y_true = []
y_pred = []

class_names = sorted(os.listdir(val_dir))

for class_name in class_names:

    class_path = os.path.join(val_dir, class_name)

    for image_name in os.listdir(class_path):

        image_path = os.path.join(class_path, image_name)

        result = model.predict(image_path, verbose=False)[0]

        pred_index = result.probs.top1
        pred_class = result.names[pred_index]

        y_true.append(class_name)
        y_pred.append(pred_class)

# Classification report
print(classification_report(y_true, y_pred))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

print(cm)