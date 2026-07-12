import numpy as np
import cv2
import tensorflow as tf

# 1. Load the TFLite model and allocate tensors
# best_float16_drone.tflite
# uav_yolo_allwv_float16.tflite
# best_matt.tflite

model_path = "uav_yolo_allwv_float16.tflite"  # Replace with your actual filename
interpreter = tf.lite.Interpreter(model_path=model_path)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# 2. Load and preprocess a test image
image_path = "dronetype.png"  # Replace with a path to a test image
raw_img = cv2.imread(image_path)
h_orig, w_orig, _ = raw_img.shape

# Resize to the 640x640 shape your model expects
img_resized = cv2.resize(raw_img, (640, 640))
# Convert BGR to RGB and normalize to [0.0, 1.0] as float32
img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
# Add batch dimension: [640, 640, 3] -> [1, 640, 640, 3]
input_data = np.expand_dims(img_rgb, axis=0)

# 3. Run Inference
interpreter.set_tensor(input_details[0]["index"], input_data)
interpreter.invoke()

# 4. Extract Output
output_data = interpreter.get_tensor(output_details[0]["index"])  # Shape [1, 5, 8400]
predictions = output_data[0]  # Shape [5, 8400]

# 5. Parse Predictions
CONFIDENCE_THRESHOLD = 0.05
detections_found = 0

# Loop through all 8400 candidate anchor boxes
for i in range(8400):
    confidence = predictions[4, i]  # Row 4 holds the drone class confidence

    if confidence > CONFIDENCE_THRESHOLD:
        detections_found += 1

        # FIX: Divide by 640 because this model outputs coordinates scaled to 640x640
        # x_center = predictions[0, i] / 640.0
        # y_center = predictions[1, i] / 640.0
        # w = predictions[2, i] / 640.0
        # h = predictions[3, i] / 640.0

        x_center = predictions[0, i]
        y_center = predictions[1, i]
        w = predictions[2, i]
        h = predictions[3, i]

        # Convert bounding box to absolute pixel values for the original image size
        xmin = int((x_center - w / 2) * w_orig)
        ymin = int((y_center - h / 2) * h_orig)
        xmax = int((x_center + w / 2) * w_orig)
        ymax = int((y_center + h / 2) * h_orig)

        print(
            f"[{detections_found}] Drone Found! Conf: {confidence:.2f} | Box: [{xmin}, {ymin}, {xmax}, {ymax}]"
        )

        # Draw on the original image
        cv2.rectangle(raw_img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
        cv2.putText(
            raw_img,
            f"Drone: {confidence:.2f}",
            (xmin, ymin - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

if detections_found == 0:
    print("No drone detected. Try lowering CONFIDENCE_THRESHOLD to see raw scores.")
else:
    # Save or display the result
    cv2.imwrite("output_result.jpg", raw_img)
    print(f"Done! Saved annotated image to output_result.jpg")
