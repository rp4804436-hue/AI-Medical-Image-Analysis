import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

# 1. Load the trained model
model = tf.keras.models.load_model('models/pneumonia_model.h5')

def predict_xray(image_path):
    # 2. Preprocess the image
    img = cv2.imread(image_path)
    img_resized = cv2.resize(img, (224, 224))
    img_array = img_resized / 255.0  # Normalize
    img_input = np.expand_dims(img_array, axis=0) # Add batch dimension

    # 3. Make Prediction
    prediction = model.predict(img_input)
    
    # 4. Interpret Result
    label = "PNEUMONIA" if prediction[0][0] > 0.5 else "NORMAL"
    confidence = prediction[0][0] if label == "PNEUMONIA" else 1 - prediction[0][0]
    
    return label, confidence

# 5. TEST IT (Use an image from your 'test' folder)
test_image = "data/test/PNEUMONIA/person11_virus_38.jpeg" # Change path to a real file you have
if os.path.exists(test_image):
    result, score = predict_xray(test_image)
    print(f"Prediction: {result} ({score*100:.2f}% confidence)")
else:
    print("Please provide a valid path to a test image!")
    # Add this to the end of predict.py
img_to_show = cv2.imread(test_image)
img_to_show = cv2.cvtColor(img_to_show, cv2.COLOR_BGR2RGB)
plt.imshow(img_to_show)
plt.title(f"Result: {result} ({score*100:.2f}%)")
plt.axis('off')
plt.show() # This will open a window showing the X-ray and the AI's diagnosis