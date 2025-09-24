# Import libraries
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import numpy as np

# Load the VGG16 model pretrained on ImageNet
model = VGG16(weights='imagenet')

# Load an image and resize to 224x224 (VGG16 input size)
img_path = "dog.jpg"   # replace with your image path
img = image.load_img(img_path, target_size=(224, 224))

# Convert image to array
x = image.img_to_array(img)

# Add batch dimension (1, 224, 224, 3)
x = np.expand_dims(x, axis=0)

# Preprocess for VGG16
x = preprocess_input(x)

# Make prediction
preds = model.predict(x)
plt.imshow(img)

# Decode predictions (top 3)
print('Predicted:', decode_predictions(preds, top=3)[0])
