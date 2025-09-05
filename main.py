import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Generate synthetic data (replace with actual X-ray data loading)
def generate_synthetic_data(num_samples=100, image_size=64):
    """Generates synthetic X-ray images and labels for demonstration."""
    images = np.random.rand(num_samples, image_size, image_size, 1)  # Grayscale images
    labels = np.random.randint(0, 2, num_samples)  # 0: No fracture, 1: Fracture
    return images, labels

# Load and preprocess data (replace with actual data loading and preprocessing)
images, labels = generate_synthetic_data(num_samples=100)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2, random_state=42)

# Define the model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 1)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')  # Binary classification
])

# Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1)

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

# Make predictions
y_pred = model.predict(X_test)
y_pred_binary = (y_pred > 0.5).astype(int)  # Convert probabilities to binary predictions

# Print classification report and confusion matrix
print("Classification Report:")
print(classification_report(y_test, y_pred_binary))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_binary))

# Visualize some predictions (optional)
def visualize_predictions(images, true_labels, predicted_labels, num_images=5):
    """Visualizes a few sample images with their true and predicted labels."""
    plt.figure(figsize=(12, 4))
    for i in range(num_images):
        plt.subplot(1, num_images, i + 1)
        plt.imshow(images[i].reshape(64, 64), cmap='gray')  # Reshape for grayscale display
        plt.title(f"True: {true_labels[i]}, Pred: {predicted_labels[i, 0]}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()

visualize_predictions(X_test[:5], y_test[:5], y_pred_binary[:5])