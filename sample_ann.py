# --- IMPORTS ---
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris
import numpy as np
# --- 1. DATA PREPARATION ---
# Load the dataset
data = load_iris()
X = data.data
y = data.target

# Split the data into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the data (Neural Networks love normalized data)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- 2. MODEL ARCHITECTURE ---
# Build the Artificial Neural Network
model = Sequential([
    Dense(8, activation='relu', input_shape=(4,)),  # Hidden Layer 1 (with input shape)
    Dense(4, activation='relu'),                    # Hidden Layer 2
    Dense(3, activation='softmax')                  # Output Layer (3 nodes for 3 classes)
])

# --- 3. COMPILE & TRAIN ---
# Tell the model how to learn
model.compile(optimizer='adam', 
              loss='sparse_categorical_crossentropy', 
              metrics=['accuracy'])

# Train the model
print("Training the model...")
model.fit(X_train, y_train, epochs=50, batch_size=5, verbose=0) # verbose=0 hides the 50 lines of output

# --- 4. EVALUATE ---
# Test the model on the 20% of data it hasn't seen yet
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTraining Complete!")
print(f"Test Accuracy: {accuracy * 100:.2f}%")
new_flower = np.array([[5.1, 3.5, 1.4, 0.2]])

# 2. Scale the new data
# IMPORTANT: Use 'transform', NOT 'fit_transform'. 
# We want to use the scaling rules the scaler already learned from the training data.
new_flower_scaled = scaler.transform(new_flower)

# 3. Make the prediction
predictions = model.predict(new_flower_scaled)

# 4. Interpret the output
# The model outputs 3 probabilities (one for each species) because we used 'softmax'
# np.argmax finds the index of the highest probability
predicted_class_index = np.argmax(predictions)

# Map the index back to the actual flower name
species_names = ['setosa', 'versicolor', 'virginica'] # These are the 3 Iris species
predicted_species = species_names[predicted_class_index]

print("\n--- Prediction Results ---")
print(f"Raw output probabilities: {predictions}")
print(f"The model predicts this flower is a: {predicted_species.upper()}")