# Neural Network Optimization for CIFAR-10 Image Classification

## 📌 Project Overview

This hands-on project focuses on building, training, evaluating, and optimizing a **Neural Network model** for image classification using the CIFAR-10 dataset.

The project begins with a baseline neural network model and then introduces an improved architecture to investigate how changes in model complexity and training parameters affect classification performance.

The main goal is to experiment with neural network architecture and hyperparameters to improve image classification accuracy.

---

## 🎯 Objectives

The objectives of this project are to:

* Build a neural network for image classification.
* Load and preprocess the CIFAR-10 dataset.
* Normalize image pixel values.
* Convert class labels using one-hot encoding.
* Train a baseline neural network.
* Develop an improved neural network architecture.
* Experiment with model parameters.
* Evaluate model performance on unseen test data.
* Visualize training and validation performance.
* Analyze model learning and potential overfitting.

---

## 📊 Dataset

This project uses the **CIFAR-10 dataset**.

The dataset contains:

* 60,000 color images
* Image dimensions of 32 × 32 pixels
* 10 different classes
* 50,000 training images
* 10,000 testing images

### Classes

The ten classes are:

1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

---

## 🛠️ Technologies Used

* Python
* TensorFlow
* Keras
* Matplotlib

---

## 🔄 Data Preprocessing

### Pixel Normalization

The image pixels initially have values between 0 and 255.

They are normalized to the range:

```text
0 to 1
```

```python
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0
```

Normalization helps the neural network train more efficiently.

---

### One-Hot Encoding

The target labels are converted into one-hot encoded vectors:

```python
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)
```

For example:

```text
Class 3 → [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
```

This representation is suitable for multiclass classification.

---

# 🧠 Baseline Neural Network

The baseline model consists of several layers:

```text
Input Image
     ↓
Convolutional Layer
     ↓
Pooling Layer
     ↓
Convolutional Layer
     ↓
Pooling Layer
     ↓
Flatten Layer
     ↓
Dense Layer
     ↓
Dropout
     ↓
Output Layer
```

The model uses:

* ReLU activation functions in hidden layers.
* Softmax activation in the output layer.
* Dropout for regularization.

```python
model = Sequential([
    Conv2D(
        32,
        (3, 3),
        activation='relu',
        input_shape=(32, 32, 3)
    ),

    MaxPooling2D((2, 2)),

    Conv2D(
        64,
        (3, 3),
        activation='relu'
    ),

    MaxPooling2D((2, 2)),

    Flatten(),

    Dense(
        128,
        activation='relu'
    ),

    Dropout(0.5),

    Dense(
        10,
        activation='softmax'
    )
])
```

---

## ⚙️ Model Compilation

The model uses the Adam optimizer:

```python
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
```

### Optimizer

Adam is used to update the model weights during training.

### Loss Function

Categorical cross-entropy is used because this is a multiclass classification problem with one-hot encoded labels.

### Evaluation Metric

Accuracy is used to measure the percentage of correctly classified images.

---

# 🚀 Improved Neural Network

An improved model was created by increasing the model's capacity.

The changes included:

* Increasing the number of filters.
* Using larger convolutional kernels.
* Increasing the number of neurons in the dense layer.
* Increasing the number of training epochs.

```python
improved_model = Sequential([
    Conv2D(
        64,
        (5, 5),
        activation='relu',
        input_shape=(32, 32, 3)
    ),

    MaxPooling2D((2, 2)),

    Conv2D(
        128,
        (5, 5),
        activation='relu'
    ),

    MaxPooling2D((2, 2)),

    Flatten(),

    Dense(
        256,
        activation='relu'
    ),

    Dropout(0.5),

    Dense(
        10,
        activation='softmax'
    )
])
```

---

## ⚙️ Hyperparameter Experimentation

The project compares the baseline and improved models using different configurations.

| Parameter            | Baseline | Improved |
| -------------------- | -------: | -------: |
| First Layer Filters  |       32 |       64 |
| Second Layer Filters |       64 |      128 |
| Kernel Size          |      3×3 |      5×5 |
| Dense Neurons        |      128 |      256 |
| Dropout              |      0.5 |      0.5 |
| Epochs               |       10 |       20 |
| Batch Size           |       64 |       64 |
| Optimizer            |     Adam |     Adam |
| Learning Rate        |    0.001 |    0.001 |

---

## 📈 Model Training

The models are trained using a validation split:

```python
history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=10,
    batch_size=64
)
```

The validation data allows the model's performance on unseen data to be monitored during training.

---

## 📊 Model Evaluation

The trained model is evaluated using the test dataset:

```python
loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)
```

The test accuracy measures how well the neural network generalizes to previously unseen images.

---

## 📉 Training and Validation Analysis

The training history is used to visualize:

* Training accuracy
* Validation accuracy
* Training loss
* Validation loss

### Accuracy Plot

```python
plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)
```

### Loss Plot

```python
plt.plot(
    history.history['loss'],
    label='Training Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)
```

These plots help identify:

* Whether the model is learning.
* Whether the model is overfitting.
* Whether the model generalizes well.
* Whether additional training is beneficial.

---

## 🔍 Key Concepts Demonstrated

This project demonstrates:

* Neural network architecture design.
* Image classification.
* Data normalization.
* One-hot encoding.
* Convolutional layers.
* Pooling layers.
* Dense layers.
* Dropout regularization.
* Adam optimization.
* Hyperparameter experimentation.
* Model evaluation.
* Training visualization.
* Overfitting analysis.

---

## 🚀 Future Improvements

The neural network could be improved further using:

* Batch normalization.
* Data augmentation.
* Early stopping.
* Learning-rate scheduling.
* Additional layers.
* Systematic hyperparameter tuning.
* Different optimizers.
* Different batch sizes.
* Different learning rates.

For example, a learning-rate scheduler can automatically reduce the learning rate when validation performance stops improving.

---

## 🧠 Conclusion

This project demonstrates the process of building, training, evaluating, and optimizing a neural network for image classification.

A baseline model was first developed and then improved by increasing the model's capacity and adjusting key architecture and training parameters.

By comparing the baseline and improved models, the project demonstrates how neural network architecture and hyperparameter choices can influence model performance.

The project provides practical experience in:

> **Building, training, evaluating, and optimizing neural networks for image classification tasks.**

---

## 👩‍💻 Author

**Vedline Ochieng**

Civil Engineering Student | AI & Machine Learning Enthusiast

Interested in:

* Machine Learning
* Deep Learning
* Computer Vision
* Data Science
* Python
* Engineering Applications of AI
