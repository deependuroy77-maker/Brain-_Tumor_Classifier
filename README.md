# Brain Tumor Classification using Artificial Neural Network (ANN)

## 1. Project Overview
This project develops a **Brain Tumor Classification** model using an Artificial Neural Network (ANN). Using brain MRI images as input, the model learns visual patterns to classify scans into two categories: **Tumor (`1`)** or **No Tumor (`0`)**.

Built using **Python**, **OpenCV**, **NumPy**, **Matplotlib**, and **Scikit-learn's `MLPClassifier`**, this project demonstrates how foundational ANN theory translates into a practical end-to-end machine learning pipeline.

---

## 2. Project Objective
* Enable a machine learning model to analyze brain MRI scans and classify them into predefined categories (`0` = No Tumor, `1` = Tumor).
* Apply core theoretical neural network concepts—such as forward propagation, loss calculation, backpropagation, and weight updates—in a real-world image classification workflow.

---

## 3. End-to-End Workflow
The notebook completes the pipeline in **8 steps**:

1. **Import Libraries**
   * `OpenCV` (`cv2`) – Read and resize MRI images.
   * `NumPy` – Handle numerical arrays and reshaping.
   * `Matplotlib` – Visualize sample MRI images.
   * `Scikit-learn` – Split data, train `MLPClassifier`, and compute metrics.
   * `Joblib` – Serialize and save the trained model.
2. **Load Dataset**
   * Load brain MRI images from class-labeled directories (`0` and `1`), where folder names serve as ground-truth labels.
3. **Image Preprocessing**
   * Resize all images to uniform dimensions (**100 × 100 pixels**) so every input shares the exact same shape.
4. **Convert Images into Numerical Data**
   * Convert 3-channel RGB images (`100 × 100 × 3`) into 1D feature vectors of **30,000 numerical pixel features** by flattening them.
5. **Split Dataset**
   * Partition the dataset into **Training** and **Testing** sets using `train_test_split`.
6. **Build and Train ANN Model**
   * Train Scikit-learn's `MLPClassifier` with:
     * **Activation Function:** `relu`
     * **Optimizer / Solver:** `adam`
     * **Training Method:** `model.fit()`
7. **Evaluate and Predict**
   * Measure performance on unseen test data using **Accuracy**, **Precision**, and **Recall**, followed by single-image inference.
8. **Save the Trained Model**
   * Export the trained classifier using `joblib.dump()` as `savedModel.pkl` for future inference without retraining.

---

## 4. Connecting ANN Theory to Implementation

| Theoretical Concept | Implementation in Notebook |
| :--- | :--- |
| **Input Features** | Flattened pixel values of MRI images (`30,000` features) |
| **Neurons** | Hidden layer computational units in `MLPClassifier` |
| **Weights & Biases** | Learnable parameters optimized during training |
| **Activation Function** | `activation="relu"` |
| **Gradient Descent / Optimizer** | `solver="adam"` |
| **Forward Propagation** | Executed internally during `model.predict()` |
| **Backpropagation** | Executed internally during `model.fit()` |
| **Weight & Bias Updates** | Performed automatically by `model.fit()` |
| **Model Evaluation** | Accuracy, Precision, and Recall scores |

> **Note:** Scikit-learn's `MLPClassifier` abstracts the low-level matrix calculus for forward propagation, backpropagation, and gradient updates automatically during `.fit()`.

---

## 5. How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```
2. **Install dependencies:**
   ```bash
   pip install numpy opencv-python matplotlib scikit-learn joblib
   ```
3. **Run the notebook:**
   Open the `.ipynb` file in Jupyter Notebook or VS Code and update `dataset_dir` to point to your local MRI dataset folder.

---

## ⚠️ Disclaimer
This project is developed **for educational purposes only**. Its predictions must **not** be used for real-world medical diagnosis or clinical decision-making.
