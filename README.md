# Face Recognition Using PCA and SVM

This project builds a face recognition system using **Principal Component Analysis (PCA)** and a **Support Vector Machine (SVM)**.

PCA reduces each face image from 1,850 pixel features to 150 components. SVM then uses these reduced features to predict the person's identity.

## Workflow

```text
Face Image → Flattened Pixels → PCA → Eigenfaces → PCA Features → SVM → Predicted Identity
```

## Dataset

The project uses the **Labeled Faces in the Wild (LFW)** dataset from `scikit-learn`.

- 1,288 face images
- 7 people
- Image size: 50 × 37 pixels
- 1,850 original features
- Only people with at least 70 images were included

The dataset is downloaded automatically when the notebook is run.

## Project Steps

- Load and explore the LFW dataset
- Visualize sample faces and class distribution
- Split the data into training and testing sets
- Apply PCA for dimensionality reduction
- Visualize the learned Eigenfaces
- Analyze explained variance
- Train an SVM classifier
- Evaluate the model using accuracy, precision, recall, F1-score, and a confusion matrix
- Display correct and incorrect predictions with confidence scores
- Compare different numbers of PCA components
- Tune SVM parameters using `GridSearchCV`
- Reconstruct a face using different numbers of PCA components

## Results

| Metric | Result |
|---|---:|
| Original features | 1,850 |
| PCA components | 150 |
| Preserved variance | 94.61% |
| Test accuracy | 86% |
| Macro F1-score | 0.83 |
| Best `C` | 1000 |
| Best `gamma` | 0.005 |

### PCA Component Experiment

| Components | Explained Variance | Accuracy | Macro F1 |
|---:|---:|---:|---:|
| 20 | 73.3% | 70.5% | 0.637 |
| 50 | 84.6% | 80.4% | 0.749 |
| 100 | 91.4% | 82.9% | 0.804 |
| 150 | 94.6% | **86.3%** | **0.828** |
| 200 | 96.4% | 82.0% | 0.768 |

The best result was achieved using 150 components. Increasing the number to 200 reduced the accuracy, showing that more components do not always improve performance.

## Technologies

- Python
- NumPy
- pandas
- Matplotlib
- scikit-learn
- Jupyter Notebook / Google Colab

## How to Run

1. Open `eigenfaces_svm_face_recognition.ipynb` in Google Colab or Jupyter Notebook.
2. Run all cells from top to bottom.
3. The LFW dataset will be downloaded automatically.

To install the required libraries locally:

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

## Main Findings

- PCA reduced the number of features while preserving most of the variance.
- SVM achieved good face recognition performance using only the PCA features.
- A small number of components removed important facial information.
- Increasing the number of components did not always improve accuracy.
- Perfect face reconstruction was not required for correct classification.

## Conclusion

PCA and SVM provided an effective traditional machine learning approach for multiclass face recognition. The experiment showed that 150 PCA components provided the best balance between dimensionality reduction and classification performance.
