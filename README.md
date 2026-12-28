# Smart_Activity_Recognition
# Smart Activity Recognition from Smartphone Sensors

### Dense vs Simple RNN vs GRU vs LSTM

A Deep Learning project for recognizing human physical activities using smartphone motion sensor data and comparing four neural network architectures.

---

## 1. Project Overview

This project aims to automatically recognize human physical activities using accelerometer and gyroscope signals collected from smartphones.

Four different neural network architectures are trained and evaluated under identical training conditions to compare their classification accuracy, training time, and model complexity.

An interactive Streamlit application demonstrates the best-performing model and allows users to explore predictions and simulate changes in motion intensity.

---

## 2. Project Objectives

- Recognize human activities using smartphone sensor data.
- Understand sequential data processing.
- Implement and compare four deep learning architectures.
- Evaluate classification accuracy and training efficiency.
- Analyze model performance and classification errors.
- Provide an interactive prediction application.

---

## 3. Dataset

The project uses the **UCI Human Activity Recognition (HAR) Dataset**.

Dataset source:
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

### Dataset Information

| Property | Value |
|----------|-------|
| Participants | 30 |
| Total Samples | 10,299 |
| Activities | 6 |
| Time Steps | 128 |
| Sensor Channels | 9 |
| Input Shape | (128, 9) |

### Activity Classes

| Index | Activity |
|-------|----------|
| 0 | Walking |
| 1 | Walking Upstairs |
| 2 | Walking Downstairs |
| 3 | Sitting |
| 4 | Standing |
| 5 | Laying |

### Sensor Features

| Channels | Sensor | Description |
|----------|--------|-------------|
| 0–2 | Body Accelerometer | Body acceleration along X, Y and Z |
| 3–5 | Gyroscope | Angular velocity along X, Y and Z |
| 6–8 | Total Accelerometer | Total acceleration including gravity |

Each sample contains 128 consecutive time steps with nine sensor readings per time step, resulting in 1,152 numerical values.

---

## 4. Data Preprocessing

The following preprocessing steps are performed:

1. Download and extract the UCI HAR dataset.
2. Load the nine sensor signal files.
3. Combine sensor channels using NumPy stacking.
4. Convert activity labels from 1–6 to 0–5.
5. Split the original training dataset into training and validation sets.
6. Preserve the official testing dataset for final evaluation.

### Dataset Distribution

| Dataset | Samples | Input Shape |
|---------|---------|-------------|
| Training | 5,881 | (5881, 128, 9) |
| Validation | 1,471 | (1471, 128, 9) |
| Testing | 2,947 | (2947, 128, 9) |
| Total | 10,299 | (10299, 128, 9) |

The validation set contains 20% of the original training samples.

The official test set contains different participants to evaluate generalization to unseen individuals.

---

## 5. Model Architectures

All models are implemented using TensorFlow/Keras Sequential API and trained from scratch.

### Model 1 — Dense Neural Network

```text
Input (128, 9)
    ↓
Flatten (1152)
    ↓
Dense (64, ReLU)
    ↓
Dense (6, Softmax)
```

The Dense model converts the input sequence into a one-dimensional vector and performs classification using fully connected layers.

It serves as the baseline model.

### Model 2 — Simple Recurrent Neural Network (RNN)

```text
Input (128, 9)
    ↓
SimpleRNN (64)
    ↓
Dense (6, Softmax)
```

The Simple RNN processes sensor readings sequentially and maintains a hidden state containing information from previous time steps.

### Model 3 — Gated Recurrent Unit (GRU)

```text
Input (128, 9)
    ↓
GRU (64)
    ↓
Dense (6, Softmax)
```

The GRU uses two gates to control information flow:

- Reset Gate
- Update Gate

These gates help the network retain useful information across time steps.

### Model 4 — Long Short-Term Memory (LSTM)

```text
Input (128, 9)
    ↓
LSTM (64)
    ↓
Dense (6, Softmax)
```

The LSTM uses a separate cell state and three gates:

- Forget Gate
- Input Gate
- Output Gate

These mechanisms help the network learn long-term dependencies.

### Architecture Comparison

| Feature | Dense | Simple RNN | GRU | LSTM |
|---------|-------|------------|-----|------|
| Recurrent Memory | No | Yes | Yes | Yes |
| Number of Gates | 0 | 0 | 2 | 3 |
| Separate Cell State | No | No | No | Yes |
| Hidden Units | 64 | 64 | 64 | 64 |
| Output Classes | 6 | 6 | 6 | 6 |

---

## 6. Training Configuration

All models use the same training hyperparameters to support a fair comparison.

| Hyperparameter | Value |
|----------------|-------|
| Random Seed | 42 |
| Time Steps | 128 |
| Input Channels | 9 |
| Hidden Units | 64 |
| Number of Classes | 6 |
| Epochs | 15 |
| Batch Size | 64 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Evaluation Metric | Accuracy |
| Validation Fraction | 20% |

### Training Concepts

- **Adam:** Updates model weights to minimize the loss function.
- **ReLU:** Replaces negative activation values with zero.
- **Softmax:** Converts output scores into class probabilities.
- **Sparse Categorical Crossentropy:** Measures classification loss using integer labels.
- **Epoch:** One complete pass through the training dataset.
- **Batch Size:** Number of samples processed before a weight update.
- **Backpropagation:** Calculates gradients used to update model parameters.

---

## 7. Project Pipeline

```text
UCI HAR Dataset
       ↓
Data Loading
       ↓
Sensor Channel Stacking
       ↓
Label Preparation
       ↓
Data Splitting
       ↓
Model Training
       ↓
Model Evaluation
       ↓
Performance Comparison
       ↓
Best Model Selection
       ↓
Streamlit Application
       ↓
Activity Prediction
```

---

## 8. Experimental Results

All four models completed 15 training epochs using the official UCI HAR dataset.

### Accuracy Comparison

| Model | Training Accuracy | Validation Accuracy | Test Accuracy |
|-------|------------------:|--------------------:|--------------:|
| Dense | 95.56% | 93.68% | 87.65% |
| Simple RNN | 60.28% | 61.25% | 56.77% |
| **GRU** | **94.80%** | **94.90%** | **90.26%** |
| LSTM | 93.88% | 95.58% | 88.80% |

### Training Time and Model Complexity

| Model | Parameters | Training Time |
|-------|-----------:|--------------:|
| Dense | 74,182 | 13.27 s |
| Simple RNN | 5,126 | 46.53 s |
| GRU | 14,790 | 113.12 s |
| LSTM | 19,334 | 148.58 s |

### Final Loss Values

| Model | Training Loss | Validation Loss |
|-------|--------------:|----------------:|
| Dense | 0.0986 | 0.1685 |
| Simple RNN | 1.0304 | 1.0162 |
| GRU | 0.1243 | 0.1365 |
| LSTM | 0.1561 | 0.1375 |

### Best Performing Model

**GRU achieved the highest test accuracy of 90.26%.**

| Measurement | Result |
|-------------|-------:|
| Total Test Samples | 2,947 |
| Correct Predictions | 2,660 |
| Incorrect Predictions | 287 |
| Test Accuracy | 90.26% |

The GRU achieved higher test accuracy than the other three models while requiring fewer parameters and less training time than LSTM.

---

## 9. Model Evaluation

### Accuracy

Accuracy measures the percentage of correctly classified samples.

```text
Accuracy = (Correct Predictions / Total Predictions) × 100
```

```text
Accuracy = (2660 / 2947) × 100 = 90.26%
```

### Loss

The loss function measures how much probability the model assigns to the correct activity.

A lower cross-entropy loss indicates that the model generally assigns higher probabilities to the correct classes.

### Training Curves

#### Dense

![Dense Training Curves](results/curves_dense.png)

#### Simple RNN

![Simple RNN Training Curves](results/curves_rnn.png)

#### GRU

![GRU Training Curves](results/curves_gru.png)

#### LSTM

![LSTM Training Curves](results/curves_lstm.png)

### Confusion Matrix

The confusion matrix shows the relationship between actual and predicted activities.

![GRU Confusion Matrix](results/cm_best.png)

- Rows represent actual activities.
- Columns represent predicted activities.
- Diagonal values represent correct predictions.
- Off-diagonal values represent classification errors.

### Failure Cases

The most common classification errors occurred between sitting and standing.

| Actual Activity | Predicted Activity | Errors |
|-----------------|-------------------|-------:|
| Standing | Sitting | 137 |
| Sitting | Standing | 62 |

These two cases account for approximately 69.3% of all classification errors.

Both activities involve relatively limited movement, which can produce similar sensor patterns.

---

## 10. Results Analysis

### Dense

- Achieved the shortest training time.
- Reached competitive classification accuracy.
- Required the highest number of parameters.
- Showed a small training-validation accuracy gap.

### Simple RNN

- Achieved the lowest test accuracy.
- Required the fewest parameters.
- Experienced training instability.
- May have difficulty learning long-term dependencies.

The exact cause of the instability was not established through gradient measurements.

### GRU

- Achieved the highest test accuracy.
- Demonstrated stable learning behavior.
- Required fewer parameters than LSTM.
- Provided the strongest classification performance in this experiment.

### LSTM

- Achieved the highest validation accuracy.
- Demonstrated strong sequential learning.
- Required the longest training time.
- Achieved slightly lower test accuracy than GRU.

---

## 11. Streamlit Application

The application provides an interactive interface for performing activity recognition using the saved best-performing model.

### Features

- Automatic best model loading.
- Dynamic model name and test accuracy.
- Test sample selection.
- Random sample selection.
- Motion Intensity Simulator.
- Recorded activity display.
- Predicted activity display.
- Prediction confidence.
- Correct and incorrect prediction indicators.
- Simulated prediction indicator.
- Three-axis acceleration visualization.
- Six-class probability visualization.
- Model and dataset caching.

### Model Inference

The application performs inference using the saved trained model without updating its weights.

```text
Selected Sample (128, 9)
        ↓
Motion Intensity Adjustment
        ↓
Add Batch Dimension (1, 128, 9)
        ↓
GRU Model
        ↓
Final Hidden State (1, 64)
        ↓
Softmax Output (1, 6)
        ↓
Argmax
        ↓
Predicted Activity
```

### Random Sample

The Random Sample button selects a different test sample whenever it is pressed.

The selected sample index is updated automatically while preserving the current motion intensity.

### Motion Intensity Simulator

The simulator allows users to modify the amplitude of recorded motion signals and observe how the trained model responds.

| Intensity | Effect |
|----------:|--------|
| 0% | Removes body acceleration and rotation while preserving estimated gravity |
| 50% | Reduces motion amplitude by half |
| 100% | Uses the original recorded signals |
| 150% | Increases motion amplitude by 50% |
| 200% | Doubles motion amplitude |

The simulator preserves the estimated gravitational component using the following calculations:

```text
Gravity = Total Acceleration - Body Acceleration

Scale Factor = Intensity / 100

New Body Acceleration = Body Acceleration × Scale Factor

New Angular Velocity = Angular Velocity × Scale Factor

New Total Acceleration = Gravity + New Body Acceleration
```

The original dataset remains unchanged because all modifications are performed on a copy of the selected sample.

The simulator is an educational sensitivity experiment. Modified signals may not represent physically realistic human motion.

### Prediction Status

| Status | Meaning |
|--------|---------|
| Correct | The prediction matches the original label at 100% intensity |
| Incorrect | The prediction differs from the original label at 100% intensity |
| Simulated | The input signals have been modified |

### Example Predictions

| Sample | Actual | Predicted | Confidence |
|-------:|--------|-----------|-----------:|
| 0 | Standing | Standing | 95.3% |
| 302 | Standing | Sitting | 53.7% |
| 2946 | Upstairs | Upstairs | 99.8% |

These examples use the original signals at 100% intensity.

---

## 12. Project Structure

```text
activity_project/
│
├── app.py
├── config.py
├── data.py
├── evaluate.py
├── train_dense.py
├── train_rnn.py
├── train_gru.py
├── train_lstm.py
├── requirements.txt
├── README.md
│
├── data/
│   └── UCI HAR Dataset/
│       ├── train/
│       └── test/
│
├── models/
│   ├── dense.keras
│   ├── rnn.keras
│   ├── gru.keras
│   ├── lstm.keras
│   └── best_model.keras
│
└── results/
    ├── comparison.csv
    ├── cm_best.png
    ├── curves_dense.png
    ├── curves_rnn.png
    ├── curves_gru.png
    ├── curves_lstm.png
    ├── dense_history.json
    ├── rnn_history.json
    ├── gru_history.json
    └── lstm_history.json
```

### File Descriptions

| File | Responsibility |
|------|----------------|
| `config.py` | Shared settings and hyperparameters |
| `data.py` | Dataset downloading, loading and preprocessing |
| `train_dense.py` | Dense model implementation and training |
| `train_rnn.py` | Simple RNN implementation and training |
| `train_gru.py` | GRU implementation and training |
| `train_lstm.py` | LSTM implementation and training |
| `evaluate.py` | Model evaluation, comparison and visualization |
| `app.py` | Model inference, signal simulation and interactive interface |
| `requirements.txt` | Required Python dependencies |
| `README.md` | Project documentation |

---

## 13. Technologies and Libraries

| Library | Purpose |
|---------|---------|
| Python | Programming language |
| TensorFlow | Deep learning framework |
| Keras | Neural network implementation |
| NumPy | Numerical operations and array processing |
| Pandas | Data manipulation and comparison tables |
| Scikit-learn | Data splitting and confusion matrix |
| Matplotlib | Training and evaluation visualizations |
| Streamlit | Interactive web application |
| JSON | Training history storage |
| Time | Training duration measurement |
| Random | Random sample selection |

---

## 14. Installation

### Requirements

- Python 3.11 recommended
- pip
- Internet connection for initial installation and dataset download

### Step 1 — Create a Virtual Environment

Open PowerShell inside the project directory.

```powershell
py -3.11 -m venv .venv
```

### Step 2 — Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 3 — Download and Prepare the Dataset

```powershell
.\.venv\Scripts\python.exe data.py
```

The dataset will be downloaded and extracted automatically if it is missing.

Close the generated visualization window after inspecting the dataset.

---

## 15. Training the Models

Run the following commands sequentially.

### Dense

```powershell
.\.venv\Scripts\python.exe train_dense.py
```

### Simple RNN

```powershell
.\.venv\Scripts\python.exe train_rnn.py
```

### GRU

```powershell
.\.venv\Scripts\python.exe train_gru.py
```

### LSTM

```powershell
.\.venv\Scripts\python.exe train_lstm.py
```

Training automatically saves the trained models and their training histories.

Running these scripts again will replace the corresponding saved models and histories.

---

## 16. Evaluating the Models

Run the evaluation script after completing all four training processes.

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

The evaluation script generates:

- Test accuracy comparison.
- Training time comparison.
- Model parameter counts.
- Training and validation accuracy curves.
- Training and validation loss curves.
- Confusion matrix for the best-performing model.
- Saved copy of the best model.
- Comparison CSV file.

---

## 17. Running the Application

If the trained models, evaluation results and dataset are already available, run only the following command.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the following URL in your browser:

http://localhost:8501

No model retraining is required for normal application usage.

---

## 18. Project Limitations

- The model recognizes only six predefined activities.
- The application uses recorded sensor data.
- Similar activities such as sitting and standing can be difficult to distinguish.
- Random validation windows may share participants with training windows.
- Motion intensity simulation changes signal amplitude without changing movement frequency.
- Prediction confidence does not guarantee a correct prediction.
- Model selection uses the highest observed test accuracy as required by the project, which can introduce selection bias.
- The reported results represent one experimental configuration.

---

## 19. Future Improvements

- Real-time smartphone sensor integration.
- Recognition of additional physical activities.
- Participant-independent validation.
- Hyperparameter optimization.
- Multiple training runs with different random seeds.
- Mobile application deployment.
- Measurement of real-time inference latency.

---

## 20. Conclusion

This project demonstrates the effectiveness of deep learning for human activity recognition using smartphone sensor data.

Four architectures were implemented and compared under identical training settings.

GRU achieved the highest test accuracy of 90.26%, while Dense achieved the shortest training time.

The experimental results highlight the importance of temporal information, model architecture, and computational efficiency when working with sequential sensor data.

The final application provides an interactive demonstration of activity recognition, model inference, and motion signal simulation.

---

## 21. References

- [UCI Human Activity Recognition Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- [TensorFlow](https://www.tensorflow.org/)
- [Keras](https://keras.io/)
- [NumPy](https://numpy.org/)
- [Pandas](https://pandas.pydata.org/)
- [Scikit-learn](https://scikit-learn.org/)
- [Matplotlib](https://matplotlib.org/)
- [Streamlit](https://streamlit.io/)
