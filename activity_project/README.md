# Smart Activity Recognition from Smartphone Sensors

Can a phone distinguish walking, walking upstairs, walking downstairs, sitting, standing and laying? Compare a Dense baseline with three recurrent networks using identical windows. The Streamlit demo replays recorded test data. No phone is needed.

## Running the prepared demo

From the project folder, run the following command in PowerShell.

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

The demo needs the test data, models/best_model.keras and results/comparison.csv. The model name and test accuracy come from the CSV. Restart Streamlit after replacing the saved experiment to refresh the cache.

Use Test window or Random Sample to select a recording. Random Sample skips the current window and keeps the intensity setting. At 100%, the model receives the original recording. Other settings scale body acceleration and angular velocity and add the original gravity component back to body acceleration. The recorded label describes the original window only. This simulation illustrates signal scaling and does not guarantee a change in activity.

Check sample 0 (standing), 302 (standing predicted as sitting), and 2946 (upstairs). These checks refer to the reported saved GRU. New training runs may produce different results.

## Installation and execution

Use Python 3.11 or 3.10. In Windows PowerShell, start in the folder containing activity_project. Run each line after the previous one succeeds. Close the six-example chart to finish the data check.

~~~powershell
cd activity_project
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python data.py
.\.venv\Scripts\python train_dense.py
.\.venv\Scripts\python train_rnn.py
.\.venv\Scripts\python train_gru.py
.\.venv\Scripts\python train_lstm.py
.\.venv\Scripts\python evaluate.py
.\.venv\Scripts\python -m streamlit run app.py
~~~

Use -3.10 if needed. Run the four experiments sequentially on the same device. Check models/dense.keras and results/dense_history.json before continuing. Each history should have 15 values for accuracy, val_accuracy, loss and val_loss, plus one training time. Rerunning training replaces that model and history. After retraining, rerun evaluation and restart Streamlit to clear its cache. For a prepared demo, run just the last command.

## Files and pipeline

- config.py holds dimensions, class order and settings shared by all scripts.
- data.py downloads the [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) from 30 volunteers. If downloading fails, unpack the [official archive](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip) and then UCI HAR Dataset.zip inside data/. Check that data/UCI HAR Dataset/train/Inertial Signals exists.
- NumPy reads nine original signal files per split. One row gives 128 readings for one axis. Stacking puts body acceleration, angular velocity and total acceleration in that order, each with x, y and z. Total acceleration includes gravity. Skip precomputed features and additional scaling.
- Subtract one from labels 1 through 6 for Softmax indices 0 through 5. Scikit-learn shuffles the original 7,352 training windows with seed 42 and reserves 20% for validation. Expected input shapes are (5881, 128, 9), (1471, 128, 9) and (2947, 128, 9). Each window has one label. The official test volunteers stay separate. Overlapping training windows can make validation more optimistic than testing on new people.
- train_dense.py, train_rnn.py, train_gru.py and train_lstm.py build TensorFlow/Keras Sequential networks from scratch. Each saves a .keras file in models/ and a JSON history in results/.
- evaluate.py uses Pandas to print and save results/comparison.csv. Matplotlib saves four curves_<name>.png figures with training and validation accuracy and loss. Scikit-learn draws results/cm_best.png. The highest test accuracy determines models/best_model.keras. Freeze all settings before evaluation. Selecting on test accuracy can make the winner's score optimistic.
- app.py caches the winner and test arrays. The chart shows total acceleration on three axes. Prediction uses all nine channels with shape (1, 128, 9). Softmax returns six probabilities summing to approximately one. argmax selects the largest.

## What changes between models?

All inputs are (128, 9). All outputs use Dense(6, activation="softmax"). Parameter counts below follow from the layers and include biases.

| Model | Middle layers | Parameters |
|---|---|---:|
| Dense | Flatten makes 1,152 values. Dense(64) uses ReLU to replace negative outputs with zero. | 74,182 |
| Simple RNN | SimpleRNN(64) updates a hidden state from nine readings and the previous state at every step. | 5,126 |
| GRU | GRU(64) uses reset to control past information in the candidate and update to blend old and new states. | 14,790 |
| LSTM | LSTM(64) uses forget and input gates to retain and write cell memory. The output gate controls what reaches the hidden state. | 19,334 |

Each recurrent layer returns its final 64 values. The output layer adds 64 x 6 + 6 = 390 parameters. Dense has 1,152 x 64 + 64 hidden parameters. Simple RNN has (9 + 64 + 1) x 64. GRU has three groups with two bias vectors per group. LSTM has four groups with one bias vector each.

## Training and interpretation

Seed 42 controls initialization and shuffling. One epoch passes through the training set once. A batch of up to 64 windows contributes to one weight update. The 64 hidden units determine representation size. Adam uses running estimates of gradients and squared gradients to adjust updates with learning rate 0.001. Validation measures performance after each of 15 epochs without updating weights.

Sparse categorical cross-entropy accepts integer labels and penalizes low probability for the correct class. Accuracy is the fraction of correct top predictions. Curves use fractions and the CSV uses percentages. Falling training loss with rising validation loss over several epochs can suggest overfitting. Training seconds include validation during fit and exclude data loading and saving. Compare the winner with Dense in percentage points, parameters and seconds.

Matrix rows show actual classes and columns show predictions. Check that counts total 2,947 and the diagonal sum divided by 2,947 matches the winner's accuracy fraction. Find the largest off-diagonal count and inspect an example. Check the sitting and standing cells before drawing conclusions. Test slider positions 0 and 2946 and record a correct and an incorrect example if available.

## Seven practical assignments

| Member | Practice model and test index | Owned code | Discussion check |
|---|---|---|---|
| 1, leader | Dense 0 | config.py dimensions, train_dense.py Sequential and training, integration | Trace Flatten, ReLU and Softmax. Explain baseline accuracy and verify the full run. |
| 2 | Simple RNN 1 | data.py load_split, train_rnn.py, app.py line chart | Trace nine inputs and hidden state across 128 steps. |
| 3 | GRU 2 | train_gru.py and evaluate.py accuracy curves | Explain both gates and compare GRU with Simple RNN. |
| 4 | LSTM 3 | train_lstm.py and evaluate.py loss curves | Explain cell and hidden states, three gates and loss versus GRU. |
| 5 | Dense 4 | data.py download, labels and get_data, train_dense.py compile and fit with member 1 | Explain Adam, loss, batches, epochs and why validation leaves weights unchanged. |
| 6 | GRU 5 | evaluate.py evaluate, count_params, CSV, time and winner copy | Verify GRU accuracy from predicted labels and compare speed and size. |
| 7 | LSTM 6 | evaluate.py predict and matrix, app.py inference and display | Trace one LSTM prediction and locate a winner error in the demo and matrix. |

Each student completes all four rehearsal tasks, worth 25% each. Allow two minutes per speaker. Each contributes one paragraph and figure for members 3 and 4 to assemble into slides and a report.

1. Build your assigned model from the Dense example in a separate practice folder. Explain the input, hidden layer, output and parameter count in summary().
2. Copy config.py, data.py and your training script into that folder. For example, member 1 changes only epochs=c.EPOCHS to epochs=1 in the copied train_dense.py. Leave config.py unchanged. Run the following from the official project directory after creating the sibling practice folder. Relative output paths use the current working directory.

~~~powershell
cd ..\practice
..\activity_project\.venv\Scripts\python train_dense.py
cd ..\activity_project
~~~

3. Read one epoch from the official 15-epoch JSON and compare both training and validation metrics with the curves. Epoch 5 uses list index 4.
4. After official evaluation, open .\.venv\Scripts\python from activity_project. Use your assigned model filename and sample index in this example. Explain the six probabilities, actual activity and whether the prediction was correct.

~~~python
# Load the assigned official model and test windows.
import tensorflow as tf
import config as c
from data import load_split
model = tf.keras.models.load_model("models/dense.keras")
x, y = load_split("test")

# Interpret one prediction in class order.
i = 0
probs = model.predict(x[i:i+1])[0]
print(c.CLASS_NAMES, probs)
print("Actual", c.CLASS_NAMES[y[i]])
print("Predicted", c.CLASS_NAMES[probs.argmax()])
print("Correct", probs.argmax() == y[i])
~~~

For the GRU accuracy check, load models/gru.keras above and compare the following percentage with its CSV row.

~~~python
# Count the percentage of correct predictions.
predictions = model.predict(x).argmax(axis=1)
print(100 * (predictions == y).mean())
~~~
