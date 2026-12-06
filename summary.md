# Summary of results

All numbers below are the outputs of the notebooks in `models/` as run with the seeds set in their Settings cells (Python 3, NumPy 2.5, PyTorch 2.15, CPU). Each model uses its own synthetic data, split 60 / 20 / 20 into training, validation and test sets, and the test set is used only once at the end.

## 1. Linear regression (`01_linear_regression.ipynb`)

- **Task:** predict house price (£1000s) from floor area, age and distance to the city centre.
- **Dataset:** 500 synthetic houses: `price = 40 + 2.2*area - 0.9*age - 4.0*distance + noise` (noise std 20). 300 training, 100 validation, 100 test.
- **Model:** `y_hat = w.x + b`, trained with full batch gradient descent on the mean squared error (learning rate 0.1, 300 epochs, standardised features).
- **Loss curve and convergence:** the MSE drops from about 37,000 to about 400 in roughly 20 epochs and is flat afterwards. Over the last 50 epochs the relative change is 0 and the weights equal the exact least squares solution to 3 decimals, so it converged to the minimum. Training and validation curves overlap.
- **Evaluation:** MSE 394.7 (train), 386.3 (validation), 487.2 (test); RMSE on test 22.1 (£22k); R^2 0.969 / 0.964 / 0.960. The noise variance is 400, so training and validation MSE are almost at the best possible value.
- **Interpretation:** learned weights (+2.19, -0.87, -3.74, bias 34.1) are close to the true values (+2.2, -0.9, -4.0, 40). Test MSE is higher than validation MSE, which I attribute to the small test set (100 houses), because training and validation errors agree and the residual std (22.1) is close to the noise std (20).
- **Suitability:** a linear model fits because the data was generated linearly.
- **Limitations:** real prices are not exactly linear; the model assumes independent features and constant-variance noise (a few synthetic prices are slightly negative); one seed and one split.

## 2. Logistic regression (`02_logistic_regression.ipynb`)

- **Task:** predict whether a customer churns (1) or stays (0).
- **Dataset:** 1,000 synthetic customers with usage hours, support calls and contract months; churn is a Bernoulli draw with probability `sigmoid(z)` from a known linear rule, so the labels are noisy. About 42% churn. 600 / 200 / 200 split.
- **Model:** `p = sigmoid(w.x + b)`, binary cross-entropy, full-batch gradient descent (learning rate 0.5, 600 epochs, threshold 0.5).
- **Loss curve and convergence:** the cost falls from 0.693 (random guessing) to 0.522 on training and 0.573 on validation, and is flat at the end. The cost stays well above 0 because the labels are random given the features.
- **Evaluation:** test accuracy 0.755 (majority-class baseline 0.560), precision 0.783, recall 0.614, F1 0.688. Test confusion matrix [[97, 15], [34, 54]]. Accuracy: 0.745 train, 0.700 validation, 0.755 test.
- **Interpretation:** the main weakness is recall: 34 of 88 churners were missed. Lowering the threshold to 0.3 raises recall to 0.830 but drops precision to 0.635. Learned weights (-0.085, +0.457, -0.098, bias 2.78) are close to the true -0.10, +0.50, -0.08, 2.94.
- **Suitability:** suitable for a binary target with a roughly linear log-odds; gives probabilities.
- **Limitations:** linear decision boundary only; 3 features; small validation/test sets (200), so differences of a few percent are within noise; one seed.

## 3. Multi-layer perceptron (`03_mlp.ipynb`)

- **Task:** classify 2-D points as inner ring (0) or outer ring (1).
- **Dataset:** 1,500 points, radius ~ N(1.0, 0.25) for class 0 and N(2.0, 0.25) for class 1, random angle. 900 / 300 / 300 split.
- **Model:** NumPy network `[2, 16, 8, 1]` (193 parameters), ReLU hidden layers, sigmoid output, binary cross-entropy, backpropagation written by hand, mini-batch gradient descent (batch 64, learning rate 0.1, 200 epochs). The gradient check agrees with numerical gradients to about 1e-11.
- **Loss curve and convergence:** cost falls from 0.97 to 0.056 (train) and 0.072 (validation). It is not perfectly flat: the training loss still falls about 6% over the last 20 epochs, and the validation loss is lowest (0.0653) at epoch 56 then rises slightly, suggesting mild overfitting. Accuracy is flat from early on.
- **Evaluation:** accuracy 0.977 train, 0.980 validation, 0.973 test; test confusion matrix [[146, 6], [2, 146]]. A network with no hidden layer (logistic regression) only gets 0.593 on the test set.
- **Interpretation:** the hidden layers let the model form a closed, ring-shaped boundary that a straight line cannot. With this radius noise the best possible accuracy is about 97.7% (the rings are 2 standard deviations from the optimal boundary), so 97% is close to the ceiling.
- **Suitability:** suitable because the classes are not linearly separable.
- **Limitations:** a toy 2-D problem; architecture and learning rate chosen by hand without a systematic search; no regularisation; small validation/test sets; one seed.

## 4. Convolutional neural network (`04_cnn.ipynb`)

- **Task:** classify 16 x 16 greyscale images as square, circle or triangle.
- **Dataset:** 3,000 synthetic noisy images (pixel noise std 0.3) of one filled shape of random size (6-10 px) and position; balanced classes. 1,800 / 600 / 600 split.
- **Model:** `Conv(1,8,3) - ReLU - MaxPool - Conv(8,16,3) - ReLU - MaxPool - Flatten - Linear(256,32) - ReLU - Linear(32,3)`, 9,571 parameters; cross-entropy loss; Adam (learning rate 0.003, batch 64, 30 epochs).
- **Loss curve and convergence:** training loss falls from 1.02 to 0.006 and training accuracy reaches 100%. The validation loss is lowest (0.1350) at epoch 21 and then fluctuates around 0.13-0.20, so learning has effectively plateaued after about 20 epochs.
- **Evaluation:** accuracy 1.000 train, 0.938 validation, 0.943 test (test loss 0.161). Test confusion matrix (rows actual: square, circle, triangle): [[192, 10, 1], [19, 183, 2], [0, 2, 191]]. Recall: triangle 0.99, square 0.95, circle 0.90.
- **Interpretation:** the main confusion is circle <-> square (small noisy shapes differ by only a few corner pixels). The gap between 100% training accuracy and about 94% validation accuracy shows some overfitting, but the model still generalises well to unseen images.
- **Suitability:** a CNN suits images where the object can appear anywhere; shared filters and pooling give position tolerance with few parameters.
- **Limitations:** synthetic, clean, single-shape images with no clutter, rotation or scale change beyond the generated range; I changed the noise level and epochs after a first run (noise 0.35, 15 epochs, about 85% validation accuracy) using validation results only; one seed; improvements would be data augmentation, dropout / weight decay, early stopping near epoch 20 and more data.
