# Summary of Results

All the results below come from running the four notebooks in the `models/` folder using the random seeds in their Settings sections. The environment used was Python 3, NumPy 2.5 and PyTorch 2.15 on CPU. Each model uses its own synthetic dataset, which is split into 60% training data, 20% validation data and 20% test data. The test data is kept separate when choosing the model and its settings, and is only used for the final evaluation.

## 1. Linear Regression (`01_linear_regression.ipynb`)

**Task:** The aim is to predict house prices in thousands of pounds using three features: floor area, age and distance from the city centre.

**Dataset:** I created 500 synthetic houses using the equation `price = 40 + 2.2*area - 0.9*age - 4.0*distance + noise`. Random noise with a standard deviation of 20 was added to the prices. The data was split into 300 training examples, 100 validation examples and 100 test examples.

**Model:** The model uses the equation `y_hat = w.x + b` and was trained using full batch gradient descent with mean squared error as the cost function. The learning rate was 0.1 and the model trained for 300 epochs. The features were standardised before training.

**Loss curve and convergence:** The training MSE decreased from approximately 37,000 to 386.6. The relative change in the mean loss over the final 50 epochs was 0, meaning the convergence check passed. The weights also matched the analytical least squares solution to three decimal places, showing that gradient descent reached the minimum.

**Evaluation:** The training MSE was 386.6, the validation MSE was 340.9 and the test MSE was 451.6. The test RMSE was 21.25, which is approximately £21,250. The R² values were 0.968 for training, 0.970 for validation and 0.967 for testing. The noise variance in the original data was 400, so the errors are close to the level expected from the noise.

**Interpretation:** The model learned coefficients of +2.180 for floor area, -0.784 for age and -4.082 for distance from the city centre. The bias was 38.86. These values are reasonably close to the original values used to generate the data, which were +2.20, -0.90, -4.00 and 40.00. The test MSE was higher than the training and validation MSE, but the R² values were very similar. The standard deviation of the test residuals was 21.08, which is close to the original noise standard deviation of 20. The mean residual was -2.67.

**Suitability:** Linear regression is suitable for this task because the synthetic house prices were generated using a linear relationship between the features and the target.

**Limitations:** Real house prices are more complicated and may have non linear relationships and interactions between features. The model also assumes that the noise has constant variance and that observations are independent. Some of the generated house prices are slightly negative, which would not be realistic. The results are also based on one random seed and one data split.

## 2. Logistic Regression (`02_logistic_regression.ipynb`)

**Task:** The aim is to predict whether a customer will cancel their subscription or stay. A value of 1 represents a customer who churns, while 0 represents a customer who stays.

**Dataset:** I created 1,000 synthetic customers using three features: usage hours, support calls and contract months. The probability of a customer churning was generated using a sigmoid function based on a known linear rule. The labels were sampled using a Bernoulli distribution, meaning that they contain some randomness. Approximately 42% of the customers churned. The data was split into 600 training examples, 200 validation examples and 200 test examples.

**Model:** The model calculates the probability of churn using `p = sigmoid(w.x + b)`. Binary cross entropy was used as the cost function, and the model was trained using full batch gradient descent. The learning rate was 0.5 and training lasted for 600 epochs. A threshold of 0.5 was used to convert predicted probabilities into class predictions.

**Loss curve and convergence:** The cost decreased from 0.693, which represents random guessing, to 0.522 on the training data and 0.573 on the validation data. The cost became almost flat towards the end of training. It does not reach zero because the labels are generated probabilistically, so the features cannot perfectly predict every customer's behaviour.

**Evaluation:** The test accuracy was 0.755, compared with a majority class baseline of 0.560. Precision was 0.783, recall was 0.614 and the F1 score was 0.688. The test confusion matrix was `[[97, 15], [34, 54]]`. Accuracy was 0.745 on the training data, 0.700 on the validation data and 0.755 on the test data.

**Interpretation:** The main weakness of the model is its recall. It missed 34 out of the 88 customers who actually churned. This means that although the model was reasonably good at identifying predicted churners correctly, it failed to identify a number of customers who did go on to churn. I also tested lowering the classification threshold from 0.5 to 0.3. This increased recall to 0.830 but reduced precision to 0.635. This shows the trade off between identifying more customers who churn and making more incorrect positive predictions. The learned weights were -0.085, +0.457 and -0.098, with a bias of 2.78. These were close to the original values used to generate the data, which were -0.10, +0.50, -0.08 and 2.94.

**Suitability:** Logistic regression is suitable because the task involves predicting one of two possible outcomes. It also provides probabilities, which makes it possible to adjust the classification threshold depending on the situation.

**Limitations:** The model can only learn a linear decision boundary and uses just three features. It may not capture more complicated relationships that affect customer churn. The validation and test sets each contain 200 examples, so small differences in performance could be caused by the particular data split. The results are also based on one random seed.

## 3. Multi Layer Perceptron (`03_mlp.ipynb`)

**Task:** The aim is to classify two dimensional points into two classes. Class 0 represents points in the inner ring, while class 1 represents points in the outer ring.

**Dataset:** I created 1,500 points. The radius of class 0 was generated using a normal distribution with a mean of 1.0 and a standard deviation of 0.25. Class 1 used a mean radius of 2.0 and the same standard deviation of 0.25. Each point was assigned a random angle. The data was split into 900 training examples, 300 validation examples and 300 test examples.

**Model:** The network was built using NumPy and has the architecture `[2, 16, 8, 1]`, with 193 parameters in total. It uses ReLU activation functions in the hidden layers and a sigmoid activation function in the output layer. Binary cross entropy was used as the cost function, and backpropagation was implemented manually. The model was trained using mini batch gradient descent with a batch size of 64, a learning rate of 0.1 and 200 epochs. I also included a gradient check, which compared the calculated gradients against numerical gradients. The difference was approximately 1e-11, showing that the calculations were very close.

**Loss curve and convergence:** The cost decreased from 0.97 to 0.056 on the training data and 0.0716 on the validation data. The training loss continued to decrease by approximately 6.1% over the final 20 epochs, meaning that it did not pass the 1% relative change convergence check. The lowest validation loss was 0.0653 at epoch 56 before increasing slightly. This suggests some mild overfitting as training continued. Accuracy remained stable from relatively early in training.

**Evaluation:** The model achieved 0.977 training accuracy, 0.980 validation accuracy and 0.973 test accuracy. The test confusion matrix was `[[146, 6], [2, 146]]`. I also compared the network against a model with no hidden layers, which is equivalent to logistic regression. That model only achieved 0.593 test accuracy.

**Interpretation:** The hidden layers allow the network to learn a curved decision boundary that separates the two rings. A model without hidden layers can only create a straight decision boundary, which is not suitable for this dataset. The MLP achieved 0.973 test accuracy compared with 0.593 for the model without hidden layers. The overlap between the two noisy rings makes perfect classification difficult, so the result is close to the expected maximum accuracy for this dataset.

**Suitability:** An MLP is suitable because the two classes are not linearly separable. The hidden layers allow the network to learn more complicated patterns and decision boundaries.

**Limitations:** This is a simple two dimensional dataset, so it does not represent the complexity of real world classification problems. The architecture and learning rate were chosen manually rather than through a systematic search. The model also has no regularisation, and the validation and test sets each contain only 300 points. The results are based on one random seed.

## 4. Convolutional Neural Network (`04_cnn.ipynb`)

**Task:** The aim is to classify 16 × 16 greyscale images into three categories: squares, circles and triangles.

**Dataset:** I created 3,000 synthetic images containing one filled shape. The shapes had random sizes between 6 and 10 pixels and appeared in different positions within the image. Pixel noise with a standard deviation of 0.3 was added to make the classification more challenging. The classes were approximately balanced. The data was split into 1,800 training images, 600 validation images and 600 test images.

**Model:** The CNN uses two convolutional layers with ReLU activation and max pooling. The first convolutional layer takes one input channel and produces eight feature maps. The second takes those eight feature maps and produces 16. The output is then flattened and passed through two fully connected layers, with 32 units in the first layer and three output units in the final layer. The network has 9,571 trainable parameters. Cross entropy was used as the loss function and Adam was used for optimisation, with a learning rate of 0.003, a batch size of 64 and 30 epochs.

**Loss curve and convergence:** The training loss decreased from 1.0217 to 0.0054, and the training accuracy reached 100%. The lowest validation loss was 0.1309 at epoch 28, while the final validation loss was 0.1367. The training loss did not pass the 5% relative change convergence check. The validation loss fluctuated around its lowest value towards the end of training, suggesting that performance had largely plateaued.

**Evaluation:** The model achieved 1.000 training accuracy, 0.937 validation accuracy and 0.943 test accuracy. The test loss was 0.1629. The test confusion matrix, with the actual classes in the order square, circle and triangle, was `[[190, 12, 1], [17, 185, 2], [0, 2, 191]]`. The recall was 0.936 for squares, 0.907 for circles and 0.990 for triangles.

**Interpretation:** The model performed best at recognising triangles and had the most difficulty distinguishing circles from squares. The confusion matrix shows that most of the mistakes happened between these two classes, with some circles being classified as squares and some squares being classified as circles. The difference between the 100% training accuracy and the 93.7% validation and 94.3% test accuracy suggests some overfitting. However, the model still performs well on images it has not seen during training.

**Suitability:** A CNN is suitable for image classification because convolutional filters can recognise features in different parts of an image. The same filters are shared across image locations, while pooling provides some tolerance to small changes in an object's position.

**Limitations:** The dataset is synthetic and only contains single shapes on a plain noisy background. It does not include clutter or much variation in rotation and scale. I also changed the settings after an initial run using pixel noise of 0.35 and 15 epochs, which achieved approximately 85% validation accuracy. I used validation results to choose the settings and kept the test set separate. Possible improvements include using data augmentation, dropout or weight decay to reduce overfitting. Early stopping based on validation loss and using more training data could also improve the model. The results are based on one random seed.