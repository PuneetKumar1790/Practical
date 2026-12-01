# Machine Learning Viva – Complete Revision Notes

> **B.Sc. (Hons.) Computer Science · Semester V · Quick revision edition**  
> Designed to be read 15–30 minutes before your viva, not like a textbook. Includes simplified explanations, important formulas, differences between algorithms, common professor follow-up questions, and numerical examples.

---

## Table of Contents

1. [Machine Learning Fundamentals](#1-machine-learning-fundamentals)
2. [Linear and Logistic Regression](#2-linear-and-logistic-regression)
3. [Model Evaluation – Confusion Matrix](#3-model-evaluation--confusion-matrix)
4. [Decision Tree](#4-decision-tree)
5. [K-Nearest Neighbors (KNN)](#5-k-nearest-neighbors-knn)
6. [Naive Bayes](#6-naive-bayes)
7. [Support Vector Machine (SVM)](#7-support-vector-machine-svm)
8. [K-Means Clustering](#8-k-means-clustering)
9. [Hierarchical Clustering](#9-hierarchical-clustering)
10. [Principal Component Analysis (PCA)](#10-principal-component-analysis-pca)
11. [Curse of Dimensionality](#11-curse-of-dimensionality)
12. [Artificial Neural Networks (ANN) – Basics](#12-artificial-neural-networks-ann--basics)
13. [Important Numerical and Formula Revision](#13-important-numerical-and-formula-revision)
14. [Most Important Difference Questions](#14-most-important-difference-questions)
15. [Last-Minute Rapid-Fire Viva Questions](#15-last-minute-rapid-fire-viva-questions)
16. [What to Prioritise Before the Viva](#16-what-to-prioritise-before-the-viva)

---

## 1. Machine Learning Fundamentals

### What is Machine Learning?

Machine Learning is a branch of Artificial Intelligence that enables computers to learn patterns from data and make predictions without being explicitly programmed for every task.

### Types of Machine Learning

| Type | Meaning | Example |
| :--- | :--- | :--- |
| **Supervised** | Learns from labelled data | Spam detection |
| **Unsupervised** | Finds patterns in unlabelled data | Customer clustering |
| **Reinforcement** | Learns through rewards and penalties | Game-playing AI |

### Classification vs Regression

- **Classification:** Predicts a category. *Example:* Spam or Not Spam.
- **Regression:** Predicts a numerical value. *Example:* House price.

### Training vs Testing Data

- **Training data:** Used to teach the model.
- **Testing data:** Used to evaluate the model on unseen data.

### Overfitting vs Underfitting

| Overfitting | Underfitting |
| :--- | :--- |
| Memorises training data | Fails to learn patterns properly |
| High training accuracy | Low training accuracy |
| Poor generalisation | Poor performance on both datasets |
| Model too complex | Model too simple |

#### How to prevent overfitting?

- Regularization
- More training data
- Cross-validation
- Pruning
- Dropout (in neural networks)

### Bias vs Variance

- **Bias:** Error caused by overly simple assumptions.
- **Variance:** Model is too sensitive to changes in training data.

> **Remember:** High bias causes underfitting; high variance causes overfitting.

---

## 2. Linear and Logistic Regression

### Linear Regression

Used to predict continuous numerical values.  
*Example:* Predicting house prices based on area.

**Equation:**

$$y = mx + c$$

- $y$: Predicted output
- $m$: Slope
- $x$: Input feature
- $c$: Intercept

#### Cost Function – MSE

Mean Squared Error measures the average squared difference between actual and predicted values.

$$MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

Lower MSE generally means better predictions.

#### Gradient Descent

An optimisation algorithm that repeatedly updates model parameters to minimise the cost function.

#### Learning Rate

Controls the size of each parameter update.

- **Too high:** May overshoot the minimum.
- **Too low:** Training becomes slow.

### Logistic Regression

Used mainly for binary classification.  
*Example:* Predicting whether an email is spam or not spam.

It uses the **sigmoid function**:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

- Output lies between 0 and 1.
- A threshold (commonly 0.5) converts the probability into a class.

### Linear vs Logistic Regression

| Linear | Logistic |
| :--- | :--- |
| Predicts continuous values | Predicts class probabilities |
| Uses a straight-line equation | Uses sigmoid for binary classification |
| Example: House price | Example: Spam detection |

---

## 3. Model Evaluation – Confusion Matrix

One of the most important viva topics. Understand this properly.

A confusion matrix compares the actual output with the model's predicted output.

### Confusion Matrix

> Rows = Actual. Columns = Predicted.

| Actual \ Model Prediction → | Predicted Positive | Predicted Negative |
| :--- | :--- | :--- |
| **Actual Positive** | **TP** (Correct positive) | **FN** (Missed positive) |
| **Actual Negative** | **FP** (False alarm) | **TN** (Correct negative) |

### Understand the Four Terms

Suppose a model detects diseases:

- **TP (True Positive):** Patient has disease; model predicts disease.
- **TN (True Negative):** Patient is healthy; model predicts healthy.
- **FP (False Positive):** Patient is healthy; model predicts disease.
- **FN (False Negative):** Patient has disease; model predicts healthy.

### Evaluation Formulas

Use this example: $\text{TP} = 8$, $\text{TN} = 8$, $\text{FP} = 2$, $\text{FN} = 2$, $\text{Total} = 20$.

| Metric | Formula | Result |
| :--- | :--- | :--- |
| **Accuracy** | $(TP + TN) / Total$ | 80% |
| **Precision** | $TP / (TP + FP)$ | 80% |
| **Recall** | $TP / (TP + FN)$ | 80% |
| **F1-score** | $2PR / (P + R)$ | 80% |
| **FPR** | $FP / (FP + TN)$ | 20% |
| **Specificity** | $TN / (TN + FP)$ | 80% |

#### Understand the logic, not just formulas:

- **Accuracy:** Out of everyone, how many predictions were correct?
- **Precision:** Out of everyone predicted positive, how many were actually positive?
- **Recall:** Out of everyone actually positive, how many did the model find?
- **F1:** Combines precision and recall using their harmonic mean.
- **FPR:** Out of everyone actually negative, how many were incorrectly predicted positive?
- **Specificity:** Out of everyone actually negative, how many were correctly identified?

**Important relationship:**

$$FPR = 1 - \text{Specificity}$$

### Why can accuracy be misleading?

Suppose 1000 patients include 990 healthy people and 10 diseased people.  
A model that predicts everyone as healthy gets **99% accuracy** but detects **zero diseased patients**.

Therefore, precision, recall, and F1-score are also important, particularly with imbalanced datasets.

---

## 4. Decision Tree

### What is a Decision Tree?

A supervised learning algorithm used for classification and regression. It makes decisions using a tree-like structure of conditions.

*Example:* Is it raining? If yes, don't play cricket. If no, check whether the ground is wet.

### Important Concepts

#### 1. Entropy

Measures impurity or uncertainty in a dataset.

$$H(S) = -\sum_i p_i \log_2(p_i)$$

- **Entropy = 0:** Completely pure dataset.
- **Entropy = 1:** Maximum impurity for two equally distributed classes.

*Example:* 4 Yes and 4 No:

$$H = -[0.5 \log_2 0.5 + 0.5 \log_2 0.5] = 1$$

#### 2. Information Gain

Measures the reduction in entropy after splitting a dataset.

$$IG = H(\text{Parent}) - H(\text{Children})$$

The algorithm generally chooses the feature with the highest information gain.

#### 3. Gini Impurity

Another measure of impurity.

$$Gini = 1 - \sum_i p_i^2$$

- $\text{Gini} = 0$ means pure.
- For two equally distributed classes, $\text{Gini} = 0.5$.

#### 4. Pruning

Removing unnecessary branches to prevent overfitting.

- **Pre-pruning:** Stop the tree from growing too much.
- **Post-pruning:** Grow the tree first, then remove unnecessary branches.

### Entropy vs Gini

- Both measure impurity.
- Entropy uses logarithms.
- Gini uses squared probabilities.
- Both are used to select good splits.

---

## 5. K-Nearest Neighbors (KNN)

### What is KNN?

A supervised learning algorithm that predicts the class of a new data point by examining its $K$ nearest neighbours.

*Example:* If 5 nearest neighbours include 4 cats and 1 dog, the prediction is cat.

### Important Concepts

- **K:** Number of nearest neighbours considered.
- **Distance:** Measures how close data points are.
- **Voting:** Most common class among neighbours becomes the prediction.

#### Choosing K

- **Small K:** Sensitive to noise; may overfit.
- **Large K:** May underfit.
- **Odd K** is often used in binary classification to reduce ties.
- Cross-validation can help select $K$.

#### Euclidean Distance

Measures straight-line distance between two points.

$$d = \sqrt{\sum_i (x_i - y_i)^2}$$

For two dimensions:

$$d = \sqrt{(x_1 - y_1)^2 + (x_2 - y_2)^2}$$

#### Feature Scaling

Makes features comparable in magnitude.

*Example:*
- Age: 18–60
- Salary: ₹10,000–₹10,00,000

Without scaling, salary may dominate distance calculations.

Common methods:
- Min-Max Normalization
- Standardization (Z-score)

### Why is KNN called a lazy learner?

Because it does not build an explicit model during training. It stores training data and performs calculations when a prediction is needed.

---

## 6. Naive Bayes

### What is Naive Bayes?

A supervised classification algorithm based on Bayes' theorem. It calculates the probability that a data point belongs to a particular class.

*Example:* Spam email detection.

### Bayes' Theorem

$$P(A|B) = \frac{P(B|A)P(A)}{P(B)}$$

| Term | Meaning |
| :--- | :--- |
| **Prior** | Initial probability |
| **Likelihood** | Probability of evidence given a class |
| **Posterior** | Updated probability after evidence |
| **Evidence** | Overall probability of observed data |

### Why is it called Naive?

Because it assumes that features are **conditionally independent** given the class.  
*Example:* It treats words in an email as independent when calculating spam probability, given the spam/non-spam class.

### Laplace Smoothing

Solves the **zero-frequency problem**.

Suppose a word has never appeared in spam emails during training. Its calculated probability would be zero.  
Laplace smoothing adds 1 to the count so that the probability does not become zero.

$$P(w|c) = \frac{Count(w, c) + 1}{Count(c) + V}$$

Here, $V$ is the vocabulary size.

### Decision Tree vs KNN vs Naive Bayes

| Feature | Decision Tree | KNN | Naive Bayes |
| :--- | :--- | :--- | :--- |
| **Approach** | Rule-based | Distance-based | Probability-based |
| **Learning** | Eager | Lazy | Eager |
| **Main concept** | Entropy, Gini | Distance, K | Bayes' theorem |
| **Training** | Builds a tree | Stores data | Calculates probabilities |
| **Scaling** | Usually unnecessary | Important | Usually unnecessary |
| **Weakness** | Overfitting | Slow prediction | Independence assumption |

#### Common difference questions

- **Decision Tree vs KNN:** Tree uses decision rules; KNN uses nearest neighbours.
- **KNN vs Naive Bayes:** KNN is distance-based; Naive Bayes is probability-based.
- **Decision Tree vs Naive Bayes:** Tree splits features; Naive Bayes calculates class probabilities.

---

## 7. Support Vector Machine (SVM)

### What is SVM?

A supervised machine learning algorithm mainly used for classification. It finds the optimal boundary that separates different classes with the maximum margin.

#### 1. Hyperplane

A decision boundary that separates different classes.

- **2D:** Line
- **3D:** Plane
- **Higher dimensions:** Hyperplane

**Equation:**

$$w_1x_1 + w_2x_2 + b = 0$$

#### 2. Margin

The distance between the decision boundary and the nearest data points from both classes. SVM tries to maximise the margin.

#### 3. Support Vectors

Data points closest to the hyperplane. They determine the position and orientation of the optimal decision boundary.

#### 4. Hard Margin vs Soft Margin

| Hard Margin | Soft Margin |
| :--- | :--- |
| No classification errors allowed | Allows some errors |
| Requires perfectly separable data | Handles overlapping data |
| Sensitive to outliers | More flexible |

#### 5. Parameter C

Controls the penalty for classification errors.

- **Small C:** More tolerance for mistakes, stronger regularisation, generally wider margin.
- **Large C:** Less tolerance for mistakes, weaker regularisation, may produce a narrower margin.

#### 6. Kernel Trick

Helps SVM classify data that cannot be separated by a straight line. It implicitly maps data into a higher-dimensional feature space to find a nonlinear boundary.

| Kernel | Meaning |
| :--- | :--- |
| **Linear** | Straight boundary |
| **Polynomial** | Polynomial-shaped relationships |
| **RBF** | Complex nonlinear boundaries |
| **Sigmoid** | Sigmoid-based kernel |

---

## 8. K-Means Clustering

### What is K-Means?

An unsupervised learning algorithm that divides data into $K$ clusters based on similarity.

*Example:* Grouping customers based on their purchasing behaviour.

### Steps of K-Means

1. Choose the number of clusters $K$.
2. Randomly initialise $K$ centroids.
3. Assign each data point to its nearest centroid.
4. Recalculate each centroid using the mean of assigned points.
5. Repeat assignment and centroid updates until convergence.

### How to choose K?

**Elbow Method:**

1. Run K-Means with different $K$ values.
2. Calculate WCSS (Within-Cluster Sum of Squares).
3. Plot $K$ against WCSS.
4. Select the point where the decrease starts slowing down, forming an elbow.

### Limitations

- Must choose $K$ beforehand.
- Sensitive to initial centroids.
- Sensitive to outliers.
- Works poorly with irregularly shaped clusters.
- Requires numerical features and suitable distance measurements.

### What is a centroid?

The centre of a cluster, calculated as the mean of all points in that cluster.

---

## 9. Hierarchical Clustering

### What is Hierarchical Clustering?

An unsupervised learning algorithm that creates a hierarchy of clusters. It is commonly represented using a dendrogram.

### Two Types

- **Agglomerative:** Bottom-up approach. Starts with individual points and repeatedly merges clusters.
- **Divisive:** Top-down approach. Starts with one cluster and repeatedly divides it.

### Single Linkage

Distance between two clusters is the **minimum distance** between any two points belonging to different clusters.

Other linkage methods:
- **Complete linkage:** Maximum distance.
- **Average linkage:** Average pairwise distance.
- **Ward linkage:** Minimises increase in within-cluster variance.

### What is a Dendrogram?

A tree-like diagram showing how clusters are merged or divided at different distances. Cutting the dendrogram at a particular height determines the number of clusters.

### K-Means vs Hierarchical Clustering

| K-Means | Hierarchical |
| :--- | :--- |
| Must specify $K$ initially | Can inspect dendrogram to choose clusters |
| Uses centroids | Uses cluster distances |
| Iterative reassignment | Repeated merging or splitting |
| More scalable generally | Can be computationally expensive |

---

## 10. Principal Component Analysis (PCA)

### What is PCA?

PCA is an unsupervised dimensionality reduction technique that reduces the number of features while retaining as much information (variance) as possible.

*Example:* Reducing 100 features to 10 important components.

### Why do we use PCA?

- Reduces dimensionality.
- Reduces computational complexity.
- Helps visualise high-dimensional data.
- Removes some redundancy caused by correlated features.
- Can reduce noise.

### Steps of PCA

1. Standardize the data.
2. Calculate the covariance matrix.
3. Calculate eigenvalues and eigenvectors.
4. Select the components with the largest eigenvalues.
5. Project the original data onto the selected components.

### What is a Principal Component?

A new feature formed as a linear combination of original features, capturing as much variance as possible.

- **PC1** captures maximum variance.
- **PC2** captures the next highest variance and is perpendicular to PC1.

### Why is standardization important?

Because features with larger numerical scales can dominate variance.  
*Example:* Income measured in lakhs and age measured in years. Standardization makes them comparable.

### Why is PCA called dimensionality reduction?

Because it transforms the original features into fewer principal components while retaining as much variance as possible.

### K-Means vs PCA

- K-Means groups similar data points (**clustering**).
- PCA reduces the number of dimensions (**dimensionality reduction**).

---

## 11. Curse of Dimensionality

### What is it?

As the number of features or dimensions increases, data becomes sparse and distance measurements become less meaningful.

*Example:* Finding nearby houses is easier using two features (area and price) than using hundreds of unrelated features.

### Problems

- More computational complexity.
- Data becomes sparse.
- Distance-based algorithms like KNN may perform poorly.
- Requires more training data.

### How to reduce it?

- Feature selection
- PCA
- Remove irrelevant features
- Regularization

---

## 12. Artificial Neural Networks (ANN) – Basics

### What is an Artificial Neural Network?

An ANN is a machine learning model inspired by the structure of the human brain. It consists of interconnected artificial neurons that learn patterns from data.

### Important Concepts

1. **Neuron:** A basic processing unit of a neural network. It receives inputs, multiplies them by weights, adds bias and applies an activation function.
2. **Weights:** Determine the importance of each input.
   - Higher weight: Greater influence.
   - Lower weight: Less influence.
   - Negative weight: Reduces the neuron's output.
3. **Bias:** An additional value added to the weighted sum. It helps the neuron adjust its output independently of the inputs.
4. **Weighted Sum:**

$$z = w_1x_1 + w_2x_2 + \cdots + w_nx_n + b$$

- $x$: Input
- $w$: Weight
- $b$: Bias
- $z$: Weighted sum

### Activation Functions

An activation function determines the output of a neuron.

#### Sigmoid

$$f(x) = \frac{1}{1 + e^{-x}}$$

- Output ranges between 0 and 1.
- Commonly used for binary classification output.
- Can suffer from vanishing gradients.

#### ReLU (Rectified Linear Unit)

$$f(x) = \max(0, x)$$

- Negative input gives 0.
- Positive input remains unchanged.
- Commonly used in hidden layers.
- Computationally simple.

#### Why do we need non-linearity?

Without nonlinear activation functions, multiple neural network layers would behave like a single linear transformation. Non-linearity allows a neural network to learn complex patterns and relationships.

### Forward Propagation

The process of passing input data through the network to generate a prediction.

1. Input enters the network.
2. Weights are multiplied by inputs.
3. Bias is added.
4. Activation function is applied.
5. Output is generated.

### Backpropagation

The process of calculating how much each weight contributed to the prediction error and propagating that error backward through the network. It helps update weights to reduce the error.

*Simple example:* Model predicts 80. Actual answer is 100. Error = 20. Backpropagation calculates how weights should change, and gradient descent updates the weights to reduce future errors.

### Forward Propagation vs Backpropagation

| Forward Propagation | Backpropagation |
| :--- | :--- |
| Moves input to output | Moves error information backward |
| Generates prediction | Calculates gradients |
| Calculates loss | Helps update weights |

### What is a Perceptron?

A perceptron is the simplest type of artificial neural network, consisting of a single artificial neuron. It is mainly used for linearly separable binary classification.

#### Why can't a single perceptron solve XOR?

XOR is not linearly separable. A single straight decision boundary cannot correctly separate all XOR outputs. A multilayer neural network with nonlinear activation functions can solve XOR.

**XOR Truth Table:**

| Input A | Input B | Output |
| :---: | :---: | :---: |
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

### Important Viva Answers

- **What is a weight?** A parameter that controls the importance of an input.
- **What is bias?** An additional parameter that shifts the neuron's activation.
- **What is an activation function?** A function that transforms a neuron's weighted sum into its output.
- **Why ReLU?** It introduces non-linearity and is computationally efficient.
- **What is backpropagation?** An algorithm that calculates gradients of the loss with respect to network parameters.
- **What is gradient descent?** An optimisation algorithm that updates parameters to minimise loss.

---

## 13. Important Numerical and Formula Revision

These are the formulas you should be able to recognise and explain in your viva.

| Topic | Formula |
| :--- | :--- |
| **Linear Regression** | $y = mx + c$ |
| **MSE** | $\frac{1}{n}\sum(y - \hat{y})^2$ |
| **Sigmoid** | $\frac{1}{1 + e^{-x}}$ |
| **ReLU** | $\max(0, x)$ |
| **Entropy** | $-\sum p_i \log_2 p_i$ |
| **Information Gain** | $\text{Parent entropy} - \text{Weighted child entropy}$ |
| **Gini** | $1 - \sum p_i^2$ |
| **Euclidean Distance** | $\sqrt{\sum(x_i - y_i)^2}$ |
| **Bayes' Theorem** | $\frac{P(B \mid A)P(A)}{P(B)}$ |
| **Accuracy** | $\frac{TP + TN}{Total}$ |
| **Precision** | $\frac{TP}{TP + FP}$ |
| **Recall** | $\frac{TP}{TP + FN}$ |
| **F1-score** | $\frac{2PR}{P + R}$ |
| **FPR** | $\frac{FP}{FP + TN}$ |
| **Specificity** | $\frac{TN}{TN + FP}$ |

> **Important correction for Naive Bayes:** For multinomial Naive Bayes, the Laplace-smoothed word probability is:
>
> $$P(w|c) = \frac{Count(w, c) + 1}{N_c + V}$$
>
> Here, $N_c$ is the total number of word occurrences in class $c$, and $V$ is vocabulary size. It is not simply the number of documents in that class.

### Understanding how evaluation formulas are formed

Use this one example throughout:

| Given Confusion Matrix | Predicted Positive | Predicted Negative |
| :--- | :---: | :---: |
| **Actual Positive** | TP = 8 | FN = 2 |
| **Actual Negative** | FP = 2 | TN = 8 |

- **Accuracy:** Correct answers / Everyone = $16/20 = 80\%$.
- **Precision:** Correct positive predictions / All positive predictions = $8/10 = 80\%$.
- **Recall:** Correctly found positive cases / All actual positive cases = $8/10 = 80\%$.
- **F1:** Harmonic mean of precision and recall = $80\%$.
- **FPR:** False alarms / All actual negative cases = $2/10 = 20\%$.

**The trick is to identify which group the question is asking about:**

- Everyone → **Accuracy**
- Predicted positive → **Precision**
- Actual positive → **Recall**
- Actual negative → **FPR** or **Specificity**

---

## 14. Most Important Difference Questions

These are common professor follow-ups. Prepare these especially well.

| Question | Main Difference |
| :--- | :--- |
| **Supervised vs Unsupervised** | Labelled vs unlabelled data |
| **Classification vs Regression** | Categories vs numerical values |
| **Linear vs Logistic Regression** | Continuous output vs class probability |
| **Overfitting vs Underfitting** | Memorisation vs failure to learn |
| **Bias vs Variance** | Oversimplification vs sensitivity to data |
| **Entropy vs Gini** | Logarithms vs squared probabilities |
| **Decision Tree vs KNN** | Rule-based vs distance-based |
| **KNN vs Naive Bayes** | Distance-based vs probability-based |
| **K-Means vs Hierarchical** | Centroid-based vs hierarchy-based |
| **PCA vs K-Means** | Dimensionality reduction vs clustering |
| **Linear vs RBF Kernel** | Linear vs nonlinear decision boundary |
| **Sigmoid vs ReLU** | Output between 0–1 vs non-negative output |
| **Forward vs Backpropagation** | Prediction vs gradient calculation |

---

## 15. Last-Minute Rapid-Fire Viva Questions

Try to answer these without looking at the notes.

1. What is machine learning?
2. What are the three types of machine learning?
3. What is overfitting?
4. What is the difference between bias and variance?
5. Why do we use gradient descent?
6. What is the purpose of a learning rate?
7. Why is logistic regression used for classification?
8. What is a confusion matrix?
9. What are TP, TN, FP and FN?
10. What is the difference between precision and recall?
11. What is FPR?
12. Why can accuracy be misleading?
13. What is entropy?
14. What is information gain?
15. What is pruning?
16. Why is KNN called a lazy learner?
17. Why is feature scaling important in KNN?
18. What is the independence assumption in Naive Bayes?
19. What problem does Laplace smoothing solve?
20. What is a hyperplane?
21. What are support vectors?
22. What happens when C is small in SVM?
23. What is the kernel trick?
24. What is a centroid?
25. What is the elbow method?
26. What is single linkage?
27. What is a dendrogram?
28. Why is PCA used?
29. Why do we standardize data before PCA?
30. What is the curse of dimensionality?
31. What is an artificial neuron?
32. What is the purpose of weights and bias?
33. Why do we need activation functions?
34. What is backpropagation?
35. Why can't a single perceptron solve XOR?

---

## 16. What to Prioritise Before the Viva

Based on the topics covered, prepare in this order:

### Priority 1 – Must Know *(Highest)*

- Confusion matrix, accuracy, precision, recall, F1 and FPR
- Decision Tree: Entropy, Information Gain, Gini
- KNN: K selection, distance and scaling
- Naive Bayes: Bayes' theorem and Laplace smoothing
- SVM: Hyperplane, margin, support vectors and C

### Priority 2 – Very Important *(High)*

- K-Means and hierarchical clustering
- PCA and curse of dimensionality
- Linear and logistic regression
- Overfitting, underfitting, bias and variance

### Priority 3 – Complete Your Preparation *(Important)*

- Neural network, neuron, weights and bias
- Sigmoid and ReLU
- Forward propagation and backpropagation
- Perceptron and XOR problem
- Training and testing data

> **Advice:** Don't spend your remaining preparation time just reading definitions. For each algorithm, be ready to answer four things:
> 1. What is it?
> 2. How does it work?
> 3. What is one real-world example?
> 4. What are its advantages and limitations?
>
> If you can explain those four things in your own words, you'll be in a much stronger position during the viva. And don't skip the small numerical calculations for entropy, Gini, Euclidean distance and confusion matrix metrics. These are straightforward once you understand the logic.
