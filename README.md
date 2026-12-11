## Applied AI Solutions for Business and Technology<br>
**Student Name:** Akhil Sai Kathula<br>
**University:** Southwest Baptist University<br>
**Course:** 2026 Fall Term Applied AI: Sol Bus & Tech (CIS-5523)<br>

## Reflection

Across the seven projects in this course, I moved from the basic structure of a machine learning workflow to building classical models, a neural network, and a text classifier. Each assignment added a new piece of the machine learning lifecycle, and together they showed me how the pieces connect.

**The machine learning lifecycle.** The end-to-end California housing project showed me the full lifecycle for the first time: getting the data, exploring it, preparing it, choosing and training models, fine-tuning them, and evaluating the final system on a held-out test set. Later projects repeated this cycle on different problems: handwritten digits in Classification, Dimensionality Reduction and Neural Networks, chemical measurements of wine in Support Vector Machines, a synthetic moons dataset in Decision Trees, and SMS messages in Natural Language Processing. Seeing the same cycle on such different data made it clear that the steps stay the same while the details change.

**Data preprocessing, cleaning, and feature engineering.** In the housing project I handled missing values with median imputation, encoded categorical attributes with one-hot encoding, scaled numerical features, and combined these steps into reusable pipelines with `ColumnTransformer`. I also built custom transformers, including a cluster-similarity feature based on KMeans, and experimented with combining attributes into new ones. In the SVM project, I saw why scaling matters: `LinearSVC` failed to converge on the unscaled Wine data, even with one million iterations, and worked once `StandardScaler` was added. In the NLP project, preprocessing meant lowercasing text, removing punctuation and stopwords, and converting messages into numeric features with a Bag-of-Words `CountVectorizer`. For the neural network on MNIST, I scaled pixel values to the 0–1 range and set aside a validation set.

**Algorithms explored.** I worked with Linear Regression, Decision Tree and Random Forest regressors, and Support Vector Regression (housing); SGD and Random Forest classifiers (MNIST classification); linear and kernelized SVMs (Wine); Decision Trees and a hand-built forest of 1,000 trees combined by majority vote (moons); PCA, t-SNE, LLE, MDS and LDA (dimensionality reduction); and feed-forward neural networks built with Keras (MNIST and SMS spam).

**Training, testing, and evaluation.** I learned to use train/test splits, stratified sampling, and cross-validation, and that the right metric depends on the problem. In the Classification project, a "5 vs. not-5" detector scored around 90% accuracy, but a baseline that never predicts "5" scores almost the same because the classes are imbalanced. This led me to the confusion matrix, precision, recall, F1-score, the precision/recall trade-off, and ROC/AUC. I then repeated the analysis on my own for the digit "3". In the NLP project, I evaluated the spam classifier with accuracy, a classification report, a confusion matrix, and a side-by-side look at predictions on individual messages.

**Model optimization.** I used `GridSearchCV` and `RandomizedSearchCV` to tune hyperparameters: `max_leaf_nodes`, `max_depth` and `min_samples_split` for Decision Trees, `C` and `gamma` for the SVM, and kernel settings for the SVR in the housing exercises. In the neural network project, I used an exponentially growing learning rate to find a good learning rate, then trained with early stopping, model checkpoints, and TensorBoard learning curves. The Dimensionality Reduction project showed me that optimization is not always an improvement: PCA made the Random Forest on MNIST slower and less accurate, while the same technique sped up `SGDClassifier` by roughly five times. The SVM project also showed me that heavy tuning can slightly overfit the cross-validation folds, so the test score can come out lower than the cross-validation score.

**Python libraries, tools, and frameworks used.**

- pandas and NumPy for data handling and numerical work
- Matplotlib and Seaborn for visualizing data, learning curves, decision boundaries, and confusion matrices
- scikit-learn for pipelines, preprocessing, model training, cross-validation, hyperparameter search, and metrics
- SciPy for probability distributions in randomized search and for majority voting
- TensorFlow/Keras and TensorBoard for building, training, and monitoring neural networks
- NLTK, Hugging Face `datasets`, and `CountVectorizer` for the text classification project
- Graphviz and ipywidgets for the process flowchart and the interactive SMS classifier

**Skills developed and real-world relevance.** Doing the work by hand taught me to build clean pipelines, choose metrics that suit the data, tune and compare models fairly, and explain results in plain language. The assignments also asked me to connect the techniques to practical uses. I wrote about SVMs for spam detection and customer sentiment analysis, Decision Trees for insurance risk and e-commerce purchase prediction, and neural networks for forecasting sales and flagging suspicious transactions. These projects are academic exercises, not professional work, but they have given me a practical base for working on real business problems that involve prediction, classification, and text.

## AI Statement

I used Generative AI as a supporting tool in several of my assignments, with the goal of learning the material better. I used it to clarify assignment instructions, to understand new concepts such as precision and recall, PCA versus t-SNE, and how text is converted into numerical features, and to understand Python, scikit-learn and Keras code that was unfamiliar to me. In some assignments it also helped me generate code blocks for specific tasks and visualize the layers of my neural network, and when my code produced errors, it helped me understand the cause and find a fix.

I ran all of the code myself, and the results and charts in my notebooks come from that code and not from AI. I reviewed the explanations I received, used them to improve my own understanding, and wrote my reflections in my own words. I treated AI as a learning and debugging aid, and not as a replacement for my own understanding.

## Projects Completed in This Course

1. **Project 1 – Chapter 1: Machine Learning Review**<br>
   An end-to-end regression project on the California housing dataset, covering data exploration and visualization, a stratified train/test split, imputation, one-hot encoding, scaling, custom transformers, and full preprocessing pipelines. I compared Linear Regression, Decision Tree, and Random Forest models with cross-validation, tuned them with grid and randomized search, and evaluated the final system on the test set. The exercises added an SVR with hyperparameter search, feature selection with `SelectFromModel`, a custom KNN-based transformer, and a from-scratch `StandardScaler` clone.<br>
2. **Project 2 – Chapter 3: Classification**<br>
   A binary classifier on the MNIST digits that detects whether an image is a "5", built with `SGDClassifier` and compared against a `DummyClassifier` baseline and a `RandomForestClassifier`. I evaluated it with cross-validation, confusion matrices, precision, recall, F1-score, precision/recall threshold trade-offs, and ROC/AUC. I learned why accuracy alone can mislead on imbalanced data, and I repeated the full evaluation for the digit "3" as an extension.<br>
3. **Project 3 – Chapter 5: Support Vector Machines**<br>
   A multiclass classifier for the scikit-learn Wine dataset (178 samples, 13 chemical features, 3 cultivators), starting with `LinearSVC`. I saw convergence fail without scaling and then fixed it with `StandardScaler` in a pipeline, which lifted cross-validated accuracy from about 91% to about 97.7%. I then tried a kernelized `SVC` tuned with `RandomizedSearchCV` over `C` and `gamma`, evaluated it on the test set, and plotted actual versus predicted classes.<br>
4. **Project 4 – Chapter 6: Decision Trees**<br>
   A Decision Tree classifier for the synthetic moons dataset (10,000 samples with noise), tuned with `GridSearchCV` over `max_leaf_nodes`, `max_depth` and `min_samples_split`, and visualized with `plot_tree`. I then built a "forest" by training 1,000 trees on random 100-instance subsets and combining their predictions by majority vote, and plotted the resulting decision boundary. I also answered written questions on Gini impurity, overfitting, and business uses of Decision Trees.<br>
5. **Project 5 – Chapter 8: Dimensionality Reduction**<br>
   Experiments on MNIST comparing `RandomForestClassifier` and `SGDClassifier` before and after PCA with 95% explained variance. PCA slowed down and hurt the Random Forest but sped up the SGD classifier by roughly five times with a slight accuracy gain. I also visualized 5,000 images in two dimensions with t-SNE and compared it with PCA, LLE, MDS, and LDA, and found that t-SNE gave the clearest separation.<br>
6. **Project 6 – Chapter 10: Artificial Neural Networks**<br>
   A deep multilayer perceptron for MNIST, built in TensorFlow/Keras with a `Flatten` layer, two hidden `Dense` layers (300 and 100 units), and a 10-unit softmax output. I used an exponentially growing learning-rate callback to choose a learning rate, then trained with `EarlyStopping`, `ModelCheckpoint` and TensorBoard logging, reaching over 98% test accuracy according to the notebook. I also wrote explanations of the perceptron, the drawbacks of neural networks, and their business and technology applications.<br>
7. **Project 7 – Chapter 16: Natural Language Processing**<br>
   An SMS spam classifier trained on the `ucirvine/sms_spam` dataset. I preprocessed the messages (lowercasing, punctuation and stopword removal), converted them to Bag-of-Words features with `CountVectorizer`, and trained a small Keras neural network on them. I evaluated it with a classification report and confusion matrix, then added a Graphviz process flowchart and an interactive ipywidgets box for classifying custom messages.<br>

## Link to Project Notebooks

Link to the Project Notebooks:<br>
All completed project notebooks are organized in my Google Drive portfolio folder.

[View All Project Notebooks on Google Drive](https://drive.google.com/drive/folders/19fwiiW4wTStAWpADjli_pPj0N306W25C?usp=sharing)

---

## Conclusion

Completing these seven projects gave me a practical understanding of how a machine learning solution is built, from preparing the data to evaluating the final model. Working through the same lifecycle on very different data, such as housing prices, handwritten digits, wine measurements and SMS messages, showed me that the steps stay the same while the details change.

The biggest lessons for me were that preprocessing and feature scaling can decide whether a model works at all, that the right evaluation metric depends on the problem, and that a technique like PCA or heavy tuning does not always improve results. I also learned to explain what my results mean in plain language and to connect them to business uses such as spam detection, fraud detection and sales forecasting.

These projects are academic exercises, but they have given me a solid base for working on real prediction, classification and text problems. I look forward to building on these skills in future projects.

**Thank you for visiting my Applied AI Learning Portfolio!**
