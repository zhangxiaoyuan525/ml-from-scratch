# Machine Learning from Scratch

Four classic classifiers implemented with **NumPy only** — no scikit-learn models — to understand what happens inside `.fit()` and `.predict()`. scikit-learn is used only to load datasets and split train/test.

| Model | Folder | Key ideas implemented | Test accuracy |
|---|---|---|---|
| Decision tree | [`DecisionTreeModel`](DecisionTreeModel) | Recursive splitting, entropy and information gain, stopping rules | 0.93 |
| Random forest | [`RandomForest`](RandomForest) | Bootstrap sampling, ensemble of the decision trees above, majority vote | 0.94 |
| Logistic regression | [`LogisticRegression`](LogisticRegression) | Sigmoid, batch gradient descent on log-loss | 0.92 |
| Support vector machine | [`SupportVectorMachine`](SupportVectorMachine) | Linear soft-margin SVM, hinge loss with L2 penalty, sub-gradient updates, margin plot | 1.00 |

Tree, forest and logistic regression are evaluated on the **Wisconsin breast cancer** dataset (569 samples, 30 features, 80/20 split). The SVM is evaluated on a 2-D synthetic `make_blobs` dataset so the decision boundary and margins can be plotted.

## Run it

```bash
pip install -r requirements.txt
cd RandomForest
python train.py
```

Each folder has a model file and a `train.py` that trains it and prints test accuracy. Random seeds are fixed, so results are reproducible.

## Notes

- The logistic regression runs on unscaled features. Standardizing them first would speed up convergence and likely improve accuracy.
- The random forest reuses the decision tree class, so improvements to the tree carry over to the forest.
