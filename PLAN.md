# Experiment plan
1. Load sklearn Wine (13 chemical measurements and three cultivar labels). Reserve a stratified 20% test set with seed 42. Save the first split counts and depth-1 baseline on the first training fold.
2. Use the same five shuffled stratified folds (seed 42) on the remaining rows. Compare depth 1, 3, 5 and unlimited, then vary minimum leaf size from 1 to 3 and 5. Record train and validation accuracy, macro F1 and their gaps.
3. Maximize mean validation macro F1 to give each class equal weight. Break ties by shallower limit then smaller leaf minimum. Fit on all development rows and predict test rows once. Export rules, predictions, confusion matrix and class metrics.
4. Calculate regression errors separately for [3, -1, 2, 7] versus [2, -1, 4, 6]. Check manual metrics, split integrity and boundary cases. Save observed results and a test report.

Requires Python, scikit-learn for data, training and scoring, and pandas for labeled tables and CSV output. No separate download of data is required.
