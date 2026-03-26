from data import generate_data, save_data
from model import train_qsvm, predict_qsvm
from visualize import plot_results
from utils import normalize_data, split_data, evaluate_model, print_kernel_matrix

# Step 1: Generate dataset
X, y = generate_data()

# Step 2: Normalize data
X = normalize_data(X)

# Step 3: Save dataset
save_data(X, y)

# Step 4: Split dataset
X_train, X_test, y_train, y_test = split_data(X, y)

# Step 5: Train QSVM
model, K = train_qsvm(X_train, y_train)

# Step 6: Debug kernel
print_kernel_matrix(K)

# Step 7: Predict
preds = predict_qsvm(model, X_train, X_test)

# Step 8: Evaluate
evaluate_model(y_test, preds)

# Step 9: Visualize (optional: use test data)
plot_results(X_test, y_test, preds)

print("Training completed successfully!")