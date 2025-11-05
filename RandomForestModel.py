import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor  # for regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset from excel into a Pandas dataframe
df = pd.read_excel("tablet examination.xlsx", header=1)

# Define input and output variables
X = df[['Press Force (kg)', 'Motor Speed (tablets/min)', 'Particle Size (Î¼m)']]
y = df[['Tablet Hardness (N)', 'Tablet Height (mm)', 'Tablet Friability (%)']]

# Split data into 80% train/ 20% test 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=25, max_depth=10, random_state=42) 
model.fit(X_train, y_train)

# Get predicted outputs (y_pred) based on the test input data (X_test)
y_pred = model.predict(X_test)


# print metrics to console window:
    
output_labels = ['Tablet Hardness', 'Tablet Height', 'Tablet Friability']
np.set_printoptions(suppress=True) # Supress scientific notation
# MSE:
# Gets MSE for each output [hardness, height, friability]
MSE_per_output = mean_squared_error(y_test, y_pred, multioutput='raw_values')
for i in range(3):
    print(f"{output_labels[i]} MSE: {MSE_per_output[i]:.6f}") 
print() # create empty line

# RMSE (root MSE), takes the square root of the mean SQUARED error to get an error that is
# in the same units as the target (easier to interpret):
RMSE_per_output = np.sqrt(MSE_per_output)
for i in range(3):
    print(f"{output_labels[i]} RMSE: {RMSE_per_output[i]:.6f}") 

# Overall R^2 score across all outputs:
R2_score = r2_score(y_test, y_pred)
print(f"\nOverall R2 score: {R2_score:.6f}\n")

# R2 score for each output
R2_per_output = r2_score(y_test, y_pred, multioutput='raw_values')
for i in range(3):
    print(f"{output_labels[i]} R2 score: {R2_per_output[i]:.6f}") 


# Plotting:
# I have no idea how to plot anything meaningful when there are multiple inputs and outputs
# We could plot the relationship between 1 input and 1 output in a 2D plot,
# but it doesn't show interactions with the other inputs
# it can also lead to misinterpretation like correlation as causation

# Example plot with 1 input and 1 output:

# Scatter plot of datapoints (X_test, y_test)
plt.scatter(X_test['Press Force (kg)'], y_test['Tablet Hardness (N)'], label='True')

# Sort X_test and y_pred in ascending order for a smooth prediction line
X_sorted = np.sort(X_test['Press Force (kg)'])
y_pred_sorted = y_pred[np.argsort(X_test['Press Force (kg)'].values), 0]  # 0 = Tablet Hardness

# Prediction line
plt.plot(X_sorted, y_pred_sorted, color='red', label='Predicted')

plt.xlabel('Press Force (kg)')
plt.ylabel('Tablet Hardness (N)')
plt.legend()
plt.show()