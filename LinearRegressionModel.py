import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Multiple Linear Regression (MLR) might work well if there is a linear relationship between
# all the inputs and outputs.
# If one of the inputs or outputs have a strong non-linear relationship with the rest, the 
# overall performance of the model will be poor
# To test if the model performs well or not, we use R^2 score to see how well the model
# fits to the data

# Read data from Excel-sheet into a dataframe
df = pd.read_excel("tablet examination.xlsx", header=1)

# Define input and output variables
X = df[['Press Force (kg)', 'Motor Speed (tablets/min)', 'Particle Size (μm)']]
y = df[['Tablet Hardness (N)', 'Tablet Height (mm)', 'Tablet Friability (%)']]

# Split data into 80% train/ 20% test 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit model using LinearRegression() from sklearn
model = LinearRegression()
model.fit(X_train, y_train)

# Get predicted outputs based on the test input data
y_pred = model.predict(X_test)


# A matrix of coefficients that tells us how much impact each input has on each output.
# since we have 3 inputs, 3 outputs, we get a 3x3 matrix
print("Coefficients:\n", model.coef_, "\n")

# Intercept: This is the predicted value of each target when all input features are zero.
# For example, for Tablet Hardness, it is the baseline value if Press Force, Motor Speed, 
# and Particle Size were all zero. It serves as the starting point of the linear equation.
print("Intercept:\n", model.intercept_, "\n")


# Print the Linear-Regression model
# MLR gives a linear equation for all outputs on the form:
# y = B0 + B1*X1 + B2*X2 + B3*X3... + Bn*Xn (n = number of features/inputs)
input_variables = ['Press Force (kg)', 'Motor Speed (tablets/min)', 'Particle Size (μm)']
output_variables = ['Tablet Hardness (N)', 'Tablet Height (mm)', 'Tablet Friability (%)']
print ("Predicted regression model")
print(f"--- X1 = {input_variables[0]}, X2 = {input_variables[1]}, X3 = {input_variables[2]} ---")
for i in range(0,3):
    output_variable = output_variables[i]
    print(f"{output_variable} = {model.intercept_[i]:.3f} + "
          f"{model.coef_[i, 0]:.3f}*X1 + {model.coef_[i, 1]:.3f}*X2 + {model.coef_[i, 2]:.3f}*X3")


# R^2 score: tells us how well the regression model fits the data
# it uses the predicted output (y_pred) and the actual test data (y_test) 
# collected from real world experiments
# in general: R^2 = 1: perfect fit, R^2 around 0.9 means the model captures most patterns

r2_hardness = r2_score(y_test['Tablet Hardness (N)'], y_pred[:,0])
r2_height = r2_score(y_test['Tablet Height (mm)'], y_pred[:,1])
r2_friability = r2_score(y_test['Tablet Friability (%)'], y_pred[:,2])
print(f"\nR² for hardness: {r2_hardness:.3f}")
print(f"R² for height: {r2_height:.3f}")
print(f"R² for friability:{r2_friability:.3f}")