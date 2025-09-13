import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Set a style for the plots for better aesthetics
sns.set_style("whitegrid")

# ======================================================================
# Task 1: Load and Explore the Dataset
# ======================================================================
print("--- Task 1: Loading and Exploring the Dataset ---")
try:
    # Load the Iris dataset from scikit-learn
    iris_data = load_iris()
    
    # Create a pandas DataFrame from the dataset
    df = pd.DataFrame(data=iris_data.data, columns=iris_data.feature_names)
    
    # Add the target species names to the DataFrame for easier analysis
    df['species'] = iris_data.target
    df['species'] = df['species'].map({
        0: iris_data.target_names[0],
        1: iris_data.target_names[1],
        2: iris_data.target_names[2]
    })
    
    print("Dataset loaded successfully.")

    # Display the first 5 rows to inspect the data
    print("\nFirst 5 rows of the dataset:")
    print(df.head())

    # Explore the structure of the dataset
    print("\nDataset Information (Data types and missing values):")
    df.info()

    # The Iris dataset is famously clean with no missing values.
    # If there were missing values, you could handle them like this:
    # df.dropna(inplace=True)  # To drop rows with any missing data
    # df.fillna(df.mean(), inplace=True) # To fill with the mean of the column

except FileNotFoundError:
    print("Error: The file was not found. Please check the file path.")
except Exception as e:
    print(f"An error occurred: {e}")

# ======================================================================
# Task 2: Basic Data Analysis
# ======================================================================
print("\n--- Task 2: Basic Data Analysis ---")

# Compute basic statistics of the numerical columns
print("\nDescriptive statistics of the dataset:")
print(df.describe())

# Findings from describe():
# - Sepal Length and Sepal Width have a similar range.
# - Petal Length and Petal Width have a much smaller range, with Petal Length having a wider spread.

# Perform groupings on a categorical column (species)
print("\nMean of numerical values grouped by species:")
species_means = df.groupby('species').mean()
print(species_means)

# Findings from groupby():
# - Setosa has the smallest sepal and petal dimensions.
# - Virginica has the largest sepal and petal dimensions.
# - There's a clear difference in the petal dimensions between the species,
#   which is a key indicator for classification.

# ======================================================================
# Task 3: Data Visualization
# ======================================================================
print("\n--- Task 3: Data Visualization ---")

# Create a figure to hold all plots
plt.figure(figsize=(15, 12))

# 1. Histogram of a numerical column (e.g., Petal Length)
plt.subplot(2, 2, 1)
plt.hist(df['petal length (cm)'], bins=15, color='skyblue', edgecolor='black')
plt.title('Distribution of Petal Length')
plt.xlabel('Petal Length (cm)')
plt.ylabel('Frequency')
print("Plot 1: Histogram of Petal Length created.")

# 2. Bar chart showing comparison across categories (e.g., average Sepal Length per species)
plt.subplot(2, 2, 2)
sns.barplot(x='species', y='sepal length (cm)', data=df, ci=None)
plt.title('Average Sepal Length by Species')
plt.xlabel('Species')
plt.ylabel('Average Sepal Length (cm)')
print("Plot 2: Bar chart of average Sepal Length per species created.")

# 3. Scatter plot to visualize relationship between two numerical columns
plt.subplot(2, 2, 3)
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df)
plt.title('Sepal Length vs. Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
print("Plot 3: Scatter plot of Sepal Length vs. Petal Length created.")

# 4. Line chart showing trends (we will use a cumulative sum as a pseudo-trend)
plt.subplot(2, 2, 4)
df['sepal length (cm)'].cumsum().plot(legend=True)
plt.title('Cumulative Sum of Sepal Lengths (as a Pseudo-Trend)')
plt.xlabel('Data Point Index')
plt.ylabel('Cumulative Sepal Length (cm)')
print("Plot 4: Line chart of cumulative Sepal Length created.")

# Adjust layout to prevent plot titles from overlapping
plt.tight_layout()

# Display all the plots
plt.show()

# ======================================================================
# Findings and Observations
# ======================================================================
print("\n--- Findings and Observations ---")
print("1. From the scatter plot, it is evident that the species are well-separated based on Petal Length and Sepal Length, a key factor for machine learning classification.")
print("2. The bar chart confirms that 'virginica' has the largest sepal length on average, while 'setosa' has the smallest.")
print("3. The histogram of Petal Length shows a bimodal distribution, with one group of smaller petals (likely 'setosa') and another group of larger petals ('versicolor' and 'virginica').")
print("4. The data is highly structured, and the strong correlations between features within species make it an excellent dataset for demonstrating basic data analysis and visualization techniques.")