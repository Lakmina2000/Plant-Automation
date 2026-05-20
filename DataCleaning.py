import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import zscore
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


class Cleaner:

    def __init__(self, file_path, file_path_output, file_name):
        self.file_path = file_path
        self.lables = [file_name, f"{file_name}_With_Outliers", f"{file_name}_Without_Outliers"]
        self.file_path_output = file_path_output


    def DateFrameCreator(self, file_path):
        return pd.read_csv(file_path)
    

    def CleanedDataSetSave(self, df, file_path_output):
        df.to_csv(file_path_output, index=False)
        print("File Save to the requird location")

    
    def SortInOrder(self, df):
        # Convert Date and Time columns into a single DateTime column
        df['Datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format="%m/%d/%Y %I:%M:%S %p", errors='coerce')

        # Drop rows with invalid DateTime values
        df = df.dropna(subset=['Datetime'])
        df = df.sort_values(by='Datetime')

        # Remove duplicate rows
        df = df.drop_duplicates()

        # Set Datetime as index
        df.set_index('Datetime', inplace=True)

        # Extract Y-values (assuming last column)
        y_column = df.columns[-1]  # Last column (Change if necessary)
        df[y_column] = pd.to_numeric(df[y_column], errors='coerce')

        return df, y_column


    # remove otliers from IQR method 
    def remove_outliers_Z_Score(self, df, y_column, labels, threshold=3):
        """
        Removes outliers from a DataFrame based on Z-Score method.

        Parameters:
        df (pd.DataFrame): Input DataFrame.
        y_column (str): Column name to apply outlier detection.
        labels (list): List containing y-axis label and title.
        threshold (float): Z-score threshold to detect outliers (default=3).

        Returns:
        tuple: (outliers DataFrame, cleaned DataFrame)
        """
        # Plot original data
        plt.figure(figsize=(12, 6))
        plt.scatter(df.index, df[y_column], color='blue', label="Original Data")
        plt.xlabel("Dates")
        plt.ylabel(labels[0])
        plt.title(labels[1])
        plt.legend()
        plt.grid(True)
        plt.show()

        # Compute Z-score
        z_scores = np.abs(zscore(df[y_column].dropna()))

        # Identify outliers and clean data
        outliers_df = df.loc[z_scores > threshold].copy()
        cleaned_df = df.loc[z_scores <= threshold].copy()

        # Plot cleaned data
        plt.figure(figsize=(12, 6))
        plt.scatter(cleaned_df.index, cleaned_df[y_column], color='green', label="Cleaned Data")
        plt.xlabel("Dates")
        plt.ylabel(labels[0])
        plt.title(labels[2])
        plt.legend()
        plt.grid(True)
        plt.show()

        return outliers_df, cleaned_df
    

    # remove otliers from IQR method 
    def remove_outliers_IQR(self, df, y_column, labels):
        """
        Removes outliers from a DataFrame based on the IQR method.

        Parameters:
        df (pd.DataFrame): Input DataFrame.
        y_column (str): Column name to apply outlier detection.
        labels (list): List containing y-axis label and title.

        Returns:
        tuple: (outliers DataFrame, cleaned DataFrame)
        """
        # Plot original data
        plt.figure(figsize=(12, 6))
        plt.scatter(df.index, df[y_column], color='blue', label="Original Data")
        plt.xlabel("Dates")
        plt.ylabel(labels[0])
        plt.title(labels[1])
        plt.legend()
        plt.grid(True)
        plt.show()

        # Compute IQR
        Q1 = df[y_column].quantile(0.25)
        Q3 = df[y_column].quantile(0.75)
        IQR = Q3 - Q1

        # Define bounds
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # Identify outliers
        outliers_IQR = df[(df[y_column] < lower_bound) | (df[y_column] > upper_bound)].copy()
        
        if outliers_IQR.empty:
            print("No outliers detected based on IQR.")
            return pd.DataFrame(), df  # Return empty DataFrame if no outliers are found

        # Compute Median Absolute Deviation (MAD)
        median = outliers_IQR[y_column].median()
        MAD = (outliers_IQR[y_column] - median).abs().median()

        if MAD == 0:
            print("MAD is zero, Modified Z-score cannot be calculated.")
            cleaned_df = df.drop(outliers_IQR.index)
            print(f"Number of final outliers Identified from IQR: {len(outliers_IQR)}")
            print(f"Number of final outliers removed: {len(outliers_IQR)}")
            print(f"Number of remaining data points: {len(cleaned_df)}")
            
            # Plot cleaned data
            plt.figure(figsize=(12, 6))
            plt.scatter(cleaned_df.index, cleaned_df[y_column], color='green', label="Cleaned Data")
            plt.xlabel("Dates")
            plt.ylabel(labels[0])
            plt.title(labels[2])
            plt.legend()
            plt.grid(True)
            plt.show()

            return outliers_IQR, cleaned_df

        # Calculate Modified Z-Score
        outliers_IQR['Modified_Z'] = 0.6745 * (outliers_IQR[y_column] - median) / MAD

        # Filter final outliers based on Modified Z-Score threshold
        final_outliers = outliers_IQR[abs(outliers_IQR['Modified_Z']) >= 2.5]

        # Remove final outliers from the original dataset
        cleaned_df = df.drop(final_outliers.index)

        print(f"Number of initial outliers identified from IQR: {len(outliers_IQR)}")
        print(f"Number of final outliers removed: {len(final_outliers)}")
        print(f"Number of remaining data points: {len(cleaned_df)}")

        # Plot cleaned data
        plt.figure(figsize=(12, 6))
        plt.scatter(cleaned_df.index, cleaned_df[y_column], color='green', label="Cleaned Data")
        plt.xlabel("Dates")
        plt.ylabel(labels[0])
        plt.title(labels[1])
        plt.legend()
        plt.grid(True)
        plt.show()

        return final_outliers, cleaned_df


    # Normaization of the data set according to the modeled based data cleaning method 
    def standardizing(self, df, y_column):
        """
        Removes duplicates and standardizes the given column in the DataFrame using Z-score normalization.

        Parameters:
        - df: DataFrame containing the data
        - y_column: The name of the column to standardize

        Returns:
        - df_standardized: DataFrame with duplicates removed and the standardized column
        - standardized_column: The standardized column as a Pandas Series
        """
        df_standardized = df.drop_duplicates().copy()  # Remove duplicates and copy to avoid modifying the original DataFrame

        # Compute mean and standard deviation
        mean = df_standardized[y_column].mean()
        std = df_standardized[y_column].std()

        # Apply Z-score normalization
        df_standardized[y_column] = (df_standardized[y_column] - mean) / std

        return df_standardized, df_standardized[y_column], (std, mean)
    

    # Function to remove outliers using model mask method
    def remove_outliers_model_mask(self, df, labels, y_column, Plus_Threshold, Minus_Threshold, std_mean, degree_1=3, degree_2=4 ):
        # Check if y_column is a pandas series or a DataFrame column
        if isinstance(y_column, str):  # If y_column is a string representing the column name
            y = df[y_column].values  # Accessing the actual data in the column
        else:
            y = y_column  # If it's already a numpy array or similar

        # Ensure that y has the same number of elements as the number of rows in the DataFrame
        if len(y) != len(df):
            raise ValueError(f"y_column length ({len(y)}) does not match DataFrame length ({len(df)})")

        # Handle datetime index conversion if needed
        if isinstance(df.index, pd.DatetimeIndex):
            X = (df.index - df.index.min()).total_seconds().values.reshape(-1, 1)
        else:
            X = np.arange(len(df)).reshape(-1, 1)  # Fallback for non-datetime index
        
        # Fit Polynomial Regression Model
        degree = degree_1
        poly = PolynomialFeatures(degree=degree)
        X_poly = poly.fit_transform(X)

        model = LinearRegression()
        model.fit(X_poly, y)

        y_pred = model.predict(X_poly)

        # Plot original data and trend line
        plt.figure(figsize=(12, 6))
        plt.scatter(df.index, y, color='blue', label="Original Data")
        plt.plot(df.index, y_pred, color='red', linestyle='--', label=f"Polynomial Fit (Degree {degree})")
        
        plt.xlabel("Dates")
        plt.ylabel(labels[0])
        plt.title(labels[1])
        plt.legend()
        plt.grid(True)
        plt.show()

        # Compute R² Score
        r2 = r2_score(y, y_pred)
        print(f"R² Score: {r2:.4f}")

        # **Outlier Removal**
        upper_bound = y_pred + Plus_Threshold
        lower_bound = y_pred - Minus_Threshold

        # Keep only the values within the defined range
        mask = (y >= lower_bound) & (y <= upper_bound)
        out_side_mask = ~mask  # Inverse of the mask
        
        df_cleaned = df[mask]
        y_column_cleaned = y_column[mask]
        X_masked = X[mask]
        df_outliers = df[out_side_mask]

        print(f"Number of final outliers Identified from model mask method: {len(df) - len(df_cleaned)}")
        print(f"Number of remaining data points: {len(df_cleaned)}")

        # Fit Polynomial Regression Model
        degree = degree_2
        poly = PolynomialFeatures(degree=degree)
        X_poly = poly.fit_transform(X_masked)

        model = LinearRegression()
        model.fit(X_poly, y_column_cleaned)

        y_pred = model.predict(X_poly)

        # **Outlier Removal**
        upper_bound = y_pred + Plus_Threshold
        lower_bound = y_pred - Minus_Threshold

        # Keep only the values within the defined range
        mask = (y_column_cleaned >= lower_bound) & (y_column_cleaned <= upper_bound)
        out_side_mask = ~mask  # Inverse of the mask
        
        df_cleaned_modeled = df_cleaned[mask]
        y_column_cleaned = y_column_cleaned[mask]
        y_column_cleaned = (y_column_cleaned * std_mean[0]) + std_mean[1]

        y_pred = (y_pred * std_mean[0]) + std_mean[1]

        X_masked = X_masked[mask]
        df_outliers = df_cleaned[out_side_mask]

        print("Standard Deviation:", std_mean[0])
        print("Mean:", std_mean[1])

        last_col = df_cleaned_modeled.columns[-1]  # Select last column dynamically
        df_cleaned_modeled[last_col] = (df_cleaned_modeled[last_col] * std_mean[0]) + std_mean[1]

        print(f"Number of final outliers Identified from model mask method applied again: {len(df_cleaned) - len(df_cleaned_modeled)}")
        print(f"Number of remaining data points applied the model for second time: {len(df_cleaned_modeled)}")

        # Plot cleaned data
        plt.figure(figsize=(12, 6))
        plt.scatter(df_cleaned_modeled.index, y_column_cleaned, color='green', label="Cleaned Data")
        plt.plot(df_cleaned.index, y_pred, color='purple', linestyle='--', label=f"Polynomial Fit (Degree {degree})")
        
        plt.xlabel("Dates")
        plt.ylabel(labels[0])
        plt.title(labels[2] + " (Modeled)")
        plt.legend()
        plt.grid(True)
        plt.show()

        return df_outliers, df_cleaned_modeled
    
