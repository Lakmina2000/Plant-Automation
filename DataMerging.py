import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import zscore
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import seaborn as sns
import scipy.stats as stats


class dataMerging():

    def __init__(self):
        data_file_paths = []
        lables = []

    
    def DataFrameCreator(self, file_path):
        """
        Read a CSV file and return the dataframe and its last column name.
        This replaces the DataFrameCreator method with a more descriptive name.
        
        Parameters:
        file_path (str): Path to the CSV file
        
        Returns:
        tuple: (DataFrame, last_column_name)
        """
        # Read the CSV file
        df = pd.read_csv(file_path)
        
        # Get the name of the last column
        last_column = df.columns[-1]
        
        return df, last_column
        
        
    def process_large_csv(self, file_path):
        """Process a large CSV file in chunks efficiently with separate Date and Time columns"""
        # Initialize empty lists to store processed data
        date_data = []
        time_data = []
        values_data = []
        
        # Process the file in chunks
        for chunk in pd.read_csv(file_path, chunksize=100000):
            # Extract the columns we need
            date_data.append(chunk['Date'])
            time_data.append(chunk['Time'])
            values_data.append(chunk.iloc[:, -1])  # Assuming last column is the value we want
            
        # Combine all chunks
        df = pd.DataFrame({
            'Date': pd.concat(date_data, ignore_index=True),
            'Time': pd.concat(time_data, ignore_index=True),
            'Value': pd.concat(values_data, ignore_index=True)
        })
        
        # Create DateTime column by combining Date and Time
        df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format="%m/%d/%Y %I:%M:%S %p", errors='coerce')
        
        # Drop invalid DateTime rows
        df = df.dropna(subset=['DateTime'])
        
        # Sort the DataFrame and remove duplicates
        df = df.sort_values(by='DateTime').drop_duplicates()
        
        # Convert value column to numeric
        y_column = 'Value'
        df[y_column] = pd.to_numeric(df[y_column], errors='coerce')
        
        # Reorder columns to make 'DateTime' the first column
        cols = ['DateTime'] + [col for col in df.columns if col != 'DateTime']
        df = df[cols]
        
        return df, y_column

    # Create the First row
    def DateTimeIndexing(self, Starting_Time="2025-02-08 00:00:00", End_Time="2025-02-26 23:59:59"):
        # Define start and end datetime
        start_datetime = pd.Timestamp(Starting_Time)
        end_datetime = pd.Timestamp(End_Time)

        # Generate datetime range with 1-second increments
        date_range = pd.date_range(start=start_datetime, end=end_datetime, freq='S')

        # Create DataFrame with 24-hour format
        df_concatenate = pd.DataFrame({'DateTime': date_range.strftime('%Y-%m-%d %H:%M:%S')})

        # return first few rows
        return df_concatenate


    def SortInOrder(self, df):
        # Check if 'DateTime' already exists
        if 'DateTime' not in df.columns:
            if 'Date' in df.columns and 'Time' in df.columns:
                df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format="%m/%d/%Y %I:%M:%S %p", errors='coerce')
            else:
                raise ValueError("Columns 'Date' and 'Time' are missing from the dataset.")

        # Drop invalid DateTime rows
        df = df.dropna(subset=['DateTime'])

        # Sort and remove duplicates
        df = df.sort_values(by='DateTime').drop_duplicates()

        # Reorder columns to make 'DateTime' the first column
        if df.columns[0] != 'DateTime':  
            cols = ['DateTime'] + [col for col in df.columns if col != 'DateTime']
            df = df[cols]

        # Convert last column to numeric (assuming it's Y-values)
        y_column = df.columns[-1]
        df[y_column] = pd.to_numeric(df[y_column], errors='coerce')

        return df, y_column
    
    

    # Visualize the dataset parameters' values
    def Visualization(self, df, y_column, lables):

        # Extract Y-values (assuming last column)
        y_column = y_column  # Last column (Change if necessary)
        df[y_column] = pd.to_numeric(df[y_column], errors='coerce')

        # Plot the data
        plt.figure(figsize=(12, 6))
        plt.plot(df['DateTime'], df[y_column], label='Data', color='blue')
        
        plt.xlabel("Dates")
        plt.ylabel(lables[0])
        plt.title(lables[2])
        plt.legend()
        plt.grid(True)
        plt.show()

    
    def map_parameters(self, df_concatenate, df_column, required_col_name):
        """
        Map parameters from a source dataframe to the concatenated dataframe,
        handling duplicate column names appropriately.
        """
        # Ensure DateTime format is consistent
        df_concatenate['DateTime'] = pd.to_datetime(df_concatenate['DateTime'])
        df_column['DateTime'] = pd.to_datetime(df_column['DateTime'])
        
        # Select only necessary columns from df_column
        df_column_selected = df_column[['DateTime', required_col_name]]
        
        # Ensure no duplicate DateTime values in df_column
        df_column_selected = df_column_selected.drop_duplicates(subset=['DateTime'])
        
        # Check if the required_col_name already exists in df_concatenate
        if required_col_name in df_concatenate.columns:
            # Rename the column in df_column_selected to avoid conflicts
            unique_col_name = f"{required_col_name}_{len(df_concatenate.columns)}"
            df_column_selected.rename(columns={required_col_name: unique_col_name}, inplace=True)
            
            # Update the required_col_name for further processing
            required_col_name = unique_col_name
        
        # Merge with 'left' join to ensure df_concatenate remains unchanged in size
        merged_df = df_concatenate.merge(df_column_selected, on='DateTime', how='left')
        
        return merged_df
    
    # interpolate linearly required parameter
    def interpolate_parameters(self, merged_df, required_col_name):
        # Step 1: Linear interpolation for middle NaN values
        merged_df[required_col_name] = merged_df[required_col_name].interpolate(method='linear')

        # Step 3: Handle NaN values at the end of the dataset (if last two values are equal)
        row_value_last = merged_df[required_col_name].iloc[-1]
        row_value_before_last = merged_df[required_col_name].iloc[-2]
        
        # Start from the last row
        x = 0
        while row_value_last == row_value_before_last:
            # Set the current value to NaN instead of dropping rows
            if x < len(merged_df):
                merged_df.loc[merged_df.index[-1 - x], required_col_name] = np.nan 
                # merged_df[required_col_name].iloc[-1 - x] = np.nan 

                # Update the last two values
                x += 1
                row_value_last = merged_df[required_col_name].iloc[-1 - x]
                row_value_before_last = merged_df[required_col_name].iloc[-2 - x]

        return merged_df

    
    # Save the predictions back to CSV
    def to_CSV(self, df_input, output_path):
        df_input.to_csv(output_path, index=False)
        print(f"File Save to the {output_path}")


    # to get the correlation and P valued matrices
    def Correlations_And_P_valued_Matrices(self, df):
        df = df.apply(pd.to_numeric, errors='coerce')  # Convert non-numeric columns to NaN

        # Compute the correlation matrix
        corr_matrix = df.corr()

        # Initialize a DataFrame for p-values
        p_values = pd.DataFrame(np.ones_like(corr_matrix), columns=df.columns, index=df.columns)

        for col1 in df.columns:
            for col2 in df.columns:
                if col1 != col2:
                    # Drop NaN rows for both columns together
                    non_na_data = df[[col1, col2]].dropna()
                    
                    if len(non_na_data) > 1:  # Pearson requires at least two data points
                        _, p = stats.pearsonr(non_na_data[col1], non_na_data[col2])
                        p_values.loc[col1, col2] = p
                    else:
                        p_values.loc[col1, col2] = np.nan  # Not enough data

        return corr_matrix, p_values
    

    # Visualization of the Correlation and P valued matrices
    def Corr_And_P_values_Visualization(self, corr_matrix, p_values):
        plt.figure(figsize=(10, 7))

        # Heatmap for correlations
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=1)
        plt.title("Correlation Matrix")
        plt.show()

        # Heatmap for p-values
        plt.figure(figsize=(10, 7))
        sns.heatmap(p_values, annot=True, fmt=".3f", cmap="coolwarm", linewidths=1)
        plt.title("P-Value Matrix")
        plt.show()