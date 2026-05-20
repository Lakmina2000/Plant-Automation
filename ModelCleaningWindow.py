from DataCleaning import Cleaner
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel, QLineEdit, QPushButton, QFileDialog, QTextEdit, QMessageBox


class ModelBasedCleaningPage(QWidget):
    def __init__(self, parent):
        super().__init__()
        # Initialize layout
        self.PAGE_INDEX = {
            "main": 0,
            "z_score": 1,
            "iqr": 2,
            "model": 3,
            "final_dataset": 4,
            "model_train": 5
        }
        self.layout = QVBoxLayout()

        # Title Label for Model Cleaning page
        self.label = QLabel("Model-Based Cleaning")
        self.label.setStyleSheet("font-size: 14px; font-weight: bold;")
        

        # Input CSV File Browse button and Entry widget
        self.model_input_entry = QLineEdit(self)
        self.browse_input_button = QPushButton("Browse Input CSV", self)
        self.browse_input_button.clicked.connect(lambda: self.browse_input(parent))  # Trigger the browse_input method
        
        # Output Folder Browse button and Entry widget
        self.model_output_entry = QLineEdit(self)
        self.browse_output_button = QPushButton("Browse Output Folder", self)
        self.browse_output_button.clicked.connect(lambda: self.browse_output(parent))  # Trigger the browse_output method
        
        # Output Name Label and Entry widget
        self.model_output_name_entry = QLineEdit(self)
        

        # Plus Threshold Label and Entry widget
        self.plus_threshold_entry = QLineEdit(self)
        

        # Minus Threshold Label and Entry widget
        self.minus_threshold_entry = QLineEdit(self)
        

        # Process Log Label and Log Output Display Area (QTextEdit)
        self.model_log_label = QLabel("Process Log:")
        self.model_log_label.setStyleSheet("font-size: 10px; font-weight: bold;")
        

        self.model_log_output = QTextEdit(self)
        self.model_log_output.setReadOnly(True)  # Log is read-only
        self.model_log_output.setStyleSheet("background-color: black; color: white;")  # Styling for the log output area
        

        # Go Back Button to return to the main page
        self.go_back_button = QPushButton("Go Back", self)
        self.go_back_button.clicked.connect(lambda: parent.switch_page(self.PAGE_INDEX["main"]))  # Switch to the main page
        

        # Clean Data Button to start the data cleaning process
        self.clean_data_button = QPushButton("Clean Data", self)
        self.clean_data_button.setStyleSheet("background-color: green; color: white;")
        self.clean_data_button.clicked.connect(self.clean_data_method)  # Trigger the data cleaning method

        # Adding widgets to the layout

        self.layout.addWidget(self.label)  # Title label for Model Cleaning page
        self.layout.addWidget(self.browse_input_button)  # Browse Input button
        self.layout.addWidget(self.model_input_entry)  # Input CSV entry field
        self.layout.addWidget(self.browse_output_button)  # Browse Output button
        self.layout.addWidget(self.model_output_entry)  # Output folder entry field
        self.layout.addWidget(QLabel("Enter Output Name:"))  # Output name label
        self.layout.addWidget(self.model_output_name_entry)  # Output name entry field
        self.layout.addWidget(QLabel("Enter Plus Threshold:"))  # Plus threshold label
        self.layout.addWidget(self.plus_threshold_entry)  # Plus threshold entry field
        self.layout.addWidget(QLabel("Enter Minus Threshold:"))  # Minus threshold label
        self.layout.addWidget(self.minus_threshold_entry)  # Minus threshold entry field
        self.layout.addWidget(self.model_log_label)  # Log label
        self.layout.addWidget(self.model_log_output)  # Log output area (text edit)
        self.layout.addWidget(self.go_back_button)  # Go Back button
        self.layout.addWidget(self.clean_data_button)  # Clean Data button

        # Set the layout for the page
        self.setLayout(self.layout)

    def browse_input(self, parent):
        """
        This method allows the user to browse and select an input CSV file.
        The selected file path is displayed in the input entry widget.
        """
        file_path, _ = QFileDialog.getOpenFileName(self, "Select CSV File", "", "CSV Files (*.csv)")
        if file_path:
            self.model_input_entry.setText(file_path)  # Set the selected file path to the input entry widget
            self.log_message(f"Selected Input File path: {file_path}")

    def browse_output(self, parent):
        """
        This method allows the user to browse and select an output folder.
        The selected folder path is displayed in the output entry widget.
        """
        folder_path = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder_path:
            self.model_output_entry.setText(folder_path)  # Set the selected folder path to the output entry widget
            self.log_message(f"Selected Output Folder path: {folder_path}")

    def log_message(self, message):
        """Add a message to the log output."""
        self.model_log_output.append(message)
        print(message)

    # Function to get Plus Threshold
    def set_plus_threshold(self):
        plus_value = self.plus_threshold_entry.text()
        try:
            value = float(plus_value)
            self.log_message(f"Selected Plus Value: {plus_value}")
            return value
        except ValueError:
            error_msg = "Please enter a valid number for Plus Threshold"
            self.log_message(f"Error: {error_msg}")
            QMessageBox.critical(self, "Error", error_msg)
            return None
        
    # Function to get Minus Threshold
    def set_minus_threshold(self):
        minus_value = self.minus_threshold_entry.text()
        try:
            value = float(minus_value)
            self.log_message(f"Selected Minus Value: {minus_value}")
            return value
        except ValueError:
            error_msg = "Please enter a valid number for Minus Threshold"
            self.log_message(f"Error: {error_msg}")
            QMessageBox.critical(self, "Error", error_msg)
            return None

    # Function to get Output File Name
    def output_file_name(self):
        """Get the output file name from the entry field"""
        output_name = self.model_output_name_entry.text().strip()

        if output_name:  # Ensures the input is not empty
            self.log_message(f"Output name: {output_name}")
            return output_name
        else:
            error_msg = "Please enter a valid name for the output file"
            self.log_message(f"Error: {error_msg}")
            QMessageBox.critical(self, "Error", error_msg)
            return None
    
    # Function to clean the dataset model method
    def clean_data_method(self, degree_1=3, degree_2=4):
        """Method to execute model-based data cleaning"""
        input_path = self.model_input_entry.text()
        output_path = self.model_output_entry.text()
        plus_threshold = self.set_plus_threshold()
        minus_threshold = self.set_minus_threshold()
        output_name = self.output_file_name()
        
        # Check if all values are valid
        if not all([input_path, output_path, plus_threshold is not None, minus_threshold is not None, output_name]):
            self.log_message("Error: Missing or invalid parameters")
            return
            
        try:
            self.log_message("Starting model-based data cleaning...")
            
            data_cleaner = Cleaner(input_path, output_path, "input_file")
            
            df = data_cleaner.DateFrameCreator(input_path)
            self.log_message("DataFrame created successfully")
            
            df, y_column = data_cleaner.SortInOrder(df)
            self.log_message("Data sorted in order")
            
            df_standardized, df_standardized_y_column, df_standardized_std_mean = data_cleaner.standardizing(df, y_column)
            self.log_message("Data standardized")
            
            df_outliers, df_cleaned_modeled = data_cleaner.remove_outliers_model_mask(
                df_standardized, 
                data_cleaner.lables, 
                df_standardized_y_column, 
                plus_threshold, 
                minus_threshold, 
                df_standardized_std_mean, 
                degree_1, 
                degree_2
            )
            self.log_message("Outliers identified and removed")
            
            output_file_path = f'{output_path}/{output_name}.csv'
            data_cleaner.CleanedDataSetSave(df_cleaned_modeled, output_file_path)
            self.log_message(f"Cleaned data saved to {output_file_path}")
            
            QMessageBox.information(self, "Success", f"Data cleaned successfully and saved to {output_file_path}")
            
        except Exception as e:
            error_message = f"Error during data cleaning: {str(e)}"
            self.log_message(error_message)
            QMessageBox.critical(self, "Error", error_message)