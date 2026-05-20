from DataCleaning import Cleaner
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel, QLineEdit, QPushButton, QFileDialog, QTextEdit, QMessageBox


class IQRCleaningPage(QWidget):
    def __init__(self, parent):
        super().__init__()
        # Initialize layout and parent reference
        self.PAGE_INDEX = {
            "main": 0,
            "z_score": 1,
            "iqr": 2,
            "model": 3,
            "final_dataset": 4,
            "model_train": 5
        }
        self.parent = parent  # Store parent reference
        self.layout = QVBoxLayout()

        # Title Label for the IQR Cleaning page
        self.label = QLabel("IQR Cleaning")
        self.label.setStyleSheet("font-size: 14px; font-weight: bold;")
        
        # Input CSV File Browse button and Entry widget
        self.iqr_input_entry = QLineEdit(self)
        self.browse_input_button = QPushButton("Browse Input CSV", self)
        self.browse_input_button.clicked.connect(self.browse_input)  # Fixed: removed parent argument
        
        # Output Folder Browse button and Entry widget
        self.iqr_output_entry = QLineEdit(self)
        self.browse_output_button = QPushButton("Browse Output Folder", self)
        self.browse_output_button.clicked.connect(self.browse_output)  # Fixed: removed parent argument
        
        # Output Name Label and Entry widget
        self.output_name_label = QLabel("Enter Output Name:")
        self.iqr_output_name_entry = QLineEdit(self)
        
        # Clean Data Button to start the data cleaning process
        self.clean_button = QPushButton("Clean Data", self)
        self.clean_button.setStyleSheet("background-color: green; color: white;")
        self.clean_button.clicked.connect(self.clean_data_IQR_method)  # Trigger the IQR data cleaning method
        
        # Back Button to return to the main page
        self.back_button = QPushButton("Go Back", self)
        self.back_button.clicked.connect(lambda: parent.switch_page(self.PAGE_INDEX["main"]))  # Switch to the main page

        # Process Log Label and Output Display Area (QTextEdit)
        self.log_label = QLabel("Process Log:")
        self.log_label.setStyleSheet("font-size: 10px; font-weight: bold;")
        self.iqr_log_output = QTextEdit(self)
        self.iqr_log_output.setReadOnly(True)  # Log is read-only
        self.iqr_log_output.setStyleSheet("background-color: black; color: white;")  # Styling for the log output area

        # Adding widgets to the layout
        self.layout.addWidget(self.label)
        self.layout.addWidget(self.browse_input_button)
        self.layout.addWidget(self.iqr_input_entry)
        self.layout.addWidget(self.browse_output_button)
        self.layout.addWidget(self.iqr_output_entry)
        self.layout.addWidget(self.output_name_label)
        self.layout.addWidget(self.iqr_output_name_entry)
        self.layout.addWidget(self.clean_button)
        self.layout.addWidget(self.back_button)
        self.layout.addWidget(self.log_label)
        self.layout.addWidget(self.iqr_log_output)
        
        # Set the layout for the page
        self.setLayout(self.layout)
    
    def browse_input(self):
        """
        This method allows the user to browse and select an input CSV file.
        The selected file path is displayed in the input entry widget.
        """
        file_path, _ = QFileDialog.getOpenFileName(self, "Select CSV File", "", "CSV Files (*.csv)")
        if file_path:
            self.iqr_input_entry.setText(file_path)  # Set the selected file path to the input entry widget
            self.log_message(f"Selected Input File path: {file_path}")
    
    def browse_output(self):
        """
        This method allows the user to browse and select an output folder.
        The selected folder path is displayed in the output entry widget.
        """
        folder_selected = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder_selected:
            self.iqr_output_entry.setText(folder_selected)  # Set the selected folder path to the output entry widget
            self.log_message(f"Selected Output Folder path: {folder_selected}")

    def log_message(self, message):
        """Add message to the log output area"""
        self.iqr_log_output.append(message)  # Fixed: changed z_score_log_output to iqr_log_output
        print(message)  # Also print to console for debugging

    # Function to get Output File Name based on the selected cleaning method
    def output_file_name(self):
        """Get the output file name from the entry field"""
        output_name = self.iqr_output_name_entry.text().strip()  # Fixed: changed z_output_name_entry to iqr_output_name_entry

        if output_name:  # Ensures the input is not empty
            self.log_message(f"Output name: {output_name}")
            return output_name
        else:
            self.log_message("Error: Please enter a valid name for the output file")
            QMessageBox.critical(self, "Error", "Please enter a valid name for the output file")
            return None
    
    # Function to clean the dataset IQR method
    def clean_data_IQR_method(self):
        """Clean data using the IQR method"""
        input_path = self.iqr_input_entry.text()  # Fixed: added self and changed get() to text()
        output_path = self.iqr_output_entry.text()  # Fixed: added self and changed get() to text()
        output_name = self.output_file_name()  # Fixed: added self and removed parameter
        
        if not (input_path and output_path and output_name):
            self.log_message("Error: Missing required information")
            return
            
        try:
            self.log_message("Starting IQR cleaning process...")
            
            # Create Cleaner instance and process data
            data_cleaner = Cleaner(input_path, output_path, "input_file")
            
            df = data_cleaner.DateFrameCreator(input_path)
            self.log_message("DataFrame created successfully")
            
            df, y_column = data_cleaner.SortInOrder(df)
            self.log_message(f"DataFrame sorted by {y_column}")
            
            df_final_outliers_IQR, cleaned_df_IQR = data_cleaner.remove_outliers_IQR(
                df, 
                y_column, 
                [df.columns[-1], f"{df.columns[-1]} With Outliers", f"{df.columns[-1]} Without Outliers"]
            )
            self.log_message("Outliers removed using IQR method")
            
            # Save the cleaned dataset
            output_file_path = f'{output_path}/{output_name}.csv'
            data_cleaner.CleanedDataSetSave(cleaned_df_IQR, output_file_path)
            self.log_message(f"Cleaned data saved to: {output_file_path}")
            
            # Show success message
            QMessageBox.information(self, "Success", f"IQR cleaning completed. File saved as {output_name}.csv")
            
        except Exception as e:
            error_message = f"Error during cleaning process: {str(e)}"
            self.log_message(error_message)
            QMessageBox.critical(self, "Error", error_message)