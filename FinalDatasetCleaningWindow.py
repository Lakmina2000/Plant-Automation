import pandas as pd
from DataMerging import dataMerging
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel, QLineEdit, QPushButton, QFileDialog, QTextEdit, QMessageBox, QProgressBar, QApplication
from PyQt5.QtCore import QThread, pyqtSignal


class DataProcessingThread(QThread):
    update_log = pyqtSignal(str)
    update_progress = pyqtSignal(int)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, data_merging, input_files, starting_time, ending_time):
        super().__init__()
        self.data_merging = data_merging
        self.input_files = input_files
        self.starting_time = starting_time
        self.ending_time = ending_time
        self.all_data_frames = []
        self.all_data_y_columns = []

    def run(self):
        try:
            self.update_log.emit("Starting final dataset creation process...")
            self.update_progress.emit(5)
            
            # Display input files
            for i, file_path in enumerate(self.input_files):
                self.update_log.emit(f"Processing input file {i+1}: {file_path}")
            
            # Create dataframes from input files
            self.update_log.emit("Creating dataframes from input files...")
            self.all_data_frames = []
            self.all_data_y_columns = []
            
            for file_path in self.input_files:
                # Use the new method instead of the old approach
                df, y_column = self.data_merging.DataFrameCreator(file_path)
                self.all_data_frames.append(df)
                self.all_data_y_columns.append(y_column)
                self.update_log.emit(f"Created dataframe from {file_path}")
            
            self.update_progress.emit(20)
            
            # Initialize concatenated dataframe
            self.update_log.emit(f"Initializing datetime index from {self.starting_time} to {self.ending_time}")
            df_concatenate = self.data_merging.DateTimeIndexing(self.starting_time, self.ending_time)
            
            self.update_progress.emit(30)
            
            # Process and sort each dataframe
            self.update_log.emit("Processing and sorting dataframes...")
            self.all_data_y_columns = []
            for i, df in enumerate(self.all_data_frames):
                df, y_column = self.data_merging.SortInOrder(df)
                df['DateTime'] = pd.to_datetime(df['DateTime'])
                self.all_data_frames[i] = df  # Ensure the list gets updated
                self.all_data_y_columns.append(y_column)
                self.update_log.emit(f"Processed dataframe {i+1}, sorted by {y_column}")
            
            self.update_progress.emit(50)
            
            # Removed visualization section (lines 66-73)
            
            self.update_log.emit("Mapping parameters to main dataframe...")
            column_names = []  # To store the mapped column names
            for i, df in enumerate(self.all_data_frames):
                original_col_name = f"{df.columns[-1]}"
                df_concatenate = self.data_merging.map_parameters(df_concatenate, df, original_col_name)
                
                # Find the new column name (it might have been renamed)
                new_columns = [col for col in df_concatenate.columns if col not in column_names and col != 'DateTime']
                if new_columns:
                    mapped_col_name = new_columns[0]
                    column_names.append(mapped_col_name)
                    self.update_log.emit(f"Mapped {original_col_name} from dataframe {i+1} as {mapped_col_name}")
                else:
                    self.update_log.emit(f"Warning: Could not determine mapped column for {original_col_name}")
                        
            self.update_progress.emit(70)
            
            # Interpolate parameters
            self.update_log.emit("Interpolating parameters...")
            for i, df in enumerate(self.all_data_frames):
                self.update_log.emit(f"Interpolating {df.columns[-1]}...")
                df_concatenate = self.data_merging.interpolate_parameters(df_concatenate, f"{df.columns[-1]}")
            self.update_log.emit("Interpolation successfully completed")
            
            self.update_progress.emit(80)
            
            # Print interpolation statistics
            self.update_log.emit("Interpolation statistics:")
            for i in range(1, len(df_concatenate.columns)):
                column_name = df_concatenate.columns[i]
                non_na_count = df_concatenate.iloc[:, i].notna().sum()
                self.update_log.emit(f"Interpolated data count of {column_name}: {non_na_count}")
            
            # Drop any remaining NaN values
            original_rows = len(df_concatenate)
            df_concatenate = df_concatenate.dropna()
            self.update_log.emit(f"Dropped rows with NaN values: {original_rows - len(df_concatenate)} rows removed")
            
            self.update_progress.emit(100)
            
            # Removed correlation visualization section (lines 125-128)
            
            # Emit the finished signal with the concatenated dataframe
            self.finished.emit(df_concatenate)
            
        except Exception as e:
            self.error.emit(str(e))


class FinalDatasetPage(QWidget):
    def __init__(self, parent):
        super().__init__()
        self.final_dataset_input_files_list = []  # Initialize file list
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
        self.processed_dataframes = None  # Store processed dataframes for visualization
        self.processed_y_columns = None   # Store y columns for visualization
        self.concatenated_df = None       # Store the final concatenated dataframe

        # Title Label for Final Dataset page
        self.label = QLabel("Final DataFrame (Merging)")
        self.label.setStyleSheet("font-size: 14px; font-weight: bold;")
        
        # Input CSV Files display
        self.final_dataset_input_entry = QLineEdit(self)
        self.final_dataset_input_entry.setReadOnly(True)  # Make it read-only as it's updated programmatically
        self.browse_input_button = QPushButton("Browse Input Dataframe CSVs", self)
        self.browse_input_button.clicked.connect(self.browse_multiple_inputs)
        
        # Output Folder Browse button and Entry widget
        self.final_dataset_output_entry = QLineEdit(self)
        self.browse_output_button = QPushButton("Browse Output Folder", self)
        self.browse_output_button.clicked.connect(self.browse_output)
        
        # Output Name Label and Entry widget
        self.output_name_label = QLabel("Enter Output Name:")
        self.final_dataset_output_name_entry = QLineEdit(self)
        
        # Starting Time Label and Entry widget
        self.starting_time_label = QLabel("Enter Starting Time (Ex-2025-02-08 23:59:59):")
        self.starting_time_entry = QLineEdit(self)

        # Ending Time Label and Entry widget
        self.ending_time_label = QLabel("Enter Ending Time (Ex-2025-02-24 23:59:59):")
        self.ending_time_entry = QLineEdit(self)
        
        # Progress Bar
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setVisible(False)
        
        # Create DataFrame Button
        self.create_button = QPushButton("Create DataFrame", self)
        self.create_button.setStyleSheet("background-color: green; color: white;")
        self.create_button.clicked.connect(self.createFinalDataset)

        # Create visualizations after the data processed 
        self.visualize_button = QPushButton("Generate Visualizations", self)
        self.visualize_button.setEnabled(False)  # Initially disabled
        self.visualize_button.clicked.connect(self.generate_visualizations)
        
        # Back Button to return to the main page
        self.back_button = QPushButton("Go Back", self)
        self.back_button.clicked.connect(lambda: parent.switch_page(self.PAGE_INDEX["main"]))
        
        # Process Log Label and Output Display Area
        self.log_label = QLabel("Process Log:")
        self.log_label.setStyleSheet("font-size: 10px; font-weight: bold;")
        self.log_output = QTextEdit(self)
        self.log_output.setReadOnly(True)
        self.log_output.setStyleSheet("background-color: black; color: white;")
        self.log_buffer = []  # Buffer for log messages

        # Adding widgets to the layout
        self.layout.addWidget(self.label)
        self.layout.addWidget(self.browse_input_button)
        self.layout.addWidget(self.final_dataset_input_entry)
        self.layout.addWidget(self.browse_output_button)
        self.layout.addWidget(self.final_dataset_output_entry)
        self.layout.addWidget(self.output_name_label)
        self.layout.addWidget(self.final_dataset_output_name_entry)
        self.layout.addWidget(self.starting_time_label)
        self.layout.addWidget(self.starting_time_entry)
        self.layout.addWidget(self.ending_time_label)
        self.layout.addWidget(self.ending_time_entry)
        self.layout.addWidget(self.progress_bar)
        self.layout.addWidget(self.create_button)
        self.layout.addWidget(self.visualize_button)
        self.layout.addWidget(self.back_button)
        self.layout.addWidget(self.log_label)
        self.layout.addWidget(self.log_output)
        
        # Set the layout for the page
        self.setLayout(self.layout)

    def log_message(self, message):
        """Add a message to the log output with optimized UI updates."""
        self.log_output.append(message)
        # Move cursor to end to show the latest log entry
        cursor = self.log_output.textCursor()
        cursor.movePosition(cursor.End)
        self.log_output.setTextCursor(cursor)
        # Ensure UI is responsive by processing pending events
        QApplication.processEvents()
        print(message)  # Also print to console for debugging

    # Function to browse and select multiple input CSV files
    def browse_multiple_inputs(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Select CSV Files", "", "CSV Files (*.csv)")
        if files:
            self.final_dataset_input_files_list.extend(files)  # Add selected files to the list
            self.update_input_display()  # Update the displayed text field
            self.log_message(f"Selected {len(files)} input file(s)")

    # Function to update the input entry field with selected file names
    def update_input_display(self):
        display_text = "; ".join(self.final_dataset_input_files_list)  # Join file paths with a semicolon
        self.final_dataset_input_entry.setText(display_text)  # Set text to the entry field

        for i, df_path in enumerate(self.final_dataset_input_files_list):
            self.log_message(f"Data Frame {i+1}, is {df_path}")

    def browse_output(self):
        """
        This method allows the user to browse and select an output folder.
        The selected folder path is displayed in the output entry widget.
        """
        folder_selected = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder_selected:
            self.final_dataset_output_entry.setText(folder_selected)
            self.log_message(f"Selected Output Folder path: {folder_selected}")

    # Function to get Output File Name
    def output_file_name(self):
        """Get the output file name from the entry field"""
        output_name = self.final_dataset_output_name_entry.text().strip()

        if output_name:  # Ensures the input is not empty
            self.log_message(f"Output name: {output_name}")
            return output_name
        else:
            error_msg = "Please enter a valid name for the output file"
            self.log_message(f"Error: {error_msg}")
            QMessageBox.critical(self, "Error", error_msg)
            return None

    # Function to get starting time 
    def input_starting_time(self):
        starting_time = self.starting_time_entry.text().strip()

        if not starting_time:  # Check if input is empty
            error_msg = "Please enter a valid starting time"
            self.log_message(f"Error: {error_msg}")
            QMessageBox.critical(self, "Error", error_msg)
            return None

        self.log_message(f"Inserted starting time string: {starting_time}")
        return starting_time  # Return the valid input
        
    # Function to get ending time
    def input_ending_time(self):
        ending_time = self.ending_time_entry.text().strip()
        
        if not ending_time: 
            error_msg = "Please enter a valid ending time"
            self.log_message(f"Error: {error_msg}")
            QMessageBox.critical(self, "Error", error_msg)
            return None

        self.log_message(f"Inserted ending time string: {ending_time}")
        return ending_time  # Return the valid input

    # Function to create the final Dataset using threaded processing
    def createFinalDataset(self):
        # Get input values
        input_files = self.final_dataset_input_files_list
        output_path = self.final_dataset_output_entry.text()
        starting_time = self.input_starting_time()
        ending_time = self.input_ending_time()
        output_name = self.output_file_name()
        
        # Check if we have all necessary inputs
        if not input_files:
            self.log_message("Error: No input files selected")
            QMessageBox.critical(self, "Error", "Please select at least one input CSV file")
            return
            
        if not output_path:
            self.log_message("Error: No output folder selected")
            QMessageBox.critical(self, "Error", "Please select an output folder")
            return
            
        if not all([starting_time, ending_time, output_name]):
            self.log_message("Error: Missing required information")
            return
        
        # Disable UI elements during processing
        self.setUIEnabled(False)
        
        # Show progress bar
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        
        try:
            # Create data merging instance
            self.data_merging = dataMerging()
            
            # Store input files for later visualization
            self.input_files = input_files
            self.starting_time = starting_time
            self.ending_time = ending_time
            
            # Create and configure the worker thread
            self.processing_thread = DataProcessingThread(self.data_merging, input_files, starting_time, ending_time)
            self.processing_thread.update_log.connect(self.log_message)
            self.processing_thread.update_progress.connect(self.progress_bar.setValue)
            self.processing_thread.finished.connect(self.onProcessingComplete)
            self.processing_thread.error.connect(self.onProcessingError)
            
            # Start the thread
            self.processing_thread.start()
            
        except Exception as e:
            error_message = f"Error starting data processing: {str(e)}"
            self.log_message(error_message)
            QMessageBox.critical(self, "Error", error_message)
            self.setUIEnabled(True)
            self.progress_bar.setVisible(False)
    
    def onProcessingComplete(self, df_concatenate):
        """Handle successful completion of data processing"""
        try:
            # Get output path and name
            output_path = self.final_dataset_output_entry.text()
            output_name = self.final_dataset_output_name_entry.text().strip()
            output_file_path = f'{output_path}/{output_name}.csv'
            
            # Save the merged file
            self.log_message(f"Saving final dataset to {output_file_path}...")
            self.data_merging.to_CSV(df_concatenate, output_file_path)
            
            # Store the concatenated dataframe for visualizations
            self.concatenated_df = df_concatenate
            
            # Enable the visualize button
            self.visualize_button.setEnabled(True)
            
            # Store processed dataframes from the thread
            self.processed_dataframes = self.processing_thread.all_data_frames
            self.processed_y_columns = self.processing_thread.all_data_y_columns
            
            self.log_message("Final dataset created successfully!")
            QMessageBox.information(self, "Success", f"Final dataset successfully created and saved to {output_file_path}")
            
        except Exception as e:
            error_message = f"Error saving dataset: {str(e)}"
            self.log_message(error_message)
            QMessageBox.critical(self, "Error", error_message)
        
        finally:
            # Re-enable UI elements
            self.setUIEnabled(True)
            self.progress_bar.setVisible(False)
    
    def generate_visualizations(self):
        """Generate visualizations using the processed data"""
        self.log_message("Starting visualization generation...")
        
        try:
            # Check if we have the required data
            if not hasattr(self, 'data_merging') or self.concatenated_df is None:
                self.log_message("Error: No processed data available for visualization")
                QMessageBox.critical(self, "Error", "Data processing must be completed first")
                return
                
            self.log_message("Generating data visualizations...")
            
            # Disable buttons during visualization
            self.visualize_button.setEnabled(False)
            self.create_button.setEnabled(False)
            
            # First set of visualizations from lines 66-73
            for i, (df, y_column) in enumerate(zip(self.processed_dataframes, self.processed_y_columns)):
                try:
                    self.log_message(f"Creating visualization for dataframe {i+1}...")
                    self.data_merging.Visualization(df, y_column, [df.columns[-1], f"{df.columns[-1]} With Outliers", f"{df.columns[-1]} Without Outliers"])
                    self.log_message(f"Created visualization for dataframe {i+1}")
                    # Process events to keep UI responsive
                    QApplication.processEvents()
                except Exception as e:
                    self.log_message(f"Warning: Could not create visualization for dataframe {i+1}: {str(e)}")
            
            # Second set of visualizations from lines 125-128
            self.log_message("Calculating correlation and p-value matrices...")
            try:
                corr_matrix, p_values = self.data_merging.Correlations_And_P_valued_Matrices(
                    self.concatenated_df.loc[:, self.concatenated_df.columns[1:]]
                )
                
                self.log_message("Creating correlation visualizations...")
                self.data_merging.Corr_And_P_values_Visualization(corr_matrix, p_values)
                self.log_message("Correlation visualizations completed")
            except Exception as e:
                self.log_message(f"Warning: Could not create correlation matrices: {str(e)}")
            
            self.log_message("All visualizations have been generated successfully")
            QMessageBox.information(self, "Success", "All visualizations have been generated")
            
        except Exception as e:
            error_message = f"Error generating visualizations: {str(e)}"
            self.log_message(error_message)
            QMessageBox.critical(self, "Error", error_message)
        
        finally:
            # Re-enable buttons
            self.visualize_button.setEnabled(True)
            self.create_button.setEnabled(True)
    
    def onProcessingError(self, error_message):
        """Handle errors during data processing"""
        self.log_message(f"Error during dataset creation: {error_message}")
        QMessageBox.critical(self, "Error", error_message)
        
        # Re-enable UI elements
        self.setUIEnabled(True)
        self.progress_bar.setVisible(False)
    
    def setUIEnabled(self, enabled):
        """Enable or disable UI elements during processing"""
        self.create_button.setEnabled(enabled)
        self.browse_input_button.setEnabled(enabled)
        self.browse_output_button.setEnabled(enabled)
        self.final_dataset_output_name_entry.setEnabled(enabled)
        self.starting_time_entry.setEnabled(enabled)
        self.ending_time_entry.setEnabled(enabled)
        self.back_button.setEnabled(enabled)