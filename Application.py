import sys
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QLabel, QPushButton
from PyQt5.QtWidgets import QFileDialog, QLineEdit


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Unilever Process Analysis")
        self.setGeometry(200, 200, 400, 400)

        layout = QVBoxLayout()

        # Title
        title_label = QLabel("Unilever Process Analysis")
        title_label.setStyleSheet("font-size: 20px; font-weight: bold;")
        layout.addWidget(title_label)

        # Step 01
        step1_label = QLabel("Step 01: Choose a data cleaning method:")
        step1_label.setStyleSheet("font-size: 12px; font-weight: bold;")
        layout.addWidget(step1_label)

        z_score_btn = QPushButton("Z-Score Cleaning")
        z_score_btn.clicked.connect(lambda: self.switch_page("z_score"))
        layout.addWidget(z_score_btn)

        iqr_btn = QPushButton("IQR Cleaning")
        iqr_btn.clicked.connect(lambda: self.switch_page("iqr"))
        layout.addWidget(iqr_btn)

        model_btn = QPushButton("Model-Based Cleaning")
        model_btn.clicked.connect(lambda: self.switch_page("model"))
        layout.addWidget(model_btn)

        # Step 02
        step2_label = QLabel("Step 02: Create your Final Dataset:")
        step2_label.setStyleSheet("font-size: 12px; font-weight: bold;")
        layout.addWidget(step2_label)

        final_dataset_btn = QPushButton("Create Final DataSet")
        final_dataset_btn.clicked.connect(lambda: self.switch_page("final_dataset"))
        layout.addWidget(final_dataset_btn)

        # Step 03
        step3_label = QLabel("Step 03: Train your Model:")
        step3_label.setStyleSheet("font-size: 12px; font-weight: bold;")
        layout.addWidget(step3_label)

        model_train_btn = QPushButton("Model Training")
        model_train_btn.clicked.connect(lambda: self.switch_page("model_train"))
        layout.addWidget(model_train_btn)

        self.setLayout(layout)

    # Function to browse input CSV file
    def browse_input(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select CSV File", "", "CSV Files (*.csv)")
        if file_path:
            if self.z_score_frame.isVisible():
                self.z_input_entry.setText(file_path)
            elif self.iqr_frame.isVisible():
                self.iqr_input_entry.setText(file_path)
            elif self.model_frame.isVisible():
                self.model_input_entry.setText(file_path)
            elif self.model_train_frame.isVisible():
                self.model_train_input_entry.setText(file_path)

            print(f"Selected Input File path: {file_path}")


    # Function to browse output Folder
    def browse_output(self):
        folder_selected = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder_selected:
            if self.z_score_frame.isVisible():
                self.z_output_entry.setText(folder_selected)
            elif self.iqr_frame.isVisible():
                self.iqr_output_entry.setText(folder_selected)
            elif self.model_frame.isVisible():
                self.model_output_entry.setText(folder_selected)
            elif self.final_dataset_frame.isVisible():
                self.final_dataset_output_entry.setText(folder_selected)
            elif self.model_train_frame.isVisible():
                self.model_train_output_entry.setText(folder_selected)

            print(f"Selected Output Folder path: {folder_selected}")


    # Function to browse and add multiple input CSV files
    def browse_multiple_inputs():
        global final_dataset_input_files_list
        files = filedialog.askopenfilenames(filetypes=[("CSV files", "*.csv")])  # Select multiple files
        if files:
            final_dataset_input_files_list.extend(files)  # Add selected files to the list
            update_input_display()  # Update the displayed text field
        


    # Function to update the input entry field with selected file names
    def update_input_display():
        Final_dataset_input_entry.delete(0, tk.END)
        display_text = "; ".join(final_dataset_input_files_list)  # Join file paths with a semicolon
        Final_dataset_input_entry.insert(0, display_text)

        for i, df_path in enumerate(final_dataset_input_files_list):
            print(f"Data Frame {i}, is {df_path}")


    # Function to go back and clear fields
    def go_back():
        for frame in [z_score_frame, iqr_frame, model_frame, final_dataset_frame, model_train_frame]:
            for widget in frame.winfo_children():
                if isinstance(widget, tk.Entry):
                    widget.delete(0, tk.END)

        z_score_frame.pack_forget()
        iqr_frame.pack_forget()
        model_frame.pack_forget()
        final_dataset_frame.pack_forget()
        model_train_frame.pack_forget()

        print("Going back to the previous screen.")
        main_frame.pack()


    # Function to get Plus Threshold
    def set_plus_threshold():
        plus_value = plus_threshold_entry.get()
        try:
            print(f"Selected Plus Value: {plus_value}")
            return float(plus_value)
        except ValueError:
            print("Error", "Please enter a valid number for Plus Threshold")
            messagebox.showerror("Error", "Please enter a valid number for Plus Threshold")
            return None
        

    # Function to get Minus Threshold
    def set_minus_threshold():
        minus_value = minus_threshold_entry.get()
        try:
            print(f"Selected Plus Value: {minus_value}")
            return float(minus_value)
        except ValueError:
            print("Error", "Please enter a valid number for Minus Threshold")
            messagebox.showerror("Error", "Please enter a valid number for Minus Threshold")
            return None


    # Function to get Output File Name based on the selected cleaning method
    def output_file_name(method):
        if method == "Z-Score":
            output_name = z_output_name_entry.get().strip()
        elif method == "IQR":
            output_name = iqr_output_name_entry.get().strip()
        elif method == "Model-Based":
            output_name = model_output_name_entry.get().strip()
        elif method == "Final-Dataset-Creation":
            output_name = Final_dataset_output_name_entry.get().strip()
        elif method == "Model-Train":
            output_name = model_train_output_name_entry.get().strip()
        else:
            messagebox.showerror("Error", "Invalid cleaning method selected")
            return None

        if output_name:  # Ensures the input is not empty
            print(f"Inserted Output name: {output_name}")
            return output_name
        else:
            print("Error", "Please enter a valid name for the output file")
            messagebox.showerror("Error", "Please enter a valid name for the output file")
            return None
        

    # Function to get starting time 
    def input_starting_time():
        starting_time = Final_dataset_starting_time_entry.get().strip()

        if not starting_time:  # Check if input is empty
            print("Error", "Please enter a valid starting time")
            messagebox.showerror("Error", "Please enter a valid starting time")
            return None

        print(f"Inserted starting time sting: {starting_time}")
        return starting_time  # Return the valid input
        

    # Function to get ending time
    def input_ending_time():
        ending_time = Final_dataset_ending_time_entry.get().strip()
        
        if not ending_time: 
            print("Error", "Please enter a valid ending time")
            messagebox.showerror("Error", "Please enter a valid ending time")
            return None

        print(f"Inserted ending time sting: {ending_time}")
        return ending_time # Return the valid input

        
    # function to get the Z_socre Treshold value
    def Z_Score_Threshold_Value():
        Z_Score_threshold = z_threshold_entry.get()
        try:
            print(f"Inserted Z_score threshold: {Z_Score_threshold}")
            return float(Z_Score_threshold)
        
        except ValueError:
            print("Error", "Please enter a valid number for Z_Score_threshold")
            messagebox.showerror("Error", "Please enter a valid number for Z_Score_threshold")
            return None
        

    # function to get the Epochs numner
    def Epochs_Value():
        epochs = model_train_epochs_entry.get()
        try:
            print(f"Inserted Epochs value: {epochs}")
            return int(epochs)
        
        except ValueError:
            print("Error", "Please enter a valid number int for Epochs value")
            messagebox.showerror("Error", "Please enter a valid int number for Epochs value")
            return None
        
        
    # function to get the batch size
    def Batch_Size():
        batch_size = model_train_batch_size_entry.get()
        try:
            print(f"Inserted Batch Size: {batch_size}")
            return int(batch_size)
        
        except ValueError:
            print("Error", "Please enter a valid int number for the Batch Size")
            messagebox.showerror("Error", "Please enter a valid int number for the Batch Size")
            return None
        

    # Function to get the target column name
    def Target_Column():
        target_column = model_train_target_column_entry.get().strip()
        
        if not target_column: 
            print("Error", "Please enter the target column")
            messagebox.showerror("Error", "Please enter the target column")
            return None

        print(f"Inserted target column name: {target_column}")
        return target_column # Return the valid input


    # Function to get X_columns names
    def X_columns():
        global independent_columns  # Ensure the correct variable name

        X_columns = model_train_x_columns_entry.get().strip()

        if not X_columns: 
            print("Error: Please enter header names for the X_columns")
            messagebox.showerror("Error", "Please enter header names for the X_columns")
            return None

        # Split and store column names properly
        independent_columns.extend(X_columns.split(','))

        print(f"Inserted header names for the X_columns: {independent_columns}")
        #return independent_columns  # Return the valid input
        return independent_columns
        
    def train_model_thread(model, X_train, y_train, X_test, y_test, epochs, batch_size, Output_name, output_path):
        History = []
        model_training = CustomModelTraining()

        for i in range(epochs):
            history = model_training.train_model(model, X_train, y_train, X_test, y_test, 1, batch_size)

            train_loss = history.history['loss'][-1]  
            val_loss = history.history['val_loss'][-1]  
            MAE_ = history.history['mae'][-1]  

            print(f"{i + 1} / {epochs} -- loss: {train_loss:.4f} -- val_loss: {val_loss:.4f} -- MAE: {MAE_:.4f}")

            History.append(history)

        print("Training Finished")

        print(History)
        # Evaluate and predict
        model_training.evaluate_model(model, X_test, y_test)
        y_pred = model_training.make_predictions(model, X_test)
        print(y_pred)

        # plot the loss
        model_training.plot_loss(History)

        # save the model 
        model_training.save_model(model, Output_name, f"{output_path}/{Output_name}.h5")

    # Run the training in a separate thread
    def start_training(model, X_train, y_train, X_test, y_test, epochs, batch_size, Output_name, output_path):
        training_thread = threading.Thread(target=train_model_thread(model, X_train, y_train, X_test, y_test, epochs, batch_size, Output_name, output_path))
        training_thread.start()

    # Function to switch to the selected method page
    def switch_page(method):
        main_frame.pack_forget()
        if method == "z_score":
            z_score_frame.pack()
            on_page_switch("Page_Z_score")

        elif method == "iqr":
            iqr_frame.pack()
            on_page_switch("Page_iqr")

        elif method == "model":
            model_frame.pack()
            on_page_switch("Page_model")
            
        elif method == "final_dataset":
            final_dataset_frame.pack()
            on_page_switch("Page_final_output_file")

        elif method == "model_train":
            model_train_frame.pack()
            on_page_switch("Page_model_train")
        

    # Redirect stdout based on the active page
    def switch_stdout(page):
        if page == "Page_Z_score":
            sys.stdout = z_score_terminal
        elif page == "Page_iqr":
            sys.stdout = iqr_terminal
        elif page == "Page_model":
            sys.stdout = model_terminal
        elif page == "Page_final_output_file":
            sys.stdout = Final_dataset_terminal
        elif page == "Page_model_train":
            sys.stdout = model_train_terminal

    def on_page_switch(page_name):
        switch_stdout(page_name)
        print(f"Switched to {page_name}, output will be displayed here.")
            

    # Function to clean the dataset IQR method
    def clean_data_Z_Score_method():
        input_path = z_input_entry.get()
        output_path = z_output_entry.get()
        Output_name = output_file_name("Z-Score")
        Z_Score_Threshold = Z_Score_Threshold_Value()

        DataCleaner = Cleaner(input_path, output_path, "input_file")
        
        df = DataCleaner.DateFrameCreator(input_path)
        df, y_column = DataCleaner.SortInOrder(df)

        df_final_outliers_IQR, cleaned_df_Z_Score = DataCleaner.remove_outliers_Z_Score(df, y_column, [df.columns[-1], f"{df.columns[-1]} With Outliers", f"{df.columns[-1]} Without Outliers"], Z_Score_Threshold)
        DataCleaner.CleanedDataSetSave(cleaned_df_Z_Score, f'{output_path}/{Output_name}.csv')


    # Function to clean the dataset IQR method
    def clean_data_IQR_method():
        input_path = iqr_input_entry.get()
        output_path = iqr_output_entry.get()
        Output_name = output_file_name("IQR")

        DataCleaner = Cleaner(input_path, output_path, "input_file")

        df = DataCleaner.DateFrameCreator(input_path)
        df, y_column = DataCleaner.SortInOrder(df)

        df_final_outliers_IQR, cleaned_df_IQR = DataCleaner.remove_outliers_IQR(df, y_column, [df.columns[-1], f"{df.columns[-1]} With Outliers", f"{df.columns[-1]} Without Outliers"])
        DataCleaner.CleanedDataSetSave(cleaned_df_IQR, f'{output_path}/{Output_name}.csv')


    # Function to clean the dataset model method
    def clean_data_Model_method(degree_1=3, degree_2=4):
        input_path = model_input_entry.get()
        output_path = model_output_entry.get()
        Plus_Threshold = set_plus_threshold()
        Minus_Threshold = set_minus_threshold()
        Output_name = output_file_name("Model-Based")

        DataCleaner = Cleaner(input_path, output_path, "input_file")

        df = DataCleaner.DateFrameCreator(input_path)
        df, y_column = DataCleaner.SortInOrder(df)
        df_standardized, df_standardized_y_column, df_standardized_std_mean = DataCleaner.standardizing(df, y_column)
        df_outliers, df_cleaned_modeled = DataCleaner.remove_outliers_model_mask(df_standardized, DataCleaner.lables, df_standardized_y_column, Plus_Threshold, Minus_Threshold, df_standardized_std_mean, degree_1, degree_2)

        DataCleaner.CleanedDataSetSave(df_cleaned_modeled, f'{output_path}/{Output_name}.csv')


    # Function to create the final Dateset
    def createFinalDataset():
        global final_dataset_input_files_list
        input_path = Final_dataset_input_entry.get()
        output_path = Final_dataset_output_entry.get()
        starting_time = input_starting_time()
        ending_time = input_ending_time()
        Output_name = output_file_name("Final-Dataset-Creation")
        
        Data_Merging = dataMerging()

        for i in final_dataset_input_files_list:
            print(i)

        # Dataframe creation
        all_data_frames = []
        for file_path in final_dataset_input_files_list:
            df = Data_Merging.DataFrameCreator(file_path)
            all_data_frames.append(df)

        # Df_concatenation Started
        df_concatenate = Data_Merging.DateTimeIndexing(starting_time, ending_time)

        # Dataframes sort in order one by one 
        all_data_y_columns = []
        for i, df in enumerate(all_data_frames):
            df, y_column = Data_Merging.SortInOrder(df)
            df['DateTime'] = pd.to_datetime(df['DateTime'])
            all_data_frames[i] = df  # Ensure the list gets updated
            all_data_y_columns.append(y_column)

        # Visualization
        for df, y_column in zip(all_data_frames, all_data_y_columns):
            Data_Merging.Visualization(df, y_column, [df.columns[-1], f"{df.columns[-1]} With Outliers", f"{df.columns[-1]} Without Outliers"])

        # Map parameters 
        for df in all_data_frames:
            # in here df.columns[-1] means the heading of the last column  
            df_concatenate = Data_Merging.map_parameters(df_concatenate, df, f"{df.columns[-1]}")

        print("Available columns:", df_concatenate.columns)

        # interpolate linearly the required parameter
        for df in all_data_frames:
            # in here df.columns[-1] means the heading of the last column 
            print(f"Interpolating Data frame {df.columns[-1]} .............")
            df_concatenate = Data_Merging.interpolate_parameters(df_concatenate, f"{df.columns[-1]}")
        print("Interpolation successfully installed .............")

        all_data_frames = []
        all_data_y_columns = []
        final_dataset_input_files_list = []

        # Print the count of non-NaN values for each column
        for i in range(1, len(df_concatenate.columns)):  # Start from 1 to skip the index column
            column_name = df_concatenate.columns[i]
            non_na_count = df_concatenate.iloc[:, i].notna().sum()
            print(f"Interpolated data count of {column_name}: {non_na_count}")
            df_concatenate = df_concatenate.dropna()

        # we can filter from date and to date here
        corr_matrix, p_values = Data_Merging.Correlations_And_P_valued_Matrices(
        df_concatenate.loc[:, df_concatenate.columns[1:]]
        ) 

        # Visualization of the correlation and P valued Matrices
        Data_Merging.Corr_And_P_values_Visualization(corr_matrix, p_values)

        # Save the merged file
        Data_Merging.to_CSV(df_concatenate, f'{output_path}/{Output_name}.csv')


    # Find parameters names
    def find_parameters_headings():
        input_path = model_train_input_entry.get()
        model_training = CustomModelTraining()

        df = model_training.load_data(input_path)

        headings = model_training.get_dataframe_headings(df)
        print(headings)

    # Training the model
    def training_the_model():
        global independent_columns

        input_path = model_train_input_entry.get()
        output_path = model_train_output_entry.get()
        Output_name = output_file_name("Model-Train")
        epochs = Epochs_Value()
        batch_size = Batch_Size()
        target_column = Target_Column()
        x_columns = X_columns()

        model_training = CustomModelTraining()

        df = model_training.load_data(input_path)

        print(x_columns)
        print(target_column)

        X_train, X_test, y_train, y_test, scaler = model_training.preprocess_data(df, target_column, x_columns)

        # Build and train model
        model = model_training.build_model(X_train.shape[1])

        print(f"Your {Output_name} Model Training in Progress .......... ")
        print(f"Your {Output_name} Model may take a while to train .......... ")

        start_training(model, X_train, y_train, X_test, y_test, epochs, batch_size, Output_name, output_path)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
