import os
import pandas as pd
import datetime
import pickle
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt
from ModelTraining import CustomModelTraining
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, 
                            QFileDialog, QTextEdit, QMessageBox, QProgressBar)
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from sklearn.tree import DecisionTreeRegressor

class DecisionTreeModule(nn.Module):
        def __init__(self, max_depth=10, min_samples_split=2, random_state=None):
            super().__init__()
            self.max_depth = max_depth
            self.min_samples_split = min_samples_split
            self.random_state = random_state
            self.tree = None
            self.feature_indices = None
            # Dummy parameter to make it compatible with PyTorch
            self.dummy_param = nn.Parameter(torch.zeros(1))
            
        def fit(self, X, y, feature_indices=None):
            # Convert tensors to numpy if needed
            if isinstance(X, torch.Tensor):
                X = X.detach().cpu().numpy()
            if isinstance(y, torch.Tensor):
                y = y.detach().cpu().numpy().flatten()
                
            # Train the decision tree
            self.tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                random_state=self.random_state
            )
            
            # If feature_indices provided, use only those features
            if feature_indices is not None:
                self.feature_indices = feature_indices
                self.tree.fit(X[:, feature_indices], y)
            else:
                self.tree.fit(X, y)
                
            return self
                
        def forward(self, X):
            # Convert tensor to numpy if needed
            if isinstance(X, torch.Tensor):
                X = X.detach().cpu().numpy()
                
            # Use only selected features if specified
            if self.feature_indices is not None:
                X_subset = X[:, self.feature_indices]
            else:
                X_subset = X
                
            # Make predictions
            predictions = self.tree.predict(X_subset)
            
            # Return as tensor
            return torch.FloatTensor(predictions).to(X.device if isinstance(X, torch.Tensor) else 'cpu')


class RandomForestModule(nn.Module):
        def __init__(self, input_dim, n_estimators=200, max_depth=20, min_samples_split=2,
                    bootstrap=True, max_features='sqrt', random_state=None):
            super().__init__()
            self.input_dim = input_dim
            self.n_estimators = n_estimators
            self.max_depth = max_depth
            self.min_samples_split = min_samples_split
            self.bootstrap = bootstrap
            self.random_state = random_state
            
            # Calculate max_features value
            if isinstance(max_features, str):
                if max_features == 'sqrt':
                    self.max_features_value = int(np.sqrt(input_dim))
                elif max_features == 'log2':
                    self.max_features_value = int(np.log2(input_dim))
                else:  # 'auto' or anything else defaults to sqrt
                    self.max_features_value = int(np.sqrt(input_dim))
            elif isinstance(max_features, float):
                self.max_features_value = int(max_features * input_dim)
            elif isinstance(max_features, int):
                self.max_features_value = max_features
            else:
                self.max_features_value = input_dim
            
            # Initialize trees list (will be filled during fit)
            self.trees = nn.ModuleList()
            self.feature_indices_list = []
            
            # Initialize dummy parameter to make it compatible with PyTorch
            self.dummy_param = nn.Parameter(torch.zeros(1))
        
        def fit(self, X, y):
            # Convert tensors to numpy if needed
            if isinstance(X, torch.Tensor):
                X = X.detach().cpu().numpy()
            if isinstance(y, torch.Tensor):
                y = y.detach().cpu().numpy().flatten()
                
            # Reset trees
            self.trees = nn.ModuleList()
            self.feature_indices_list = []
            
            # Random state handling
            rng = np.random.RandomState(self.random_state)
            
            # Train each tree
            for i in range(self.n_estimators):
                # Create a new tree
                tree = DecisionTreeModule(
                    max_depth=self.max_depth,
                    min_samples_split=self.min_samples_split,
                    random_state=self.random_state + i if self.random_state else None
                )
                
                # Bootstrap sampling if required
                if self.bootstrap:
                    indices = rng.choice(len(X), size=len(X), replace=True)
                    X_sample = X[indices]
                    y_sample = y[indices]
                else:
                    X_sample = X
                    y_sample = y
                    
                # Feature selection
                feature_indices = rng.choice(
                    self.input_dim, 
                    size=self.max_features_value, 
                    replace=False
                )
                self.feature_indices_list.append(feature_indices)
                
                # Fit the tree
                tree.fit(X_sample, y_sample, feature_indices)
                self.trees.append(tree)
                
            return self
        
        def forward(self, X):
            # Check if trees are trained
            if len(self.trees) == 0:
                # Instead of raising an error, return zeros with warning
                import warnings
                warnings.warn("Model has no trees. Returning zeros. Please fit model before prediction.")
                if isinstance(X, torch.Tensor):
                    return torch.zeros((X.shape[0], 1), device=X.device)
                else:
                    return torch.zeros((X.shape[0], 1))
                
            # Get predictions from all trees
            predictions = []
            for tree in self.trees:
                pred = tree(X)
                predictions.append(pred)
                
            # Average predictions (stack and mean along tree dimension)
            all_preds = torch.stack(predictions, dim=1)
            return torch.mean(all_preds, dim=1).reshape(-1, 1)
        
        def predict(self, X):
            return self.forward(X)


class DNNModel(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.input_dim = input_dim
            self.model = RandomForestModule(
                input_dim=input_dim,
                n_estimators=200,
                max_depth=20,
                min_samples_split=2,
                bootstrap=True,
                max_features='sqrt',
                random_state=42
            )
        
        def forward(self, x):
            return self.model


class ModelTrainingThread(QThread):
    # Define signals for communication with the main thread
    progress_signal = pyqtSignal(int)
    log_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(bool, str)
    
    def __init__(self, model, train_loader, test_loader, X_test, y_test, 
             n_estimators, tree_depth, output_name, output_path, scaler, 
             feature_names=None, target_name=None, dataframe=None):
        super().__init__()
        self.model = model  # PyTorch model
        self.forest = None  # Will store our scikit-learn model separately
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.X_test = X_test
        self.y_test = y_test
        self.n_estimators = n_estimators
        self.tree_depth = tree_depth
        self.output_name = output_name
        self.output_path = output_path
        self.scaler = scaler
        self.feature_names = feature_names  
        self.target_name = target_name      
        self.dataframe = dataframe  # This is optional with default None
       
        # Explicitly target the NVIDIA RTX 3050 GPU (device 1)
        if torch.cuda.is_available():
            self.device = torch.device("cuda:1")  # Use GPU 1 (your RTX 3050)
            self.log_signal.emit(f"Using GPU: {torch.cuda.get_device_name(1)}")
        else:
            self.device = torch.device("cpu")
            self.log_signal.emit("GPU not available. Using CPU.")
        
    def run(self):
        try:
            self.log_signal.emit(f"Starting training for {self.n_estimators} trees with max depth {self.tree_depth}...")
            self.log_signal.emit(f"Using device: {self.device}")
            
            # Move model to device (for PyTorch operations if needed)
            self.model = self.model.to(self.device)
            
            # Collect all training data
            self.log_signal.emit("Collecting training data...")
            X_train_all = []
            y_train_all = []

            for inputs, targets in self.train_loader:
                X_train_all.append(inputs.cpu().numpy())
                y_train_all.append(targets.cpu().numpy())

            X_train_all = np.vstack(X_train_all)
            y_train_all = np.vstack(y_train_all).ravel()  # Flatten targets for sklearn

            # Initialize history dictionary to track metrics
            history = {
                'train_loss': [],
                'val_loss': [],
                'train_mae': [],
                'val_mae': []
            }
            
            # Create an empty forest that we'll add trees to
            self.log_signal.emit(f"Initializing Random Forest with max depth {self.tree_depth}...")
            from sklearn.ensemble import RandomForestRegressor
            
            # Create a new Random Forest with warm_start=True to allow incremental fitting
            self.forest = RandomForestRegressor(
                n_estimators=1,  # Start with 1 tree
                max_depth=self.tree_depth,
                warm_start=True,  # Important: enables adding trees incrementally
                random_state=42
            )
            
            # Get test data as numpy arrays for evaluation
            X_test_np = self.X_test.cpu().numpy()
            y_test_np = self.y_test.cpu().numpy().ravel()
            
            # Train one tree at a time
            for n_estimator in range(self.n_estimators):
                # Set the number of trees to n_estimator + 1
                self.forest.n_estimators = n_estimator + 1
                
                # Fit the forest (this will add one more tree)
                self.forest.fit(X_train_all, y_train_all)
                
                # Evaluate on training data
                train_preds = self.forest.predict(X_train_all)
                train_loss = mean_squared_error(y_train_all, train_preds)
                train_mae = np.mean(np.abs(y_train_all - train_preds))
                
                # Evaluate on validation/test data
                val_preds = self.forest.predict(X_test_np)
                val_loss = mean_squared_error(y_test_np, val_preds)
                val_mae = np.mean(np.abs(y_test_np - val_preds))
                
                # Store metrics in history
                history['train_loss'].append(train_loss)
                history['val_loss'].append(val_loss)
                history['train_mae'].append(train_mae)
                history['val_mae'].append(val_mae)
                
                # Update progress
                progress = int((n_estimator + 1) / self.n_estimators * 100)
                self.progress_signal.emit(progress)
                
                # Log results
                self.log_signal.emit(f"Tree {n_estimator + 1}/{self.n_estimators} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - Train MAE: {train_mae:.4f} - Val MAE: {val_mae:.4f}")
            
            # DON'T DO THIS: self.model.model = forest
            # Instead, let's create a combined model object to save
            combined_model = {
                'pytorch_model': self.model,
                'sklearn_forest': self.forest
            }
            
            # Final evaluation metrics
            mse = val_loss
            r2 = r2_score(y_test_np, val_preds)
            
            self.log_signal.emit(f"Final Test Loss: {val_loss:.4f} - Test MAE: {val_mae:.4f}")
            self.log_signal.emit(f"MSE: {mse:.4f} - R² Score: {r2:.4f}")
            
            # Save the PyTorch model separately in .pt format
            # After training the forest:
            self.log_signal.emit("Training complete. Preparing to save model...")

            # Transfer the trained forest to the PyTorch model
            if isinstance(self.model, DNNModel) and hasattr(self.model.model, 'trees'):
                # Clear existing trees
                self.model.model.trees = nn.ModuleList()
                self.model.model.feature_indices_list = []
                
                # For each tree in our forest
                for tree_idx, tree_estimator in enumerate(self.forest.estimators_):
                    # Create a new DecisionTreeModule
                    tree_module = DecisionTreeModule(
                        max_depth=self.tree_depth,
                        min_samples_split=2,
                        random_state=42 + tree_idx
                    )
                    
                    # Store the trained tree inside the module
                    tree_module.tree = tree_estimator
                    
                    # Add to our model's tree collection
                    self.model.model.trees.append(tree_module)
                    
                    # Get feature indices (using all features since scikit-learn model uses all by default)
                    feature_indices = np.arange(len(self.feature_names))
                    self.model.model.feature_indices_list.append(feature_indices)
                
                self.log_signal.emit(f"Added {len(self.model.model.trees)} trees to PyTorch model")

            # Save the model data in PKL format
            model_save_path = os.path.join(self.output_path, f"{self.output_name}.pkl")
            model_info = {
                'sklearn_forest': self.forest,  # This is the primary model for prediction
                'n_estimators': self.n_estimators,
                'max_depth': self.tree_depth,
                'input_dim': len(self.feature_names),
                'feature_names': self.feature_names,
                'target_name': self.target_name,
            }
            
            with open(model_save_path, 'wb') as f:
                pickle.dump(model_info, f)
            self.log_signal.emit(f"Model saved to {model_save_path}")

            # Also save the scikit-learn forest and metadata separately for backup
            sklearn_model_info = {
                'sklearn_forest': self.forest,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'target_name': self.target_name,
                'n_estimators': self.n_estimators,
                'max_depth': self.tree_depth,
                'model_type': 'RandomForestRegressor',
                'training_date': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'metrics': {
                    'mse': float(mse),
                    'r2': float(r2),
                    'mae': float(val_mae)
                },
                'history': history  # Save the training history
            }

            sklearn_save_path = os.path.join(self.output_path, f"{self.output_name}_sklearn.pkl")
            with open(sklearn_save_path, 'wb') as f:
                pickle.dump(sklearn_model_info, f)
            self.log_signal.emit(f"scikit-learn model and metadata saved to {sklearn_save_path}")
            
            self.log_signal.emit(f"Model and model information saved successfully at: {self.output_path}")
            
            # Plot the loss history
            self.plot_loss(history)
            
            self.finished_signal.emit(True, "Training completed successfully!")
            
        except Exception as e:
            import traceback
            error_msg = f"Error during training: {str(e)}\n{traceback.format_exc()}"
            self.log_signal.emit(error_msg)
            self.finished_signal.emit(False, error_msg)

    def plot_loss(self, history):
        """
        Plots training and validation loss against epochs.

        Parameters:
        history: Dictionary containing loss history

        Returns:
        None
        """
        train_loss = history['train_loss']
        val_loss = history['val_loss']
        epochs = range(1, len(train_loss) + 1)

        plt.figure(figsize=(8, 6))
        plt.plot(epochs, train_loss, label='Training Loss', color='blue', marker='o')
        plt.plot(epochs, val_loss, label='Validation Loss', color='red', marker='o')

        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title('Training vs Validation Loss')
        plt.legend()
        plt.grid(True)
        
        # Save the plot
        plot_path = os.path.join(self.output_path, f"{self.output_name}_loss_plot.png")
        plt.savefig(plot_path)
        self.log_signal.emit(f"Loss plot saved to {plot_path}")
        
        # Also plot MAE
        plt.figure(figsize=(8, 6))
        plt.plot(epochs, history['train_mae'], label='Training MAE', color='green', marker='o')
        plt.plot(epochs, history['val_mae'], label='Validation MAE', color='orange', marker='o')

        plt.xlabel('Epochs')
        plt.ylabel('Mean Absolute Error (MAE)')
        plt.title('Training vs Validation MAE')
        plt.legend()
        plt.grid(True)
        
        # Save the MAE plot
        mae_plot_path = os.path.join(self.output_path, f"{self.output_name}_mae_plot.png")
        plt.savefig(mae_plot_path)
        self.log_signal.emit(f"MAE plot saved to {mae_plot_path}")
        
        plt.close('all')  # Close all figures to prevent memory issues

class ModelTrainingPage(QWidget):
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
        self.independent_columns = []  # Initialize as instance variable
        self.training_thread = None  # Will hold our training thread

        # Title Label for the Model Training page
        self.label = QLabel("Train Customized Model")
        self.label.setStyleSheet("font-size: 14px; font-weight: bold;")
        
        # Input CSV File Browse button and Entry widget
        self.model_train_input_entry = QLineEdit(self)
        self.browse_input_button = QPushButton("Browse Input Final Cleaned CSV", self)
        self.browse_input_button.clicked.connect(self.browse_input)
        
        # Output Folder Browse button and Entry widget
        self.model_train_output_entry = QLineEdit(self)
        self.browse_output_button = QPushButton("Browse Output Folder To the Model", self)
        self.browse_output_button.clicked.connect(self.browse_output)

        # Clean Data Button to start the data cleaning process
        self.find_headings_button = QPushButton("Find Headings", self)
        self.find_headings_button.setStyleSheet("background-color: green; color: white;")
        self.find_headings_button.clicked.connect(self.find_parameters_headings)
                
        # Output Name Label and Entry widget
        self.model_train_output_name_label = QLabel("Enter Output Name for the Model:")
        self.model_train_output_name_entry = QLineEdit(self)

        # Create a frame for Target Variable & X Variables fields
        self.model_train_target_label = QLabel("Enter the Target Variable:") # y variable (dependent)
        self.model_train_target_entry = QLineEdit(self)

        self.model_train_X_variables_label = QLabel("Enter the X Variables (separate by ','):")
        self.model_train_X_variables_entry = QLineEdit(self)

        # Create a frame for Epochs & batch size headings
        self.model_train_n_estimators_label = QLabel("Enter Number of n Estimators:")
        self.model_train_n_estimators_entry = QLineEdit(self)
        self.model_train_n_estimators_entry.setText("200")  # Default value

        # Create a frame for batch size fields
        self.model_train_tree_depth_label = QLabel("Enter the tree_depth:")
        self.model_train_tree_depth_entry = QLineEdit(self)
        self.model_train_tree_depth_entry.setText("20")  # Default value
        
        # Progress bar for training
        self.progress_label = QLabel("Training Progress:")
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        
        # Train Model Button to start the model training process
        self.model_train_button = QPushButton("Train Model", self)
        self.model_train_button.setStyleSheet("background-color: green; color: white;")
        self.model_train_button.clicked.connect(self.training_the_model)
        
        # Back Button to return to the main page
        self.back_button = QPushButton("Go Back", self)
        self.back_button.clicked.connect(lambda: parent.switch_page(self.PAGE_INDEX["main"]))

        # Process Log Label and Output Display Area (QTextEdit)
        self.log_label = QLabel("Process Log:")
        self.log_label.setStyleSheet("font-size: 10px; font-weight: bold;")
        self.model_train_log_output = QTextEdit(self)
        self.model_train_log_output.setReadOnly(True)  # Log is read-only
        self.model_train_log_output.setStyleSheet("background-color: black; color: white;")


        # Adding widgets to the layout
        self.layout.addWidget(self.label)

        # Create a horizontal layout for the Find Headings button
        headings_layout = QHBoxLayout()
        headings_layout.addStretch(1)  # This pushes the button to the right
        headings_layout.addWidget(self.find_headings_button)
        self.layout.addLayout(headings_layout)  # Add horizontal layout to main layout

        self.layout.addWidget(self.browse_input_button)
        self.layout.addWidget(self.model_train_input_entry)
        self.layout.addWidget(self.browse_output_button)
        self.layout.addWidget(self.model_train_output_entry)
        self.layout.addWidget(self.model_train_output_name_label)
        self.layout.addWidget(self.model_train_output_name_entry)
        self.layout.addWidget(self.model_train_target_label)
        self.layout.addWidget(self.model_train_target_entry)
        self.layout.addWidget(self.model_train_X_variables_label)
        self.layout.addWidget(self.model_train_X_variables_entry)
        self.layout.addWidget(self.model_train_n_estimators_label)
        self.layout.addWidget(self.model_train_n_estimators_entry)
        self.layout.addWidget(self.model_train_tree_depth_label)
        self.layout.addWidget(self.model_train_tree_depth_entry)
        self.layout.addWidget(self.progress_label)
        self.layout.addWidget(self.progress_bar)
        self.layout.addWidget(self.model_train_button)
        self.layout.addWidget(self.back_button)
        self.layout.addWidget(self.log_label)
        self.layout.addWidget(self.model_train_log_output)
        
        # Set the layout for the page
        self.setLayout(self.layout)
    
    def browse_input(self):
        """
        This method allows the user to browse and select an input CSV file.
        The selected file path is displayed in the input entry widget.
        """
        file_path, _ = QFileDialog.getOpenFileName(self, "Select CSV File", "", "CSV Files (*.csv)")
        if file_path:
            self.model_train_input_entry.setText(file_path)
            self.log_message(f"Selected Input File path: {file_path}")
    
    def browse_output(self):
        """
        This method allows the user to browse and select an output folder.
        The selected folder path is displayed in the output entry widget.
        """
        folder_selected = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder_selected:
            self.model_train_output_entry.setText(folder_selected)
            self.log_message(f"Selected Output Folder path: {folder_selected}")

    def log_message(self, message):
        """Add message to the log output area"""
        self.model_train_log_output.append(message)
        print(message)  # Also print to console for debugging

    def output_file_name(self):
        """Get the output file name from the entry field"""
        output_name = self.model_train_output_name_entry.text().strip()

        if output_name:  # Ensures the input is not empty
            self.log_message(f"Output name: {output_name}")
            return output_name
        else:
            self.log_message("Error: Please enter a valid name for the output file")
            QMessageBox.critical(self, "Error", "Please enter a valid name for the output file")
            return None
        
    def find_parameters_headings(self):
        """Find and display column headings from the input CSV file"""
        input_path = self.model_train_input_entry.text()
        if not input_path:
            self.log_message("Error: Please select an input CSV file first")
            QMessageBox.critical(self, "Error", "Please select an input CSV file first")
            return
        
        try:
            # Use pandas directly instead of CustomModelTraining for simplicity
            df = pd.read_csv(input_path)
            headings = df.columns.tolist()
            
            self.log_message("Found the following column headings:")
            for i, heading in enumerate(headings):
                self.log_message(f"{i+1}. {heading}")
                
        except Exception as e:
            self.log_message(f"Error finding headings: {str(e)}")
            QMessageBox.critical(self, "Error", f"Failed to read CSV file: {str(e)}")

    def get_target_column(self):
        """Get the target column name from the entry field"""
        target_column = self.model_train_target_entry.text().strip()
        
        if not target_column: 
            self.log_message("Error: Please enter the target column")
            QMessageBox.critical(self, "Error", "Please enter the target column")
            return None

        self.log_message(f"Target column: {target_column}")
        return target_column

    def get_x_columns(self):
        """Get the X variable column names from the entry field"""
        self.independent_columns = []  # Reset the list
        
        x_columns_text = self.model_train_X_variables_entry.text().strip()
        
        if not x_columns_text: 
            self.log_message("Error: Please enter header names for the X variables")
            QMessageBox.critical(self, "Error", "Please enter header names for the X variables")
            return None

        # Split the input by commas and strip whitespace
        self.independent_columns = [col.strip() for col in x_columns_text.split(',')]
        
        self.log_message(f"X variables: {self.independent_columns}")
        return self.independent_columns
    
    def get_n_estimators(self):
        """Get the number of n_estimators from the entry field"""
        try:
            n_estimators = int(self.model_train_n_estimators_entry.text().strip())
            if n_estimators <= 0:
                raise ValueError("n_estimators must be a positive integer")
            self.log_message(f"Number of n_estimators: {n_estimators}")
            return n_estimators
        except ValueError as e:
            self.log_message(f"Error: {str(e)}")
            QMessageBox.critical(self, "Error", "Please enter a valid positive integer for n_estimators")
            return None
        
    def get_tree_depth(self):
        """Get the tree_depth from the entry field"""
        try:
            tree_depth = int(self.model_train_tree_depth_entry.text().strip())
            if tree_depth <= 0:
                raise ValueError("Tree Depth must be a positive integer")
            self.log_message(f"Tree Depth: {tree_depth}")
            return tree_depth
        except ValueError as e:
            self.log_message(f"Error: {str(e)}")
            QMessageBox.critical(self, "Error", "Please enter a valid positive integer for Tree Depth")
            return None
    
    def update_progress(self, value):
        """Update the progress bar value"""
        self.progress_bar.setValue(value)
        
    def update_log(self, message):
        """Update the log with a message from the training thread"""
        self.log_message(message)
        
    def training_completed(self, success, message):
        """Handle the training completion"""
        if success:
            self.log_message(f"Training completed successfully: {message}")
            QMessageBox.information(self, "Success", message)
        else:
            self.log_message(f"Training failed: {message}")
            QMessageBox.critical(self, "Error", f"Training failed: {message}")
            
        # Re-enable the train button
        self.model_train_button.setEnabled(True)
        self.model_train_button.setText("Train Model")
        
    def training_the_model(self):
        """Start the model training process"""
        # Get all required inputs
        input_path = self.model_train_input_entry.text()
        output_path = self.model_train_output_entry.text()
        output_name = self.output_file_name()
        n_estimators = self.get_n_estimators()
        tree_depth = self.get_tree_depth()
        target_column = self.get_target_column()
        x_columns = self.get_x_columns()
        
        # Validate all inputs
        if not all([input_path, output_path, output_name, n_estimators, tree_depth, target_column, x_columns]):
            self.log_message("Error: Missing required inputs")
            return
        
        try:
            # Check if the output directory exists
            if not os.path.exists(output_path):
                self.log_message(f"Creating output directory: {output_path}")
                os.makedirs(output_path)
                
            # Initialize CustomModelTraining
            model_training = CustomModelTraining()
            
            # Load data
            self.log_message("Loading data...")
            df = model_training.load_data(input_path)
            
            # Preprocess data
            #self.log_message("Preprocessing data...")
            #X_train, X_test, y_train, y_test, scaler = model_training.preprocess_data(df, target_column, x_columns)
            
            # Build model
            #self.log_message("Building model...")
            #model = model_training.build_model(X_train.shape[1])

            # Preprocess data
            self.log_message("Preprocessing data...")
            train_loader, test_loader, X_test, y_test, scaler = model_training.preprocess_data(df, target_column, x_columns)

            # Get the input shape from the feature count
            input_shape = len(x_columns)

            # Build model
            self.log_message("Building model...")
            model = model_training.build_model(input_shape)
            self.log_message(str(model))
            
            # Display model summary in the log
            self.log_message("Model architecture:")
            #model.summary(print_fn=lambda x: self.log_message(x))
            
            # Disable the train button during training
            self.model_train_button.setEnabled(False)
            self.model_train_button.setText("Training in Progress...")
            
            # Reset progress bar
            self.progress_bar.setValue(0)
            
            # Start training in a separate thread
            self.log_message(f"Starting training with {n_estimators} n_estimators...")
            self.training_thread = ModelTrainingThread(
                model, train_loader, test_loader, X_test, y_test,
                n_estimators, tree_depth, output_name, output_path, scaler,
                feature_names=x_columns, target_name=target_column, dataframe=None
            )
            print(x_columns)
            
            # Connect signals
            self.training_thread.progress_signal.connect(self.update_progress)
            self.training_thread.log_signal.connect(self.update_log)
            self.training_thread.finished_signal.connect(self.training_completed)
            
            # Start the thread
            self.training_thread.start()
            
        except Exception as e:
            self.log_message(f"Error: {str(e)}")
            QMessageBox.critical(self, "Error", f"An error occurred: {str(e)}")
            self.model_train_button.setEnabled(True)
            self.model_train_button.setText("Train Model")