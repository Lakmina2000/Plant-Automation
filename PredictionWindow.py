from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
                            QFileDialog, QTableWidget, QTableWidgetItem, QComboBox,
                            QFormLayout, QLineEdit, QMessageBox, QGroupBox, QTextEdit,
                            QProgressBar)
from PyQt5.QtCore import Qt
import pandas as pd
import numpy as np
import pickle
import os
import collections
import torch
from torch import nn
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
            X_np = X.detach().cpu().numpy()
        else:
            X_np = X
            
        # Use only selected features if specified
        if self.feature_indices is not None:
            X_subset = X_np[:, self.feature_indices]
        else:
            X_subset = X_np
            
        # Make predictions
        predictions = self.tree.predict(X_subset)
        
        # Return as tensor
        if isinstance(X, torch.Tensor):
            return torch.FloatTensor(predictions).to(X.device)
        else:
            return torch.FloatTensor(predictions)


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
        self.max_features = max_features
        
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
                size=min(self.max_features_value, self.input_dim),  # Ensure we don't select more features than available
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
        return self.model(x)


class PredictionPage(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.model = None
        self.scaler = None
        self.test_data = None
        self.input_dim = None
        self.feature_names = None
        self.target_name = None
        self.setup_ui()
        
    def setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Title
        title_label = QLabel("Test Your Model")
        title_label.setStyleSheet("font-size: 18px; font-weight: bold;")
        title_label.setAlignment(Qt.AlignCenter)
        
        # Model loading section
        model_group = QGroupBox("Load Trained Model")
        model_layout = QVBoxLayout()
        
        model_btn_layout = QHBoxLayout()
        self.model_path_label = QLabel("No model file selected")
        load_model_btn = QPushButton("Load Model")
        load_model_btn.clicked.connect(self.load_model)
        model_btn_layout.addWidget(self.model_path_label)
        model_btn_layout.addWidget(load_model_btn)
        
        scaler_btn_layout = QHBoxLayout()
        self.scaler_path_label = QLabel("No scaler file selected")
        load_scaler_btn = QPushButton("Load Scaler")
        load_scaler_btn.clicked.connect(self.load_scaler)
        scaler_btn_layout.addWidget(self.scaler_path_label)
        scaler_btn_layout.addWidget(load_scaler_btn)

        model_layout.addLayout(model_btn_layout)
        model_layout.addLayout(scaler_btn_layout)
        model_group.setLayout(model_layout)
        
        # Input data section
        input_group = QGroupBox("Load Prediction Data")
        input_layout = QVBoxLayout()
        
        # Only option to load test data from file
        load_test_file_btn = QPushButton("Load X File")
        load_test_file_btn.clicked.connect(self.load_test_file)
        self.file_path_label = QLabel("No data file selected")
        
        file_layout = QHBoxLayout()
        file_layout.addWidget(self.file_path_label)
        file_layout.addWidget(load_test_file_btn)
        
        input_layout.addLayout(file_layout)
        input_group.setLayout(input_layout)
        
        # Log terminal section
        log_group = QGroupBox("Process Log")
        log_layout = QVBoxLayout()
        
        self.log_terminal = QTextEdit()
        self.log_terminal.setReadOnly(True)
        self.log_terminal.setStyleSheet("background-color: #2b2b2b; color: #f0f0f0; font-family: Consolas, monospace;")
        self.log_terminal.setMinimumHeight(150)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        
        log_layout.addWidget(self.log_terminal)
        log_layout.addWidget(self.progress_bar)
        log_group.setLayout(log_layout)
        
        # Prediction output section
        output_group = QGroupBox("Prediction Results")
        output_layout = QVBoxLayout()
        
        self.prediction_result = QLabel("No predictions made yet")
        self.prediction_result.setAlignment(Qt.AlignCenter)
        self.prediction_result.setStyleSheet("font-size: 14px; font-weight: bold;")
        
        predict_btn = QPushButton("Run Prediction")
        predict_btn.clicked.connect(self.make_prediction)
        predict_btn.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        
        output_layout.addWidget(self.prediction_result)
        output_layout.addWidget(predict_btn)
        output_group.setLayout(output_layout)
        
        # Navigation section
        nav_layout = QHBoxLayout()
        back_btn = QPushButton("Back to Main Menu")
        back_btn.clicked.connect(lambda: self.main_window.switch_page(self.main_window.PAGE_INDEX["main"]))
        nav_layout.addWidget(back_btn)
        
        # Add all sections to main layout
        layout.addWidget(title_label)
        layout.addWidget(model_group)
        layout.addWidget(input_group)
        layout.addWidget(log_group)
        layout.addWidget(output_group)
        layout.addLayout(nav_layout)
        
        # Initialize log
        self.log("System initialized. Please load model, scaler, and X data file.")
    
    def log(self, message):
        """Add message to the log terminal"""
        self.log_terminal.append(f"> {message}")
        # Scroll to the bottom
        scroll_bar = self.log_terminal.verticalScrollBar()
        scroll_bar.setValue(scroll_bar.maximum())
    
    def load_model(self):
        """Load a trained model from a pickle file"""
        model_path, _ = QFileDialog.getOpenFileName(
            self, "Select Model File", "", "Pickle Files (*.pkl);;All Files (*)"
        )
        
        # Check if user canceled the dialog
        if not model_path:
            return False
        
        # Validate model_path
        if not isinstance(model_path, (str, bytes, os.PathLike)) or not os.path.exists(model_path):
            self.log(f"Error: Invalid or non-existent model path: {model_path}")
            QMessageBox.critical(self, "Error", "Invalid model path provided")
            return False
        
        self.log(f"Loading model from {model_path}...")
        self.progress_bar.setValue(25)
        
        try:
            with open(model_path, 'rb') as f:
                data = pickle.load(f)
            
            if isinstance(data, dict):
                # Display available keys in the dictionary
                self.log(f"Pickle file contains: {', '.join(data.keys())}")
                
                # Load model
                if 'sklearn_forest' in data:
                    self.log("Found scikit-learn forest in the pickle file")
                    forest = data['sklearn_forest']
                    
                    # Store the actual model for prediction
                    self.sklearn_model = forest
                    self.model = forest  # Keep both references
                    
                    # Display forest information
                    self.log(f"Forest type: {type(forest).__name__}")
                    if hasattr(forest, 'n_estimators'):
                        self.n_estimators = forest.n_estimators
                        self.log(f"Number of trees: {forest.n_estimators}")
                    if hasattr(forest, 'max_depth'):
                        self.max_depth = forest.max_depth
                        self.log(f"Max depth: {forest.max_depth}")
                    
                    # Determine input dimension
                    self.input_dim = len(data.get('feature_names', [])) if data.get('feature_names') else forest.n_features_in_ if hasattr(forest, 'n_features_in_') else 1
                elif 'model' in data and hasattr(data['model'], 'predict'):
                    # Direct model in the dict
                    self.model = data['model']
                    self.sklearn_model = self.model  # Store the sklearn model for direct prediction
                    self.log(f"Loaded model directly from dictionary (Type: {type(self.model).__name__})")
                else:
                    self.log("No recognized model found in the pickle file")
                    QMessageBox.warning(self, "Warning", "No recognized model found in pickle file")
                    return False
                
                # Get features and metadata
                if 'feature_names' in data:
                    self.feature_names = data['feature_names']
                    self.log(f"Feature names loaded: {len(self.feature_names)} features")
                    if len(self.feature_names) > 0:
                        self.log(f"First 5 features: {', '.join(self.feature_names[:5] if len(self.feature_names) >= 5 else self.feature_names)}")
                
                if 'target_name' in data:
                    self.target_name = data['target_name']
                    self.log(f"Target variable: {self.target_name}")
                
                # Load scaler if present
                if 'scaler' in data and self.scaler is None:
                    self.scaler = data['scaler']
                    self.log("Loaded scaler from the model file")
                    if hasattr(self.scaler, '__class__'):
                        self.log(f"Scaler type: {self.scaler.__class__.__name__}")
                    self.scaler_path_label.setText(os.path.basename(model_path) + " (embedded)")
            else:
                # Direct object - check if it's a scikit-learn model
                if hasattr(data, 'predict') and callable(data.predict):
                    self.model = data
                    self.sklearn_model = data  # Store for direct prediction
                    self.log(f"Loaded direct model object from pickle file (Type: {type(data).__name__})")
                    
                    # Try to get additional information
                    if hasattr(data, 'n_estimators'):
                        self.n_estimators = data.n_estimators
                        self.log(f"Number of estimators: {data.n_estimators}")
                    
                    if hasattr(data, 'max_depth'):
                        self.max_depth = data.max_depth
                        self.log(f"Max tree depth: {data.max_depth}")
                        
                    if hasattr(data, 'n_features_in_'):
                        self.input_dim = data.n_features_in_
                        self.log(f"Input dimension: {data.n_features_in_}")
                        
                    if hasattr(data, 'feature_names_in_'):
                        self.feature_names = list(data.feature_names_in_)
                        self.log(f"Feature names extracted: {len(self.feature_names)} features")
                else:
                    self.log(f"Warning: Could not identify model type in pickle file")
                    QMessageBox.warning(self, "Warning", "Could not identify model type in pickle file")
                    return False
            
            # Update UI
            self.model_path_label.setText(os.path.basename(model_path))
            self.progress_bar.setValue(100)
            self.log("Model loaded successfully!")
            return True
            
        except Exception as e:
            import traceback
            self.log(f"Error loading model: {str(e)}")
            self.log(f"Traceback: {traceback.format_exc()}")
            self.progress_bar.setValue(0)
            QMessageBox.critical(self, "Error", f"Failed to load model: {str(e)}")
            return False

    def load_scaler(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Scaler File", "", "Pickle Files (*.pkl);;All Files (*)"
        )
        if not file_path:
            return
            
        try:
            self.log(f"Loading scaler from {os.path.basename(file_path)}...")
            self.progress_bar.setValue(25)
            
            with open(file_path, 'rb') as file:
                model_data = pickle.load(file)
            
            # Display available data in the file
            if isinstance(model_data, dict):
                self.log(f"Scaler file contains: {', '.join(model_data.keys())}")
            
            # Try to extract scaler
            if isinstance(model_data, dict) and 'scaler' in model_data:
                self.scaler = model_data['scaler']
                scaler_type = type(self.scaler).__name__
                self.log(f"Loaded scaler from dictionary (Type: {scaler_type})")
                
                # Also extract other metadata if available
                # Display metadata information
                self.log("Available metadata in scaler file:")
                
                if 'model_type' in model_data:
                    self.log(f"Model type: {model_data['model_type']}")
                
                if 'training_date' in model_data:
                    self.log(f"Training date: {model_data['training_date']}")
                
                if 'metrics' in model_data:
                    metrics = model_data['metrics']
                    self.log("Performance metrics:")
                    for metric_name, metric_value in metrics.items():
                        self.log(f"- {metric_name}: {metric_value}")
                
                if 'feature_names' in model_data and model_data['feature_names'] is not None:
                    self.feature_names = model_data['feature_names']
                    self.input_dim = len(self.feature_names)
                    self.log(f"Loaded {len(self.feature_names)} feature names")
                    if len(self.feature_names) > 0:
                        self.log(f"First 5 features: {', '.join(self.feature_names[:5] if len(self.feature_names) >= 5 else self.feature_names)}")
                
                if 'target_name' in model_data and model_data['target_name'] is not None:
                    self.target_name = model_data['target_name']
                    self.log(f"Loaded target name: {self.target_name}")
                    
                if 'input_dim' in model_data and model_data['input_dim'] is not None:
                    self.input_dim = model_data['input_dim']
                    self.log(f"Loaded input dimension: {self.input_dim}")
                    
                if 'n_estimators' in model_data:
                    self.n_estimators = model_data['n_estimators']
                    self.log(f"Number of estimators: {model_data['n_estimators']}")
                    
                if 'max_depth' in model_data:
                    self.max_depth = model_data['max_depth']
                    self.log(f"Max tree depth: {model_data['max_depth']}")
                    
                if 'history' in model_data:
                    self.log("Training history data is available")
                    
                if 'sklearn_forest' in model_data:
                    forest = model_data['sklearn_forest']
                    self.log(f"scikit-learn forest available (Type: {type(forest).__name__})")
                    if hasattr(forest, 'n_estimators'):
                        self.log(f"Forest trees: {forest.n_estimators}")
                        
            else:
                # Check if the object itself is a scaler
                if hasattr(model_data, 'transform') and hasattr(model_data, 'fit_transform'):
                    self.scaler = model_data
                    scaler_type = type(self.scaler).__name__
                    self.log(f"Loaded scaler object (Type: {scaler_type})")
                    
                    # Try to extract feature names if available
                    if hasattr(self.scaler, 'feature_names_in_'):
                        self.feature_names = list(self.scaler.feature_names_in_)
                        self.input_dim = len(self.feature_names)
                        self.log(f"Extracted {len(self.feature_names)} feature names from scaler")
                        if len(self.feature_names) > 0:
                            self.log(f"First 5 features: {', '.join(self.feature_names[:5] if len(self.feature_names) >= 5 else self.feature_names)}")
                else:
                    self.log("WARNING: Could not find a valid scaler in the file")
                    QMessageBox.warning(self, "Warning", "No valid scaler found in the selected file")
                    self.progress_bar.setValue(0)
                    return
            
            # Update UI
            self.scaler_path_label.setText(os.path.basename(file_path))
            self.progress_bar.setValue(100)
            self.log("Scaler loaded successfully!")
            
        except Exception as e:
            import traceback
            self.log(f"ERROR: Failed to load scaler: {str(e)}")
            self.log(f"Error details: {traceback.format_exc()}")
            self.progress_bar.setValue(0)
            QMessageBox.warning(self, "Error", f"Failed to load scaler: {str(e)}")
        
    def load_test_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select X Data File", "", "CSV Files (*.csv);;Excel Files (*.xlsx);;All Files (*)"
        )
        if not file_path:
            return
            
        try:
            self.log(f"Loading X data from {os.path.basename(file_path)}...")
            self.progress_bar.setValue(25)
            
            # Load the data
            if file_path.endswith('.csv'):
                self.test_data = pd.read_csv(file_path)
            elif file_path.endswith(('.xlsx', '.xls')):
                self.test_data = pd.read_excel(file_path)
            else:
                self.log("ERROR: Unsupported file format")
                QMessageBox.warning(self, "Error", "Unsupported file format")
                return
            
            self.progress_bar.setValue(50)
            
            # Check if feature names match expected features
            if self.feature_names is not None:
                # Check if all required features are present
                missing_features = [f for f in self.feature_names if f not in self.test_data.columns]
                if missing_features:
                    self.log(f"WARNING: Missing expected features: {', '.join(missing_features)}")
                    choice = QMessageBox.question(
                        self, "Missing Features", 
                        f"The data file is missing {len(missing_features)} expected features. Proceed anyway?",
                        QMessageBox.Yes | QMessageBox.No, QMessageBox.No
                    )
                    if choice == QMessageBox.No:
                        self.test_data = None
                        self.progress_bar.setValue(0)
                        return
            
            # Update input_dim if not already set
            if self.input_dim is None:
                self.input_dim = self.test_data.shape[1]
                self.log(f"Set input dimension to {self.input_dim} based on data file")
            
            # Log data information
            self.log(f"Loaded data with {self.test_data.shape[0]} rows and {self.test_data.shape[1]} columns")
            self.log("First 5 columns: " + ", ".join(self.test_data.columns[:5]))
            if len(self.test_data.columns) > 5:
                self.log(f"... and {len(self.test_data.columns) - 5} more columns")
            
            self.file_path_label.setText(os.path.basename(file_path))
            self.progress_bar.setValue(100)
            self.log("X data file loaded successfully!")
            
        except Exception as e:
            import traceback
            self.log(f"ERROR: Failed to load X data: {str(e)}")
            self.log(f"Error details: {traceback.format_exc()}")
            self.progress_bar.setValue(0)
            QMessageBox.warning(self, "Error", f"Failed to load test data: {str(e)}")

    def make_prediction(self):
        # Check if model and data are loaded
        if self.model is None:
            self.log("ERROR: Please load a model first")
            QMessageBox.warning(self, "Error", "Please load a model first")
            return
            
        if self.test_data is None:
            self.log("ERROR: Please load X data file first")
            QMessageBox.warning(self, "Error", "Please load X data file first")
            return
            
        try:
            self.log("Starting prediction process...")
            self.progress_bar.setValue(10)
            
            # Prepare input data based on feature names if available
            if self.feature_names is not None:
                # Check for missing columns
                missing_cols = [col for col in self.feature_names if col not in self.test_data.columns]
                if missing_cols:
                    self.log(f"WARNING: Missing columns: {', '.join(missing_cols)}")
                    # Add missing columns with zeros
                    for col in missing_cols:
                        self.test_data[col] = 0
                    self.log("Added missing columns with zero values")
                
                # Select only needed columns in correct order
                try:
                    X_data = self.test_data[self.feature_names].values
                    self.log("Using selected features in the correct order")
                except KeyError as e:
                    self.log(f"ERROR: Could not select features: {str(e)}")
                    # Fall back to using all columns
                    X_data = self.test_data.values
                    self.log("WARNING: Using all columns in the data file")
            else:
                # Use all columns
                X_data = self.test_data.values
                self.log("No feature names available. Using all columns.")
            
            self.progress_bar.setValue(30)
            
            # Apply scaler if available
            if self.scaler is not None:
                self.log("Applying scaler transformation...")
                try:
                    X_scaled = self.scaler.transform(X_data)
                    self.log("Data scaled successfully")
                except Exception as e:
                    self.log(f"ERROR: Scaling failed: {str(e)}")
                    self.log("Proceeding with unscaled data")
                    X_scaled = X_data
            else:
                self.log("No scaler found. Using raw data...")
                X_scaled = X_data
                
            self.progress_bar.setValue(50)
            
            self.log("Running model predictions...")
            
            # Make predictions based on model type
            try:
                # First check if we have a direct scikit-learn model (preferred for random forest)
                if hasattr(self, 'sklearn_model') and self.sklearn_model is not None:
                    self.log("Using scikit-learn model directly for prediction")
                    predictions = self.sklearn_model.predict(X_scaled)
                    if not isinstance(predictions, np.ndarray):
                        predictions = np.array(predictions)
                elif hasattr(self.model, 'predict') and callable(self.model.predict):
                    # Scikit-learn compatible model
                    self.log("Using model's predict method")
                    predictions = self.model.predict(X_scaled)
                    if not isinstance(predictions, np.ndarray):
                        predictions = np.array(predictions)
                else:
                    self.log("ERROR: Model doesn't have a valid predict method")
                    QMessageBox.warning(self, "Error", "Invalid model type")
                    return
            except Exception as e:
                import traceback
                self.log(f"ERROR: Prediction failed: {str(e)}")
                self.log(f"Traceback: {traceback.format_exc()}")
                QMessageBox.critical(self, "Error", f"Prediction failed: {str(e)}")
                self.progress_bar.setValue(0)
                return
                
            self.progress_bar.setValue(70)
            
            # Process predictions
            self.log(f"Predictions generated: {len(predictions)} samples")
            
            # Ensure predictions are flattened
            if predictions.ndim > 1 and predictions.shape[1] == 1:
                predictions = predictions.flatten()
            
            # Save predictions to output file
            try:
                # Ask user for output path
                output_path, _ = QFileDialog.getSaveFileName(
                    self, "Save Predictions", "predictions.csv", "CSV Files (*.csv);;All Files (*)"
                )
                
                if not output_path:
                    output_path = "predictions.csv"  # Default if user cancels
                    self.log(f"Using default output path: {output_path}")
                
                # Create a DataFrame with predictions
                if self.test_data.index.name:
                    index_name = self.test_data.index.name
                else:
                    index_name = "ID"
                    
                # Create output dataframe
                pred_df = pd.DataFrame({
                    "prediction": predictions.flatten()
                }, index=self.test_data.index)
                
                # Save to CSV
                pred_df.to_csv(output_path)
                self.log(f"Predictions saved to {output_path}")
                
                self.progress_bar.setValue(90)
                
                # Display first few predictions
                preview_rows = min(5, len(predictions))
                preview = pred_df.head(preview_rows)
                self.log(f"Preview of predictions:\n{preview}")
                
                self.progress_bar.setValue(100)
                QMessageBox.information(self, "Success", f"Predictions completed and saved to {output_path}")
                
                # Display prediction result in UI
                mean_pred = predictions.mean()
                self.prediction_result.setText(f"Average prediction: {mean_pred:.4f} ({len(predictions)} samples)")
                
            except Exception as e:
                self.log(f"ERROR: Failed to save predictions: {str(e)}")
                QMessageBox.warning(self, "Error", f"Failed to save predictions: {str(e)}")
                self.progress_bar.setValue(0)
                return
                
        except Exception as e:
            import traceback
            self.log(f"ERROR: Prediction process failed: {str(e)}")
            self.log(f"Traceback: {traceback.format_exc()}")
            QMessageBox.critical(self, "Error", f"Prediction process failed: {str(e)}")
            self.progress_bar.setValue(0)