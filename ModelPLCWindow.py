from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
                            QFileDialog, QTableWidget, QTableWidgetItem, QComboBox,
                            QFormLayout, QLineEdit, QMessageBox, QGroupBox, QTextEdit,
                            QProgressBar, QSpinBox, QDoubleSpinBox, QScrollArea, 
                            QSplitter, QSizePolicy, QHeaderView)
from PyQt5.QtCore import Qt, QTimer
import pandas as pd
import numpy as np
import pickle
import os
import csv
import collections
import snap7
import struct
from snap7.util import get_real, set_real, get_bool, set_bool
from snap7.type import Areas
import time
import torch
from torch import nn
from torch.autograd import Variable
import traceback
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np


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
    
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(1, 10),   # 1*10 + 10 = 20
            nn.ReLU(),
            nn.Linear(10, 9),   # 10*9 + 9 = 99
            nn.ReLU(),
            nn.Linear(9, 1)     # 9*1 + 1 = 10 → Total: 129
        )

    def forward(self, x):
        return self.model(x)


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


class ModelPLCPage(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.model = None
        self.scaler = None
        self.plc_connections = None
        self.plc_client = None
        self.input_dim = None
        self.control_timer = QTimer(self)
        self.control_timer.timeout.connect(self.control_loop)
        self.control_active = False
        self.X_scaled = None
        self.X_minus = None
        self.X_plus = None
        self.inspection_mode_off = 1
        self.exceeded_target_from_high = False
        self.exceeded_target_from_low = False
        self.setup_ui()
        self.moisture_offset = 0
        self.moisture_offset_variable = 0
        self.target_values_predicted_tested_list = {
                                                    "predicted": [], 
                                                    "tested": [],
                                                    "predicted_From_Model": [],
                                                    "Independent_Value_1": [],
                                                    "Independent_Value_2": [],
                                                    "Independent_Value_3": [],
                                                    "Independent_Value_4": [],
                                                    "Independent_Value_5": [],
                                                    "Independent_Value_6": [],
                                                    "Independent_Value_7": [],
                                                    "Independent_Value_8": [],
                                                    "Independent_Value_9": [],
                                                    "Independent_Value_10": [],
                                                    "Independent_Value_11": [],
                                                    }
        
        self.target_values_predicted_tested_list_average = {
                                                            "predicted": [], 
                                                            "tested": [],
                                                            "predicted_From_Model": [],
                                                            "Independent_Value_1": [],
                                                            "Independent_Value_2": [],
                                                            "Independent_Value_3": [],
                                                            "Independent_Value_4": [],
                                                            "Independent_Value_5": [],
                                                            "Independent_Value_6": [],
                                                            "Independent_Value_7": [],
                                                            "Independent_Value_8": [],
                                                            "Independent_Value_9": [],
                                                            "Independent_Value_10": [],
                                                            "Independent_Value_11": [],
                                                            }
        self.incrementor = 0
        self.clear_all = False
        self.input_values = {}
        self.tested_value = 0
        
        # Model for get the off set
        self.simple_model = SimpleModel()
        
    def setup_ui(self):
        # Create main vertical layout
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(5, 5, 5, 5)
        
        # Title at the very top, spanning both panels
        title_label = QLabel("Control PLC from ML Model")
        title_label.setStyleSheet("font-size: 18px; font-weight: bold;")
        title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title_label)
        
        # Create panel container for left and right panels
        panels_container = QHBoxLayout()
        panels_container.setSpacing(10)
        
        # Left panel
        left_panel = QWidget()
        left_panel.setObjectName("leftPanel")
        left_panel.setStyleSheet("#leftPanel { background-color: #f5f5f5; border: 1px solid #ddd; border-radius: 4px; }")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)
        
        # Files section - Model, Scaler, and PLC Connections
        files_group = QGroupBox("Load Required Files")
        files_layout = QVBoxLayout()
        files_layout.setSpacing(5)
        
        # Model loading
        model_btn_layout = QHBoxLayout()
        self.model_path_label = QLabel("No model file selected")
        load_model_btn = QPushButton("Load Model (.pt)")
        load_model_btn.clicked.connect(self.load_model)
        # Setting consistent styling for load buttons
        load_model_btn.setFixedSize(250, 35)
        load_model_btn.setStyleSheet("QPushButton { height: 35px; }")
        
        model_btn_layout.addWidget(self.model_path_label, 1)
        model_btn_layout.addWidget(load_model_btn, 0)
        files_layout.addLayout(model_btn_layout)
        
        # Scaler loading
        scaler_btn_layout = QHBoxLayout()
        self.scaler_path_label = QLabel("No scaler file selected")
        load_scaler_btn = QPushButton("Load Scaler (.pkl)")
        load_scaler_btn.clicked.connect(self.load_scaler)
        # Setting consistent styling for load buttons
        load_scaler_btn.setFixedSize(250, 35)
        load_scaler_btn.setStyleSheet("QPushButton { height: 35px; }")
        
        scaler_btn_layout.addWidget(self.scaler_path_label, 1)
        scaler_btn_layout.addWidget(load_scaler_btn, 0)
        files_layout.addLayout(scaler_btn_layout)
        
        # PLC connections loading
        plc_conn_btn_layout = QHBoxLayout()
        self.plc_conn_path_label = QLabel("No PLC connections file selected")
        load_plc_conn_btn = QPushButton("Load PLC Connections (.pkl)")
        load_plc_conn_btn.clicked.connect(self.load_plc_connections)
        # Setting consistent styling for load buttons
        load_plc_conn_btn.setFixedSize(250, 35)
        load_plc_conn_btn.setStyleSheet("QPushButton { height: 35px; }")
        
        plc_conn_btn_layout.addWidget(self.plc_conn_path_label, 1)
        plc_conn_btn_layout.addWidget(load_plc_conn_btn, 0)
        files_layout.addLayout(plc_conn_btn_layout)
        
        files_group.setLayout(files_layout)
        left_layout.addWidget(files_group)
        
        # PLC Connection Settings
        plc_settings_group = QGroupBox("PLC Connection Settings")
        plc_settings_layout = QFormLayout()
        plc_settings_layout.setSpacing(10)
        
        self.plc_ip_input = QLineEdit("22.33.44.81")
        self.plc_1_ip_input = QLineEdit("22.33.44.55")
        self.plc_rack_input = QSpinBox()
        self.plc_rack_input.setValue(0)
        self.plc_slot_input = QSpinBox()
        self.plc_slot_input.setValue(1)
        
        plc_settings_layout.addRow("PLC_1 IP Address:", self.plc_ip_input)
        plc_settings_layout.addRow("PLC_2 IP Address:", self.plc_1_ip_input)
        plc_settings_layout.addRow("Rack:", self.plc_rack_input)
        plc_settings_layout.addRow("Slot:", self.plc_slot_input)

        mode_btns_layout = QHBoxLayout()
        self.connect_plc_btn = QPushButton("Connect to PLC")
        self.connect_plc_btn.clicked.connect(self.connect_to_plc)
        # Setting Connect to PLC button styling
        self.connect_plc_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; font-weight: bold; height: 40px; }")
      
        self.inspection_btn = QPushButton("Inspection Mode")
        self.inspection_btn.clicked.connect(self.inspection_mode_on_off)
        self.inspection_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; font-weight: bold; height: 40px; }")
        
        mode_btns_layout.addWidget(self.connect_plc_btn)
        mode_btns_layout.addWidget(self.inspection_btn)
        left_layout.addLayout(mode_btns_layout)
    
        plc_settings_group.setLayout(plc_settings_layout)
        left_layout.addWidget(plc_settings_group)
        
        # Progress
        progress_group = QGroupBox("Progress")
        progress_layout = QVBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")
        progress_layout.addWidget(self.progress_bar)
        progress_group.setLayout(progress_layout)
        left_layout.addWidget(progress_group)
        
        # Log terminal section
        log_group = QGroupBox("Process Log")
        log_layout = QVBoxLayout()
        
        self.log_terminal = QTextEdit()
        self.log_terminal.setReadOnly(True)
        self.log_terminal.setStyleSheet("background-color: #2b2b2b; color: #f0f0f0; font-family: Consolas, monospace;")
        self.log_terminal.setMinimumHeight(300)
        
        log_layout.addWidget(self.log_terminal)
        log_group.setLayout(log_layout)
        left_layout.addWidget(log_group)
        
        # Right panel
        right_panel = QWidget()
        right_panel.setObjectName("rightPanel")
        right_panel.setStyleSheet("#rightPanel { background-color: #f5f5f5; border: 1px solid #ddd; border-radius: 4px; }")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(10, 10, 10, 10)
        
        # Control Parameters
        control_params_group = QGroupBox("Control Parameters")
        control_params_layout = QFormLayout()
        control_params_layout.setSpacing(10)
        
        self.target_threshold = QDoubleSpinBox()
        self.target_threshold.setValue(4.0)
        self.target_threshold.setDecimals(2)
        self.target_threshold.setRange(0.0, 10.0)
        
        self.target_goal = QDoubleSpinBox()
        self.target_goal.setValue(4.0)
        self.target_goal.setDecimals(2)
        self.target_goal.setRange(0.0, 10.0)
        
        self.gradient_step = QDoubleSpinBox()
        self.gradient_step.setValue(0.01)
        self.gradient_step.setDecimals(3)
        self.gradient_step.setRange(0.001, 1.0)
        
        self.update_interval = QSpinBox()
        self.update_interval.setValue(1000)  # ms
        self.update_interval.setRange(100, 10000)
        self.update_interval.setSingleStep(100)
        
        control_params_layout.addRow("Target Threshold:", self.target_threshold)
        control_params_layout.addRow("Target Goal:", self.target_goal)
        control_params_layout.addRow("Gradient Step:", self.gradient_step)
        control_params_layout.addRow("Update Interval (ms):", self.update_interval)
        
        control_params_group.setLayout(control_params_layout)
        right_layout.addWidget(control_params_group)
        
        # Control buttons
        control_btns_layout = QHBoxLayout()
        self.start_control_btn = QPushButton("Start Control")
        self.start_control_btn.clicked.connect(self.start_control)
        self.start_control_btn.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; height: 40px;")
        self.start_control_btn.setEnabled(False)
        
        self.stop_control_btn = QPushButton("Stop Control")
        self.stop_control_btn.clicked.connect(self.stop_control)
        self.stop_control_btn.setStyleSheet("background-color: #f44336; color: white; font-weight: bold; height: 40px;")
        self.stop_control_btn.setEnabled(False)
        
        control_btns_layout.addWidget(self.start_control_btn)
        control_btns_layout.addWidget(self.stop_control_btn)
        right_layout.addLayout(control_btns_layout)
        
        # Current values display
        values_group = QGroupBox("Current Values")
        values_layout = QVBoxLayout()
        
        self.current_values_table = QTableWidget(0, 3)
        self.current_values_table.setHorizontalHeaderLabels(["Parameter", "Value", "Output"])
        header = self.current_values_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        self.current_values_table.setMinimumHeight(300)
        
        values_layout.addWidget(self.current_values_table)
        
        self.target_value_label = QLabel("Dependent Variable Predicted: --")
        self.target_value_label.setStyleSheet("font-size: 14px; font-weight: bold;")
        values_layout.addWidget(self.target_value_label)
        self.target_value_label_2 = QLabel("Dependent Variable Tested: --")
        self.target_value_label_2.setStyleSheet("font-size: 14px; font-weight: bold;")
        values_layout.addWidget(self.target_value_label_2)
        
        values_group.setLayout(values_layout)
        right_layout.addWidget(values_group)
        
        # Back to Main Menu button
        back_btn = QPushButton("Back to Main Menu")
        back_btn.clicked.connect(lambda: self.main_window.switch_page(self.main_window.PAGE_INDEX["main"]))
        back_btn.setStyleSheet("font-weight: bold; height: 30px;")
        right_layout.addWidget(back_btn)
        
        # Add panels to panel container
        panels_container.addWidget(left_panel, 1)
        panels_container.addWidget(right_panel, 1)
        
        # Add panel container to main layout
        main_layout.addLayout(panels_container, 1)
        
        # Initialize log
        self.log("System initialized. Please load model, scaler, PLC connections and connect to PLC.")
    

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
    
    def load_plc_connections(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select PLC Connections File", "", "Pickle Files (*.pkl);;All Files (*)"
        )
        if not file_path:
            self.log("No file selected. PLC connections loading cancelled.")
            return
            
        try:
            self.log(f"Loading PLC connections from {os.path.basename(file_path)}...")
            self.progress_bar.setValue(25)
            
            with open(file_path, 'rb') as file:
                self.plc_connections = pickle.load(file)
            
            # Display header for PLC connections information
            self.log("=== PLC Connections Information ===")
            
            # Parse the PLC connections data
            if isinstance(self.plc_connections, list) and len(self.plc_connections) == 4:
                analog_input_only = self.plc_connections[0]
                analog_bidirectional = self.plc_connections[1]
                digital_input_only = self.plc_connections[2]
                digital_bidirectional = self.plc_connections[3]
                
                # Log the connections information
                self.log(f"Analog Input-Only Connections: {len(analog_input_only)}")
                for i, conn in enumerate(analog_input_only):
                    self.log(f"  {i+1}. Tag: {conn[0]}, Pin: {conn[1]}, Scale: {conn[2]}-{conn[3]}, Actual: {conn[4]}-{conn[5]}")
                
                self.log(f"Analog Bidirectional Connections: {len(analog_bidirectional)}")
                for i, conn in enumerate(analog_bidirectional):
                    self.log(f"  {i+1}. Input Tag: {conn[0]}, Pin: {conn[1]}, Scale: {conn[2]}-{conn[3]}, Actual: {conn[4]}-{conn[5]}")
                    self.log(f"     Output Tag: {conn[6]}, Pin: {conn[7]}, Scale: {conn[8]}-{conn[9]}, Actual: {conn[10]}-{conn[11]}")
                
                self.log(f"Digital Input-Only Connections: {len(digital_input_only)}")
                for i, conn in enumerate(digital_input_only):
                    self.log(f"  {i+1}. Tag: {conn[0]}, Pin: {conn[1]}")
                
                self.log(f"Digital Bidirectional Connections: {len(digital_bidirectional)}")
                for i, conn in enumerate(digital_bidirectional):
                    self.log(f"  {i+1}. Input Tag: {conn[0]}, Pin: {conn[1]}, Output Tag: {conn[2]}, Pin: {conn[3]}")
                
                # Setup the values table
                total_parameters = len(analog_input_only) + len(analog_bidirectional)
                self.current_values_table.setRowCount(total_parameters)
                
                row = 0
                # Add analog input only parameters
                for conn in analog_input_only:
                    self.current_values_table.setItem(row, 0, QTableWidgetItem(conn[0]))
                    self.current_values_table.setItem(row, 1, QTableWidgetItem("--"))
                    self.current_values_table.setItem(row, 2, QTableWidgetItem("N/A"))
                    row += 1
                
                # Add analog bidirectional parameters
                for conn in analog_bidirectional:
                    self.current_values_table.setItem(row, 0, QTableWidgetItem(conn[0]))
                    self.current_values_table.setItem(row, 1, QTableWidgetItem("--"))
                    self.current_values_table.setItem(row, 2, QTableWidgetItem("--"))
                    row += 1
                
                # Try to determine input dimension if not already known
                if self.input_dim is None:
                    self.input_dim = len(analog_input_only) + len(analog_bidirectional)
                    self.log(f"Setting input dimension to {self.input_dim} based on PLC connections")
                    
            else:
                self.log("WARNING: PLC connections data format is not as expected!")
                QMessageBox.warning(self, "Warning", "PLC connections data format is not as expected!")
            
            # Update UI elements
            self.plc_conn_path_label.setText(os.path.basename(file_path))
            self.progress_bar.setValue(100)
            self.log("PLC connections loaded successfully!")
            self.update_start_button_state()
            
        except Exception as e:
            self.log(f"ERROR: Failed to load PLC connections: {str(e)}")
            self.log(f"Error details: {traceback.format_exc()}")
            self.progress_bar.setValue(0)
            QMessageBox.warning(self, "Error", f"Failed to load PLC connections: {str(e)}")
            self.plc_connections = None
    
    def inspection_mode_on_off(self):
        # When the inspection mode on button clicked the inspection_mode_off variable status should be changed to 0
        if self.inspection_mode_off == 1:
            self.inspection_mode_off = 0
            self.inspection_btn.setText("Back to Control Mode")
            self.inspection_btn.setStyleSheet("QPushButton { background-color: #f44336; color: white; font-weight: bold; height: 40px; }")
            self.log("✅ Inspection Mode on .......")

        elif self.inspection_mode_off == 0:
            self.inspection_mode_off = 1
            self.inspection_btn.setText("Inspection Mode")
            self.inspection_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; font-weight: bold; height: 40px; }")
            self.log("✅ Back to Control Mode .......")
            #self.start_control_btn.setEnabled(True)
            #self.stop_control_btn.setEnabled(False)
            
    
    def parse_db_address(self, address_string):
        """
        Parse a DB address string like "DB114.DBD0" or "DB1.DBX4.0" to extract DB number and offset
        
        Parameters:
        address_string: String in format "DB{number}.DB{type}{offset}" or "DB{number}.DBX{byte}.{bit}"
        
        Returns:
        tuple: For non-boolean: (db_number, start_offset, data_type)
            For boolean: (db_number, byte_offset, bit_offset, data_type)
        """
        # Remove any whitespace and convert to uppercase
        address = address_string.strip().upper()
        
        try:
            # Special handling for DBX (boolean) addresses which have two dots
            if 'DBX' in address:
                # Format is like "DB1.DBX4.0"
                parts = address.split('.')
                
                if len(parts) != 3:
                    raise ValueError(f"Invalid DBX address format: {address_string}")
                
                # Extract DB number from the first part (DB1)
                db_part = parts[0]
                db_number = int(db_part.replace('DB', ''))
                
                # Extract byte offset from the second part (DBX4)
                offset_part = parts[1]
                byte_offset = int(offset_part.replace('DBX', ''))
                
                # Extract bit offset from the third part (0)
                bit_offset = int(parts[2])
                
                data_type = 'BOOL'
                return db_number, byte_offset, bit_offset, data_type
            
            # For other types (DBD, DBW, DBB)
            else:
                # First split by the dot to separate DB number and the offset part
                db_part, offset_part = address.split('.')
                
                # Extract the DB number
                db_number = int(db_part.replace('DB', ''))
                
                # Determine data type and extract offset
                if 'DBD' in offset_part:
                    # This is a DWORD or REAL (32-bit/4 bytes)
                    start_offset = int(offset_part.replace('DBD', ''))
                    data_type = 'REAL'
                elif 'DBW' in offset_part:
                    # This is a WORD or INT (16-bit/2 bytes)
                    start_offset = int(offset_part.replace('DBW', ''))
                    data_type = 'INT'
                elif 'DBB' in offset_part:
                    # This is a BYTE (8-bit/1 byte)
                    start_offset = int(offset_part.replace('DBB', ''))
                    data_type = 'BYTE'
                else:
                    raise ValueError(f"Unsupported address format: {address_string}")
                
                return db_number, start_offset, data_type
                
        except Exception as e:
            raise ValueError(f"Failed to parse DB address '{address_string}': {str(e)}")
        

    def connect_to_plc(self):
        try:
            # Get connection parameters
            plc_ip = self.plc_ip_input.text()
            plc_ip_1 = self.plc_1_ip_input.text()
            rack = self.plc_rack_input.value()
            slot = self.plc_slot_input.value()
            
            self.log(f"Connecting to PLC at {plc_ip} (Rack: {rack}, Slot: {slot})...")
            self.log(f"Connecting to PLC at {plc_ip_1} (Rack: {rack}, Slot: {slot})...")
            self.progress_bar.setValue(25)
            
            # Create PLC client
            self.plc_client = snap7.client.Client()
            self.plc_client_1 = snap7.client.Client()
            
            # Try to connect
            self.plc_client.connect(plc_ip, rack, slot)
            self.plc_client_1.connect(plc_ip_1, rack, slot)
            
            # Check if connected
            if self.plc_client.get_connected() and self.plc_client_1.get_connected():
                self.log("✅ Connected to PLCs successfully!")
                self.connect_plc_btn.setText("Disconnect")
                self.connect_plc_btn.clicked.disconnect()
                self.connect_plc_btn.setStyleSheet("QPushButton { background-color: #f44336; color: white; font-weight: bold; height: 40px; }")
                self.connect_plc_btn.clicked.connect(self.disconnect_from_plc)
                self.update_start_button_state()
            else:
                self.log("❌ Failed to connect to PLC")
                QMessageBox.warning(self, "Error", "Failed to connect to PLC")
                self.plc_client = None
            
            self.progress_bar.setValue(100)
            
        except Exception as e:
            self.log(f"❌ Error connecting to PLC: {str(e)}")
            self.log(f"Error details: {traceback.format_exc()}")
            self.progress_bar.setValue(0)
            QMessageBox.warning(self, "Error", f"Failed to connect to PLC: {str(e)}")
            self.plc_client = None
    
    def disconnect_from_plc(self):
        try:
            if self.plc_client and self.plc_client.get_connected() and self.plc_client_1 and self.plc_client_1.get_connected():
                self.plc_client.disconnect()
                self.plc_client_1.disconnect()
                self.connect_plc_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; font-weight: bold; height: 40px; }")
                self.log("✅ Disconnected from PLC") 
            
            self.connect_plc_btn.setText("Connect to PLC")
            self.connect_plc_btn.clicked.disconnect()
            self.connect_plc_btn.clicked.connect(self.connect_to_plc)
            self.plc_client = None
            self.stop_control()
            self.update_start_button_state()
            
        except Exception as e:
            self.log(f"❌ Error disconnecting from PLC: {str(e)}")

    
    def update_start_button_state(self):
        """Enable/disable the start control button based on prerequisites"""
        if (self.model is not None and 
            self.scaler is not None and 
            self.plc_connections is not None and 
            self.plc_client is not None and 
            self.plc_client.get_connected()):
            self.start_control_btn.setEnabled(True)
        else:
            self.start_control_btn.setEnabled(False)
            self.stop_control_btn.setEnabled(False)
    
    def start_control(self):
        """Start the control loop for optimizing process variables"""
        if not self.plc_client or not self.plc_client.get_connected():
            self.log("❌ Error: Not connected to PLC")
            return
            
        if self.model is None:
            self.log("❌ Error: No model loaded")
            return
            
        if self.plc_connections is None:
            self.log("❌ Error: No PLC connections loaded")
            return
            
        try:
            self.log("Starting control loop...")
            self.control_active = True
            self.start_control_btn.setEnabled(False)
            self.stop_control_btn.setEnabled(True)
            
            # Set the timer interval
            interval = self.update_interval.value()
            self.control_timer.setInterval(interval)
            self.control_timer.start()
            
            self.log(f"✅ Control loop started with {interval}ms interval")
            
        except Exception as e:
            self.log(f"❌ Error starting control: {str(e)}")
            self.log(f"Error details: {traceback.format_exc()}")
            self.stop_control()
    
    def stop_control(self):
        """Stop the control loop"""
        self.control_timer.stop()
        self.control_active = False
        if self.plc_client and self.plc_client.get_connected():
            self.start_control_btn.setEnabled(True)
        else:
            self.start_control_btn.setEnabled(False)
        self.stop_control_btn.setEnabled(False)
        self.log("Control loop stopped")
    

    def control_loop(self):
        """Main control loop that reads PLC values, makes predictions, and adjusts outputs"""
        if not self.control_active or not self.plc_client or not self.plc_client.get_connected():
            self.log("Control loop inactive or PLC disconnected")
            self.stop_control()
            return
            
        try:
            self.log("--- Control Loop Iteration ---")
            self.progress_bar.setValue(10)
            
            # Extract the connection lists
            analog_input_only = self.plc_connections[0]
            analog_bidirectional = self.plc_connections[1]
            digital_input_only = self.plc_connections[2]
            digital_bidirectional = self.plc_connections[3]
            
            # Dictionary to store input values
            
            all_inputs = []
            
            # Read analog input-only values (these will contain our target variable)
            self.log("Reading analog input-only values...")
            for i, conn in enumerate(analog_input_only):
                tag, DB_number, signal_min, signal_max, actual_min, actual_max, memory_tag, memory_pin = conn
                tag, DB_number, signal_min, signal_max, actual_min, actual_max, memory_tag, memory_pin =\
                tag, str(DB_number), float(signal_min), float(signal_max), float(actual_min), float(actual_max), memory_tag, str(memory_pin)
                
                if i == 0:
                    tag_dependent_variable_predicted = tag
                    DB_number_dependent_variable_predicted = DB_number

                elif i == 1:
                    tag_dependent_variable_tested = tag
                    DB_number_dependent_variable_tested = DB_number

                    db_number, offset, data_type = self.parse_db_address(DB_number_dependent_variable_tested)
                    scaled_value = self.plc_client_1.read_area(Areas.DB, db_number, offset, 4)
                    scaled_value = get_real(scaled_value, 0)

                    
                    # Store the value
                    
                    if len(self.input_values) != 0:
                        if self.input_values[tag] != scaled_value:
                            self.clear_all = True

                    self.input_values[tag] = scaled_value
                     
                    # Update the table
                    self.current_values_table.setItem(i, 1, QTableWidgetItem(f"{self.input_values[tag]:.3f}"))
                    self.current_values_table.setItem(i, 2, QTableWidgetItem(f"N / A"))
                    
                    
                                
                # Scale the value from signal range to actual range
                """
                We can use this one if we using only the input pins
                # Read the raw value from PLC
                raw_bytes = self.plc_client.read_area(Areas.PE, 0, int(pin), 2)
                raw_value = struct.unpack(">h", raw_bytes)[0]

                if raw_value < 0:
                    raw_value = 0
                elif raw_value > 27648:
                    raw_value = 27648
                    
                scaled_value = ((raw_value) / (27648)) * (actual_max - actual_min) + actual_min
                """

                
            self.progress_bar.setValue(30)
            

            # Read analog bidirectional values (these are our X variables)
            self.log("Reading analog bidirectional input values...")
            for i, conn in enumerate(analog_bidirectional):
                input_tag, input_DB_number, input_signal_min, input_signal_max, input_actual_min, input_actual_max  = conn[:6]
                offset_input = conn[12] ######################################
                input_memory_tag, input_memory_pin, output_memory_tag, output_memory_pin = conn[14:]

                input_tag, input_DB_number, input_signal_min, input_signal_max, input_actual_min, input_actual_max  =\
                input_tag, str(input_DB_number), float(input_signal_min), float(input_signal_max), float(input_actual_min), float(input_actual_max)
                offset_input = float(offset_input) ######################################
                input_memory_tag, input_memory_pin, output_memory_tag, output_memory_pin =\
                input_memory_tag, str(input_memory_pin), output_memory_tag, str(output_memory_pin)
                
                """ 
                We can use this method if we use input pins and output pins 
                # Read the raw value from PLC
                raw_bytes = self.plc_client.read_area(Areas.PE, 0, int(input_pin), 2)
                raw_value = struct.unpack(">h", raw_bytes)[0]
                
                # Scale the value from signal range to actual range
                if raw_value < 0:
                    raw_value = 0
                elif raw_value > 27648:
                    raw_value = 27648
                    
                scaled_value = ((raw_value) / (27648)) * (input_actual_max - input_actual_min) + input_actual_min + offset_input
                """

                input_db_number, input_offset, data_type = self.parse_db_address(input_DB_number)
                scaled_value = self.plc_client.read_area(Areas.DB, input_db_number, input_offset, 4)
                scaled_value = get_real(scaled_value, 0)
            
                # Store the value
                self.input_values[input_tag] = scaled_value
                all_inputs.append(scaled_value)

                self.target_values_predicted_tested_list[f"Independent_Value_{i + 1}"].append(scaled_value)
                
                # Update the table (offset by the number of analog inputs)
                table_row = len(analog_input_only) + i
                self.current_values_table.setItem(table_row, 1, QTableWidgetItem(f"{scaled_value:.3f}"))
            
            self.progress_bar.setValue(50)
            
            # Prepare input data for the model
            X = np.array(all_inputs).reshape(1, -1)
            
            # Scale the input data if scaler is available
            if self.scaler:
                self.X_scaled = self.scaler.transform(X)
            else:
                self.X_scaled = X
                
            # Convert to PyTorch tensor
            X_tensor = Variable(torch.FloatTensor(self.X_scaled))
            
            # Make prediction
            with torch.no_grad():
                prediction = self.model.predict(self.X_scaled)
                
            # Get the predicted value
            predicted_value = prediction.item() # After the preduction we need to insert this in to the secnd model
            self.target_values_predicted_tested_list["predicted_From_Model"].append(predicted_value)
            
            self.current_values_table.setItem(0, 1, QTableWidgetItem(f"{predicted_value:.3f}"))  ##############################################

            if self.clear_all:
                # Calculate averages only if the lists are not empty
                if self.target_values_predicted_tested_list["predicted"] and self.target_values_predicted_tested_list["tested"]:

                    predicted_avg = sum(self.target_values_predicted_tested_list["predicted"]) / len(self.target_values_predicted_tested_list["predicted"])
                    tested_avg = sum(self.target_values_predicted_tested_list["tested"]) / len(self.target_values_predicted_tested_list["tested"])
                    predicted_model_avg = sum(self.target_values_predicted_tested_list["predicted_From_Model"]) / len(self.target_values_predicted_tested_list["predicted_From_Model"])
                    value_1_avg = sum(self.target_values_predicted_tested_list["Independent_Value_1"]) / len(self.target_values_predicted_tested_list["Independent_Value_1"])
                    value_2_avg = sum(self.target_values_predicted_tested_list["Independent_Value_2"]) / len(self.target_values_predicted_tested_list["Independent_Value_2"])
                    value_3_avg = sum(self.target_values_predicted_tested_list["Independent_Value_3"]) / len(self.target_values_predicted_tested_list["Independent_Value_3"])
                    value_4_avg = sum(self.target_values_predicted_tested_list["Independent_Value_4"]) / len(self.target_values_predicted_tested_list["Independent_Value_4"])
                    value_5_avg = sum(self.target_values_predicted_tested_list["Independent_Value_5"]) / len(self.target_values_predicted_tested_list["Independent_Value_5"])
                    value_6_avg = sum(self.target_values_predicted_tested_list["Independent_Value_6"]) / len(self.target_values_predicted_tested_list["Independent_Value_6"])
                    value_7_avg = sum(self.target_values_predicted_tested_list["Independent_Value_7"]) / len(self.target_values_predicted_tested_list["Independent_Value_7"])
                    value_8_avg = sum(self.target_values_predicted_tested_list["Independent_Value_8"]) / len(self.target_values_predicted_tested_list["Independent_Value_8"])
                    value_9_avg = sum(self.target_values_predicted_tested_list["Independent_Value_9"]) / len(self.target_values_predicted_tested_list["Independent_Value_9"])
                    value_10_avg = sum(self.target_values_predicted_tested_list["Independent_Value_10"]) / len(self.target_values_predicted_tested_list["Independent_Value_10"])
                    value_11_avg = sum(self.target_values_predicted_tested_list["Independent_Value_11"]) / len(self.target_values_predicted_tested_list["Independent_Value_11"])


                    self.target_values_predicted_tested_list_average["predicted"].append(predicted_avg)
                    self.target_values_predicted_tested_list_average["tested"].append(tested_avg)
                    self.target_values_predicted_tested_list_average["predicted_From_Model"].append(predicted_model_avg)
                    self.target_values_predicted_tested_list_average["Independent_Value_1"].append(value_1_avg)
                    self.target_values_predicted_tested_list_average["Independent_Value_2"].append(value_2_avg)
                    self.target_values_predicted_tested_list_average["Independent_Value_3"].append(value_3_avg)
                    self.target_values_predicted_tested_list_average["Independent_Value_4"].append(value_4_avg)
                    self.target_values_predicted_tested_list_average["Independent_Value_5"].append(value_5_avg)
                    self.target_values_predicted_tested_list_average["Independent_Value_6"].append(value_6_avg)
                    self.target_values_predicted_tested_list_average["Independent_Value_7"].append(value_7_avg)
                    self.target_values_predicted_tested_list_average["Independent_Value_8"].append(value_8_avg)
                    self.target_values_predicted_tested_list_average["Independent_Value_9"].append(value_9_avg)
                    self.target_values_predicted_tested_list_average["Independent_Value_10"].append(value_10_avg)
                    self.target_values_predicted_tested_list_average["Independent_Value_11"].append(value_11_avg)

                    predicted_extended_average = self.target_values_predicted_tested_list_average["predicted"]
                    tested_extended_average = self.target_values_predicted_tested_list_average["tested"]
                    predicted_model_extended_average = self.target_values_predicted_tested_list_average["predicted_From_Model"]
                    value_1_extended_average = self.target_values_predicted_tested_list_average["Independent_Value_1"]
                    value_2_extended_average = self.target_values_predicted_tested_list_average["Independent_Value_2"]
                    value_3_extended_average = self.target_values_predicted_tested_list_average["Independent_Value_3"]
                    value_4_extended_average = self.target_values_predicted_tested_list_average["Independent_Value_4"]
                    value_5_extended_average = self.target_values_predicted_tested_list_average["Independent_Value_5"]
                    value_6_extended_average = self.target_values_predicted_tested_list_average["Independent_Value_6"]
                    value_7_extended_average = self.target_values_predicted_tested_list_average["Independent_Value_7"]
                    value_8_extended_average = self.target_values_predicted_tested_list_average["Independent_Value_8"]
                    value_9_extended_average = self.target_values_predicted_tested_list_average["Independent_Value_9"]
                    value_10_extended_average = self.target_values_predicted_tested_list_average["Independent_Value_10"]
                    value_11_extended_average = self.target_values_predicted_tested_list_average["Independent_Value_11"]

                    with open('comparison_data_average.csv', 'w', newline='') as csvfile: 
                        writer = csv.writer(csvfile)
                        # Write header
                        writer.writerow(['predicted', 'tested', "predicted_From_Model", 
                                         "Independent_Value_1", 
                                         "Independent_Value_2", 
                                         "Independent_Value_3", 
                                         "Independent_Value_4",
                                         "Independent_Value_5",
                                         "Independent_Value_6",
                                         "Independent_Value_7",
                                         "Independent_Value_8",
                                         "Independent_Value_9",
                                         "Independent_Value_10",
                                         "Independent_Value_11",
                                         ])
                        # Write data rows
                        for pred, test, pred_model, val_1, val_2, val_3, val_4, val_5, val_6, val_7, val_8, val_9, val_10, val_11 in zip(predicted_extended_average, tested_extended_average, predicted_model_extended_average, 
                                              value_1_extended_average,
                                              value_2_extended_average,
                                              value_3_extended_average,
                                              value_4_extended_average,
                                              value_5_extended_average,
                                              value_6_extended_average,
                                              value_7_extended_average,
                                              value_8_extended_average,
                                              value_9_extended_average,
                                              value_10_extended_average,
                                              value_11_extended_average):
                            writer.writerow([pred, test, pred_model, val_1, val_2, val_3, val_4, val_5, val_6, val_7, val_8, val_9, val_10, val_11])

                    self.log('Data saved to comparison_data_average.csv')

                # Clear the lists
                self.target_values_predicted_tested_list = {
                                                                "predicted": [], 
                                                                "tested": [],
                                                                "predicted_From_Model": [],
                                                                "Independent_Value_1": [],
                                                                "Independent_Value_2": [],
                                                                "Independent_Value_3": [],
                                                                "Independent_Value_4": [],
                                                                "Independent_Value_5": [],
                                                                "Independent_Value_6": [],
                                                                "Independent_Value_7": [],
                                                                "Independent_Value_8": [],
                                                                "Independent_Value_9": [],
                                                                "Independent_Value_10": [],
                                                                "Independent_Value_11": [],
                                                            }
                self.clear_all = False
                self.incrementor = 0


            self.incrementor += 1
            if self.incrementor >= 10:
                # Write to CSV file    
                predicted_extended = self.target_values_predicted_tested_list["predicted"]
                tested_extended = self.target_values_predicted_tested_list["tested"]
                predicted_model_extended = self.target_values_predicted_tested_list["predicted_From_Model"]
                value_1_extended = self.target_values_predicted_tested_list["Independent_Value_1"]
                value_2_extended = self.target_values_predicted_tested_list["Independent_Value_2"]
                value_3_extended = self.target_values_predicted_tested_list["Independent_Value_3"]
                value_4_extended = self.target_values_predicted_tested_list["Independent_Value_4"]
                value_5_extended = self.target_values_predicted_tested_list["Independent_Value_5"]
                value_6_extended = self.target_values_predicted_tested_list["Independent_Value_6"]
                value_7_extended = self.target_values_predicted_tested_list["Independent_Value_7"]
                value_8_extended = self.target_values_predicted_tested_list["Independent_Value_8"]
                value_9_extended = self.target_values_predicted_tested_list["Independent_Value_9"]
                value_10_extended = self.target_values_predicted_tested_list["Independent_Value_10"]
                value_11_extended = self.target_values_predicted_tested_list["Independent_Value_11"]

                with open('comparison_data.csv', 'w', newline='') as csvfile: ##########################
                    writer = csv.writer(csvfile)
                    # Write header
                    writer.writerow([   'predicted', 
                                        'tested', 
                                        "predicted_From_Model",
                                        "Independent_Value_1", 
                                        "Independent_Value_2", 
                                        "Independent_Value_3", 
                                        "Independent_Value_4",
                                        "Independent_Value_5",
                                        "Independent_Value_6",
                                        "Independent_Value_7",
                                        "Independent_Value_8",
                                        "Independent_Value_9",
                                        "Independent_Value_10",
                                        "Independent_Value_11",
                                    ])
                    # Write data rows
                    for pred, test, pred_model, val_1, val_2, val_3, val_4, val_5, val_6, val_7, val_8, val_9, val_10, val_11 in zip(predicted_extended, tested_extended, 
                                                predicted_model_extended, 
                                              value_1_extended,
                                              value_2_extended,
                                              value_3_extended,
                                              value_4_extended,
                                              value_5_extended,
                                              value_6_extended,
                                              value_7_extended,
                                              value_8_extended,
                                              value_9_extended,
                                              value_10_extended,
                                              value_11_extended):
                            writer.writerow([pred, test, pred_model, val_1, val_2, val_3, val_4, val_5, val_6, val_7, val_8, val_9, val_10, val_11])


                self.log('Data saved to comparison_data.csv')  ##################################
                
                # Basic way to read a CSV file
                df = pd.read_csv('comparison_data.csv')

                # Step 1: Extract input and target
                X = df.iloc[:, 0].values.reshape(-1, 1).astype(np.float32)
                y = df.iloc[:, 1].values.reshape(-1, 1).astype(np.float32)

                # Step 2: Split into train/test
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

                # Convert to PyTorch tensors
                X_train_tensor = torch.from_numpy(X_train)
                y_train_tensor = torch.from_numpy(y_train)

                # Step 4: Define loss and optimizer
                criterion = nn.MSELoss()
                optimizer = optim.Adam(self.simple_model.parameters(), lr=0.01)

                # Step 5: Train the model
                epochs = 2
                for epoch in range(epochs):
                    self.simple_model.train()
                    optimizer.zero_grad()
                    output = self.simple_model(X_train_tensor)
                    loss = criterion(output, y_train_tensor)
                    loss.backward()
                    optimizer.step()
                    
                    self.log(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

                self.incrementor = 0

            # One input value
            x_val = predicted_value

            # Convert to PyTorch tensor and reshape to match (batch_size, input_size)
            x_tensor = torch.tensor([[x_val]], dtype=torch.float32)

            # Make prediction
            self.simple_model.eval()
            with torch.no_grad():
                prediction = self.simple_model(x_tensor)

            # Get the scalar result
            predicted_value = prediction.item()

            self.log(f"Predicted target value: {predicted_value:.3f}")

            # display the predicted value in the value table
            #self.current_values_table.setItem(0, 1, QTableWidgetItem(f"{predicted_value:.3f}"))   ##############################################

            ############### Target value pushing in to the TIA portal######################
            prediction_value = float(predicted_value)
            buffer = bytearray(4)
            set_real(buffer, 0, prediction_value)
            output_db_number, output_offset, data_type = self.parse_db_address(DB_number_dependent_variable_predicted)
            self.plc_client.write_area(Areas.DB, output_db_number, output_offset, buffer)
            self.log(f"✅ The Predicted Value of the Target Variable is {prediction_value} and it sent to PLC again")

            # Assume the first analog_input_only is our target variable
            self.target_value_label.setText(f"Dependent Variable Predicted {tag_dependent_variable_predicted}: {prediction_value:.3f}")
            self.target_value_label_2.setText(f"Dependent Variable Tested {tag_dependent_variable_tested}: {self.input_values[tag_dependent_variable_tested]:.3f}")
            
            # Check if we need to optimize (target value > threshold)
            target_threshold = self.target_threshold.value()
            target_goal = self.target_goal.value()

            # Inserting the Tested and the predicted values in to a list to train a model to get the offset
            self.target_values_predicted_tested_list["predicted"].append(prediction_value)
            self.target_values_predicted_tested_list["tested"].append(self.input_values[tag_dependent_variable_tested])

            

            # When the target is equals to the goal that target need to be reached from both sides
            if target_threshold == target_goal:
                self.log("✅ You have activated the optimal Value Mode .....")
                self.log("This mode will reach the target from eighter side...")

                if predicted_value > target_threshold:
                    self.log(f"Target value {predicted_value:.3f} exceeds threshold {target_threshold}")
                    self.log("Calculating gradients to reduce target value...")
                    
                    # Initialize array to store our approximate gradients
                    approx_gradients = np.zeros(len(self.X_scaled[0]))
                    
                    # Calculate finite difference approximation of gradients
                    epsilon = 10  # Small perturbation value

                    # Create deep copies for perturbation
                    self.X_plus = self.X_scaled.copy()
                    self.X_minus = self.X_scaled.copy()

                    for i in range(len(self.X_scaled[0])):
                        # Apply small perturbation to only the i-th feature
                        self.X_plus[0, i] += epsilon
                        self.X_minus[0, i] -= epsilon

                        #print(f'X_plus {self.X_plus[0, i]}')
                        #print(f'X_scaled {self.X_scaled[0, i]}')
                        #print(f'X_minus {self.X_minus[0, i]}')
                        
                        # Ensure the changes were applied correctly (for debugging)
                        # print(f"Feature {i}: Original={X_scaled[0, i]}, Plus={X_plus[0, i]}, Minus={X_minus[0, i]}")
                        
                        # Get predictions for perturbed inputs
                        # Make prediction
                        with torch.no_grad():
                            pred_plus = self.model.predict(self.X_plus)
                            pred_minus = self.model.predict(self.X_minus)
                            #print(f'Pred plus {pred_plus}')
                            #print(f'Pred minus {pred_minus}')
                        
                        # Calculate approximate gradient using central difference
                        approx_gradients[i] = (pred_plus - pred_minus) / (2 * epsilon)

                    self.log("Calculated sensitivity for each parameter:")
                    for i, grad in enumerate(approx_gradients):
                        self.log(f"Parameter {i+1}: {grad:.6f}")
                    
                    # Calculate step sizes for each parameter
                    gradient_step = self.gradient_step.value()
                    step_sizes = 1 * gradient_step * np.sign(approx_gradients)  # Negative step to improve the target
                
                    self.log("Applying adjustments to output parameters:")
                    
                    # this list is the list that we need to store the required output values
                    required_outputs = []

                    # Apply the changes to the bidirectional outputs
                    for i, conn in enumerate(analog_bidirectional):
                        input_tag = conn[0]
                        input_DB_number = str(conn[1])
                        input_signal_min, input_signal_max = float(conn[2]), float(conn[3])
                        input_actual_min, input_actual_max = float(conn[4]), float(conn[5])
                        offset_input = float(conn[12]) ########################################
                        
                        output_tag = conn[6]
                        output_DB_number = str(conn[7])
                        output_signal_min, output_signal_max = float(conn[8]), float(conn[9])
                        output_actual_min, output_actual_max = float(conn[10]), float(conn[11])
                        offset_output = float(conn[13])  ########################################

                        input_memory_tag, input_memory_pin, output_memory_tag, output_memory_pin = conn[14:]
                        input_memory_tag, input_memory_pin, output_memory_tag, output_memory_pin =\
                        input_memory_tag, str(input_memory_pin), output_memory_tag, str(output_memory_pin)
                        
                        """
                        # Read current value
                        raw_bytes = self.plc_client.read_area(Areas.PE, 0, input_pin, 2)
                        current_raw = struct.unpack(">h", raw_bytes)[0]
                        print(offset_input)
                        print(offset_output)
                        
                        # Scale to actual value
                        current_actual = (current_raw / 27648) * (output_actual_max - output_actual_min) + output_actual_min + offset_input
                        """
                        input_db_number, input_offset, data_type = self.parse_db_address(input_DB_number)
                        current_actual = self.plc_client.read_area(Areas.DB, input_db_number, input_offset, 4)
                        current_actual = get_real(current_actual, 0)
                        current_actual += offset_input
                        
                        # Checking the memory value
                        not_controled_manually = 1

                        status = False
                        if input_memory_pin:
                            input_db_number_memory, input_offset_memory, byte_offset, data_type = self.parse_db_address(input_memory_pin)
                            memory = self.plc_client.read_area(Areas.DB, input_db_number_memory, input_offset_memory, 1)
                            memory = get_bool(memory, 0, byte_offset)
                            """byte_str, bit_str = input_memory_pin.split(".")
                            byte_address = int(byte_str)
                            bit_number = int(bit_str)
                            # Read 1 byte from the specified memory byte
                            memory = self.plc_client.read_area(Areas.MK, 0, byte_address, 1)
                            status = get_bool(memory, 0, bit_number)"""

                            # Get the status of the specific bit
                            if memory == 0:
                                status = False
                            else:
                                status == True

                            if status:
                                not_controled_manually = 0
                            else:
                                not_controled_manually = 1


                        # Apply gradient step
                        new_actual = current_actual - step_sizes[i] * (output_actual_max - output_actual_min) *\
                                    not_controled_manually * self.inspection_mode_off
                        
                        new_actual -= offset_output
                        
                        # Ensure within bounds
                        if new_actual < output_actual_min:
                            new_actual = output_actual_min
                        elif new_actual > output_actual_max:
                            new_actual = output_actual_max

                        # added the predicted and new required outputs in to this list
                        required_outputs.append(new_actual)

                        # Create a buffer for the DINT value (4 bytes)
                        buffer = bytearray(4)
                        set_real(buffer, 0, new_actual)
                        output_db_number, output_offset, data_type = self.parse_db_address(output_DB_number)
                        if self.inspection_mode_off:
                            self.plc_client.write_area(Areas.DB, output_db_number, output_offset, buffer)

                        """
                        # We can use this one when dirctly write in to the pin
                        # Scale back to signal range
                        new_raw = int(((new_actual - offset_output - output_actual_min) / (output_actual_max - output_actual_min)) * (27648) + 0)
                        
                        # Write back to PLC
                        new_bytes = struct.pack(">h", new_raw)

                        # When the Inspection mode is on this output values should not effect to the operation
                        if self.inspection_mode_off:
                            self.plc_client.write_area(Areas.PA, 0, output_pin, new_bytes)
                        """

                        
                        # Update table
                        table_row = len(analog_input_only) + i
                        self.current_values_table.setItem(table_row, 2, QTableWidgetItem(f"{new_actual:.3f}"))
                        
                        self.log(f"Adjusted {output_tag}: {current_actual:.3f} → {new_actual:.3f}")

                    # Prepare input data for the model
                    # Prepare input data for the model                 
                    X_out = np.array(required_outputs).reshape(1, -1)                                  

                    # Scale the input data if scaler is available                 
                    if self.scaler:                     
                        X_scaled_out = self.scaler.transform(X_out)                 
                    else:                     
                        X_scaled_out = X_out                          

                    # Make prediction                 
                    with torch.no_grad():                     
                        prediction = self.model.predict(X_scaled_out)                                  

                    # Extract the predicted value from the array and format it
                    prediction_value = prediction[0] if isinstance(prediction, np.ndarray) else prediction
                    
                    # One input value
                    x_val = prediction_value

                    # Convert to PyTorch tensor and reshape to match (batch_size, input_size)
                    x_tensor = torch.tensor([[x_val]], dtype=torch.float32)

                    # Make prediction
                    self.simple_model.eval()
                    with torch.no_grad():
                        prediction = self.simple_model(x_tensor)

                    # Get the scalar result
                    prediction_value = prediction.item()

                    formatted_prediction = f"{float(prediction_value):.3f}"

                    
                    # Display the predicted value in the value table in the output column                 
                    self.current_values_table.setItem(0, 2, QTableWidgetItem(formatted_prediction))

                    self.log(f"All outputs adjusted. Goal is to reduce target from {predicted_value:.3f} to below {target_goal}")
                
                elif predicted_value < target_threshold:

                    self.log(f"Target value {predicted_value:.3f} need to reach the threshold {target_threshold}")
                    self.log("Calculating gradients to improve the target value...")
                    
                    # Initialize array to store our approximate gradients
                    approx_gradients = np.zeros(len(self.X_scaled[0]))
                    
                    # Calculate finite difference approximation of gradients
                    epsilon = 10  # Small perturbation value
                    
                    self.X_plus = self.X_scaled.copy()
                    self.X_minus = self.X_scaled.copy()

                    for i in range(len(self.X_scaled[0])):                    
                        # Apply small perturbation to only the i-th feature
                        self.X_plus[0, i] += epsilon
                        self.X_minus[0, i] -= epsilon

                        #print(f'X_plus {self.X_plus[0, i]}')
                        #print(f'X_scaled {self.X_scaled[0, i]}')
                        #print(f'X_minus {self.X_minus[0, i]}')
                        
                        # Ensure the changes were applied correctly (for debugging)
                        # print(f"Feature {i}: Original={X_scaled[0, i]}, Plus={X_plus[0, i]}, Minus={X_minus[0, i]}")
                        
                        # Get predictions for perturbed inputs
                        with torch.no_grad():
                            pred_plus = self.model.predict(self.X_plus)
                            pred_minus = self.model.predict(self.X_minus)
                            #print(f'Pred plus {pred_plus}')
                            #print(f'Pred minus {pred_minus}')
                        
                        # Calculate approximate gradient using central difference
                        approx_gradients[i] = (pred_plus - pred_minus) / (2 * epsilon)

                    self.log("Calculated sensitivity for each parameter:")
                    for i, grad in enumerate(approx_gradients):
                        self.log(f"Parameter {i+1}: {grad:.6f}")
                    
                    # Calculate step sizes for each parameter
                    gradient_step = self.gradient_step.value()
                    step_sizes = 1 * gradient_step * np.sign(approx_gradients)  # Negative step to reduce the target
                    
                    self.log("Applying adjustments to output parameters:")
                    
                    required_outputs = []

                    # Apply the changes to the bidirectional outputs
                    for i, conn in enumerate(analog_bidirectional):
                        input_tag = conn[0]
                        input_DB_number = str(conn[1])
                        input_signal_min, input_signal_max = float(conn[2]), float(conn[3])
                        input_actual_min, input_actual_max = float(conn[4]), float(conn[5])
                        offset_input = float(conn[12]) ########################################
                        
                        output_tag = conn[6]
                        output_DB_number = str(conn[7])
                        output_signal_min, output_signal_max = float(conn[8]), float(conn[9])
                        output_actual_min, output_actual_max = float(conn[10]), float(conn[11])
                        offset_output = float(conn[13])  ########################################

                        input_memory_tag, input_memory_pin, output_memory_tag, output_memory_pin = conn[14:]
                        input_memory_tag, input_memory_pin, output_memory_tag, output_memory_pin =\
                        input_memory_tag, str(input_memory_pin), output_memory_tag, str(output_memory_pin)

                        """
                        # We can use this for direct pin numbers
                        # Read current value
                        raw_bytes = self.plc_client.read_area(Areas.PE, 0, input_pin, 2)
                        current_raw = struct.unpack(">h", raw_bytes)[0]
                        
                        # Scale to actual value
                        current_actual = ((current_raw) / (27648)) * (output_actual_max - output_actual_min) + output_actual_min + offset_input
                        """

                        input_db_number, input_offset, data_type = self.parse_db_address(input_DB_number)
                        current_actual = self.plc_client.read_area(Areas.DB, input_db_number, input_offset, 4)
                        current_actual = get_real(current_actual, 0)

                        # Checking the memory value
                        not_controled_manually = 1
                        status = False
                        if input_memory_pin:
                            input_db_number_memory, input_offset_memory, byte_offset, data_type = self.parse_db_address(input_memory_pin)
                            memory = self.plc_client.read_area(Areas.DB, input_db_number_memory, input_offset_memory, 1)
                            memory = get_bool(memory, 0, byte_offset)

                            """byte_str, bit_str = input_memory_pin.split(".")
                            byte_address = int(byte_str)
                            bit_number = int(bit_str)
                            # Read 1 byte from the specified memory byte
                            memory = self.plc_client.read_area(Areas.MK, 0, byte_address, 1)
                            status = get_bool(memory, 0, bit_number)"""

                            # Get the status of the specific bit
                            
                            if memory == 0:
                                status = False
                            else:
                                status == True

                            if status:
                                not_controled_manually = 0
                            else:
                                not_controled_manually = 1

                        # Apply gradient step
                        new_actual = current_actual + step_sizes[i] * (output_actual_max - output_actual_min) *\
                                    not_controled_manually * self.inspection_mode_off
                        
                        new_actual -= offset_output
                        
                        # Ensure within bounds
                        if new_actual < output_actual_min:
                            new_actual = output_actual_min
                        elif new_actual > output_actual_max:
                            new_actual = output_actual_max

                        # added the predicted and new required outputs in to this list
                        required_outputs.append(new_actual)

                        # Create a buffer for the DINT value (4 bytes)
                        buffer = bytearray(4)
                        set_real(buffer, 0, new_actual)
                        output_db_number, output_offset, data_type = self.parse_db_address(output_DB_number)
                        if self.inspection_mode_off:
                            self.plc_client.write_area(Areas.DB, output_db_number, output_offset, buffer)


                        """
                        # We can use this method to dircet pin outputs
                        # Scale back to signal range
                        new_raw = int(((new_actual - offset_output - output_actual_min) / (output_actual_max - output_actual_min)) * (27648) + 0)
                        
                        # Write back to PLC
                        new_bytes = struct.pack(">h", new_raw)

                        # When the Inspection mode is on this output values should not effect to the operation
                        if self.inspection_mode_off:
                            self.plc_client.write_area(Areas.PA, 0, output_pin, new_bytes)
                        """
                        
                        # Update table
                        table_row = len(analog_input_only) + i
                        self.current_values_table.setItem(table_row, 2, QTableWidgetItem(f"{new_actual:.3f}"))
                        
                        self.log(f"Adjusted {output_tag}: {current_actual:.3f} → {new_actual:.3f}")
                    
                    # Prepare input data for the model                 
                    X_out = np.array(required_outputs).reshape(1, -1)                                  

                    # Scale the input data if scaler is available                 
                    if self.scaler:                     
                        X_scaled_out = self.scaler.transform(X_out)                 
                    else:                     
                        X_scaled_out = X_out                          

                    # Make prediction                 
                    with torch.no_grad():                     
                        prediction = self.model.predict(X_scaled_out)                                  

                    # Extract the predicted value from the array and format it
                    prediction_value = prediction[0] if isinstance(prediction, np.ndarray) else prediction

                    # One input value
                    x_val = prediction_value

                    # Convert to PyTorch tensor and reshape to match (batch_size, input_size)
                    x_tensor = torch.tensor([[x_val]], dtype=torch.float32)

                    # Make prediction
                    self.simple_model.eval()
                    with torch.no_grad():
                        prediction = self.simple_model(x_tensor)

                    # Get the scalar result
                    prediction_value = prediction.item()

                    formatted_prediction = f"{float(prediction_value):.3f}"


                    # Display the predicted value in the value table in the output column                 
                    self.current_values_table.setItem(0, 2, QTableWidgetItem(formatted_prediction))
                    
                    self.log(f"All outputs adjusted. Goal is to improve the target from {predicted_value:.3f} to above {target_goal}")
                
                else:
                    self.log(f"Target value {predicted_value:.3f} is below threshold {target_threshold}. No adjustment needed.")
                    
                    # Still update the table's output column to show current values
                    for i, conn in enumerate(analog_bidirectional):
                        input_tag = conn[0]
                        input_DB_number = str(conn[1])
                        input_signal_min, input_signal_max = conn[3], conn[2]
                        input_actual_min, input_actual_max = conn[5], conn[4]
                        offset_input = conn[12]   ########################################
                        output_tag = conn[6]
                        output_DN_number = str(conn[7])
                        output_signal_min, output_signal_max = conn[9], conn[8]
                        output_actual_min, output_actual_max = conn[11], conn[10]
                        offset_output = conn[13]   ########################################
                        input_memory_tag, input_memory_pin, output_memory_tag, output_memory_pin = conn[14:]

                        """# Read current value
                        raw_bytes = self.plc_client.read_area(Areas.PA, 0, output_pin, 2)
                        current_raw = struct.unpack(">h", raw_bytes)[0]

                        print(offset_input)
                        print(offset_output)
                        
                        # Scale to actual value
                        current_actual = ((current_raw - output_signal_min) / (output_signal_max - output_signal_min)) * (output_actual_max - output_actual_min) + output_actual_min + offset_input
                        """
                        input_db_number, input_offset, data_type = self.parse_db_address(input_DB_number)
                        current_actual = self.plc_client.read_area(Areas.DB, input_db_number, input_offset, 4)
                        current_actual = get_real(current_actual, 0)
                        current_actual += offset_input
                        
                        # Update table
                        table_row = len(analog_input_only) + i
                        self.current_values_table.setItem(table_row, 2, QTableWidgetItem(f"{current_actual:.3f}"))
            
            elif target_goal < target_threshold:
                self.log("✅ You have activated the optimal Range Mode to up wards .....")
                self.log("This mode will activate if the predicted value exceeds the target Threshold...")

                if predicted_value >= target_threshold:
                    self.exceeded_target_from_high = True

                if self.exceeded_target_from_high:
                    self.log(f"Target value {predicted_value:.3f} exceeds threshold {target_threshold}")
                    self.log("Calculating gradients to improve target value...")
                    
                    # Initialize array to store our approximate gradients
                    approx_gradients = np.zeros(len(self.X_scaled[0]))
                    
                    # Calculate finite difference approximation of gradients
                    epsilon = 10  # Small perturbation value

                    # Create deep copies for perturbation
                    self.X_plus = self.X_scaled.copy()
                    self.X_minus = self.X_scaled.copy()

                    for i in range(len(self.X_scaled[0])):
                        # Apply small perturbation to only the i-th feature
                        self.X_plus[0, i] += epsilon
                        self.X_minus[0, i] -= epsilon

                        #print(f'X_plus {self.X_plus[0, i]}')
                        #print(f'X_scaled {self.X_scaled[0, i]}')
                        #print(f'X_minus {self.X_minus[0, i]}')
                        
                        # Ensure the changes were applied correctly (for debugging)
                        # print(f"Feature {i}: Original={X_scaled[0, i]}, Plus={X_plus[0, i]}, Minus={X_minus[0, i]}")
                        
                        # Get predictions for perturbed inputs
                        # Make prediction
                        with torch.no_grad():
                            pred_plus = self.model.predict(self.X_plus)
                            pred_minus = self.model.predict(self.X_minus)
                            #print(f'Pred plus {pred_plus}')
                            #print(f'Pred minus {pred_minus}')
                        
                        # Calculate approximate gradient using central difference
                        approx_gradients[i] = (pred_plus - pred_minus) / (2 * epsilon)

                    self.log("Calculated sensitivity for each parameter:")
                    for i, grad in enumerate(approx_gradients):
                        self.log(f"Parameter {i+1}: {grad:.6f}")
                    
                    # Calculate step sizes for each parameter
                    gradient_step = self.gradient_step.value()
                    step_sizes = 1 * gradient_step * np.sign(approx_gradients)  # Negative step to improve the target
                
                    self.log("Applying adjustments to output parameters:")
                    
                    # this list is the list that we need to store the required output values
                    required_outputs = []

                    # Apply the changes to the bidirectional outputs
                    for i, conn in enumerate(analog_bidirectional):
                        input_tag = conn[0]
                        input_DB_number = str(conn[1])
                        input_signal_min, input_signal_max = float(conn[2]), float(conn[3])
                        input_actual_min, input_actual_max = float(conn[4]), float(conn[5])
                        offset_input = float(conn[12]) ########################################
                        
                        output_tag = conn[6]
                        output_DB_number = str(conn[7])
                        output_signal_min, output_signal_max = float(conn[8]), float(conn[9])
                        output_actual_min, output_actual_max = float(conn[10]), float(conn[11])
                        offset_output = float(conn[13])  ########################################

                        input_memory_tag, input_memory_pin, output_memory_tag, output_memory_pin = conn[14:]
                        input_memory_tag, input_memory_pin, output_memory_tag, output_memory_pin =\
                        input_memory_tag, str(input_memory_pin), output_memory_tag, str(output_memory_pin)
                        
                        """
                        # Read current value
                        raw_bytes = self.plc_client.read_area(Areas.PE, 0, input_pin, 2)
                        current_raw = struct.unpack(">h", raw_bytes)[0]
                        print(offset_input)
                        print(offset_output)
                        
                        # Scale to actual value
                        current_actual = (current_raw / 27648) * (output_actual_max - output_actual_min) + output_actual_min + offset_input
                        """
                        input_db_number, input_offset, data_type = self.parse_db_address(input_DB_number)
                        current_actual = self.plc_client.read_area(Areas.DB, input_db_number, input_offset, 4)
                        current_actual = get_real(current_actual, 0)
                        current_actual += offset_input
                        
                        # Checking the memory value
                        not_controled_manually = 1
                        status = False
                        if input_memory_pin:
                            input_db_number_memory, input_offset_memory, byte_offset, data_type = self.parse_db_address(input_memory_pin)
                            memory = self.plc_client.read_area(Areas.DB, input_db_number_memory, input_offset_memory, 1)
                            memory = get_bool(memory, 0, byte_offset)
                            """byte_str, bit_str = input_memory_pin.split(".")
                            byte_address = int(byte_str)
                            bit_number = int(bit_str)
                            # Read 1 byte from the specified memory byte
                            memory = self.plc_client.read_area(Areas.MK, 0, byte_address, 1)
                            status = get_bool(memory, 0, bit_number)"""
                            
                            # Get the status of the specific bit
                            
                            if memory == 0:
                                status = False
                            else:
                                status == True


                            if status:
                                not_controled_manually = 0
                            else:
                                not_controled_manually = 1


                        # Apply gradient step
                        new_actual = current_actual - step_sizes[i] * (output_actual_max - output_actual_min) *\
                                    not_controled_manually * self.inspection_mode_off
                        
                        new_actual -= offset_output
                        
                        # Ensure within bounds
                        if new_actual < output_actual_min:
                            new_actual = output_actual_min
                        elif new_actual > output_actual_max:
                            new_actual = output_actual_max

                        # added the predicted and new required outputs in to this list
                        required_outputs.append(new_actual)

                        # Create a buffer for the DINT value (4 bytes)
                        buffer = bytearray(4)
                        set_real(buffer, 0, new_actual)
                        output_db_number, output_offset, data_type = self.parse_db_address(output_DB_number)
                        if self.inspection_mode_off:
                            self.plc_client.write_area(Areas.DB, output_db_number, output_offset, buffer)

                        """
                        # We can use this one when dirctly write in to the pin
                        # Scale back to signal range
                        new_raw = int(((new_actual - offset_output - output_actual_min) / (output_actual_max - output_actual_min)) * (27648) + 0)
                        
                        # Write back to PLC
                        new_bytes = struct.pack(">h", new_raw)

                        # When the Inspection mode is on this output values should not effect to the operation
                        if self.inspection_mode_off:
                            self.plc_client.write_area(Areas.PA, 0, output_pin, new_bytes)
                        """

                        
                        # Update table
                        table_row = len(analog_input_only) + i
                        self.current_values_table.setItem(table_row, 2, QTableWidgetItem(f"{new_actual:.3f}"))
                        
                        self.log(f"Adjusted {output_tag}: {current_actual:.3f} → {new_actual:.3f}")

                    # Prepare input data for the model
                    # Prepare input data for the model                 
                    X_out = np.array(required_outputs).reshape(1, -1)                                  

                    # Scale the input data if scaler is available                 
                    if self.scaler:                     
                        X_scaled_out = self.scaler.transform(X_out)                 
                    else:                     
                        X_scaled_out = X_out                          

                    # Make prediction                 
                    with torch.no_grad():                     
                        prediction = self.model.predict(X_scaled_out)                                  

                    # Extract the predicted value from the array and format it
                    prediction_value = prediction[0] if isinstance(prediction, np.ndarray) else prediction

                    # One input value
                    x_val = prediction_value

                    # Convert to PyTorch tensor and reshape to match (batch_size, input_size)
                    x_tensor = torch.tensor([[x_val]], dtype=torch.float32)

                    # Make prediction
                    self.simple_model.eval()
                    with torch.no_grad():
                        prediction = self.simple_model(x_tensor)

                    # Get the scalar result
                    prediction_value = prediction.item()

                    formatted_prediction = f"{float(prediction_value):.3f}"

    
                    # Display the predicted value in the value table in the output column                 
                    self.current_values_table.setItem(0, 2, QTableWidgetItem(formatted_prediction))

                    self.log(f"All outputs adjusted. Goal is to reduce target from {predicted_value:.3f} to below {target_goal}")
                
                    if predicted_value <= target_goal:
                        self.exceeded_target_from_high = False

            elif target_goal > target_threshold:
                self.log("✅ You have activated the optimal Range Mode to down wards .....")
                self.log("This mode will activate if the predicted value is getting leeser than the target Threshold...")
                if predicted_value <= target_threshold:
                    self.exceeded_target_from_low = True

                if self.exceeded_target_from_low:

                    self.log(f"Target value {predicted_value:.3f} need to reach the threshold {target_threshold}")
                    self.log("Calculating gradients to reduce the target value...")
                    
                    # Initialize array to store our approximate gradients
                    approx_gradients = np.zeros(len(self.X_scaled[0]))
                    
                    # Calculate finite difference approximation of gradients
                    epsilon = 10  # Small perturbation value
                    
                    self.X_plus = self.X_scaled.copy()
                    self.X_minus = self.X_scaled.copy()

                    for i in range(len(self.X_scaled[0])):                    
                        # Apply small perturbation to only the i-th feature
                        self.X_plus[0, i] += epsilon
                        self.X_minus[0, i] -= epsilon

                        #print(f'X_plus {self.X_plus[0, i]}')
                        #print(f'X_scaled {self.X_scaled[0, i]}')
                        #print(f'X_minus {self.X_minus[0, i]}')
                        
                        # Ensure the changes were applied correctly (for debugging)
                        # print(f"Feature {i}: Original={X_scaled[0, i]}, Plus={X_plus[0, i]}, Minus={X_minus[0, i]}")
                        
                        # Get predictions for perturbed inputs
                        with torch.no_grad():
                            pred_plus = self.model.predict(self.X_plus)
                            pred_minus = self.model.predict(self.X_minus)
                            #print(f'Pred plus {pred_plus}')
                            #print(f'Pred minus {pred_minus}')
                        
                        # Calculate approximate gradient using central difference
                        approx_gradients[i] = (pred_plus - pred_minus) / (2 * epsilon)

                    self.log("Calculated sensitivity for each parameter:")
                    for i, grad in enumerate(approx_gradients):
                        self.log(f"Parameter {i+1}: {grad:.6f}")
                    
                    # Calculate step sizes for each parameter
                    gradient_step = self.gradient_step.value()
                    step_sizes = 1 * gradient_step * np.sign(approx_gradients)  # Negative step to reduce the target
                    
                    self.log("Applying adjustments to output parameters:")
                    
                    required_outputs = []

                    # Apply the changes to the bidirectional outputs
                    for i, conn in enumerate(analog_bidirectional):
                        input_tag = conn[0]
                        input_DB_number = str(conn[1])
                        input_signal_min, input_signal_max = float(conn[2]), float(conn[3])
                        input_actual_min, input_actual_max = float(conn[4]), float(conn[5])
                        offset_input = float(conn[12]) ########################################
                        
                        output_tag = conn[6]
                        output_DB_number = str(conn[7])
                        output_signal_min, output_signal_max = float(conn[8]), float(conn[9])
                        output_actual_min, output_actual_max = float(conn[10]), float(conn[11])
                        offset_output = float(conn[13])  ########################################

                        input_memory_tag, input_memory_pin, output_memory_tag, output_memory_pin = conn[14:]
                        input_memory_tag, input_memory_pin, output_memory_tag, output_memory_pin =\
                        input_memory_tag, str(input_memory_pin), output_memory_tag, str(output_memory_pin)

                        """
                        # We can use this for direct pin numbers
                        # Read current value
                        raw_bytes = self.plc_client.read_area(Areas.PE, 0, input_pin, 2)
                        current_raw = struct.unpack(">h", raw_bytes)[0]
                        
                        # Scale to actual value
                        current_actual = ((current_raw) / (27648)) * (output_actual_max - output_actual_min) + output_actual_min + offset_input
                        """

                        input_db_number, input_offset, data_type = self.parse_db_address(input_DB_number)
                        current_actual = self.plc_client.read_area(Areas.DB, input_db_number, input_offset, 4)
                        current_actual = get_real(current_actual, 0)

                        # Checking the memory value
                        not_controled_manually = 1
                        status = False
                        if input_memory_pin:
                            input_db_number_memory, input_offset_memory, byte_offset, data_type = self.parse_db_address(input_memory_pin)
                            memory = self.plc_client.read_area(Areas.DB, input_db_number_memory, input_offset_memory, 1)
                            memory = get_bool(memory, 0, byte_offset)

                            """byte_str, bit_str = input_memory_pin.split(".")
                            byte_address = int(byte_str)
                            bit_number = int(bit_str)
                            # Read 1 byte from the specified memory byte
                            memory = self.plc_client.read_area(Areas.MK, 0, byte_address, 1)
                            status = get_bool(memory, 0, bit_number)"""
                            
                            # Get the status of the specific bit
                            if memory == 0:
                                status = False
                            else:
                                status == True

                            if status:
                                not_controled_manually = 0
                            else:
                                not_controled_manually = 1

                        # Apply gradient step
                        new_actual = current_actual + step_sizes[i] * (output_actual_max - output_actual_min) *\
                                    not_controled_manually * self.inspection_mode_off
                        
                        new_actual -= offset_output
                        
                        # Ensure within bounds
                        if new_actual < output_actual_min:
                            new_actual = output_actual_min
                        elif new_actual > output_actual_max:
                            new_actual = output_actual_max

                        # added the predicted and new required outputs in to this list
                        required_outputs.append(new_actual)

                        # Create a buffer for the DINT value (4 bytes)
                        buffer = bytearray(4)
                        set_real(buffer, 0, new_actual)
                        output_db_number, output_offset, data_type = self.parse_db_address(output_DB_number)
                        if self.inspection_mode_off:
                            self.plc_client.write_area(Areas.DB, output_db_number, output_offset, buffer)


                        """
                        # We can use this method to dircet pin outputs
                        # Scale back to signal range
                        new_raw = int(((new_actual - offset_output - output_actual_min) / (output_actual_max - output_actual_min)) * (27648) + 0)
                        
                        # Write back to PLC
                        new_bytes = struct.pack(">h", new_raw)

                        # When the Inspection mode is on this output values should not effect to the operation
                        if self.inspection_mode_off:
                            self.plc_client.write_area(Areas.PA, 0, output_pin, new_bytes)
                        """
                        
                        # Update table
                        table_row = len(analog_input_only) + i
                        self.current_values_table.setItem(table_row, 2, QTableWidgetItem(f"{new_actual:.3f}"))
                        
                        self.log(f"Adjusted {output_tag}: {current_actual:.3f} → {new_actual:.3f}")
                    
                    # Prepare input data for the model                 
                    X_out = np.array(required_outputs).reshape(1, -1)                                  

                    # Scale the input data if scaler is available                 
                    if self.scaler:                     
                        X_scaled_out = self.scaler.transform(X_out)                 
                    else:                     
                        X_scaled_out = X_out                          

                    # Make prediction                 
                    with torch.no_grad():                     
                        prediction = self.model.predict(X_scaled_out)                                  

                    # Extract the predicted value from the array and format it
                    prediction_value = prediction[0] if isinstance(prediction, np.ndarray) else prediction

                    # One input value
                    x_val = prediction_value

                    # Convert to PyTorch tensor and reshape to match (batch_size, input_size)
                    x_tensor = torch.tensor([[x_val]], dtype=torch.float32)

                    # Make prediction
                    self.simple_model.eval()
                    with torch.no_grad():
                        prediction = self.simple_model(x_tensor)

                    # Get the scalar result
                    prediction_value = prediction.item()

                    formatted_prediction = f"{float(prediction_value):.3f}"

                    
                    # Display the predicted value in the value table in the output column                 
                    self.current_values_table.setItem(0, 2, QTableWidgetItem(formatted_prediction))
                    
                    self.log(f"All outputs adjusted. Goal is to improve the target from {predicted_value:.3f} to above {target_goal}")

                    if predicted_value >= target_goal:
                        self.exceeded_target_from_low = False
                
            # Check if we've reached our goal
            if predicted_value == target_goal:
                self.log(f"✅ SUCCESS: Target value {predicted_value:.3f} is below goal {target_goal}")
                self.progress_bar.setValue(100)

            elif target_threshold != target_goal:
                self.log(f"Progress right now: {predicted_value:.3f}")
                self.log("IF Predicted value reaches Target Threshold, Below Action will take")
                self.log(f"Action: {target_threshold} → {target_goal} (goal) if Predicted value reaches Target Threshold")
                # Calculate progress percentage (from threshold to goal)
                if predicted_value >= target_threshold:
                    progress = 0  # Above threshold
                else:
                    progress = ((target_threshold - predicted_value) / (target_threshold - target_goal)) * 100
                    if progress > 100:
                        progress = 100
                
                self.progress_bar.setValue(int(progress))
            
        except Exception as e:
            self.log(f"❌ Error in control loop: {str(e)}")
            self.log(f"Error details: {traceback.format_exc()}")
            self.stop_control()