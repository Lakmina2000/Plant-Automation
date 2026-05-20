import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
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

class CustomModelTraining():
    def __init__(self):
        # Explicitly target the NVIDIA RTX 3050 GPU (device 1)
        if torch.cuda.is_available():
            self.device = torch.device("cuda:1")  # Use GPU 1 (your RTX 3050)
            #self.log_signal.emit(f"Using GPU: {torch.cuda.get_device_name(1)}")
        else:
            self.device = torch.device("cpu")
            #self.log_signal.emit("GPU not available. Using CPU.")
        #self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

    # Function to load dataset and drop Nan values
    def load_data(self, file_path):
        df = pd.read_csv(file_path)
        df = df.dropna(how='any')
        return df
    
    # Function to get the all headings of the dataframe
    def get_dataframe_headings(self, df):
        """
        Returns all column names of the given DataFrame.
        
        Parameters:
        df (pd.DataFrame): The input DataFrame
        
        Returns:
        list: A list of column names
        """
        return df.columns.tolist()
    
    
    # Function to preprocess data (split and normalize)
    def preprocess_data(self, df, target_column, independent_columns):
        """
        Preprocess data by splitting into training and testing sets and normalizing.

        Parameters:
            df (DataFrame): The input dataset.
            target_column (str): The name of the dependent variable (target).
            independent_columns (list): A list of independent variable column names.

        Returns:
            train_loader (DataLoader): DataLoader for training data
            test_loader (DataLoader): DataLoader for testing data
            scaler (StandardScaler): Fitted scaler for future transformations.
        """
        # Extract independent and dependent variables
        X = df[independent_columns].values
        y = df[target_column].values.reshape(-1, 1)  # Reshape for PyTorch

        # Split dataset into training (80%) and testing (20%) sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Normalize features using StandardScaler
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train)
        X_test_tensor = torch.FloatTensor(X_test)
        y_test_tensor = torch.FloatTensor(y_test)

        # Create TensorDatasets
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

        # Create DataLoaders
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

        return train_loader, test_loader, X_test_tensor, y_test_tensor, scaler


    # Function to build model
    def build_model(self, input_shape):
        model = DNNModel(input_shape)
        model = model.to(self.device)
        
        # Print model summary
        print(model)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total parameters: {total_params}")
        
        return model
    
    # Function to train model
    def train_model(self, model, train_loader, test_loader, epochs=100):
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters())
        
        history = {'train_loss': [], 'val_loss': [], 'val_mae': []}
        
        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                # Zero the parameter gradients
                optimizer.zero_grad()
                
                # Forward pass
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                # Backward pass and optimize
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item() * inputs.size(0)
            
            # Calculate average losses
            train_loss = train_loss / len(train_loader.dataset)
            history['train_loss'].append(train_loss)
            
            # Validation
            val_loss, val_mae = self.evaluate_model(model, test_loader)
            history['val_loss'].append(val_loss)
            history['val_mae'].append(val_mae)
            
            if (epoch + 1) % 10 == 0:
                print(f'Epoch {epoch+1}/{epochs}, '
                      f'Train Loss: {train_loss:.4f}, '
                      f'Val Loss: {val_loss:.4f}, '
                      f'Val MAE: {val_mae:.4f}')
        
        return history
    
    # Function to evaluate model
    def evaluate_model(self, model, test_loader):
        model.eval()
        criterion = nn.MSELoss()
        mae_criterion = nn.L1Loss()
        
        val_loss = 0.0
        val_mae = 0.0
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = model(inputs)
                
                # Calculate MSE loss
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
                
                # Calculate MAE
                mae = mae_criterion(outputs, targets)
                val_mae += mae.item() * inputs.size(0)
        
        val_loss = val_loss / len(test_loader.dataset)
        val_mae = val_mae / len(test_loader.dataset)
        
        return val_loss, val_mae
    
    # Function to evaluate model on test set
    def evaluate_final_model(self, model, X_test_tensor, y_test_tensor):
        model.eval()
        with torch.no_grad():
            X_test_tensor = X_test_tensor.to(self.device)
            y_test_tensor = y_test_tensor.to(self.device)
            
            y_pred = model(X_test_tensor)
            test_mae = nn.L1Loss()(y_pred, y_test_tensor).item()
            test_mse = nn.MSELoss()(y_pred, y_test_tensor).item()
        
        print(f"Test Mean Absolute Error: {test_mae}")
        print(f"Test Mean Squared Error: {test_mse}")
        return test_mse, test_mae
    
    # Function to make predictions
    def make_predictions(self, model, X_test_tensor):
        model.eval()
        with torch.no_grad():
            X_test_tensor = X_test_tensor.to(self.device)
            y_pred = model(X_test_tensor)
        
        return y_pred.cpu().numpy()
    
    # Function to save model with a specified path
    def save_model(self, model, model_name, save_path=None):
        # Save the model
        torch.save(model.state_dict(), save_path)
        print(f"{model_name}, Model saved at: {save_path}")
    
    # Function to load a saved model
    def load_model(self, input_shape, model_path):
        model = self.build_model(input_shape)
        model.load_state_dict(torch.load(model_path))
        model.eval()
        return model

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