import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import mlflow
import mlflow.pytorch
from itertools import product
import warnings
import json
import os
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)


class MLP(nn.Module):
    """Multi-Layer Perceptron with variable dimensions per layer"""
    def __init__(self, input_dim, hidden_dims, activation='relu', 
                 dropout_p=0.0, use_norm=False):
        """
        Args:
            input_dim: Input feature dimension
            hidden_dims: List of hidden layer dimensions (e.g., [128, 64, 32])
            activation: Activation function name
            dropout_p: Dropout probability
            use_norm: Whether to use batch normalization
        """
        super(MLP, self).__init__()
        
        layers = []
        current_dim = input_dim
        
        # Hidden layers with variable dimensions
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            
            if use_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            if activation == 'relu':
                layers.append(nn.ReLU())
            elif activation == 'sigmoid':
                layers.append(nn.Sigmoid())
            elif activation == 'elu':
                layers.append(nn.ELU())
            elif activation == 'leaky_relu':
                layers.append(nn.LeakyReLU())
            
            if dropout_p > 0:
                layers.append(nn.Dropout(dropout_p))
            
            current_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(current_dim, 1))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    def __init__(self, patience=20, min_delta=1e-6):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_model = None
    
    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_model = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.best_model = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0


def train_model(model, train_loader, val_loader, criterion, optimizer, 
                epochs, device, early_stopping):
    """Train the model with early stopping"""
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_X.size(0)
        
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_X.size(0)
        
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        
        # Early stopping check
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            break
    
    # Load best model
    model.load_state_dict(early_stopping.best_model)
    return model, train_losses, val_losses


def evaluate_model(model, data_loader, device):
    """Evaluate model and return predictions and targets"""
    model.eval()
    predictions = []
    targets = []
    
    with torch.no_grad():
        for batch_X, batch_y in data_loader:
            batch_X = batch_X.to(device)
            outputs = model(batch_X)
            predictions.append(outputs.cpu().numpy())
            targets.append(batch_y.numpy())
    
    predictions = np.concatenate(predictions, axis=0).flatten()
    targets = np.concatenate(targets, axis=0).flatten()
    
    rmse = np.sqrt(mean_squared_error(targets, predictions))
    mae = mean_absolute_error(targets, predictions)
    r2 = r2_score(targets, predictions)
    
    return rmse, mae, r2


def generate_hidden_dims_combinations(num_layers_list, hidden_dim_list):
    """
    Generate all possible combinations of hidden layer dimensions where each 
    subsequent layer has the same or smaller dimension (non-increasing).
    
    Args:
        num_layers_list: List of number of layers to try (e.g., [2, 3, 4])
        hidden_dim_list: List of dimensions to try for each layer (e.g., [32, 64, 128])
    
    Returns:
        List of tuples, each representing a valid hidden_dims configuration
        where dims[i] >= dims[i+1] for all i
    """
    all_combinations = []
    
    # Sort hidden_dim_list in descending order for easier filtering
    sorted_dims = sorted(hidden_dim_list, reverse=True)
    
    for num_layers in num_layers_list:
        # Generate all combinations of dimensions for this number of layers
        for dims in product(hidden_dim_list, repeat=num_layers):
            # Check if dimensions are non-increasing (each layer <= previous layer)
            is_valid = all(dims[i] >= dims[i+1] for i in range(len(dims)-1))
            
            if is_valid:
                all_combinations.append(dims)
    
    return all_combinations


def nested_cross_validation(X, y, params, device, outer_folds=5, inner_folds=5):
    """
    Perform nested cross-validation with 5-fold outer loop.
    
    Args:
        X: Features
        y: Labels
        params: Hyperparameters to evaluate
        device: torch device
        outer_folds: Number of outer CV folds (test folds)
        inner_folds: Number of inner CV folds (validation folds)
    
    Returns:
        List of test R² scores for each outer fold
    """
    outer_kfold = KFold(n_splits=outer_folds, shuffle=True, random_state=42)
    test_r2_scores = []
    
    print(f"\n{'='*80}")
    print(f"Starting {outer_folds}-Fold Nested Cross-Validation")
    print(f"{'='*80}")
    
    for outer_fold_idx, (trainval_idx, test_idx) in enumerate(outer_kfold.split(X)):
        print(f"\n--- Outer Fold {outer_fold_idx + 1}/{outer_folds} ---")
        
        # Split into train/val and test sets
        X_trainval, X_test = X[trainval_idx], X[test_idx]
        y_trainval, y_test = y[trainval_idx], y[test_idx]
        
        # Inner cross-validation for hyperparameter tuning
        inner_kfold = KFold(n_splits=inner_folds, shuffle=True, random_state=42)
        fold_results = []
        
        for inner_fold_idx, (train_idx, val_idx) in enumerate(inner_kfold.split(X_trainval)):
            # Split data
            X_train, X_val = X_trainval[train_idx], X_trainval[val_idx]
            y_train, y_val = y_trainval[train_idx], y_trainval[val_idx]
            
            # Standard scaling
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            
            # Convert to PyTorch tensors
            X_train_tensor = torch.FloatTensor(X_train_scaled)
            y_train_tensor = torch.FloatTensor(y_train)
            X_val_tensor = torch.FloatTensor(X_val_scaled)
            y_val_tensor = torch.FloatTensor(y_val)
            
            # Create data loaders
            train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
            
            train_loader = DataLoader(
                train_dataset, batch_size=params['batch_size'], shuffle=True
            )
            val_loader = DataLoader(
                val_dataset, batch_size=params['batch_size'], shuffle=False
            )
            
            # Initialize model
            input_dim = X_train_scaled.shape[1]
            model = MLP(
                input_dim=input_dim,
                hidden_dims=params['hidden_dims'],
                activation=params['activation'],
                dropout_p=params.get('dropout_p', 0.0),
                use_norm=params['use_norm']
            ).to(device)
            
            # Loss and optimizer
            criterion = nn.MSELoss()
            optimizer = optim.Adam(
                model.parameters(),
                lr=params['lr'],
                weight_decay=params['weight_decay']
            )
            
            # Early stopping
            early_stopping = EarlyStopping(patience=20)
            
            # Train model
            model, _, _ = train_model(
                model, train_loader, val_loader, criterion, optimizer,
                params['epochs'], device, early_stopping
            )
            
            # Evaluate
            _, _, val_r2 = evaluate_model(model, val_loader, device)
            fold_results.append(val_r2)
        
        # Average validation R² across inner folds
        avg_val_r2 = np.mean(fold_results)
        print(f"  Inner CV Average Validation R²: {avg_val_r2:.4f}")
        
        # Retrain on full train/val set and evaluate on test set
        scaler = StandardScaler()
        X_trainval_scaled = scaler.fit_transform(X_trainval)
        X_test_scaled = scaler.transform(X_test)
        
        X_trainval_tensor = torch.FloatTensor(X_trainval_scaled)
        y_trainval_tensor = torch.FloatTensor(y_trainval)
        X_test_tensor = torch.FloatTensor(X_test_scaled)
        y_test_tensor = torch.FloatTensor(y_test)
        
        trainval_dataset = TensorDataset(X_trainval_tensor, y_trainval_tensor)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
        
        trainval_loader = DataLoader(
            trainval_dataset, batch_size=params['batch_size'], shuffle=True
        )
        test_loader = DataLoader(
            test_dataset, batch_size=params['batch_size'], shuffle=False
        )
        
        # Initialize and train final model for this outer fold
        input_dim = X_trainval_scaled.shape[1]
        model = MLP(
            input_dim=input_dim,
            hidden_dims=params['hidden_dims'],
            activation=params['activation'],
            dropout_p=params.get('dropout_p', 0.0),
            use_norm=params['use_norm']
        ).to(device)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(
            model.parameters(),
            lr=params['lr'],
            weight_decay=params['weight_decay']
        )
        
        early_stopping = EarlyStopping(patience=20)
        
        model, _, _ = train_model(
            model, trainval_loader, trainval_loader, criterion, optimizer,
            params['epochs'], device, early_stopping
        )
        
        # Evaluate on test set
        test_rmse, test_mae, test_r2 = evaluate_model(model, test_loader, device)
        test_r2_scores.append(test_r2)
        
        print(f"  Test Set Performance:")
        print(f"    RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}, R²: {test_r2:.4f}")
        
        # Log to MLflow
        with mlflow.start_run(nested=True, run_name=f"outer_fold_{outer_fold_idx + 1}"):
            mlflow.log_param("outer_fold", outer_fold_idx + 1)
            mlflow.log_param("hidden_dims", str(params['hidden_dims']))
            mlflow.log_param("num_layers", len(params['hidden_dims']))
            mlflow.log_param("batch_size", params['batch_size'])
            mlflow.log_param("lr", params['lr'])
            mlflow.log_param("weight_decay", params['weight_decay'])
            mlflow.log_param("epochs", params['epochs'])
            mlflow.log_param("activation", params['activation'])
            mlflow.log_param("use_norm", params['use_norm'])
            mlflow.log_param("dropout_p", params.get('dropout_p', 0.0))
            
            mlflow.log_metric("avg_val_r2", avg_val_r2)
            mlflow.log_metric("test_rmse", test_rmse)
            mlflow.log_metric("test_mae", test_mae)
            mlflow.log_metric("test_r2", test_r2)
            
            # Create input example and signature for model logging
            sample_input = X_trainval_tensor[:1].cpu().numpy()
            
            # Log model with signature
            signature = mlflow.models.infer_signature(
                sample_input, 
                model(X_trainval_tensor[:1].to(device)).detach().cpu().numpy()
            )
            
            mlflow.pytorch.log_model(
                model, 
                artifact_path=f"model_fold_{outer_fold_idx + 1}",
                signature=signature,
                input_example=sample_input
            )
    
    print(f"\n{'='*80}")
    print(f"Nested CV Results:")
    print(f"{'='*80}")
    for i, r2 in enumerate(test_r2_scores):
        print(f"Fold {i+1} Test R²: {r2:.4f}")
    print(f"Mean Test R²: {np.mean(test_r2_scores):.4f} ± {np.std(test_r2_scores):.4f}")
    print(f"{'='*80}")
    
    return test_r2_scores


def tune_mlp_nested_cv(X_trainval, y_trainval, device, param_grid):
    """Tune MLP hyperparameters using nested cross-validation with random search"""
    print(f"\n{'='*80}")
    print(f"Tuning MLP with Nested Cross-Validation")
    print(f"{'='*80}")
    
    # Generate hidden dimensions combinations
    hidden_dims_combinations = generate_hidden_dims_combinations(
        param_grid['num_layers'],
        param_grid['hidden_dim']
    )
    
    print(f"\nTotal hidden_dims combinations: {len(hidden_dims_combinations)}")
    
    # Generate parameter combinations (excluding num_layers and hidden_dim)
    other_params = {k: v for k, v in param_grid.items() 
                   if k not in ['num_layers', 'hidden_dim']}
    
    param_combinations = []
    keys = list(other_params.keys())
    values = [other_params[k] for k in keys]
    
    for combo in product(*values):
        param_dict = dict(zip(keys, combo))
        param_combinations.append(param_dict)
    
    # Combine with hidden_dims
    all_param_combinations = []
    for hidden_dims in hidden_dims_combinations:
        for params in param_combinations:
            full_params = params.copy()
            full_params['hidden_dims'] = hidden_dims
            all_param_combinations.append(full_params)
    
    total_combinations = len(all_param_combinations)
    print(f"Total parameter combinations: {total_combinations}")
    
    # Random sampling if too many combinations
    max_trials = 50  # Adjust based on computational budget
    if total_combinations > max_trials:
        print(f"Randomly sampling {max_trials} combinations...")
        np.random.shuffle(all_param_combinations)
        all_param_combinations = all_param_combinations[:max_trials]
    
    # Track best configuration
    best_mean_r2 = -float('inf')
    best_params = None
    best_test_r2_scores = None
    
    # Evaluate each parameter combination
    for idx, params in enumerate(all_param_combinations):
        print(f"\n[{idx+1}/{len(all_param_combinations)}] Testing configuration:")
        print(f"  hidden_dims: {params['hidden_dims']}")
        print(f"  batch_size: {params['batch_size']}, lr: {params['lr']}")
        print(f"  activation: {params['activation']}, use_norm: {params['use_norm']}")
        
        with mlflow.start_run(nested=True, run_name=f"config_{idx+1}"):
            # Log configuration
            mlflow.log_param("config_id", idx + 1)
            mlflow.log_param("hidden_dims", str(params['hidden_dims']))
            mlflow.log_param("num_layers", len(params['hidden_dims']))
            
            # Perform nested cross-validation
            test_r2_scores = nested_cross_validation(
                X_trainval, y_trainval, params, device,
                outer_folds=5, inner_folds=5
            )
            
            mean_r2 = np.mean(test_r2_scores)
            std_r2 = np.std(test_r2_scores)
            
            # Log summary metrics
            mlflow.log_metric("mean_test_r2", mean_r2)
            mlflow.log_metric("std_test_r2", std_r2)
            
            # Update best configuration
            if mean_r2 > best_mean_r2:
                best_mean_r2 = mean_r2
                best_params = params.copy()
                best_test_r2_scores = test_r2_scores.copy()
                print(f"  *** New best configuration! Mean R²: {mean_r2:.4f} ***")
    
    print(f"\n{'='*80}")
    print(f"Best Configuration Found:")
    print(f"{'='*80}")
    print(f"hidden_dims: {best_params['hidden_dims']}")
    print(f"batch_size: {best_params['batch_size']}")
    print(f"lr: {best_params['lr']}")
    print(f"weight_decay: {best_params['weight_decay']}")
    print(f"activation: {best_params['activation']}")
    print(f"use_norm: {best_params['use_norm']}")
    print(f"Mean Test R²: {best_mean_r2:.4f} ± {np.std(best_test_r2_scores):.4f}")
    
    return {
        'params': best_params,
        'mean_test_r2': best_mean_r2,
        'std_test_r2': np.std(best_test_r2_scores),
        'test_r2_scores': best_test_r2_scores
    }


def run_experiment(file_dir, embedding_name):
    """Run complete experiment for a given embedding"""
    print("\n" + "="*100)
    print(f"STARTING EXPERIMENT: {embedding_name.upper()} - MLP with Nested CV")
    print("="*100)
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Setup paths
    data_dir = f"{file_dir}/data_pH/{embedding_name}_training_data"
    features_path = f"{data_dir}/{embedding_name}_features.npy"
    labels_path = f"{data_dir}/{embedding_name}_labels.npy"

    # Create MLflow directory
    mlflow_dir = f"mlruns_{embedding_name}_mlp_nested_cv"
    os.makedirs(mlflow_dir, exist_ok=True)
    
    # Setup MLflow
    mlflow.set_tracking_uri(mlflow_dir)
    mlflow.set_experiment(f"{embedding_name}_mlp_nested_cv")
    
    # Load data
    print(f"\nLoading data from {data_dir}...")
    X = np.load(features_path)
    y = np.load(labels_path)
    print(f"Data shape: X={X.shape}, y={y.shape}")
    
    # Ensure y is 2D
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    
    print(f"Total dataset size: {X.shape[0]} samples")
    
    # Define hyperparameter grid with variable layer dimensions
    param_grid = {
        'num_layers': [2, 3, 4, 5],
        'hidden_dim': [32, 64, 128, 256, 512],  # Each layer can be any of these
        'batch_size': [32, 64, 128],
        'lr': [1e-3, 1e-4],
        'weight_decay': [0.0, 1e-4, 1e-3],
        'epochs': [20, 50],
        'activation': ['relu', 'sigmoid'],
        'use_norm': [True, False],
        'dropout_p': [0.0, 0.1, 0.2]
    }
    
    # Start MLflow run for the entire experiment
    with mlflow.start_run(run_name=f"{embedding_name}_nested_cv_experiment"):
        mlflow.set_tag("experiment_type", "nested_cross_validation")
        mlflow.set_tag("embedding_name", embedding_name)
        
        # Tune hyperparameters using nested CV on entire dataset
        best_result = tune_mlp_nested_cv(
            X, y, device, param_grid
        )
        
        # Log best results
        mlflow.log_param("best_hidden_dims", str(best_result['params']['hidden_dims']))
        mlflow.log_param("best_batch_size", best_result['params']['batch_size'])
        mlflow.log_param("best_lr", best_result['params']['lr'])
        mlflow.log_param("best_weight_decay", best_result['params']['weight_decay'])
        mlflow.log_param("best_activation", best_result['params']['activation'])
        mlflow.log_param("best_use_norm", best_result['params']['use_norm'])
        
        mlflow.log_metric("best_mean_test_r2", best_result['mean_test_r2'])
        mlflow.log_metric("best_std_test_r2", best_result['std_test_r2'])
        
        # Log individual fold R² scores
        for i, r2 in enumerate(best_result['test_r2_scores']):
            mlflow.log_metric(f"fold_{i+1}_test_r2", r2)
    
    # Final summary
    print("\n" + "="*100)
    print(f"FINAL SUMMARY - {embedding_name.upper()}")
    print("="*100)
    print(f"Best Configuration:")
    print(f"  hidden_dims: {best_result['params']['hidden_dims']}")
    print(f"  batch_size: {best_result['params']['batch_size']}")
    print(f"  lr: {best_result['params']['lr']}")
    print(f"  weight_decay: {best_result['params']['weight_decay']}")
    print(f"  activation: {best_result['params']['activation']}")
    print(f"  use_norm: {best_result['params']['use_norm']}")
    print(f"\nNested CV Test R² Scores:")
    for i, r2 in enumerate(best_result['test_r2_scores']):
        print(f"  Fold {i+1}: {r2:.4f}")
    print(f"\nMean Test R²: {best_result['mean_test_r2']:.4f} ± {best_result['std_test_r2']:.4f}")
    
    # Save results
    results_file = f'nested_cv_results_{embedding_name}.json'
    
    def convert_to_native(obj):
        if isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(convert_to_native(item) for item in obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj
    
    results_serializable = convert_to_native(best_result)
    
    with open(results_file, 'w') as f:
        json.dump(results_serializable, f, indent=2)
    print(f"\nResults saved to {results_file}")
    
    return best_result


if __name__ == "__main__":
    
    # file directory
    file_dir = ""

    # List of embeddings to process
    embedding_names = ["molt5", "PCD", "chemberta", "ECFP", "molformer"]
    
    # Run experiments for all embeddings
    all_results = {}
    
    for embedding_name in embedding_names:
        try:
            print(f"\n{'#'*100}")
            print(f"# Processing: {embedding_name}")
            print(f"{'#'*100}\n")
            
            results = run_experiment(file_dir, embedding_name)
            all_results[embedding_name] = results
            
        except Exception as e:
            print(f"\n{'!'*100}")
            print(f"ERROR processing {embedding_name}: {str(e)}")
            print(f"{'!'*100}\n")
            import traceback
            traceback.print_exc()
            continue
    
    # Print overall summary
    print("\n" + "#"*100)
    print("# OVERALL SUMMARY - ALL EMBEDDINGS (Nested CV)")
    print("#"*100)
    
    for embedding_name, results in all_results.items():
        print(f"\n{embedding_name.upper()}:")
        print(f"  Best hidden_dims: {results['params']['hidden_dims']}")
        print(f"  Mean Test R²: {results['mean_test_r2']:.4f} ± {results['std_test_r2']:.4f}")
        print(f"  Individual Fold R² Scores:")
        for i, r2 in enumerate(results['test_r2_scores']):
            print(f"    Fold {i+1}: {r2:.4f}")
    
    print("\n" + "#"*100)
    print("# ALL EXPERIMENTS COMPLETED")
    print("#"*100)