import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from itertools import product
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
from joblib import Parallel, delayed
import json
import mlflow
import mlflow.sklearn
from datetime import datetime
import os

def evaluate_fold(model, X_train, y_train, X_val, y_val, scaler=None):
    """Evaluate a model on a single fold"""
    if scaler is not None:
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
    else:
        X_train_scaled = X_train
        X_val_scaled = X_val
    
    # Train
    model.fit(X_train_scaled, y_train)
    
    # Predict
    y_train_pred = model.predict(X_train_scaled)
    y_val_pred = model.predict(X_val_scaled)
    
    # Metrics
    metrics = {
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
        'train_mae': mean_absolute_error(y_train, y_train_pred),
        'train_r2': r2_score(y_train, y_train_pred),
        'val_rmse': np.sqrt(mean_squared_error(y_val, y_val_pred)),
        'val_mae': mean_absolute_error(y_val, y_val_pred),
        'val_r2': r2_score(y_val, y_val_pred)
    }
    
    return metrics, model


def evaluate_params_inner_cv(model_name, params, X_train_inner, y_train_inner, n_folds=5):
    """Evaluate hyperparameters using inner cross-validation"""
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_results = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(X_train_inner)):
        X_train, X_val = X_train_inner[train_idx], X_train_inner[val_idx]
        y_train, y_val = y_train_inner[train_idx], y_train_inner[val_idx]
        
        # Initialize model
        model_class = model_constructors[model_name]
        if model_name == 'XGBoost':
            model = model_class(**params, random_state=42, n_jobs=1)
        elif model_name in ['Decision Tree', 'Random Forest', 'AdaBoost']:
            model = model_class(**params, random_state=42)
        else:
            model = model_class(**params)
        
        # Scale data
        scaler = StandardScaler()
        
        # Evaluate
        metrics, _ = evaluate_fold(model, X_train, y_train, X_val, y_val, scaler)
        metrics['fold'] = fold_idx + 1
        fold_results.append(metrics)
    
    return fold_results


def tune_model_inner_cv(model_name, param_grid, X_train_outer, y_train_outer, outer_fold):
    """Tune hyperparameters using inner cross-validation for a single outer fold"""
    print(f"\n  Inner CV: Tuning {model_name} for outer fold {outer_fold}")
    
    # Generate all parameter combinations
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    param_combinations = list(product(*param_values))
    
    print(f"  Testing {len(param_combinations)} parameter combinations...")
    
    all_results = []
    
    # Parallel processing of parameter combinations
    results_list = Parallel(n_jobs=-1)(
        delayed(evaluate_params_inner_cv)(
            model_name, 
            dict(zip(param_names, params)), 
            X_train_outer, 
            y_train_outer
        )
        for params in param_combinations
    )
    
    # Process results and log to MLflow
    for params, fold_results in zip(param_combinations, results_list):
        param_dict = dict(zip(param_names, params))
        
        # Calculate averages across inner folds
        avg_metrics = {
            'train_rmse': np.mean([f['train_rmse'] for f in fold_results]),
            'train_mae': np.mean([f['train_mae'] for f in fold_results]),
            'train_r2': np.mean([f['train_r2'] for f in fold_results]),
            'val_rmse': np.mean([f['val_rmse'] for f in fold_results]),
            'val_mae': np.mean([f['val_mae'] for f in fold_results]),
            'val_r2': np.mean([f['val_r2'] for f in fold_results]),
        }
        
        # Log to MLflow
        with mlflow.start_run(run_name=f"{model_name}_outer{outer_fold}_inner_cv_{len(all_results)+1}", nested=True):
            # Log parameters
            mlflow.log_param("model_type", model_name)
            mlflow.log_param("outer_fold", outer_fold)
            for param_name, param_value in param_dict.items():
                mlflow.log_param(param_name, param_value)
            
            # Log average metrics
            mlflow.log_metric("inner_cv_train_rmse", float(avg_metrics['train_rmse']))
            mlflow.log_metric("inner_cv_train_mae", float(avg_metrics['train_mae']))
            mlflow.log_metric("inner_cv_train_r2", float(avg_metrics['train_r2']))
            mlflow.log_metric("inner_cv_val_rmse", float(avg_metrics['val_rmse']))
            mlflow.log_metric("inner_cv_val_mae", float(avg_metrics['val_mae']))
            mlflow.log_metric("inner_cv_val_r2", float(avg_metrics['val_r2']))
            
            # Add tags
            mlflow.set_tag("cv_type", "inner")
            mlflow.set_tag("n_inner_folds", "5")
        
        result = {
            'params': param_dict,
            'fold_results': fold_results,
            'avg_metrics': avg_metrics
        }
        all_results.append(result)
    
    # Find best parameters based on validation RMSE
    best_result = min(all_results, key=lambda x: x['avg_metrics']['val_rmse'])
    
    print(f"  Best params for outer fold {outer_fold}: {best_result['params']}")
    print(f"  Inner CV Val RMSE: {best_result['avg_metrics']['val_rmse']:.4f}")
    
    return best_result


def nested_cv_model(model_name, param_grid, X_trainval, y_trainval, n_outer_folds=5):
    """
    Perform nested cross-validation for a single model
    Outer loop: 5-fold CV for model evaluation
    Inner loop: 5-fold CV for hyperparameter tuning
    """
    print(f"\n{'='*80}")
    print(f"NESTED CV: {model_name}")
    print(f"{'='*80}")
    
    # Outer cross-validation loop
    outer_kfold = KFold(n_splits=n_outer_folds, shuffle=True, random_state=42)
    outer_results = []
    best_params_per_fold = []
    
    for outer_fold, (train_outer_idx, test_outer_idx) in enumerate(outer_kfold.split(X_trainval), 1):
        print(f"\n{'─'*80}")
        print(f"OUTER FOLD {outer_fold}/{n_outer_folds}")
        print(f"{'─'*80}")
        
        X_train_outer = X_trainval[train_outer_idx]
        y_train_outer = y_trainval[train_outer_idx]
        X_test_outer = X_trainval[test_outer_idx]
        y_test_outer = y_trainval[test_outer_idx]
        
        # Inner cross-validation for hyperparameter tuning
        best_result = tune_model_inner_cv(
            model_name, 
            param_grid, 
            X_train_outer, 
            y_train_outer, 
            outer_fold
        )
        
        best_params = best_result['params']
        best_params_per_fold.append(best_params)
        
        # Train model with best parameters on outer training fold
        model_class = model_constructors[model_name]
        if model_name == 'XGBoost':
            model = model_class(**best_params, random_state=42)
        elif model_name in ['Decision Tree', 'Random Forest', 'AdaBoost']:
            model = model_class(**best_params, random_state=42)
        else:
            model = model_class(**best_params)
        
        # Scale data
        scaler = StandardScaler()
        X_train_outer_scaled = scaler.fit_transform(X_train_outer)
        X_test_outer_scaled = scaler.transform(X_test_outer)
        
        # Train and evaluate
        model.fit(X_train_outer_scaled, y_train_outer)
        y_pred_outer = model.predict(X_test_outer_scaled)
        
        # Calculate metrics for outer fold
        outer_metrics = {
            'fold': outer_fold,
            'best_params': best_params,
            'test_rmse': np.sqrt(mean_squared_error(y_test_outer, y_pred_outer)),
            'test_mae': mean_absolute_error(y_test_outer, y_pred_outer),
            'test_r2': r2_score(y_test_outer, y_pred_outer)
        }
        outer_results.append(outer_metrics)
        
        # Log outer fold results to MLflow
        with mlflow.start_run(run_name=f"{model_name}_outer_fold_{outer_fold}"):
            mlflow.log_param("model_type", model_name)
            mlflow.log_param("outer_fold", outer_fold)
            for param_name, param_value in best_params.items():
                mlflow.log_param(f"best_{param_name}", param_value)
            
            mlflow.log_metric("outer_test_rmse", float(outer_metrics['test_rmse']))
            mlflow.log_metric("outer_test_mae", float(outer_metrics['test_mae']))
            mlflow.log_metric("outer_test_r2", float(outer_metrics['test_r2']))
            
            mlflow.set_tag("cv_type", "outer")
            mlflow.set_tag("n_outer_folds", str(n_outer_folds))
        
        print(f"\n  Outer Fold {outer_fold} Results:")
        print(f"    Best Params: {best_params}")
        print(f"    Test RMSE: {outer_metrics['test_rmse']:.4f}")
        print(f"    Test MAE: {outer_metrics['test_mae']:.4f}")
        print(f"    Test R²: {outer_metrics['test_r2']:.4f}")
    
    # Calculate average metrics across outer folds
    avg_outer_metrics = {
        'avg_test_rmse': np.mean([r['test_rmse'] for r in outer_results]),
        'std_test_rmse': np.std([r['test_rmse'] for r in outer_results]),
        'avg_test_mae': np.mean([r['test_mae'] for r in outer_results]),
        'std_test_mae': np.std([r['test_mae'] for r in outer_results]),
        'avg_test_r2': np.mean([r['test_r2'] for r in outer_results]),
        'std_test_r2': np.std([r['test_r2'] for r in outer_results])
    }
    
    print(f"\n{'*'*80}")
    print(f"NESTED CV RESULTS FOR {model_name}")
    print(f"{'*'*80}")
    print(f"Average Test RMSE: {avg_outer_metrics['avg_test_rmse']:.4f} ± {avg_outer_metrics['std_test_rmse']:.4f}")
    print(f"Average Test MAE: {avg_outer_metrics['avg_test_mae']:.4f} ± {avg_outer_metrics['std_test_mae']:.4f}")
    print(f"Average Test R²: {avg_outer_metrics['avg_test_r2']:.4f} ± {avg_outer_metrics['std_test_r2']:.4f}")
    
    # Log nested CV summary
    with mlflow.start_run(run_name=f"{model_name}_NESTED_CV_SUMMARY"):
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("n_outer_folds", n_outer_folds)
        
        mlflow.log_metric("nested_cv_avg_test_rmse", float(avg_outer_metrics['avg_test_rmse']))
        mlflow.log_metric("nested_cv_std_test_rmse", float(avg_outer_metrics['std_test_rmse']))
        mlflow.log_metric("nested_cv_avg_test_mae", float(avg_outer_metrics['avg_test_mae']))
        mlflow.log_metric("nested_cv_std_test_mae", float(avg_outer_metrics['std_test_mae']))
        mlflow.log_metric("nested_cv_avg_test_r2", float(avg_outer_metrics['avg_test_r2']))
        mlflow.log_metric("nested_cv_std_test_r2", float(avg_outer_metrics['std_test_r2']))
        
        mlflow.set_tag("cv_type", "nested_summary")
    
    return {
        'outer_fold_results': outer_results,
        'avg_metrics': avg_outer_metrics,
        'best_params_per_fold': best_params_per_fold
    }


def run_experiment(file_dir, embedding_name):
    """Run complete nested cross-validation experiment for a given embedding"""
    print("\n" + "="*100)
    print(f"STARTING NESTED CV EXPERIMENT: {embedding_name.upper()}")
    print("="*100)
    
    # Setup paths
    data_dir = f"{file_dir}/data_pH/{embedding_name}_training_data"
    features_path = f"{data_dir}/{embedding_name}_features.npy"
    labels_path = f"{data_dir}/{embedding_name}_labels.npy"
    
    # Create MLflow directory
    mlflow_dir = f"mlruns_{embedding_name}_nested_cv"
    os.makedirs(mlflow_dir, exist_ok=True)
    
    # Setup MLflow
    mlflow.set_tracking_uri(mlflow_dir)
    mlflow.set_experiment(f"{embedding_name}_nested_cv_experiment")
    
    # Load all data
    print(f"\nLoading data from {data_dir}...")
    X = np.load(features_path)
    y = np.load(labels_path)
    print(f"Data shape: X={X.shape}, y={y.shape}")
    print(f"Using all {len(X)} samples for nested cross-validation")
    
    # Main nested CV loop - use all data
    nested_cv_results = {}
    
    for model_name in param_grids.keys():
        # Perform nested cross-validation on all data
        nested_result = nested_cv_model(
            model_name, 
            param_grids[model_name], 
            X, 
            y
        )
        nested_cv_results[model_name] = nested_result
    
    # Final summary
    print("\n" + "="*100)
    print(f"FINAL SUMMARY - {embedding_name.upper()}")
    print("="*100)
    
    for model_name in param_grids.keys():
        nested_metrics = nested_cv_results[model_name]['avg_metrics']
        
        print(f"\n{model_name}:")
        print(f"  Nested CV (Outer Folds):")
        print(f"    Avg Test RMSE: {nested_metrics['avg_test_rmse']:.4f} ± {nested_metrics['std_test_rmse']:.4f}")
        print(f"    Avg Test MAE: {nested_metrics['avg_test_mae']:.4f} ± {nested_metrics['std_test_mae']:.4f}")
        print(f"    Avg Test R²: {nested_metrics['avg_test_r2']:.4f} ± {nested_metrics['std_test_r2']:.4f}")
    
    # Save results
    results_file = f'nested_cv_results_{embedding_name}.json'
    
    # Convert numpy types to native Python types for JSON serialization
    def convert_to_native(obj):
        if isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(item) for item in obj]
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj
    
    # Prepare results for saving
    results_to_save = {
        'nested_cv_results': convert_to_native({
            model: {
                'outer_fold_results': data['outer_fold_results'],
                'avg_metrics': data['avg_metrics'],
                'best_params_per_fold': data['best_params_per_fold']
            }
            for model, data in nested_cv_results.items()
        })
    }
    
    with open(results_file, 'w') as f:
        json.dump(results_to_save, f, indent=2)
    print(f"\nResults saved to {results_file}")
    
    return nested_cv_results


if __name__ == "__main__":

    # file directory
    file_dir = ""

    # Define hyperparameter grids
    param_grids = {
        'Linear Regression': {
            'fit_intercept': [True, False]
        },
        'Decision Tree': {
            'max_depth': [5, 10, 20, None],
            'min_samples_split': [2, 10, 50],
            'min_samples_leaf': [1, 5, 10]
        },
        'Random Forest': {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 10],
            'min_samples_leaf': [1, 5]
        },
        'AdaBoost': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 1.0],
            'loss': ['linear', 'square', 'exponential']
        },
        'KNN': {
            'n_neighbors': [3, 5, 10, 15],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan']
        },
        'SVR': {
            'C': [0.1, 1.0, 10.0],
            'epsilon': [0.01, 0.1, 0.2],
            'kernel': ['rbf', 'linear']
        },
        'XGBoost': {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.3],
            'subsample': [0.8, 1.0]
        }
    }

    # Model constructors
    model_constructors = {
        'Linear Regression': LinearRegression,
        'Decision Tree': DecisionTreeRegressor,
        'Random Forest': RandomForestRegressor,
        'AdaBoost': AdaBoostRegressor,
        'KNN': KNeighborsRegressor,
        'SVR': SVR,
        'XGBoost': XGBRegressor
    }

    # List of embeddings to process
    embedding_names = ["molt5", "PCD", "chemberta", "ECFP", "molformer"]  
    
    # Run experiments for all embeddings
    all_results = {}
    
    for embedding_name in embedding_names:
        try:
            print(f"\n{'#'*100}")
            print(f"# Processing: {embedding_name}")
            print(f"{'#'*100}\n")
            
            nested_cv_results = run_experiment(file_dir, embedding_name)
            all_results[embedding_name] = nested_cv_results
            
        except Exception as e:
            print(f"\n{'!'*100}")
            print(f"ERROR processing {embedding_name}: {str(e)}")
            print(f"{'!'*100}\n")
            import traceback
            traceback.print_exc()
            continue
    
    # Print overall summary
    print("\n" + "#"*100)
    print("# OVERALL SUMMARY - ALL EMBEDDINGS")
    print("#"*100)
    
    for embedding_name, nested_cv_results in all_results.items():
        print(f"\n{embedding_name.upper()}:")
        for model_name in param_grids.keys():
            if model_name in nested_cv_results:
                nested_metrics = nested_cv_results[model_name]['avg_metrics']
                print(f"  {model_name}:")
                print(f"    Nested CV Avg Test RMSE: {nested_metrics['avg_test_rmse']:.4f} ± {nested_metrics['std_test_rmse']:.4f}")
                print(f"    Nested CV Avg Test R²: {nested_metrics['avg_test_r2']:.4f} ± {nested_metrics['std_test_r2']:.4f}")
    
    print("\n" + "#"*100)
    print("# ALL EXPERIMENTS COMPLETED")
    print("#"*100)