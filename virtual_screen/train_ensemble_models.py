import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
import joblib
import os
from datetime import datetime

def train_and_save_ensemble_models(file_dir, embedding_name="molformer"):
    """
    Train 5 XGBoost models (one per fold) with optimized hyperparameters
    and save them for future virtual screening use.
    """
    
    print("="*80)
    print(f"Training Ensemble Models for Virtual Screening")
    print(f"Embedding: {embedding_name}")
    print("="*80)
    
    # Setup paths
    data_dir = f"{file_dir}/data_pH/{embedding_name}_training_data"
    features_path = f"{data_dir}/{embedding_name}_features.npy"
    labels_path = f"{data_dir}/{embedding_name}_labels.npy"
    
    # Create output directory for models
    model_dir = f"{file_dir}/trained_models/{embedding_name}_xgboost_ensemble"
    os.makedirs(model_dir, exist_ok=True)
    
    # Load all data
    print(f"\nLoading data from {data_dir}...")
    X = np.load(features_path)
    y = np.load(labels_path)
    print(f"Data shape: X={X.shape}, y={y.shape}")
    
    # Best hyperparameters from nested CV for each fold
    best_params_per_fold = [
        {
            "n_estimators": 200,
            "max_depth": 5,
            "learning_rate": 0.3,
            "subsample": 1.0
        },
        {
            "n_estimators": 200,
            "max_depth": 7,
            "learning_rate": 0.1,
            "subsample": 0.8
        },
        {
            "n_estimators": 200,
            "max_depth": 5,
            "learning_rate": 0.3,
            "subsample": 1.0
        },
        {
            "n_estimators": 200,
            "max_depth": 7,
            "learning_rate": 0.1,
            "subsample": 1.0
        },
        {
            "n_estimators": 200,
            "max_depth": 5,
            "learning_rate": 0.3,
            "subsample": 1.0
        }
    ]
    
    # Initialize 5-fold CV with same random state as nested CV
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    
    trained_models = []
    scalers = []
    
    # Train one model per fold
    for fold_idx, (train_idx, test_idx) in enumerate(kfold.split(X), 1):
        print(f"\n{'─'*80}")
        print(f"Training Fold {fold_idx}/5")
        print(f"{'─'*80}")
        
        # Get fold data
        X_train = X[train_idx]
        y_train = y[train_idx]
        X_test = X[test_idx]
        y_test = y[test_idx]
        
        print(f"Training samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        
        # Get best params for this fold
        params = best_params_per_fold[fold_idx - 1]
        print(f"Hyperparameters: {params}")
        
        # Initialize scaler
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Initialize and train model
        model = XGBRegressor(
            n_estimators=params['n_estimators'],
            max_depth=params['max_depth'],
            learning_rate=params['learning_rate'],
            subsample=params['subsample'],
            random_state=42,
            n_jobs=-1
        )
        
        print("Training model...")
        model.fit(X_train_scaled, y_train)
        
        # Evaluate on test fold
        y_pred = model.predict(X_test_scaled)
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        test_mae = mean_absolute_error(y_test, y_pred)
        test_r2 = r2_score(y_test, y_pred)
        
        print(f"\nFold {fold_idx} Performance:")
        print(f"  Test RMSE: {test_rmse:.4f}")
        print(f"  Test MAE: {test_mae:.4f}")
        print(f"  Test R²: {test_r2:.4f}")
        
        # Save model and scaler
        model_path = f"{model_dir}/model_fold_{fold_idx}.pkl"
        scaler_path = f"{model_dir}/scaler_fold_{fold_idx}.pkl"
        
        joblib.dump(model, model_path)
        joblib.dump(scaler, scaler_path)
        
        print(f"\nSaved:")
        print(f"  Model: {model_path}")
        print(f"  Scaler: {scaler_path}")
        
        trained_models.append(model)
        scalers.append(scaler)
    
    # Save metadata
    metadata = {
        'embedding_name': embedding_name,
        'n_folds': 5,
        'best_params_per_fold': best_params_per_fold,
        'training_date': datetime.now().isoformat(),
        'data_shape': {'n_samples': X.shape[0], 'n_features': X.shape[1]},
        'random_state': 42
    }
    
    metadata_path = f"{model_dir}/ensemble_metadata.pkl"
    joblib.dump(metadata, metadata_path)
    print(f"\n{'─'*80}")
    print(f"Saved metadata: {metadata_path}")
    
    print("\n" + "="*80)
    print("Ensemble Training Complete!")
    print(f"All models saved in: {model_dir}")
    print("="*80)
    
    return trained_models, scalers, metadata


def load_ensemble_models(file_dir, embedding_name="molformer"):
    """
    Load the trained ensemble models for virtual screening.
    
    Returns:
        models: List of 5 trained XGBoost models
        scalers: List of 5 fitted StandardScalers
        metadata: Dictionary containing ensemble metadata
    """
    model_dir = f"{file_dir}/trained_models/{embedding_name}_xgboost_ensemble"
    
    models = []
    scalers = []
    
    for fold_idx in range(1, 6):
        model_path = f"{model_dir}/model_fold_{fold_idx}.pkl"
        scaler_path = f"{model_dir}/scaler_fold_{fold_idx}.pkl"
        
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        
        models.append(model)
        scalers.append(scaler)
    
    metadata_path = f"{model_dir}/ensemble_metadata.pkl"
    metadata = joblib.load(metadata_path)
    
    print(f"Loaded {len(models)} ensemble models from {model_dir}")
    
    return models, scalers, metadata


def predict_with_ensemble(X_new, models, scalers):
    """
    Make predictions using the ensemble of models.
    
    Args:
        X_new: New feature array (n_samples, n_features)
        models: List of trained models
        scalers: List of fitted scalers
    
    Returns:
        predictions_mean: Mean predictions across all models
        predictions_std: Standard deviation of predictions (uncertainty estimate)
        all_predictions: Array of all individual model predictions (n_samples, n_models)
    """
    all_predictions = []
    
    for model, scaler in zip(models, scalers):
        X_scaled = scaler.transform(X_new)
        pred = model.predict(X_scaled)
        all_predictions.append(pred)
    
    all_predictions = np.array(all_predictions).T  # Shape: (n_samples, n_models)
    
    predictions_mean = np.mean(all_predictions, axis=1)
    predictions_std = np.std(all_predictions, axis=1)
    
    return predictions_mean, predictions_std, all_predictions


if __name__ == "__main__":
    # File directory
    file_dir = "/home/song/ml/REE_ML/github"
    
    # Train and save ensemble models
    trained_models, scalers, metadata = train_and_save_ensemble_models(
        file_dir=file_dir,
        embedding_name="molformer"
    )
    
    print("\n" + "="*80)
    print("Example: Loading models and making predictions")
    print("="*80)
    
    # Example: Load models back
    models, scalers, metadata = load_ensemble_models(
        file_dir=file_dir,
        embedding_name="molformer"
    )
    
    print(f"\nEnsemble metadata:")
    print(f"  Embedding: {metadata['embedding_name']}")
    print(f"  Number of folds: {metadata['n_folds']}")
    print(f"  Training date: {metadata['training_date']}")
    print(f"  Data shape: {metadata['data_shape']}")
    
    # Example: Make predictions on training data (just for demonstration)
    data_dir = f"{file_dir}/data_pH/molformer_training_data"
    X_example = np.load(f"{data_dir}/molformer_features.npy")[:10]  # First 10 samples
    
    pred_mean, pred_std, all_preds = predict_with_ensemble(X_example, models, scalers)
    
    print(f"\nExample predictions (first 10 samples):")
    print(f"{'Sample':<10} {'Mean Pred':<12} {'Std Dev':<12} {'95% CI'}")
    print("─"*60)
    for i in range(len(pred_mean)):
        ci_lower = pred_mean[i] - 1.96 * pred_std[i]
        ci_upper = pred_mean[i] + 1.96 * pred_std[i]
        print(f"{i+1:<10} {pred_mean[i]:<12.4f} {pred_std[i]:<12.4f} [{ci_lower:.4f}, {ci_upper:.4f}]")
    
    print("\n" + "="*80)
    print("Ready for virtual screening!")
    print("="*80)