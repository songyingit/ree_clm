import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
import shap
import json
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def load_feature_names(embedding_name, mapping_dir='/home/song/ml/REE_ML/github/predictor/SHAP/feature_mappings'):
    """Load feature names for a specific embedding from CSV file"""
    csv_path = f'{mapping_dir}/{embedding_name}_feature_names.csv'
    
    if os.path.exists(csv_path):
        print(f"Loading feature names from: {csv_path}")
        df = pd.read_csv(csv_path)
        feature_names = df['feature_name'].tolist()
        print(f"Loaded {len(feature_names)} feature names")
        return feature_names, df
    else:
        print(f"Warning: Feature names file not found at {csv_path}")
        print("Using generic feature indices...")
        return None, None


def get_base_feature_mask(feature_df):
    """Get boolean mask for base features vs embedding features from the feature DataFrame"""
    if feature_df is None:
        return None
    
    mask = (feature_df['feature_type'] == 'base').values
    return mask


def load_nested_cv_results(embedding_name):
    """Load nested CV results to get best hyperparameters"""
    results_file = f'/home/song/ml/REE_ML/github/predictor/test_20/random_split_nested_pH/ml_models/nested_cv_results_{embedding_name}.json'
    
    if os.path.exists(results_file):
        with open(results_file, 'r') as f:
            results = json.load(f)
        return results
    else:
        print(f"Warning: Results file {results_file} not found.")
        return None


def get_best_params_from_nested_cv(results, model_name='XGBoost'):
    """Extract the most common best parameters across outer folds"""
    if results is None:
        return None
    
    nested_cv_results = results.get('nested_cv_results', {})
    model_results = nested_cv_results.get(model_name, {})
    best_params_per_fold = model_results.get('best_params_per_fold', [])
    
    if not best_params_per_fold:
        return None
    
    # Count frequency of each parameter combination
    from collections import Counter
    
    # Convert dicts to tuples for counting
    param_tuples = [tuple(sorted(params.items())) for params in best_params_per_fold]
    most_common = Counter(param_tuples).most_common(1)[0][0]
    
    # Convert back to dict
    best_params = dict(most_common)
    
    print(f"Best parameters (most common across folds): {best_params}")
    return best_params


def train_final_model(X_train, y_train, params=None):
    """Train final XGBoost model with best parameters"""
    if params is None:
        # Default parameters if nested CV results not available
        params = {
            'n_estimators': 100,
            'max_depth': 5,
            'learning_rate': 0.1,
            'subsample': 0.8
        }
        print("Using default parameters")
    
    model = XGBRegressor(**params, random_state=42)
    model.fit(X_train, y_train)
    
    return model


def create_shap_analysis_with_names(file_dir, embedding_name='molformer', 
                                    test_size=0.2, n_samples_shap=1000,
                                    mapping_dir='/home/song/ml/REE_ML/github/predictor/SHAP/feature_mappings'):
    """
    Complete SHAP analysis with actual feature names
    
    Parameters:
    -----------
    file_dir : str
        Base directory containing the data
    embedding_name : str
        Name of the embedding (default: 'molformer')
    test_size : float
        Proportion of data to use for testing (default: 0.2)
    n_samples_shap : int
        Number of samples to use for SHAP analysis (default: 1000)
    mapping_dir : str
        Directory containing feature name CSV files
    """
    
    print("="*80)
    print(f"SHAP ANALYSIS WITH FEATURE NAMES - {embedding_name.upper()} + XGBOOST")
    print("="*80)
    
    # Setup paths
    data_dir = f"{file_dir}/data_pH/{embedding_name}_training_data"
    features_path = f"{data_dir}/{embedding_name}_features.npy"
    labels_path = f"{data_dir}/{embedding_name}_labels.npy"
    
    # Create output directory
    output_dir = f"shap_analysis_{embedding_name}_with_names"
    os.makedirs(output_dir, exist_ok=True)
    
    # Load feature names from CSV
    print("\nLoading feature names from CSV...")
    feature_names, feature_df = load_feature_names(embedding_name, mapping_dir)
    
    if feature_names is None:
        print("IMPORTANT: Feature names not found!")
        print(f"Please make sure {mapping_dir}/{embedding_name}_feature_names.csv exists.")
        print("Continuing with generic feature indices...\n")
    else:
        print(f"First 5 features: {feature_names[:5]}")
        print(f"Last 5 features: {feature_names[-5:]}")
    
    # Load data
    print(f"\nLoading data from {data_dir}...")
    X = np.load(features_path)
    y = np.load(labels_path)
    print(f"Data shape: X={X.shape}, y={y.shape}")
    
    # Verify feature names match data
    if feature_names is not None and len(feature_names) != X.shape[1]:
        print(f"WARNING: Feature name count ({len(feature_names)}) doesn't match data ({X.shape[1]})")
        print("Using generic indices instead.")
        feature_names = None
        feature_df = None
    
    # Get base feature mask
    base_feature_mask = None
    n_base_features = None
    if feature_df is not None:
        base_feature_mask = get_base_feature_mask(feature_df)
        n_base_features = base_feature_mask.sum()
        n_embedding_features = (~base_feature_mask).sum()
        print(f"\nBase features: {n_base_features}")
        print(f"Embedding features: {n_embedding_features}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Load nested CV results to get best parameters
    print("\nLoading nested CV results to extract best hyperparameters...")
    nested_results = load_nested_cv_results(embedding_name)
    best_params = get_best_params_from_nested_cv(nested_results, 'XGBoost')
    
    # Train final model
    print("\nTraining final XGBoost model...")
    model = train_final_model(X_train_scaled, y_train, best_params)
    
    # Evaluate model
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)
    print(f"Train R² score: {train_score:.4f}")
    print(f"Test R² score: {test_score:.4f}")
    
    # Subsample for SHAP if dataset is large
    if len(X_test_scaled) > n_samples_shap:
        print(f"\nSubsampling {n_samples_shap} samples for SHAP analysis...")
        indices = np.random.choice(len(X_test_scaled), n_samples_shap, replace=False)
        X_shap = X_test_scaled[indices]
    else:
        X_shap = X_test_scaled
        print(f"\nUsing all {len(X_shap)} test samples for SHAP analysis...")
    
    # Create SHAP explainer
    print("\nCreating SHAP explainer (this may take a few minutes)...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_shap)
    
    print(f"SHAP values shape: {shap_values.values.shape}")
    
    # =========================================================================
    # 1. SUMMARY PLOT (Bar) - Feature Importance WITH NAMES
    # =========================================================================
    print("\nGenerating summary plot (feature importance)...")
    plt.figure(figsize=(12, 10))
    shap.summary_plot(shap_values, X_shap, plot_type="bar", show=False, 
                     feature_names=feature_names, max_display=20)
    plt.title(f'SHAP Feature Importance - {embedding_name.upper()} + XGBoost', 
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/shap_importance_bar_with_names.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir}/shap_importance_bar_with_names.png")
    
    # =========================================================================
    # 2. SUMMARY PLOT (Beeswarm) - Feature Impact Distribution WITH NAMES
    # =========================================================================
    print("Generating summary plot (beeswarm)...")
    plt.figure(figsize=(12, 12))
    shap.summary_plot(shap_values, X_shap, show=False, 
                     feature_names=feature_names, max_display=20)
    plt.title(f'SHAP Feature Impact Distribution - {embedding_name.upper()} + XGBoost', 
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/shap_summary_beeswarm_with_names.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir}/shap_summary_beeswarm_with_names.png")
    
    # =========================================================================
    # 3. TOP FEATURES ANALYSIS WITH ACTUAL NAMES
    # =========================================================================
    print("\nAnalyzing top features...")
    
    # Calculate mean absolute SHAP values for each feature
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    
    # Get top 30 features
    top_n = min(30, len(mean_abs_shap))
    top_indices = np.argsort(mean_abs_shap)[-top_n:][::-1]
    
    # Create DataFrame for top features with names
    if feature_names is not None:
        top_feature_names = [feature_names[i] for i in top_indices]
    else:
        top_feature_names = [f"Feature_{i}" for i in top_indices]
    
    top_features_df = pd.DataFrame({
        'Rank': range(1, top_n + 1),
        'Feature_Index': top_indices,
        'Feature_Name': top_feature_names,
        'Mean_Abs_SHAP': mean_abs_shap[top_indices],
        'Mean_SHAP': shap_values.values[:, top_indices].mean(axis=0),
        'Std_SHAP': shap_values.values[:, top_indices].std(axis=0)
    })
    
    # Add feature type column if we have feature_df
    if feature_df is not None:
        top_features_df['Feature_Type'] = [
            feature_df.loc[idx, 'feature_type'] for idx in top_indices
        ]
    
    print(f"\nTop {top_n} Most Important Features:")
    print(top_features_df.to_string(index=False))
    
    # Save to CSV
    top_features_df.to_csv(f'{output_dir}/top_features_with_names.csv', index=False)
    print(f"\nSaved: {output_dir}/top_features_with_names.csv")
    
    # =========================================================================
    # 4. SEPARATE ANALYSIS FOR BASE vs EMBEDDING FEATURES
    # =========================================================================
    if base_feature_mask is not None:
        print("\n" + "="*80)
        print("ANALYZING BASE vs EMBEDDING FEATURES")
        print("="*80)
        
        base_shap = shap_values.values[:, base_feature_mask]
        emb_shap = shap_values.values[:, ~base_feature_mask]
        
        base_importance = np.abs(base_shap).mean(axis=0)
        emb_importance = np.abs(emb_shap).mean(axis=0)
        
        print(f"\nBase features - Average importance: {base_importance.mean():.4f}")
        print(f"Embedding features - Average importance: {emb_importance.mean():.4f}")
        print(f"\nTop base feature importance: {base_importance.max():.4f}")
        print(f"Top embedding feature importance: {emb_importance.max():.4f}")
        
        # Get top base features
        top_base_n = min(15, len(base_importance))
        top_base_indices = np.argsort(base_importance)[-top_base_n:][::-1]
        
        # Map back to original indices
        base_indices_array = np.where(base_feature_mask)[0]
        top_base_original_indices = base_indices_array[top_base_indices]
        
        if feature_names is not None:
            top_base_names = [feature_names[i] for i in top_base_original_indices]
        else:
            top_base_names = [f"Feature_{i}" for i in top_base_original_indices]
        
        # Create comparison plot
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        
        # Top base features
        axes[0].barh(range(top_base_n), base_importance[top_base_indices], color='steelblue')
        axes[0].set_yticks(range(top_base_n))
        axes[0].set_yticklabels(top_base_names, fontsize=9)
        axes[0].set_xlabel('Mean |SHAP|', fontsize=12)
        axes[0].set_title(f'Top {top_base_n} Base Features\n(REE & Solvent Properties)', 
                         fontsize=12, fontweight='bold')
        axes[0].invert_yaxis()
        axes[0].grid(True, alpha=0.3, axis='x')
        
        # Distribution comparison
        importance_data = pd.DataFrame({
            'Feature Type': ['Base']*len(base_importance) + ['Embedding']*len(emb_importance),
            'Importance': np.concatenate([base_importance, emb_importance])
        })
        
        sns.violinplot(data=importance_data, x='Feature Type', y='Importance', ax=axes[1])
        axes[1].set_ylabel('Mean |SHAP|', fontsize=12)
        axes[1].set_title('Importance Distribution\nBase vs Embedding Features', 
                         fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.suptitle(f'Base vs Embedding Feature Analysis - {embedding_name.upper()}',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/base_vs_embedding_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\nSaved: {output_dir}/base_vs_embedding_importance.png")
        
        # Save top base features
        top_base_df = pd.DataFrame({
            'Rank': range(1, top_base_n + 1),
            'Feature_Index': top_base_original_indices,
            'Feature_Name': top_base_names,
            'Mean_Abs_SHAP': base_importance[top_base_indices]
        })
        top_base_df.to_csv(f'{output_dir}/top_base_features.csv', index=False)
        print(f"Saved: {output_dir}/top_base_features.csv")
    
    # =========================================================================
    # 5. DEPENDENCE PLOTS FOR TOP 5 FEATURES WITH NAMES
    # =========================================================================
    print("\nGenerating dependence plots for top 5 features...")
    
    top_5_indices = top_indices[:5]
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    axes = axes.flatten()
    
    for idx, feature_idx in enumerate(top_5_indices):
        ax = axes[idx]
        shap.dependence_plot(
            feature_idx, 
            shap_values.values, 
            X_shap,
            ax=ax,
            show=False,
            feature_names=feature_names
        )
        if feature_names is not None:
            ax.set_title(f'{feature_names[feature_idx]}\n(Rank #{idx+1})', 
                        fontsize=11, fontweight='bold')
        else:
            ax.set_title(f'Feature {feature_idx} (Rank #{idx+1})', 
                        fontsize=11, fontweight='bold')
    
    # Remove extra subplot
    fig.delaxes(axes[5])
    
    plt.suptitle(f'SHAP Dependence Plots - Top 5 Features\n{embedding_name.upper()} + XGBoost',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/shap_dependence_top5_with_names.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir}/shap_dependence_top5_with_names.png")
    
    # =========================================================================
    # 6. SAVE COMPREHENSIVE REPORT
    # =========================================================================
    print("\nGenerating comprehensive report...")

    # Helper function to convert numpy types to native Python types
    def convert_to_native(obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(item) for item in obj]
        else:
            return obj

    report = {
        'embedding': embedding_name,
        'model': 'XGBoost',
        'data_info': {
            'total_samples': int(len(X)),
            'train_samples': int(len(X_train)),
            'test_samples': int(len(X_test)),
            'n_features': int(X.shape[1]),
            'n_base_features': int(n_base_features) if n_base_features is not None else None,
            'n_embedding_features': int(X.shape[1] - n_base_features) if n_base_features is not None else None,
            'shap_analysis_samples': int(len(X_shap))
        },
        'model_performance': {
            'train_r2': float(train_score),
            'test_r2': float(test_score)
        },
        'best_parameters': convert_to_native(best_params) if best_params else 'default',
        'top_features': [
            {
                'rank': int(row['Rank']),
                'feature_index': int(row['Feature_Index']),
                'feature_name': str(row['Feature_Name']),
                'mean_abs_shap': float(row['Mean_Abs_SHAP']),
                'mean_shap': float(row['Mean_SHAP']),
                'std_shap': float(row['Std_SHAP']),
                'feature_type': str(row.get('Feature_Type', 'unknown'))
            }
            for _, row in top_features_df.head(20).iterrows()
        ]
    }

    with open(f'{output_dir}/shap_analysis_report_with_names.json', 'w') as f:
        json.dump(report, f, indent=2)
    print(f"Saved: {output_dir}/shap_analysis_report_with_names.json")

if __name__ == "__main__":
    # Configuration
    file_dir = "/home/song/ml/REE_ML/github"
    embedding_name = "molformer"
    mapping_dir = "/home/song/ml/REE_ML/github/predictor/SHAP/feature_mappings"
    
    print("\n" + "="*80)
    print("SHAP ANALYSIS WITH FEATURE NAMES")
    print("="*80)
    print(f"\nLoading feature names from: {mapping_dir}/{embedding_name}_feature_names.csv")
    print("Make sure this file exists with columns: feature_index, feature_name, feature_type\n")
    
    # Run SHAP analysis with feature names
    results = create_shap_analysis_with_names(
        file_dir=file_dir,
        embedding_name=embedding_name,
        test_size=0.2,
        n_samples_shap=1000,
        mapping_dir=mapping_dir
    )
    
    print("\n✓ Analysis complete! Check the output directory for all visualizations with feature names.")