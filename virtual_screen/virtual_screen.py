import pandas as pd
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from rdkit import Chem
import joblib
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

def molformer_embs_gen(smiles_list, model, tokenizer, batch_size=1024):
    """Generate MolFormer embeddings with batching (matching training code)"""
    embeddings = []
    for i in tqdm(range(0, len(smiles_list), batch_size), desc="MolFormer Embeddings"):
        batch_smiles = smiles_list[i:i+batch_size]
        tokenized_smiles = tokenizer(batch_smiles, padding=True, return_tensors="pt")
        with torch.no_grad():
            output = model(**tokenized_smiles)
        batch_embeddings = output.pooler_output
        embeddings.append(batch_embeddings.cpu().numpy())
    return np.vstack(embeddings)

def predict_with_ensemble(X_new, models, scalers):
    """
    Make predictions using the ensemble of models (matching training code pattern).
    
    Args:
        X_new: New feature array (n_samples, n_features)
        models: List of trained models (5 folds)
        scalers: List of fitted scalers (5 folds)
    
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

def prepare_features_for_ree(smiles_list, ree_name, ree_features_df, 
                              ligand_conc, ree_conc, ph, temp,
                              org_solvent_a, org_solvent_b, org_sol_features_df):
    """
    Prepare feature array for prediction matching training data format
    
    This function replicates the exact feature preparation from training:
    1. Ligand Concentration (M)
    2. REE Concentration (M)
    3. pH
    4. Temperature (K)
    5. REE features (14 columns with 'REE ' prefix)
    6. Organic Solvent A features (7 columns with 'Organic Solvent A ' prefix)
    7. Organic Solvent B features (7 columns with 'Organic Solvent B ' prefix, zeros if None)
    
    Parameters:
    -----------
    smiles_list : list
        List of SMILES strings
    ree_name : str
        REE element name (e.g., 'Y', 'La', 'Ce', etc.)
    ree_features_df : DataFrame
        REE features with 'REE' as index
        Columns: Atomic Number_metal, Outer shell electrons_metal, Melting Point_metal (K),
                 Boiling Point_metal (K), Density_metal (g/cm3), First IE_metal (kJ/mol),
                 Second IE_metal (kJ/mol), Third IE_metal (kJ/mol), 
                 Electron Affinity_metal (kJ/mol), Atomic Radius_metal, 
                 Covalent Radius_metal, Pauling EN_metal, Ionic Radius_metal, 
                 Standard Entropy_metal (J/mol.K)
    ligand_conc : float
        Ligand concentration (M)
    ree_conc : float
        REE concentration (M)
    ph : float
        pH value
    temp : float
        Temperature (K) - note: should be in Kelvin!
    org_solvent_a : str
        Primary organic solvent name
    org_solvent_b : str or None
        Secondary organic solvent name (None if not used)
    org_sol_features_df : DataFrame
        Organic solvent features with 'Solvent' as index
        Columns: MolecularWeight, XLogP, Complexity, HBD, HBA, RotatableBonds, HeavyAtoms
    """
    n_samples = len(smiles_list)
    
    # 1. Experimental conditions (4 features)
    exp_conditions = np.array([[ligand_conc, ree_conc, ph, temp]] * n_samples, dtype=np.float32)
    
    # 2. REE features (14 features) - should match columns in REE_features.csv
    # These will be prefixed with 'REE ' in the merged dataframe
    ree_feat = ree_features_df.loc[ree_name].values  # Should be 14 values
    ree_feat_array = np.tile(ree_feat, (n_samples, 1))
    
    # 3. Organic Solvent A features (7 features)
    # These will be prefixed with 'Organic Solvent A ' in the merged dataframe
    org_a_feat = org_sol_features_df.loc[org_solvent_a].values  # Should be 7 values
    org_a_feat_array = np.tile(org_a_feat, (n_samples, 1))
    
    # 4. Organic Solvent B features (7 features)
    # These will be prefixed with 'Organic Solvent B ' in the merged dataframe
    # Fill with zeros if solvent B is not provided (matching training code)
    if org_solvent_b is not None and org_solvent_b in org_sol_features_df.index:
        org_b_feat = org_sol_features_df.loc[org_solvent_b].values  # Should be 7 values
    else:
        org_b_feat = np.zeros(len(org_sol_features_df.columns))  # Should be 7 zeros
    org_b_feat_array = np.tile(org_b_feat, (n_samples, 1))
    
    # Combine all base features in order: [exp_conditions, REE_features, org_A_features, org_B_features]
    # Total: 4 + 14 + 7 + 7 = 32 features
    base_features = np.hstack([exp_conditions, ree_feat_array, org_a_feat_array, org_b_feat_array])
    
    return base_features.astype(np.float32)

# =====================================================================
# Main Prediction Pipeline
# =====================================================================

print("="*70)
print("ZINC Compound Log D Prediction Pipeline")
print("="*70)

# Load ZINC compounds
print("\n1. Loading ZINC compounds...")
zinc_df = pd.read_csv('zinc_instock_logp_gt_5_test.csv')
print(f"   Loaded {len(zinc_df)} ZINC compounds")

# Extract SMILES and convert to RDKit canonical form
smiles_list = zinc_df['smiles'].to_list()
rdkit_smiles_list = []
valid_indices = []

print("   Converting SMILES to canonical form...")
for idx, smile in enumerate(tqdm(smiles_list)):
    try:
        mol = Chem.MolFromSmiles(smile)
        if mol is not None:
            rdkit_smiles_list.append(Chem.MolToSmiles(mol))
            valid_indices.append(idx)
    except:
        continue

print(f"   Valid SMILES: {len(rdkit_smiles_list)}/{len(smiles_list)}")
zinc_df_valid = zinc_df.iloc[valid_indices].reset_index(drop=True)

# Load REE and solvent features
print("\n2. Loading REE and solvent features...")
ree_features_df = pd.read_csv('REE_features.csv').set_index('REE')
org_sol_features_df = pd.read_csv('organic_solvent_features.csv').set_index('Solvent')

print(f"   REE features shape: {ree_features_df.shape}")
print(f"   Expected: (n_REEs, 14) - columns should be:")
print(f"   Atomic Number_metal, Outer shell electrons_metal, Melting Point_metal (K),")
print(f"   Boiling Point_metal (K), Density_metal (g/cm3), First IE_metal (kJ/mol),")
print(f"   Second IE_metal (kJ/mol), Third IE_metal (kJ/mol), Electron Affinity_metal (kJ/mol),")
print(f"   Atomic Radius_metal, Covalent Radius_metal, Pauling EN_metal,")
print(f"   Ionic Radius_metal, Standard Entropy_metal (J/mol.K)")
print(f"\n   Solvent features shape: {org_sol_features_df.shape}")
print(f"   Expected: (n_solvents, 7) - columns should be:")
print(f"   MolecularWeight, XLogP, Complexity, HBD, HBA, RotatableBonds, HeavyAtoms")

# Validate feature dimensions
if ree_features_df.shape[1] != 14:
    print(f"\n   WARNING: REE features has {ree_features_df.shape[1]} columns, expected 14!")
    print(f"   Actual columns: {list(ree_features_df.columns)}")
if org_sol_features_df.shape[1] != 7:
    print(f"\n   WARNING: Solvent features has {org_sol_features_df.shape[1]} columns, expected 7!")
    print(f"   Actual columns: {list(org_sol_features_df.columns)}")

# Check if all required REEs are present
REE_LIST = ['Y', 'Pr', 'Gd', 'La', 'Nd', 'Tb', 'Ce', 'Eu', 'Dy']
missing_rees = [ree for ree in REE_LIST if ree not in ree_features_df.index]
if missing_rees:
    raise ValueError(f"Missing REEs in REE_features.csv: {missing_rees}")

# Define experimental conditions (matching your typical conditions)
# IMPORTANT: These should match the conditions you want to evaluate
# Temperature should be in KELVIN (not Celsius)
LIGAND_CONC = 0.05  # Ligand concentration in M
REE_CONC = 0.005    # REE concentration in M  
PH = 0.0            # pH value
TEMP = 298.0       # Temperature in K (298.15 K = 25°C)
ORG_SOLVENT_A = 'toluene'  # Primary organic solvent (must match name in organic_solvent_features.csv)
ORG_SOLVENT_B = None  # Secondary organic solvent (set to None if not used, or solvent name)

print(f"\n3. Experimental conditions:")
print(f"   Ligand concentration: {LIGAND_CONC} M")
print(f"   REE concentration: {REE_CONC} M")
print(f"   pH: {PH}")
print(f"   Temperature: {TEMP} K ({TEMP-273.15:.1f}°C)")
print(f"   Organic solvent A: {ORG_SOLVENT_A}")
print(f"   Organic solvent B: {ORG_SOLVENT_B if ORG_SOLVENT_B else 'None'}")

# Generate MolFormer embeddings
print("\n4. Generating MolFormer embeddings...")
print("   Loading MolFormer model...")
model = AutoModel.from_pretrained("ibm/MoLFormer-XL-both-10pct",
                                   deterministic_eval=True,
                                   trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained("ibm/MoLFormer-XL-both-10pct",
                                          trust_remote_code=True)

print(f"   Generating embeddings for {len(rdkit_smiles_list)} compounds...")
molformer_embeddings = molformer_embs_gen(rdkit_smiles_list, model, tokenizer, batch_size=512)
print(f"   ✓ Embeddings generated: {molformer_embeddings.shape}")

# Clean up model
del model, tokenizer
torch.cuda.empty_cache() if torch.cuda.is_available() else None

# Load ensemble models
print("\n5. Loading ensemble models and scalers...")
MODEL_DIR = '.'  # Adjust to your model directory path
EMBEDDING_NAME = 'molformer'

# Construct paths based on training code structure
model_ensemble_dir = f"{MODEL_DIR}/trained_models/{EMBEDDING_NAME}_xgboost_ensemble"

models = []
scalers = []

print(f"   Loading from: {model_ensemble_dir}")
for fold_idx in range(1, 6):
    model_path = f"{model_ensemble_dir}/model_fold_{fold_idx}.pkl"
    scaler_path = f"{model_ensemble_dir}/scaler_fold_{fold_idx}.pkl"
    
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        models.append(model)
        scalers.append(scaler)
        print(f"   ✓ Loaded fold {fold_idx} model and scaler")
    except FileNotFoundError as e:
        print(f"   ✗ Could not find files for fold {fold_idx}")
        print(f"     Expected: {model_path}")
        print(f"     Expected: {scaler_path}")

if len(models) == 0:
    raise ValueError("No models found! Please check the model directory path.")

# Load metadata (optional but useful for verification)
try:
    metadata_path = f"{model_ensemble_dir}/ensemble_metadata.pkl"
    metadata = joblib.load(metadata_path)
    print(f"\n   Ensemble metadata:")
    print(f"     Embedding: {metadata['embedding_name']}")
    print(f"     Training date: {metadata['training_date']}")
    print(f"     Data shape: {metadata['data_shape']}")
except FileNotFoundError:
    print(f"\n   Note: Metadata file not found (optional)")

print(f"\n   Successfully loaded {len(models)} models and {len(scalers)} scalers")

# Define REEs to predict
REE_LIST = ['Y', 'Pr', 'Gd', 'La', 'Nd', 'Tb', 'Ce', 'Eu', 'Dy']

# Optional: Load training data to verify feature dimensions match
print("\n   Verifying feature dimensions against training data...")
try:
    # Try to load a training data file to verify dimensions
    data_dir = f"{MODEL_DIR}/data_pH/{EMBEDDING_NAME}_training_data"
    training_data = np.load(f'{data_dir}/{EMBEDDING_NAME}_features.npy')
    training_labels = np.load(f'{data_dir}/{EMBEDDING_NAME}_labels.npy')
    print(f"   Training data shape: {training_data.shape}")
    print(f"   Training labels shape: {training_labels.shape}")
    print(f"   Expected prediction features shape: [n_samples, {training_data.shape[1]}]")
except FileNotFoundError:
    print(f"   Training data files not found (optional check)")
    print(f"   Will proceed with expected dimensions: [n_samples, 800]")

# Configuration for batch processing
BATCH_SIZE = 10000  # Process compounds in batches to avoid memory issues
n_compounds = len(rdkit_smiles_list)
n_batches = (n_compounds + BATCH_SIZE - 1) // BATCH_SIZE

print(f"\n   Processing {n_compounds} compounds in {n_batches} batches of {BATCH_SIZE}")

# Initialize storage for all predictions (will accumulate across batches)
all_predictions_dict = {ree: {'mean': [], 'uncertainty': []} for ree in REE_LIST}

# Predict for each REE
print("\n6. Generating predictions for each REE...")
for ree in REE_LIST:
    print(f"\n   Processing {ree}...")
    
    # Process in batches to handle large datasets
    ree_predictions_mean = []
    ree_predictions_std = []
    
    for batch_idx in tqdm(range(n_batches), desc=f"   Predicting {ree}", leave=False):
        # Get batch indices
        start_idx = batch_idx * BATCH_SIZE
        end_idx = min((batch_idx + 1) * BATCH_SIZE, n_compounds)
        batch_smiles = rdkit_smiles_list[start_idx:end_idx]
        batch_embeddings = molformer_embeddings[start_idx:end_idx]
        
        # Prepare base features for this batch
        base_features = prepare_features_for_ree(
            batch_smiles, ree, ree_features_df,
            LIGAND_CONC, REE_CONC, PH, TEMP,
            ORG_SOLVENT_A, ORG_SOLVENT_B, org_sol_features_df
        )
        
        # Combine with MolFormer embeddings
        full_features = np.hstack([base_features, batch_embeddings.astype(np.float32)])
        
        # Validate dimensions on first batch only
        if batch_idx == 0:
            print(f"\n      First batch validation:")
            print(f"      Base features shape: {base_features.shape} (should be [{end_idx - start_idx}, 32])")
            print(f"      MolFormer embeddings shape: {batch_embeddings.shape} (should be [{end_idx - start_idx}, 768])")
            print(f"      Full features shape: {full_features.shape} (should be [{end_idx - start_idx}, 800])")
            
            expected_base_features = 32
            expected_embedding_dim = 768
            expected_total = expected_base_features + expected_embedding_dim
            
            if base_features.shape[1] != expected_base_features:
                print(f"      WARNING: Base features has {base_features.shape[1]} columns, expected {expected_base_features}!")
            if full_features.shape[1] != expected_total:
                print(f"      WARNING: Full features has {full_features.shape[1]} columns, expected {expected_total}!")
        
        # Generate predictions using ensemble with proper scaling
        mean_pred, std_pred, all_preds = predict_with_ensemble(full_features, models, scalers)
        
        # Accumulate predictions
        ree_predictions_mean.extend(mean_pred)
        ree_predictions_std.extend(std_pred)
    
    # Convert to numpy arrays
    ree_predictions_mean = np.array(ree_predictions_mean)
    ree_predictions_std = np.array(ree_predictions_std)
    
    # Store in dictionary
    all_predictions_dict[ree]['mean'] = ree_predictions_mean
    all_predictions_dict[ree]['uncertainty'] = ree_predictions_std
    
    print(f"      Completed {ree}: Mean Log D range: [{ree_predictions_mean.min():.3f}, {ree_predictions_mean.max():.3f}]")
    print(f"      Mean uncertainty: {ree_predictions_std.mean():.3f}")

# Create results DataFrame
print("\n7. Creating results summary...")

# Create final summary with one row per compound
final_df = zinc_df_valid[['zinc_id', 'smiles']].copy()
final_df.rename(columns={'zinc_id': 'ZINC_ID', 'smiles': 'SMILES'}, inplace=True)

# Add experimental conditions
final_df['Ligand_Conc'] = LIGAND_CONC
final_df['REE_Conc'] = REE_CONC
final_df['pH'] = PH
final_df['Temperature'] = TEMP
final_df['Organic_Solvent_A'] = ORG_SOLVENT_A
final_df['Organic_Solvent_B'] = ORG_SOLVENT_B if ORG_SOLVENT_B else 'None'

# Add predictions for each REE
print("   Adding predictions for all REEs...")
for ree in tqdm(REE_LIST, desc="   Building dataframe"):
    final_df[f'LogD_{ree}_Mean'] = all_predictions_dict[ree]['mean']
    final_df[f'LogD_{ree}_Uncertainty'] = all_predictions_dict[ree]['uncertainty']

# Calculate best selectivity pairs for each compound
print("\n8. Calculating selectivity metrics...")
print("   Finding best REE separation pairs for each compound...")

best_pair_ree1 = []
best_pair_ree2 = []
best_selectivity = []

for idx in tqdm(range(len(final_df)), desc="   Computing selectivity"):
    max_diff = -np.inf
    best_ree1 = None
    best_ree2 = None
    
    # Check all pairs of REEs
    for i, ree1 in enumerate(REE_LIST):
        for j, ree2 in enumerate(REE_LIST):
            if i < j:  # Only check each pair once
                logd1 = final_df.loc[idx, f'LogD_{ree1}_Mean']
                logd2 = final_df.loc[idx, f'LogD_{ree2}_Mean']
                diff = abs(logd1 - logd2)
                
                if diff > max_diff:
                    max_diff = diff
                    # Store the REE with higher Log D first
                    if logd1 > logd2:
                        best_ree1 = ree1
                        best_ree2 = ree2
                    else:
                        best_ree1 = ree2
                        best_ree2 = ree1
    
    best_pair_ree1.append(best_ree1)
    best_pair_ree2.append(best_ree2)
    best_selectivity.append(max_diff)

final_df['Best_Separation_REE1'] = best_pair_ree1
final_df['Best_Separation_REE2'] = best_pair_ree2
final_df['Best_Separation_LogD_Difference'] = best_selectivity

# Save results
print("\n9. Saving results...")
print("   Writing summary CSV (this may take a moment for large files)...")
final_df.to_csv('zinc_ree_predictions_summary.csv', index=False)

print(f"\n   ✓ Summary saved: zinc_ree_predictions_summary.csv ({len(final_df)} compounds)")
print(f"     File size: ~{len(final_df) * (7 + 9*2 + 3) * 10 / 1024 / 1024:.1f} MB (estimated)")

# Note: We skip saving the detailed file as it would be too large for 148K compounds

# Display summary statistics
print("\n" + "="*70)
print("PREDICTION SUMMARY STATISTICS")
print("="*70)
print(f"\nTotal compounds processed: {len(final_df)}")
print(f"Total predictions generated: {len(final_df) * len(REE_LIST)}")

print(f"\nLog D Statistics by REE:")
print("-"*70)

for ree in REE_LIST:
    mean_col = f'LogD_{ree}_Mean'
    unc_col = f'LogD_{ree}_Uncertainty'
    
    print(f"\n{ree}:")
    print(f"  Mean Log D:        {final_df[mean_col].mean():.3f} ± {final_df[mean_col].std():.3f}")
    print(f"  Range:             [{final_df[mean_col].min():.3f}, {final_df[mean_col].max():.3f}]")
    print(f"  Avg Uncertainty:   {final_df[unc_col].mean():.3f}")
    print(f"  Max Uncertainty:   {final_df[unc_col].max():.3f}")

# Display selectivity statistics
print("\n" + "="*70)
print("SELECTIVITY ANALYSIS")
print("="*70)

# Count most common separation pairs
pair_counts = final_df.groupby(['Best_Separation_REE1', 'Best_Separation_REE2']).size().sort_values(ascending=False)

print(f"\nMost Common Best Separation Pairs:")
print(f"{'Pair':<15} {'Count':<10} {'Percentage'}")
print("-"*70)
for (ree1, ree2), count in pair_counts.head(10).items():
    pct = 100 * count / len(final_df)
    print(f"{ree1}/{ree2:<12} {count:<10} {pct:.2f}%")

print(f"\nBest Separation Statistics:")
print(f"  Mean separation: {final_df['Best_Separation_LogD_Difference'].mean():.3f}")
print(f"  Max separation:  {final_df['Best_Separation_LogD_Difference'].max():.3f}")
print(f"  Min separation:  {final_df['Best_Separation_LogD_Difference'].min():.3f}")

# Find compounds with highest selectivity
# top_selective = final_df.nlargest(5, 'Best_Separation_LogD_Difference')
# print(f"\nTop 5 Most Selective Compounds:")
# print("-"*70)
# for idx, row in top_selective.iterrows():
#     print(f"\nZINC ID: {row['ZINC_ID']}")
#     print(f"  Pair: {row['Best_Separation_REE1']}/{row['Best_Separation_REE2']}")
#     print(f"  Log D difference: {row['Best_Separation_LogD_Difference']:.3f}")
#     print(f"  SMILES: {row['SMILES'][:80]}...")

print("\n" + "="*70)
print("Pipeline completed successfully!")
print("="*70)