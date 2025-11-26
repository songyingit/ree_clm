from transformers import AutoTokenizer, AutoModel, T5ForConditionalGeneration, RobertaModel, RobertaTokenizer
import torch
import os
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim as optim
import matplotlib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import accuracy_score
from rdkit import Chem, DataStructs
import tqdm
from tqdm import tqdm
from rdkit.Chem import AllChem, Descriptors
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")
import pickle
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def molformer_embs_gen(smiles_list, model, tokenizer, batch_size=1024):
    """Generate MolFormer embeddings with batching"""
    embeddings = []
    for i in tqdm(range(0, len(smiles_list), batch_size), desc="MolFormer Embeddings"):
        batch_smiles = smiles_list[i:i+batch_size]
        tokenized_smiles = tokenizer(batch_smiles, padding=True, return_tensors="pt")
        with torch.no_grad():
            output = model(**tokenized_smiles)
        batch_embeddings = output.pooler_output
        embeddings.append(batch_embeddings.cpu().numpy())
    return np.vstack(embeddings)

def molt5_embs_gen(smiles_list, model, tokenizer, batch_size=32):
    """Generate MolT5 embeddings with batching (smaller batches due to model size)"""
    embeddings = []
    for i in tqdm(range(0, len(smiles_list), batch_size), desc="MolT5 Embeddings"):
        batch_smiles = smiles_list[i:i+batch_size]
        inputs = tokenizer(batch_smiles, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            outputs = model.encoder(**inputs)
        # Mean pooling over sequence dimension
        batch_embeddings = outputs.last_hidden_state.mean(dim=1)
        embeddings.append(batch_embeddings.cpu().numpy())
    return np.vstack(embeddings)

def chemberta_embs_gen(smiles_list, model, tokenizer, batch_size=128):
    """Generate ChemBERTa embeddings with batching"""
    embeddings = []
    for i in tqdm(range(0, len(smiles_list), batch_size), desc="ChemBERTa Embeddings"):
        batch_smiles = smiles_list[i:i+batch_size]
        inputs = tokenizer(batch_smiles, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        # Mean pooling over sequence dimension
        batch_embeddings = outputs.last_hidden_state.mean(dim=1)
        embeddings.append(batch_embeddings.cpu().numpy())
    return np.vstack(embeddings)

def generate_ecfp_fingerprints(smiles_list, radius=2, nBits=1024):
    """Generate ECFP (Extended Connectivity Fingerprints) - Morgan Fingerprints"""
    fingerprints = []
    for smiles in tqdm(smiles_list, desc="Generating ECFP"):
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nBits)
            fp_array = np.zeros((nBits,), dtype=int)
            DataStructs.ConvertToNumpyArray(fp, fp_array)
            fingerprints.append(fp_array)
        else:
            # Handle invalid SMILES
            fingerprints.append(np.zeros(nBits, dtype=int))
    return np.array(fingerprints)

def calculate_descriptors(df, smiles_list):
    """Calculate RDKit physicochemical descriptors"""
    descriptor_names = [name for name, _ in Descriptors.descList]
    descriptors_df = pd.DataFrame(index=range(len(smiles_list)), columns=descriptor_names)
    
    for index, smiles in enumerate(tqdm(smiles_list, desc="Calculating Descriptors")):
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            for name, func in Descriptors.descList:
                try:
                    descriptors_df.at[index, name] = func(mol)
                except Exception as e:
                    descriptors_df.at[index, name] = None
        else:
            descriptors_df.loc[index] = None
    
    descriptors_df = descriptors_df.where(pd.notnull(descriptors_df), other=pd.NA)
    descriptors_df.dropna(axis=1, how='any', inplace=True)
    print(f"Descriptors shape: {descriptors_df.shape}")
    return descriptors_df

def save_features_and_labels(feature_array, label_array, save_dir, prefix):
    """Helper function to save features and labels"""
    os.makedirs(save_dir, exist_ok=True)
    np.save(f'{save_dir}/{prefix}_features.npy', feature_array)
    np.save(f'{save_dir}/{prefix}_labels.npy', label_array)
    print(f'Saved to {save_dir}/')
    print(f'  Features shape: {feature_array.shape}')
    print(f'  Labels shape: {label_array.shape}')


if __name__ == '__main__':
    
    # Load datasets
    print("Loading datasets...")
    df = pd.read_csv('REE_LogD_Cleaned_Dataset.csv')
    ree_df = pd.read_csv('REE_features.csv')
    org_sol_df = pd.read_csv('organic_solvent_features.csv')

    # Prepare feature DataFrames
    ree_features = ree_df.set_index('REE').add_prefix('REE ')
    org_sol_features = org_sol_df.set_index('Solvent')
    solvent_feature_cols = [col for col in org_sol_df.columns if col != 'Solvent']

    # Merge features
    print("Merging features...")
    merged_df = df.merge(ree_features, left_on='REE', right_index=True, how='left')
    merged_df = merged_df.merge(
        org_sol_features.add_prefix('Organic Solvent A '),
        left_on='Organic Solvent A',
        right_index=True,
        how='left'
    )
    merged_df = merged_df.merge(
        org_sol_features.add_prefix('Organic Solvent B '),
        left_on='Organic Solvent B',
        right_index=True,
        how='left'
    )
    
    # Fill missing solvent B features with 0
    b_feature_cols = [f'Organic Solvent B {col}' for col in solvent_feature_cols]
    merged_df[b_feature_cols] = merged_df[b_feature_cols].fillna(0)
    
    print(merged_df.info())
    merged_df.to_csv('REE_LogD_Processed_Dataset.csv', index=False)

    # Prepare SMILES and base features
    smiles_list = merged_df['Canonical SMILES'].to_list()
    rdkit_smiles_list = [Chem.MolToSmiles(Chem.MolFromSmiles(smile)) for smile in smiles_list]
    
    # Extract base features (all numeric columns except Log D)
    numeric_feature_df = merged_df.select_dtypes(include=[np.number]).drop(columns=['Log D'])
    base_feature_array = numeric_feature_df.to_numpy(dtype=np.float32)
    label_array = merged_df['Log D'].to_numpy(dtype=np.float32)
    
    print(f"\nBase features shape: {base_feature_array.shape}")
    print(f"Labels shape: {label_array.shape}\n")

    # =====================================================================
    # 1. MolFormer Embeddings
    # =====================================================================
    print("\n" + "="*70)
    print("Generating MolFormer Embeddings")
    print("="*70)
    model = AutoModel.from_pretrained("ibm/MoLFormer-XL-both-10pct", 
                                      deterministic_eval=True, 
                                      trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained("ibm/MoLFormer-XL-both-10pct", 
                                              trust_remote_code=True)
    
    molformer_embeddings = molformer_embs_gen(rdkit_smiles_list, model, tokenizer, batch_size=1024)
    molformer_features = np.hstack([base_feature_array, molformer_embeddings.astype(np.float32)])
    save_features_and_labels(molformer_features, label_array, 'molformer_training_data', 'molformer')
    
    # Clean up
    del model, tokenizer, molformer_embeddings
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # # =====================================================================
    # # 2. MolT5 Embeddings
    # # =====================================================================
    print("\n" + "="*70)
    print("Generating MolT5 Embeddings")
    print("="*70)
    tokenizer = AutoTokenizer.from_pretrained("laituan245/molt5-large", model_max_length=512)
    model = T5ForConditionalGeneration.from_pretrained('laituan245/molt5-large')
    
    molt5_embeddings = molt5_embs_gen(rdkit_smiles_list, model, tokenizer, batch_size=32)
    molt5_features = np.hstack([base_feature_array, molt5_embeddings.astype(np.float32)])
    save_features_and_labels(molt5_features, label_array, 'molt5_training_data', 'molt5')
    
    # Clean up
    del model, tokenizer, molt5_embeddings
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # # =====================================================================
    # # 3. ChemBERTa Embeddings
    # # =====================================================================
    print("\n" + "="*70)
    print("Generating ChemBERTa Embeddings")
    print("="*70)
    model_version = 'DeepChem/ChemBERTa-77M-MLM'
    model = RobertaModel.from_pretrained(model_version)
    tokenizer = RobertaTokenizer.from_pretrained(model_version)
    
    chemberta_embeddings = chemberta_embs_gen(rdkit_smiles_list, model, tokenizer, batch_size=128)
    chemberta_features = np.hstack([base_feature_array, chemberta_embeddings.astype(np.float32)])
    save_features_and_labels(chemberta_features, label_array, 'chemberta_training_data', 'chemberta')
    
    # Clean up
    del model, tokenizer, chemberta_embeddings
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # # =====================================================================
    # # 4. ECFP (Extended Connectivity Fingerprints)
    # # =====================================================================
    print("\n" + "="*70)
    print("Generating ECFP Fingerprints")
    print("="*70)
    ecfp_fingerprints = generate_ecfp_fingerprints(smiles_list, radius=2, nBits=1024)
    ecfp_features = np.hstack([base_feature_array, ecfp_fingerprints.astype(np.float32)])
    save_features_and_labels(ecfp_features, label_array, 'ECFP_training_data', 'ECFP')

    # # =====================================================================
    # # 5. Physicochemical Descriptors
    # # =====================================================================
    print("\n" + "="*70)
    print("Calculating Physicochemical Descriptors")
    print("="*70)
    pcd_df = calculate_descriptors(merged_df, smiles_list)
    pcd_array = pcd_df.to_numpy(dtype=np.float32)
    pcd_features = np.hstack([base_feature_array, pcd_array])
    save_features_and_labels(pcd_features, label_array, 'PCD_training_data', 'PCD')
    
    # Also save the descriptors DataFrame for reference
    pcd_df.to_csv('PCD_training_data/descriptors.csv', index=False)
    
    print("\n" + "="*70)
    print("All embeddings and features generated successfully!")
    print("="*70)