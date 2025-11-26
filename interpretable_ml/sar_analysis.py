import torch
import numpy as np
from transformers import AutoModel, AutoTokenizer
from rdkit import Chem
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import pandas as pd
from collections import defaultdict
import seaborn as sns
from typing import List, Dict, Optional
import os
from scipy.stats import pearsonr

class REELigandDimensionAnalyzer:
    """
    Analyzer for correlating MoLFormer embedding dimensions with functional group counts
    (No attention analysis - just dimension values vs FG counts)
    """
    
    def __init__(self, model_name="ibm/MoLFormer-XL-both-10pct"):
        print("Initializing REE Ligand Dimension Analyzer...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.model.eval()
        
        self.functional_groups = self._define_ree_functional_groups()
        
        print(f"✓ Loaded {len(self.functional_groups)} functional groups")
    
    def _define_ree_functional_groups(self):
        """Define functional groups relevant to REE ligands"""
        return {
            # STRONG O-DONORS
            'carboxylic_acid': 'C(=O)[OH]',
            'carboxylate': 'C(=O)[O-]',
            'phosphonic_acid': 'P(=O)([OH])[OH]',
            'phosphonate': 'P(=O)([O])[O]',
            'phosphate': 'P(=O)(O)(O)O',
            'phosphine_oxide': 'P(=O)',
            
            # CHELATING O-DONORS
            'beta_diketone': 'C(=O)CC(=O)',
            'hydroxamic_acid': 'N([OH])C(=O)',
            'catechol': 'c([OH])c[OH]',
            'salicylate': 'c([OH])c(C(=O)O)',
            
            # ALCOHOLS AND PHENOLS
            'phenol': 'c[OH]',
            'primary_alcohol': 'C[OH]',
            'secondary_alcohol': 'C([OH])C',
            'tertiary_alcohol': 'C([OH])(C)C',
            
            # AROMATIC N-DONORS
            'pyridine': 'n1ccccc1',
            'bipyridine': 'n1cccc(c1)c2ccccn2',
            'pyrimidine': 'n1cnccc1',
            'pyrazine': 'n1ccncc1',
            'quinoline': 'n1cccc2c1cccc2',
            'isoquinoline': 'c1ccc2cnccc2c1',
            
            # AZOLES
            'imidazole': 'n1cc[nH]c1',
            'pyrazole': '[nH]1nccc1',
            'triazole': 'n1[nH]ncn1',
            'oxazole': 'n1ccoc1',
            'thiazole': 'n1ccsc1',
            'benzimidazole': 'n1cnc2c1cccc2',
            'oxine': 'n1cccc2c1ccc([OH])c2',
            
            # ALIPHATIC AMINES
            'primary_amine': '[NX3;H2]',
            'secondary_amine': '[NX3;H1]',
            'tertiary_amine': '[NX3;H0;!$(N-*=O)]',
            'aromatic_amine': 'c[NH2,NH1,NH0]',
            
            # AMIDES
            'amide': 'NC(=O)',
            'primary_amide': '[NH2]C(=O)',
            'secondary_amide': '[NH1]C(=O)',
            'tertiary_amide': '[NH0]C(=O)',
            'urea': 'NC(=O)N',
            'carbamate': 'NC(=O)O',
            
            # S-DONORS
            'thiol': '[SH]',
            'sulfide': '[S;!$(S=O)]([C,c])[C,c]',
            'sulfoxide': 'S(=O)([C,c])[C,c]',
            'sulfone': 'S(=O)(=O)([C,c])[C,c]',
            'sulfonic_acid': 'S(=O)(=O)[OH]',
            'sulfonate': 'S(=O)(=O)[O-]',
            'sulfonamide': 'S(=O)(=O)N',
            'thiophene': 's1cccc1',
            
            # CHELATING STRUCTURES
            'edta_like': 'N(CC(=O)O)CC(=O)O',
            'crown_ether': 'OCCOCCO',
            'diphosphate': 'P(=O)(O)OP(=O)(O)O',
            
            # AROMATIC SCAFFOLDS
            'benzene': 'c1ccccc1',
            'naphthalene': 'c1ccc2ccccc2c1',
            'anthracene': 'c1ccc2cc3ccccc3cc2c1',
            'biphenyl': 'c1ccccc1c2ccccc2',
            'furan': 'o1cccc1',
            'pyrrole': '[nH]1cccc1',
            
            # CARBONYL COMPOUNDS
            'ketone': '[C;!$(C=O[OH,O-])](=O)[C,c]',
            'aldehyde': '[CH](=O)',
            'ester': 'C(=O)O[C,c]',
            'lactone': 'C(=O)O',
            
            # ETHERS
            'ether': '[C,c]O[C,c]',
            'aromatic_ether': 'cOc',
            'vinyl_ether': 'C=CO',
            
            # SPECIAL GROUPS
            'nitrile': 'C#N',
            'nitro': '[N+](=O)[O-]',
            'halogen_F': 'F',
            'halogen_Cl': 'Cl',
            'halogen_Br': 'Br',
            'halogen_I': 'I',
            'trifluoromethyl': 'C(F)(F)F',
            
            # MULTIPLE BONDS
            'alkene': 'C=C',
            'alkyne': 'C#C',
            'conjugated_diene': 'C=CC=C',
            
            # ADDITIONAL GROUPS
            'imine': 'C=N',
            'oxime': 'C=N[OH]',
            'hydrazone': 'C=NN',
            'azo': 'N=N',
            'azide': 'N=[N+]=[N-]',
        }
    
    def get_embeddings(self, smiles):
        """Get embedding vector from MoLFormer"""
        inputs = self.tokenizer(smiles, return_tensors="pt", padding=True)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Get [CLS] token embedding
        embeddings = outputs.last_hidden_state[:, 0, :]
        
        return embeddings[0].numpy()
    
    def count_functional_groups(self, mol):
        """Count occurrences of each functional group in molecule"""
        fg_counts = {}
        
        for group_name, smarts in self.functional_groups.items():
            try:
                pattern = Chem.MolFromSmarts(smarts)
                if pattern is not None:
                    matches = mol.GetSubstructMatches(pattern)
                    fg_counts[group_name] = len(matches)
                else:
                    fg_counts[group_name] = 0
            except Exception as e:
                fg_counts[group_name] = 0
        
        return fg_counts
    
    def process_molecule(self, smiles, dimension_indices=None):
        """Process single molecule: get embeddings and count functional groups"""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            
            # Get embeddings
            embeddings = self.get_embeddings(smiles)
            
            # Count functional groups
            fg_counts = self.count_functional_groups(mol)
            
            result = {
                'smiles': smiles,
                'full_embeddings': embeddings,
                'fg_counts': fg_counts,
                'num_atoms': mol.GetNumAtoms()
            }
            
            # Extract specific dimensions if requested
            if dimension_indices is not None:
                if isinstance(dimension_indices, int):
                    result['dimension_value'] = embeddings[dimension_indices]
                    result['dimension_idx'] = dimension_indices
                elif isinstance(dimension_indices, (list, tuple)):
                    result['dimension_values'] = embeddings[dimension_indices]
                    result['dimension_indices'] = dimension_indices
            
            return result
            
        except Exception as e:
            print(f"Error processing {smiles}: {e}")
            return None


def analyze_dataset(smiles_list: List[str], 
                   analyzer: REELigandDimensionAnalyzer,
                   dimension_indices: Optional[List[int]] = None,
                   output_dir: str = 'ree_dimension_analysis'):
    """
    Analyze dataset: correlate dimensions with functional group counts
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"REE LIGAND DIMENSION-FUNCTIONAL GROUP ANALYSIS")
    print(f"{'='*80}")
    print(f"Dataset: {len(smiles_list)} molecules")
    if dimension_indices:
        print(f"Important dimensions: {len(dimension_indices)}")
        print(f"  {dimension_indices}")
    print(f"Output: {output_dir}/")
    print(f"{'='*80}\n")
    
    all_results = []
    failed_molecules = []
    
    # Process molecules
    print("Processing molecules...")
    for i, smiles in enumerate(smiles_list):
        result = analyzer.process_molecule(smiles, dimension_indices)
        
        if result is not None:
            all_results.append(result)
        else:
            failed_molecules.append((i, smiles))
        
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(smiles_list)} processed...")
    
    print(f"\n✓ Successfully processed: {len(all_results)}/{len(smiles_list)}")
    if failed_molecules:
        print(f"✗ Failed: {len(failed_molecules)}")
    
    if len(all_results) == 0:
        print("\nERROR: No molecules processed successfully!")
        return None
    
    # Create DataFrame
    print("\nCreating dataset DataFrame...")
    
    summary_data = []
    for result in all_results:
        row = {'smiles': result['smiles'], 'num_atoms': result['num_atoms']}
        
        # Add dimension values
        if 'dimension_values' in result:
            for dim_idx, val in zip(result['dimension_indices'], result['dimension_values']):
                row[f'dim_{dim_idx}'] = val
        elif 'dimension_value' in result:
            row[f'dim_{result["dimension_idx"]}'] = result['dimension_value']
        
        # Add functional group counts
        for fg_name, count in result['fg_counts'].items():
            row[f'fg_count_{fg_name}'] = count
        
        summary_data.append(row)
    
    df = pd.DataFrame(summary_data)
    
    # Save to CSV
    csv_path = f'{output_dir}/dataset_dimensions_fg_counts.csv'
    df.to_csv(csv_path, index=False)
    print(f"✓ Saved: {csv_path}")
    
    # Functional group statistics
    print(f"\n{'='*80}")
    print("FUNCTIONAL GROUP STATISTICS")
    print(f"{'='*80}\n")
    
    fg_count_cols = [col for col in df.columns if col.startswith('fg_count_')]
    
    fg_stats = []
    for fg_col in fg_count_cols:
        fg_name = fg_col.replace('fg_count_', '')
        total_count = df[fg_col].sum()
        molecules_with_fg = (df[fg_col] > 0).sum()
        prevalence = (molecules_with_fg / len(df)) * 100
        avg_count = df[fg_col].mean()
        
        fg_stats.append({
            'functional_group': fg_name,
            'total_count': int(total_count),
            'molecules_with_fg': int(molecules_with_fg),
            'prevalence': prevalence,
            'avg_count': avg_count
        })
    
    fg_stats_df = pd.DataFrame(fg_stats)
    fg_stats_df = fg_stats_df.sort_values('prevalence', ascending=False)
    
    print(f"{'Rank':<6}{'Functional Group':<30}{'Total':<10}{'Molecules':<12}{'Prev %':<10}{'Avg/Mol'}")
    print(f"{'-'*90}")
    
    for i, row in fg_stats_df.head(15).iterrows():
        print(f"{i+1:<6}{row['functional_group']:<30}{row['total_count']:<10}"
              f"{row['molecules_with_fg']:<12}{row['prevalence']:<10.1f}{row['avg_count']:.2f}")
    
    fg_stats_df.to_csv(f'{output_dir}/functional_group_statistics.csv', index=False)
    print(f"\n✓ Saved: {output_dir}/functional_group_statistics.csv")
    
    return {
        'df': df,
        'fg_stats': fg_stats_df,
        'all_results': all_results,
        'failed_molecules': failed_molecules,
        'analyzer': analyzer
    }


def correlate_dimensions_with_functional_groups(analysis_results, output_dir='ree_dimension_analysis'):
    """
    Correlate embedding dimensions with functional group COUNTS
    This shows what chemical features each dimension encodes
    """
    print(f"\n{'='*80}")
    print("CORRELATION: EMBEDDING DIMENSIONS vs FUNCTIONAL GROUP COUNTS")
    print(f"{'='*80}\n")
    
    df = analysis_results['df']
    
    # Get dimension and FG count columns
    dim_cols = [col for col in df.columns if col.startswith('dim_')]
    fg_count_cols = [col for col in df.columns if col.startswith('fg_count_')]
    
    if not dim_cols:
        print("ERROR: No dimension columns found!")
        return None
    
    if not fg_count_cols:
        print("ERROR: No functional group count columns found!")
        return None
    
    print(f"Found {len(dim_cols)} dimensions")
    print(f"Found {len(fg_count_cols)} functional groups\n")
    
    # Calculate correlation matrix
    print("Calculating correlation matrix...")
    correlation_df = df[dim_cols + fg_count_cols]
    corr_matrix = correlation_df.corr()
    dim_fg_corr = corr_matrix.loc[dim_cols, fg_count_cols]
    
    # Find top correlations with p-values
    print("\nCalculating statistical significance...")
    
    correlations = []
    for dim in dim_cols:
        for fg in fg_count_cols:
            corr_val = dim_fg_corr.loc[dim, fg]
            
            if not np.isnan(corr_val):
                # Calculate p-value
                valid_mask = ~(df[dim].isna() | df[fg].isna())
                if valid_mask.sum() > 3:
                    _, p_val = pearsonr(df[dim][valid_mask], df[fg][valid_mask])
                else:
                    p_val = 1.0
                
                correlations.append({
                    'dimension': dim,
                    'functional_group': fg.replace('fg_count_', ''),
                    'correlation': corr_val,
                    'p_value': p_val,
                    'abs_correlation': abs(corr_val),
                    'n_samples': valid_mask.sum()
                })
    
    corr_df = pd.DataFrame(correlations)
    corr_df = corr_df.sort_values('abs_correlation', ascending=False)
    
    # Print top correlations
    print(f"\n{'='*80}")
    print("TOP CORRELATIONS: Dimensions ↔ Functional Group Counts")
    print(f"{'='*80}\n")
    
    print(f"{'Rank':<6}{'Dimension':<15}{'Functional Group':<30}{'Corr':<10}{'p-value':<12}{'Strength'}")
    print(f"{'-'*95}")
    
    for i, row in corr_df.head(30).iterrows():
        strength = 'STRONG' if row['abs_correlation'] > 0.5 else 'MODERATE' if row['abs_correlation'] > 0.3 else 'WEAK'
        sig = '***' if row['p_value'] < 0.001 else '**' if row['p_value'] < 0.01 else '*' if row['p_value'] < 0.05 else ''
        
        print(f"{i+1:<6}{row['dimension']:<15}{row['functional_group']:<30}"
              f"{row['correlation']:<10.3f}{row['p_value']:<12.4f}{strength} {sig}")
    
    # Save correlations
    corr_df.to_csv(f'{output_dir}/dimension_fg_correlations.csv', index=False)
    print(f"\n✓ Saved: {output_dir}/dimension_fg_correlations.csv")
    
    # Filter significant correlations
    significant = corr_df[corr_df['p_value'] < 0.05]
    
    if len(significant) > 0:
        significant.to_csv(f'{output_dir}/significant_correlations.csv', index=False)
        print(f"✓ Saved: {output_dir}/significant_correlations.csv")
        print(f"\nFound {len(significant)} statistically significant correlations (p < 0.05)")
    
    # Visualizations
    create_correlation_visualizations(df, dim_fg_corr, corr_df, significant, 
                                     analysis_results['fg_stats'], output_dir)
    
    # Interpretation
    print(f"\n{'='*80}")
    print("INTERPRETATION: What do the SHAP-important dimensions encode?")
    print(f"{'='*80}\n")
    
    if len(significant) > 0:
        for i, row in significant.head(10).iterrows():
            dim = row['dimension']
            fg = row['functional_group']
            corr = row['correlation']
            p_val = row['p_value']
            
            if abs(corr) > 0.5:
                if corr > 0:
                    print(f"• {dim} STRONGLY encodes '{fg}' count (r={corr:.3f}, p={p_val:.4f})")
                    print(f"  → Molecules with more {fg} groups have higher {dim} values\n")
                else:
                    print(f"• {dim} STRONGLY anti-correlates with '{fg}' count (r={corr:.3f}, p={p_val:.4f})")
                    print(f"  → Molecules with more {fg} groups have lower {dim} values\n")
            elif abs(corr) > 0.3:
                if corr > 0:
                    print(f"• {dim} moderately encodes '{fg}' count (r={corr:.3f}, p={p_val:.4f})\n")
                else:
                    print(f"• {dim} moderately anti-correlates with '{fg}' count (r={corr:.3f}, p={p_val:.4f})\n")
    else:
        print("No statistically significant correlations found (p < 0.05)")
        print("This suggests dimensions encode complex interactions rather than simple FG counts.")
    
    return {
        'correlation_matrix': dim_fg_corr,
        'all_correlations': corr_df,
        'significant_correlations': significant if len(significant) > 0 else None
    }


def create_correlation_visualizations(df, dim_fg_corr, corr_df, significant, 
                                     fg_stats, output_dir):
    """Create visualization plots"""
    
    print(f"\n{'='*80}")
    print("CREATING VISUALIZATIONS")
    print(f"{'='*80}\n")
    
    # Figure 1: Correlation Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(22, 10))
    
    # Left: Heatmap
    ax1 = axes[0]
    
    # Select top 25 FGs by prevalence or variance
    top_fgs = fg_stats.head(15)['functional_group'].tolist()
    top_fg_cols = [f'fg_count_{fg}' for fg in top_fgs]
    
    # Filter correlation matrix
    dim_fg_corr_filtered = dim_fg_corr[top_fg_cols]
    
    sns.heatmap(dim_fg_corr_filtered, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, vmin=-1, vmax=1, ax=ax1, 
                cbar_kws={'label': 'Correlation Coefficient'},
                linewidths=0.5, linecolor='gray')
    
    ax1.set_xlabel('Functional Group', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Embedding Dimension', fontsize=13, fontweight='bold')
    ax1.set_title('Correlation: Dimensions ↔ Functional Group Counts', 
                  fontsize=14, fontweight='bold', pad=15)
    
    # Fix x-axis labels
    xticklabels = [label.get_text().replace('fg_count_', '') for label in ax1.get_xticklabels()]
    ax1.set_xticklabels(xticklabels, rotation=45, ha='right', fontsize=10)
    ax1.set_yticklabels(ax1.get_yticklabels(), fontsize=10)
    
    # Right: Top correlations bar plot
    ax2 = axes[1]
    
    top_30 = corr_df.head(15).copy()
    colors = ['red' if x < 0 else 'green' for x in top_30['correlation']]
    
    y_pos = np.arange(len(top_30))
    bars = ax2.barh(y_pos, top_30['correlation'], color=colors, alpha=0.7, 
                    edgecolor='black', linewidth=0.8)
    
    # Add significance markers
    for i, (idx, row) in enumerate(top_30.iterrows()):
        if row['p_value'] < 0.001:
            marker = '***'
        elif row['p_value'] < 0.01:
            marker = '**'
        elif row['p_value'] < 0.05:
            marker = '*'
        else:
            marker = ''
        
        if marker:
            x_pos = row['correlation'] + (0.04 if row['correlation'] > 0 else -0.08)
            ax2.text(x_pos, i, marker, va='center', fontsize=12, fontweight='bold')
    
    labels = [f"{row['dimension']} ↔ {row['functional_group']}" 
              for _, row in top_30.iterrows()]
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9)
    ax2.set_xlabel('Correlation Coefficient', fontsize=13, fontweight='bold')
    ax2.set_title('Top 30 Dimension-FG Correlations', fontsize=14, fontweight='bold', pad=15)
    ax2.axvline(x=0, color='black', linestyle='-', linewidth=1.5)
    ax2.grid(axis='x', alpha=0.3, linestyle='--')
    ax2.invert_yaxis()
    ax2.set_xlim(-1, 1)
    
    # Add legend for significance
    ax2.text(0.02, 0.98, '*** p<0.001  ** p<0.01  * p<0.05', 
             transform=ax2.transAxes, fontsize=9, va='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    heatmap_path = f'{output_dir}/correlation_heatmap.png'
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {heatmap_path}")
    plt.show()
    
    # Figure 2: Scatter plots for top significant correlations
    if len(significant) > 0:
        print("\nCreating scatter plots for significant correlations...")
        
        n_plots = min(6, len(significant))
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for idx, (_, row) in enumerate(significant.head(n_plots).iterrows()):
            ax = axes[idx]
            
            dim = row['dimension']
            fg = f"fg_count_{row['functional_group']}"
            
            # Get data
            x_data = df[dim]
            y_data = df[fg]
            
            # Scatter plot
            ax.scatter(x_data, y_data, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
            
            # Add trend line
            if len(x_data) > 1:
                z = np.polyfit(x_data, y_data, 1)
                p = np.poly1d(z)
                x_trend = np.linspace(x_data.min(), x_data.max(), 100)
                ax.plot(x_trend, p(x_trend), "r--", linewidth=2, alpha=0.8)
            
            ax.set_xlabel(f'{dim} value', fontsize=11, fontweight='bold')
            ax.set_ylabel(f"{row['functional_group']}\ncount", fontsize=11, fontweight='bold')
            
            title = f"r = {row['correlation']:.3f}, p = {row['p_value']:.4f}"
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3, linestyle='--')
        
        # Hide unused subplots
        for idx in range(n_plots, 6):
            axes[idx].axis('off')
        
        plt.suptitle('Top Significant Dimension-Functional Group Correlations', 
                    fontsize=15, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        scatter_path = f'{output_dir}/correlation_scatterplots.png'
        plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {scatter_path}")
        plt.show()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("REE LIGAND: DIMENSION vs FUNCTIONAL GROUP COUNT ANALYSIS")
    print("="*80 + "\n")
    
    # Initialize analyzer
    analyzer = REELigandDimensionAnalyzer()
    
    # Load dataset
    df = pd.read_csv('/home/song/ml/REE_ML/github/data_pH/REE_LogD_Processed_Dataset.csv')
    smiles_list = df['Canonical SMILES'].tolist()
    smiles_list = list(set(smiles_list))
    
    print(f"\nLoaded {len(smiles_list)} unique molecules\n")
    
    # SHAP-important dimensions
    important_dimensions = [213, 604, 665, 749, 554, 725, 737, 496, 647, 234, 448, 226, 549, 436]
    
    # Analyze dataset
    print("="*80)
    print("STEP 1: EXTRACT DIMENSIONS AND COUNT FUNCTIONAL GROUPS")
    print("="*80 + "\n")
    
    analysis_results = analyze_dataset(
        smiles_list=smiles_list,
        analyzer=analyzer,
        dimension_indices=important_dimensions,
        output_dir='ree_dimension_analysis'
    )
    
    if analysis_results:
        # Correlate dimensions with FG counts
        print("\n" + "="*80)
        print("STEP 2: CORRELATE DIMENSIONS WITH FUNCTIONAL GROUP COUNTS")
        print("="*80 + "\n")
        
        correlation_results = correlate_dimensions_with_functional_groups(
            analysis_results=analysis_results,
            output_dir='ree_dimension_analysis'
        )
        
        print("\n" + "="*80)
        print("✓ ANALYSIS COMPLETE")
        print("="*80)
        print("\nResults saved to: ree_dimension_analysis/")
        print("  - dataset_dimensions_fg_counts.csv")
        print("  - functional_group_statistics.csv")
        print("  - dimension_fg_correlations.csv")
        print("  - significant_correlations.csv")
        print("  - correlation_heatmap.png")
        print("  - correlation_scatterplots.png")