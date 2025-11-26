import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score
import selfies as sf
from rdkit import Chem
import tqdm
from tqdm import tqdm
from rdkit.Chem import Crippen

#### This python code is for generation of novel ligands for binding Rare Earth Elements

#### Read the logd processed dataset
logd_ds_process_file=pd.ExcelFile('')
logd_ds = pd.read_excel(logd_ds_process_file)
smiles_list = logd_ds['Canonical SMILES'].to_list()
rdkit_smiles_list = [Chem.MolToSmiles(Chem.MolFromSmiles(smile)) for smile in smiles_list]
selfies_list = [sf.encoder(smile) for smile in rdkit_smiles_list]

#### Load the Chemical Language Model-Molgen
tokenizer = AutoTokenizer.from_pretrained("zjunlp/MolGen-large-opt")
model = AutoModelForSeq2SeqLM.from_pretrained("zjunlp/MolGen-large-opt")

#### Generate new ligands
unique_selfies_list = list(set(selfies_list))
gen_logd_mole = []
for selfie in tqdm(unique_selfies_list):
      sf_input = tokenizer(selfie, return_tensors="pt")
      molecules = model.generate(input_ids=sf_input["input_ids"],
                                    attention_mask=sf_input["attention_mask"],
                                    max_length=50,
                                    min_length=5,
                                    num_return_sequences=10,
                                    num_beams=10)
      sf_output = [tokenizer.decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=True).replace(" ","") for g in molecules]
      gen_logd_mole.append(sf_output)
##save generated ligands in txt file
gen_logd_molecules = []
with open('Generate_molecules_logd.txt', 'w') as f:
    for i in range(len(gen_logd_mole)):
        for j in range(len(gen_logd_mole[i])):
            gen_logd_molecules.append(gen_logd_mole[i][j])
            f.write(str(gen_logd_mole[i][j]) + '\n')
gen_logd_molecules = list(set(gen_logd_molecules))

#### Generated Molecules logd Prediction
with open('Generate_molecules_logd.txt') as f:
      selfies = f.readlines()
gen_logd_molecules = []
for selfie in selfies:
      gen_logd_molecules.append(selfie.replace('\n',''))
with open('Generate_molecules_logk.txt') as f:
      selfies = f.readlines()
gen_logk_molecules = []
for selfie in selfies:
      gen_logk_molecules.append(selfie.replace('\n',''))

gen_molecules = list(set(gen_logd_molecules)) + list(set(gen_logk_molecules))

gen_valid_mole_selfies = []
gen_valid_mole_smiles = []

def is_valid_selfies(selfies_string):
    try:
        smiles_string = sf.decoder(selfies_string)
        molecule = Chem.MolFromSmiles(smiles_string)
        gen_valid_mole_selfies.append(sf.encoder(smiles_string))
        gen_valid_mole_smiles.append(smiles_string)
    except:
        print("Wrong SELFIES")
    
for selfie in gen_molecules:
    is_valid_selfies(selfie)

gen_valid_mole_selfies = list(set(gen_valid_mole_selfies))
gen_valid_mole_smiles = list(set(gen_valid_mole_smiles))


