#%%writefile app.py
# app.py
import streamlit as st
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
import joblib

# Load the trained model cleanly
model = joblib.load('/content/best_model.pkl')

# Same fingerprint function
def smiles_to_fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    return np.array(fp)

# Streamlit UI
st.title("Drug Discovery ML Demo")
st.subheader("Blood-Brain Barrier Permeability Predictor")
st.write("Enter a molecule SMILES → Get instant prediction!")

# User input
smiles_input = st.text_input("Enter SMILES (example: CC(=O)OC1=CC=CC=C1C(=O)O)",
                            value="CC(=O)OC1=CC=CC=C1C(=O)O")

if st.button("Predict"):
    fp = smiles_to_fingerprint(smiles_input)

    if fp is None:
        st.error("Invalid SMILES! Please check.")
    else:
        prediction = model.predict([fp])[0]
        probability = model.predict_proba([fp])[0][1]  # probability of crossing

        if prediction == 1:
            st.success(f"✅ YES – This molecule is predicted to CROSS the Blood-Brain Barrier")
        else:
            st.error(f"❌ NO – This molecule is predicted NOT to cross the Blood-Brain Barrier")

        st.progress(probability)
        st.write(f"Confidence: **{probability:.1%}** chance it crosses BBB")

        st.info("This demo uses a tiny real dataset + Gradient Boosting + RDKit fingerprints")
