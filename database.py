"""
database.py - Base de données de spectres de référence moléculaires
===================================================================
Contient les spectres de référence IR, UV-Vis, RMN ¹H et RMN ¹³C
pour une large collection de molécules organiques courantes.
"""

import numpy as np

# ============================================================
# BASE DE DONNÉES MOLÉCULAIRES
# ============================================================

MOLECULES_DB = {
    "acetone": {
        "name": "Acétone",
        "formula": "C₃H₆O",
        "smiles": "CC(=O)C",
        "mw": 58.08,
        "functional_groups": ["cétone"],
        "cas": "67-64-1",
        "ir_bands": {
            1715: {"intensity": "strong", "assignment": "C=O stretch (cétone)"},
            1435: {"intensity": "medium", "assignment": "C-H bending (CH₃)"},
            1360: {"intensity": "medium", "assignment": "CH₃ symétrique bend"},
            1215: {"intensity": "medium", "assignment": "C-C stretch"},
            1085: {"intensity": "weak", "assignment": "C-C-C bending"},
        },
        "uv_vis": {
            "lambda_max": 279,
            "epsilon": 15,
            "solvent": "hexane",
            "transition": "n→π* (C=O)",
        },
        "nmr_h1": [
            {"shift": 2.17, "multiplicity": "s", "integration": 6, "assignment": "CH₃ (2x)"},
        ],
        "nmr_c13": [
            {"shift": 206.4, "assignment": "C=O"},
            {"shift": 30.9, "assignment": "CH₃ (2x)"},
        ],
    },
    "ethanol": {
        "name": "Éthanol",
        "formula": "C₂H₆O",
        "smiles": "CCO",
        "mw": 46.07,
        "functional_groups": ["alcool primaire"],
        "cas": "64-17-5",
        "ir_bands": {
            3350: {"intensity": "strong", "assignment": "O-H stretch (large)"},
            2980: {"intensity": "medium", "assignment": "C-H stretch (sp³)"},
            1450: {"intensity": "medium", "assignment": "C-H bend (CH₂)"},
            1375: {"intensity": "medium", "assignment": "CH₃ symétrique bend"},
            1085: {"intensity": "strong", "assignment": "C-O stretch (alcool)"},
            880: {"intensity": "weak", "assignment": "O-H wag"},
        },
        "uv_vis": {
            "lambda_max": None,
            "epsilon": None,
            "solvent": None,
            "transition": "Pas d'absorption UV notable (<200nm)",
        },
        "nmr_h1": [
            {"shift": 3.71, "multiplicity": "q", "integration": 2, "assignment": "CH₂"},
            {"shift": 1.20, "multiplicity": "t", "integration": 3, "assignment": "CH₃"},
            {"shift": 2.60, "multiplicity": "s", "integration": 1, "assignment": "OH (échangeable)"},
        ],
        "nmr_c13": [
            {"shift": 58.4, "assignment": "CH₂-O"},
            {"shift": 18.2, "assignment": "CH₃"},
        ],
    },
    "acetic_acid": {
        "name": "Acide acétique",
        "formula": "C₂H₄O₂",
        "smiles": "CC(=O)O",
        "mw": 60.05,
        "functional_groups": ["acide carboxylique"],
        "cas": "64-19-7",
        "ir_bands": {
            3000: {"intensity": "strong", "assignment": "O-H stretch (très large, 2500-3300)"},
            1710: {"intensity": "strong", "assignment": "C=O stretch (acide)"},
            1415: {"intensity": "medium", "assignment": "C-O stretch"},
            1280: {"intensity": "medium", "assignment": "C-O stretch (OH)"},
            940: {"intensity": "medium", "assignment": "O-H bend"},
        },
        "uv_vis": {
            "lambda_max": 204,
            "epsilon": 60,
            "solvent": "eau",
            "transition": "n→π* (COOH)",
        },
        "nmr_h1": [
            {"shift": 2.10, "multiplicity": "s", "integration": 3, "assignment": "CH₃"},
            {"shift": 11.8, "multiplicity": "s", "integration": 1, "assignment": "COOH (très large)"},
        ],
        "nmr_c13": [
            {"shift": 178.1, "assignment": "C=O (COOH)"},
            {"shift": 20.8, "assignment": "CH₃"},
        ],
    },
    "benzene": {
        "name": "Benzène",
        "formula": "C₆H₆",
        "smiles": "c1ccccc1",
        "mw": 78.11,
        "functional_groups": ["aromatique"],
        "cas": "71-43-2",
        "ir_bands": {
            3060: {"intensity": "weak", "assignment": "C-H stretch aromatique"},
            1475: {"intensity": "medium", "assignment": "C=C stretch aromatique"},
            1035: {"intensity": "medium", "assignment": "C-H bend (out-of-plane)"},
            675: {"intensity": "strong", "assignment": "C-H wag (mono-substitué)"},
        },
        "uv_vis": {
            "lambda_max": 255,
            "epsilon": 204,
            "solvent": "hexane",
            "transition": "π→π* (benzène, band B)",
        },
        "nmr_h1": [
            {"shift": 7.27, "multiplicity": "s", "integration": 6, "assignment": "Ar-H (6H)"},
        ],
        "nmr_c13": [
            {"shift": 128.5, "assignment": "C aromatique (tous identiques)"},
        ],
    },
    "toluene": {
        "name": "Toluène",
        "formula": "C₇H₈",
        "smiles": "Cc1ccccc1",
        "mw": 92.14,
        "functional_groups": ["aromatique", "méthyle"],
        "cas": "108-88-3",
        "ir_bands": {
            3025: {"intensity": "weak", "assignment": "C-H stretch aromatique"},
            2920: {"intensity": "medium", "assignment": "C-H stretch CH₃ (sp³)"},
            1605: {"intensity": "medium", "assignment": "C=C aromatique"},
            1495: {"intensity": "medium", "assignment": "C=C aromatique"},
            730: {"intensity": "strong", "assignment": "C-H wag (mono-substitué)"},
            695: {"intensity": "strong", "assignment": "C-H wag (mono-substitué)"},
        },
        "uv_vis": {
            "lambda_max": 261,
            "epsilon": 270,
            "solvent": "hexane",
            "transition": "π→π* (toluène)",
        },
        "nmr_h1": [
            {"shift": 7.20, "multiplicity": "m", "integration": 5, "assignment": "Ar-H"},
            {"shift": 2.35, "multiplicity": "s", "integration": 3, "assignment": "CH₃ aromatique"},
        ],
        "nmr_c13": [
            {"shift": 137.7, "assignment": "C quaternaire aromatique"},
            {"shift": 129.3, "assignment": "CH aromatique (meta)"},
            {"shift": 128.4, "assignment": "CH aromatique (para)"},
            {"shift": 125.5, "assignment": "CH aromatique (ortho)"},
            {"shift": 21.3, "assignment": "CH₃"},
        ],
    },
    "benzaldehyde": {
        "name": "Benzaldéhyde",
        "formula": "C₇H₆O",
        "smiles": "O=Cc1ccccc1",
        "mw": 106.12,
        "functional_groups": ["aromatique", "aldéhyde"],
        "cas": "100-52-7",
        "ir_bands": {
            2820: {"intensity": "medium", "assignment": "C-H stretch aldéhyde (doublet)"},
            2720: {"intensity": "medium", "assignment": "C-H stretch aldéhyde (doublet)"},
            1703: {"intensity": "strong", "assignment": "C=O stretch (aldéhyde conjugué)"},
            1600: {"intensity": "medium", "assignment": "C=C aromatique"},
            1497: {"intensity": "medium", "assignment": "C=C aromatique"},
            745: {"intensity": "strong", "assignment": "C-H wag (mono-substitué)"},
            690: {"intensity": "strong", "assignment": "C-H wag (mono-substitué)"},
        },
        "uv_vis": {
            "lambda_max": 244,
            "epsilon": 15000,
            "solvent": "éthanol",
            "transition": "π→π* (C=O conjugué)",
        },
        "nmr_h1": [
            {"shift": 10.00, "multiplicity": "s", "integration": 1, "assignment": "CHO"},
            {"shift": 7.90, "multiplicity": "d", "integration": 2, "assignment": "Ar-H (ortho)"},
            {"shift": 7.60, "multiplicity": "m", "integration": 1, "assignment": "Ar-H (para)"},
            {"shift": 7.50, "multiplicity": "m", "integration": 2, "assignment": "Ar-H (meta)"},
        ],
        "nmr_c13": [
            {"shift": 192.1, "assignment": "C=O (aldéhyde)"},
            {"shift": 136.5, "assignment": "C quaternaire aromatique"},
            {"shift": 135.1, "assignment": "CH aromatique (para)"},
            {"shift": 129.6, "assignment": "CH aromatique (ortho)"},
            {"shift": 128.6, "assignment": "CH aromatique (meta)"},
        ],
    },
    "methyl_acetate": {
        "name": "Acétate de méthyle",
        "formula": "C₃H₆O₂",
        "smiles": "CC(=O)OC",
        "mw": 74.08,
        "functional_groups": ["ester"],
        "cas": "79-20-9",
        "ir_bands": {
            1745: {"intensity": "strong", "assignment": "C=O stretch (ester)"},
            1440: {"intensity": "medium", "assignment": "C-H bend"},
            1370: {"intensity": "medium", "assignment": "CH₃ symétrique"},
            1240: {"intensity": "strong", "assignment": "C-O stretch (ester, acétate)"},
            1050: {"intensity": "strong", "assignment": "C-O stretch (ester, méthyle)"},
        },
        "uv_vis": {
            "lambda_max": 204,
            "epsilon": 120,
            "solvent": "eau",
            "transition": "n→π* (ester)",
        },
        "nmr_h1": [
            {"shift": 3.67, "multiplicity": "s", "integration": 3, "assignment": "OCH₃"},
            {"shift": 2.06, "multiplicity": "s", "integration": 3, "assignment": "COCH₃"},
        ],
        "nmr_c13": [
            {"shift": 170.7, "assignment": "C=O (ester)"},
            {"shift": 51.4, "assignment": "OCH₃"},
            {"shift": 20.7, "assignment": "COCH₃"},
        ],
    },
    "aniline": {
        "name": "Aniline",
        "formula": "C₆H₇N",
        "smiles": "Nc1ccccc1",
        "mw": 93.13,
        "functional_groups": ["aromatique", "amine primaire"],
        "cas": "62-53-3",
        "ir_bands": {
            3430: {"intensity": "medium", "assignment": "N-H stretch asymétrique"},
            3350: {"intensity": "medium", "assignment": "N-H stretch symétrique"},
            1620: {"intensity": "strong", "assignment": "N-H bend (amine)"},
            1600: {"intensity": "medium", "assignment": "C=C aromatique"},
            1500: {"intensity": "medium", "assignment": "C=C aromatique"},
            1280: {"intensity": "strong", "assignment": "C-N stretch"},
            750: {"intensity": "strong", "assignment": "C-H wag (mono-substitué)"},
        },
        "uv_vis": {
            "lambda_max": 230,
            "epsilon": 8600,
            "solvent": "eau",
            "transition": "π→π* (aniline, band E2)",
        },
        "nmr_h1": [
            {"shift": 7.10, "multiplicity": "m", "integration": 2, "assignment": "Ar-H (meta)"},
            {"shift": 6.75, "multiplicity": "m", "integration": 3, "assignment": "Ar-H (ortho+para)"},
            {"shift": 3.70, "multiplicity": "s", "integration": 2, "assignment": "NH₂"},
        ],
        "nmr_c13": [
            {"shift": 147.0, "assignment": "C-N aromatique"},
            {"shift": 118.1, "assignment": "CH aromatique (ortho)"},
            {"shift": 113.7, "assignment": "CH aromatique (para)"},
            {"shift": 129.2, "assignment": "CH aromatique (meta)"},
        ],
    },
    "phenol": {
        "name": "Phénol",
        "formula": "C₆H₆O",
        "smiles": "Oc1ccccc1",
        "mw": 94.11,
        "functional_groups": ["aromatique", "phénol"],
        "cas": "108-95-2",
        "ir_bands": {
            3350: {"intensity": "strong", "assignment": "O-H stretch (phénol)"},
            1595: {"intensity": "strong", "assignment": "C=C aromatique"},
            1495: {"intensity": "medium", "assignment": "C=C aromatique"},
            1230: {"intensity": "strong", "assignment": "C-O stretch (phénol)"},
            1150: {"intensity": "medium", "assignment": "C-O stretch"},
            755: {"intensity": "strong", "assignment": "C-H wag (mono-substitué)"},
        },
        "uv_vis": {
            "lambda_max": 270,
            "epsilon": 1450,
            "solvent": "eau",
            "transition": "π→π* (phénol)",
        },
        "nmr_h1": [
            {"shift": 7.30, "multiplicity": "m", "integration": 2, "assignment": "Ar-H (meta)"},
            {"shift": 6.90, "multiplicity": "m", "integration": 3, "assignment": "Ar-H (ortho+para)"},
            {"shift": 5.05, "multiplicity": "s", "integration": 1, "assignment": "OH"},
        ],
        "nmr_c13": [
            {"shift": 155.6, "assignment": "C-O aromatique"},
            {"shift": 130.2, "assignment": "CH aromatique (meta)"},
            {"shift": 121.1, "assignment": "CH aromatique (para)"},
            {"shift": 115.6, "assignment": "CH aromatique (ortho)"},
        ],
    },
    "ethylbenzene": {
        "name": "Éthylbenzène",
        "formula": "C₈H₁₀",
        "smiles": "CCc1ccccc1",
        "mw": 106.17,
        "functional_groups": ["aromatique", "éthyle"],
        "cas": "100-41-4",
        "ir_bands": {
            3025: {"intensity": "weak", "assignment": "C-H stretch aromatique"},
            2960: {"intensity": "medium", "assignment": "C-H stretch CH₃"},
            2930: {"intensity": "medium", "assignment": "C-H stretch CH₂"},
            1605: {"intensity": "medium", "assignment": "C=C aromatique"},
            1495: {"intensity": "medium", "assignment": "C=C aromatique"},
            775: {"intensity": "strong", "assignment": "C-H wag (mono-substitué)"},
            700: {"intensity": "strong", "assignment": "C-H wag (mono-substitué)"},
        },
        "uv_vis": {
            "lambda_max": 261,
            "epsilon": 200,
            "solvent": "hexane",
            "transition": "π→π* (éthylbenzène)",
        },
        "nmr_h1": [
            {"shift": 7.20, "multiplicity": "m", "integration": 5, "assignment": "Ar-H"},
            {"shift": 2.65, "multiplicity": "q", "integration": 2, "assignment": "CH₂"},
            {"shift": 1.25, "multiplicity": "t", "integration": 3, "assignment": "CH₃"},
        ],
        "nmr_c13": [
            {"shift": 144.0, "assignment": "C quaternaire aromatique"},
            {"shift": 128.3, "assignment": "CH aromatique"},
            {"shift": 127.7, "assignment": "CH aromatique"},
            {"shift": 125.7, "assignment": "CH aromatique"},
            {"shift": 28.9, "assignment": "CH₂"},
            {"shift": 15.6, "assignment": "CH₃"},
        ],
    },
    "chloroform": {
        "name": "Chloroforme",
        "formula": "CHCl₃",
        "smiles": "ClC(Cl)Cl",
        "mw": 119.38,
        "functional_groups": ["halogénure"],
        "cas": "67-66-3",
        "ir_bands": {
            3015: {"intensity": "weak", "assignment": "C-H stretch (CHCl₃)"},
            1215: {"intensity": "strong", "assignment": "C-H bend"},
            750: {"intensity": "strong", "assignment": "C-Cl stretch"},
        },
        "uv_vis": {
            "lambda_max": None,
            "epsilon": None,
            "solvent": None,
            "transition": "Pas d'absorption UV notable",
        },
        "nmr_h1": [
            {"shift": 7.26, "multiplicity": "s", "integration": 1, "assignment": "CHCl₃"},
        ],
        "nmr_c13": [
            {"shift": 77.0, "assignment": "CHCl₃ (triplet)"},
        ],
    },
    "acetamide": {
        "name": "Acétamide",
        "formula": "C₂H₅NO",
        "smiles": "CC(=O)N",
        "mw": 59.07,
        "functional_groups": ["amide primaire"],
        "cas": "60-35-5",
        "ir_bands": {
            3350: {"intensity": "strong", "assignment": "N-H stretch (doublet, amide I)"},
            3180: {"intensity": "strong", "assignment": "N-H stretch symétrique"},
            1690: {"intensity": "strong", "assignment": "C=O stretch (amide I)"},
            1620: {"intensity": "strong", "assignment": "N-H bend (amide II)"},
            1415: {"intensity": "medium", "assignment": "CH₃ bend"},
            1360: {"intensity": "medium", "assignment": "C-N stretch (amide III)"},
        },
        "uv_vis": {
            "lambda_max": 214,
            "epsilon": 60,
            "solvent": "eau",
            "transition": "n→π* (amide)",
        },
        "nmr_h1": [
            {"shift": 1.98, "multiplicity": "s", "integration": 3, "assignment": "CH₃"},
            {"shift": 6.60, "multiplicity": "s", "integration": 1, "assignment": "NH₂ (large)"},
            {"shift": 6.40, "multiplicity": "s", "integration": 1, "assignment": "NH₂ (large)"},
        ],
        "nmr_c13": [
            {"shift": 172.8, "assignment": "C=O (amide)"},
            {"shift": 22.4, "assignment": "CH₃"},
        ],
    },
    "dmso": {
        "name": "Diméthylsulfoxyde (DMSO)",
        "formula": "C₂H₆OS",
        "smiles": "CS(=O)C",
        "mw": 78.13,
        "functional_groups": ["sulfoxyde"],
        "cas": "67-68-5",
        "ir_bands": {
            3000: {"intensity": "weak", "assignment": "C-H stretch (sp³)"},
            1050: {"intensity": "strong", "assignment": "S=O stretch"},
            950: {"intensity": "strong", "assignment": "S=O stretch symétrique"},
            705: {"intensity": "medium", "assignment": "C-S stretch"},
        },
        "uv_vis": {
            "lambda_max": None,
            "epsilon": None,
            "solvent": None,
            "transition": "Pas d'absorption UV notable",
        },
        "nmr_h1": [
            {"shift": 2.50, "multiplicity": "s", "integration": 6, "assignment": "2x CH₃"},
        ],
        "nmr_c13": [
            {"shift": 39.5, "assignment": "CH₃ (DMSO)"},
        ],
    },
    "diethyl_ether": {
        "name": "Éther diéthylique",
        "formula": "C₄H₁₀O",
        "smiles": "CCOCC",
        "mw": 74.12,
        "functional_groups": ["éther"],
        "cas": "60-29-7",
        "ir_bands": {
            2970: {"intensity": "medium", "assignment": "C-H stretch (sp³)"},
            1455: {"intensity": "medium", "assignment": "C-H bend (CH₂)"},
            1380: {"intensity": "medium", "assignment": "CH₃ symétrique"},
            1125: {"intensity": "strong", "assignment": "C-O-C stretch asymétrique"},
            1050: {"intensity": "strong", "assignment": "C-O-C stretch symétrique"},
            850: {"intensity": "medium", "assignment": "C-C-O bend"},
        },
        "uv_vis": {
            "lambda_max": None,
            "epsilon": None,
            "solvent": None,
            "transition": "Pas d'absorption UV notable (<200nm)",
        },
        "nmr_h1": [
            {"shift": 3.48, "multiplicity": "q", "integration": 4, "assignment": "2x CH₂-O"},
            {"shift": 1.21, "multiplicity": "t", "integration": 6, "assignment": "2x CH₃"},
        ],
        "nmr_c13": [
            {"shift": 66.1, "assignment": "CH₂-O"},
            {"shift": 15.1, "assignment": "CH₃"},
        ],
    },
    "methylamine": {
        "name": "Méthylamine",
        "formula": "CH₅N",
        "smiles": "CN",
        "mw": 31.06,
        "functional_groups": ["amine primaire"],
        "cas": "74-89-5",
        "ir_bands": {
            3420: {"intensity": "medium", "assignment": "N-H stretch asymétrique"},
            3340: {"intensity": "medium", "assignment": "N-H stretch symétrique"},
            2960: {"intensity": "weak", "assignment": "C-H stretch"},
            1625: {"intensity": "strong", "assignment": "N-H bend"},
            1250: {"intensity": "medium", "assignment": "C-N stretch"},
        },
        "uv_vis": {
            "lambda_max": None,
            "epsilon": None,
            "solvent": None,
            "transition": "Pas d'absorption UV notable",
        },
        "nmr_h1": [
            {"shift": 2.45, "multiplicity": "q", "integration": 3, "assignment": "CH₃"},
            {"shift": 1.40, "multiplicity": "s", "integration": 2, "assignment": "NH₂"},
        ],
        "nmr_c13": [
            {"shift": 27.4, "assignment": "CH₃-N"},
        ],
    },
    "cyclohexane": {
        "name": "Cyclohexane",
        "formula": "C₆H₁₂",
        "smiles": "C1CCCCC1",
        "mw": 84.16,
        "functional_groups": ["alcane cyclique"],
        "cas": "110-82-7",
        "ir_bands": {
            2925: {"intensity": "strong", "assignment": "C-H stretch (CH₂)"},
            2850: {"intensity": "strong", "assignment": "C-H stretch (CH₂)"},
            1450: {"intensity": "medium", "assignment": "CH₂ bend"},
            1260: {"intensity": "medium", "assignment": "CH₂ wag"},
            860: {"intensity": "medium", "assignment": "CH₂ rock"},
        },
        "uv_vis": {
            "lambda_max": None,
            "epsilon": None,
            "solvent": None,
            "transition": "Pas d'absorption UV notable",
        },
        "nmr_h1": [
            {"shift": 1.43, "multiplicity": "s", "integration": 12, "assignment": "6x CH₂ (tous identiques)"},
        ],
        "nmr_c13": [
            {"shift": 27.2, "assignment": "CH₂ (tous identiques)"},
        ],
    },
}

# ============================================================
# TABLEAU DES FRÉQUENCES IR CARACTÉRISTIQUES
# ============================================================
IR_REFERENCE = {
    "O-H (alcool)": {"range": (3200, 3600), "shape": "large", "intensity": "strong"},
    "O-H (acide)": {"range": (2500, 3300), "shape": "très large", "intensity": "strong"},
    "O-H (phénol)": {"range": (3200, 3600), "shape": "large", "intensity": "strong"},
    "N-H (amine prim.)": {"range": (3300, 3500), "shape": "doublet", "intensity": "medium"},
    "N-H (amine sec.)": {"range": (3300, 3500), "shape": "singulet", "intensity": "weak"},
    "N-H (amide)": {"range": (3200, 3500), "shape": "doublet", "intensity": "strong"},
    "C-H (sp³)": {"range": (2850, 3000), "shape": "multiplet", "intensity": "medium"},
    "C-H (sp²)": {"range": (3000, 3100), "shape": "multiplet", "intensity": "weak"},
    "C-H (sp)": {"range": (3300, 3310), "shape": "singulet", "intensity": "weak"},
    "C-H (aldéhyde)": {"range": (2700, 2850), "shape": "doublet", "intensity": "medium"},
    "C=O (aldéhyde)": {"range": (1720, 1740), "shape": "singulet", "intensity": "strong"},
    "C=O (cétone)": {"range": (1705, 1725), "shape": "singulet", "intensity": "strong"},
    "C=O (ester)": {"range": (1735, 1750), "shape": "singulet", "intensity": "strong"},
    "C=O (acide)": {"range": (1700, 1725), "shape": "singulet", "intensity": "strong"},
    "C=O (amide)": {"range": (1630, 1690), "shape": "singulet", "intensity": "strong"},
    "C=O (anhydride)": {"range": (1740, 1820), "shape": "doublet", "intensity": "strong"},
    "C=C (alcène)": {"range": (1620, 1680), "shape": "variable", "intensity": "variable"},
    "C=C (aromatique)": {"range": (1450, 1600), "shape": "multiplet", "intensity": "medium"},
    "C≡C (alcyne)": {"range": (2100, 2260), "shape": "singulet", "intensity": "weak"},
    "C≡N (nitrile)": {"range": (2210, 2260), "shape": "singulet", "intensity": "medium"},
    "C-O (alcool)": {"range": (1000, 1300), "shape": "singulet", "intensity": "strong"},
    "C-O (ester)": {"range": (1000, 1300), "shape": "singulet", "intensity": "strong"},
    "C-O (éther)": {"range": (1050, 1300), "shape": "singulet", "intensity": "strong"},
    "C-O (phénol)": {"range": (1200, 1300), "shape": "singulet", "intensity": "strong"},
    "C-N (amine)": {"range": (1000, 1350), "shape": "singulet", "intensity": "medium"},
    "NO₂ (asym.)": {"range": (1500, 1570), "shape": "singulet", "intensity": "strong"},
    "NO₂ (sym.)": {"range": (1315, 1360), "shape": "singulet", "intensity": "strong"},
    "S=O (sulfoxyde)": {"range": (1030, 1060), "shape": "singulet", "intensity": "strong"},
}


def get_all_molecules():
    """Retourne la liste de toutes les molécules dans la base de données."""
    return list(MOLECULES_DB.keys())


def get_molecule(key):
    """Retourne les données complètes d'une molécule."""
    return MOLECULES_DB.get(key, None)


def get_ir_reference():
    """Retourne le tableau de référence IR."""
    return IR_REFERENCE


def generate_synthetic_spectrum(molecule_key, noise_level=0.02):
    """
    Génère un spectre IR synthétique pour une molécule donnée.
    Utilise des fonctions gaussiennes inversées pour simuler les pics d'absorption.
    En transmittance: baseline à 1.0, pics vers 0.
    """
    molecule = MOLECULES_DB.get(molecule_key)
    if molecule is None:
        return None, None

    wavenumbers = np.arange(4000, 400, -1, dtype=float)
    # Baseline de transmittance à ~0.98 (légèrement en dessous de 1)
    spectrum = np.full(len(wavenumbers), 0.95)

    # Facteurs d'intensité (fraction de transmittance)
    intensity_map = {"strong": 0.25, "medium": 0.45, "weak": 0.65, "very_weak": 0.80}

    for band_wavenumber, band_info in molecule["ir_bands"].items():
        intensity = intensity_map.get(band_info["intensity"], 0.5)
        
        # Largeur de la bande dépend du type
        if "O-H" in band_info.get("assignment", "") and ("large" in band_info.get("assignment", "") or "acide" in band_info.get("assignment", "")):
            width = 40
        elif "N-H" in band_info.get("assignment", ""):
            width = 15
        else:
            width = 8 + band_wavenumber * 0.005

        # Fonction gaussienne inversée (pic d'absorption en transmittance)
        gaussian = -intensity * np.exp(-0.5 * ((wavenumbers - band_wavenumber) / width) ** 2)
        spectrum += gaussian

    # Ajouter un léger bruit de fond
    noise = np.random.normal(0, noise_level, len(wavenumbers))
    spectrum += noise
    spectrum = np.clip(spectrum, 0.05, 1.0)

    return wavenumbers, spectrum


def generate_nmr_h1_data(molecule_key):
    """Génère les données RMN ¹H."""
    molecule = MOLECULES_DB.get(molecule_key)
    if molecule is None:
        return None, None, None

    nmr_data = molecule.get("nmr_h1", [])
    shifts = []
    intensities = []
    assignments = []

    for signal in nmr_data:
        shifts.append(signal["shift"])
        intensities.append(signal["integration"])
        assignments.append(signal["assignment"])

    return np.array(shifts), np.array(intensities), assignments


def generate_nmr_c13_data(molecule_key):
    """Génère les données RMN ¹³C."""
    molecule = MOLECULES_DB.get(molecule_key)
    if molecule is None:
        return None, None

    nmr_data = molecule.get("nmr_c13", [])
    shifts = []
    assignments = []

    for signal in nmr_data:
        shifts.append(signal["shift"])
        assignments.append(signal["assignment"])

    return np.array(shifts), assignments


def generate_uv_vis_spectrum(molecule_key, noise_level=0.01):
    """Génère un spectre UV-Vis synthétique."""
    molecule = MOLECULES_DB.get(molecule_key)
    if molecule is None:
        return None, None

    uv_data = molecule.get("uv_vis", {})
    if uv_data.get("lambda_max") is None:
        return None, None

    wavelengths = np.arange(200, 800, 0.5)
    lambda_max = uv_data["lambda_max"]
    epsilon = uv_data.get("epsilon", 1000)

    width = 18 + lambda_max * 0.015
    absorbance = epsilon * np.exp(-0.5 * ((wavelengths - lambda_max) / width) ** 2)
    absorbance = absorbance / (absorbance.max() + 1e-10)

    noise = np.random.normal(0, noise_level, len(wavelengths))
    absorbance += noise
    absorbance = np.clip(absorbance, 0, 1)

    return wavelengths, absorbance
