#!/usr/bin/env python3
"""
demo_notebook.py - Script de démonstration SpectroAI
=====================================================
Ce script montre toutes les fonctionnalités de SpectroAI :
- Analyse IR avec identification des groupes fonctionnels
- Analyse UV-Vis avec détection des chromophores
- Analyse RMN ¹H et RMN ¹³C
- Classification IA hybride
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spectroai.database import (
    MOLECULES_DB, generate_synthetic_spectrum,
    generate_uv_vis_spectrum, generate_nmr_h1_data,
    generate_nmr_c13_data
)
from spectroai.analyzer import SpectralAnalyzer
from spectroai.neural_network import MolecularClassifier


def main():
    print("\n" + "=" * 70)
    print("  SPECTROAI - DÉMONSTRATION COMPLÈTE")
    print("  Analyse Spectroscopique assistée par Intelligence Artificielle")
    print("=" * 70)

    analyzer = SpectralAnalyzer()
    classifier = MolecularClassifier()
    classifier.train(verbose=False)

    # Liste des molécules à démontrer
    demos = [
        ("acetone", "Cétone - Exemple classique IR/UV"),
        ("benzene", "Aromatique - Spectre IR/UV/RMN"),
        ("ethanol", "Alcool - Groupes O-H caractéristiques"),
        ("benzaldehyde", "Aldéhyde aromatique - Multi-technique"),
        ("acetic_acid", "Acide carboxylique - IR large"),
        ("aniline", "Amine aromatique - N-H + aromatique"),
        ("methyl_acetate", "Ester - C=O décalé"),
    ]

    for mol_key, description in demos:
        mol = MOLECULES_DB[mol_key]
        print(f"\n{'─' * 70}")
        print(f"  🔬 {mol['name']} ({mol['formula']})")
        print(f"     SMILES: {mol['smiles']} | Masse: {mol['mw']} g/mol")
        print(f"     {description}")
        print(f"{'─' * 70}")

        # ---- Analyse IR ----
        wns, spectrum = generate_synthetic_spectrum(mol_key, noise_level=0.01)
        ir_result = analyzer.analyze_ir(wns, spectrum)

        print(f"\n  📊 SPECTRE INFRAROUGE (IR)")
        print(f"  Nombre de bandes détectées: {ir_result['num_peaks']}")
        print(f"  Groupes fonctionnels identifiés:")
        for g in ir_result['functional_groups'][:6]:
            print(f"    • {g}")

        print(f"\n  Bandes principales:")
        for band in ir_result['bands'][:5]:
            print(f"    {band['wavenumber']:.0f} cm⁻¹ [{band['intensity']}] → {', '.join(band['assignment'][:2])}")

        # ---- Analyse UV-Vis ----
        wls, uv = generate_uv_vis_spectrum(mol_key, noise_level=0.005)
        if uv is not None:
            uv_result = analyzer.analyze_uv_vis(wls, uv)
            print(f"\n  📊 SPECTRE UV-VISIBLE")
            for band in uv_result['bands']:
                print(f"    λmax = {band['lambda_max']:.0f} nm | {band['chromophore']}")
            print(f"    Chromophores: {', '.join(uv_result['chromophores'])}")
            print(f"    Longueur de conjugaison: {uv_result['conjugation_length']} doubles liaisons")
        else:
            print(f"\n  📊 SPECTRE UV-VISIBLE: Pas d'absorption notable (>200 nm)")

        # ---- Analyse RMN ¹H ----
        h1_shifts, h1_intensities, h1_assignments = generate_nmr_h1_data(mol_key)
        if h1_shifts is not None:
            h1_result = analyzer.analyze_nmr_h1(h1_shifts, h1_intensities, 
                                                  [{"shift": s, "multiplicity": "s", "assignment": a} 
                                                   for s, a in zip(h1_shifts, h1_assignments)])
            print(f"\n  📊 RMN ¹H ({h1_result['unique_environments']} environnements)")
            for sig in h1_result['signals']:
                print(f"    δ {sig['shift']:.2f} ppm | {sig['integration']:.0f}H | {sig['environment']}")

        # ---- Analyse RMN ¹³C ----
        c13_shifts, c13_assignments = generate_nmr_c13_data(mol_key)
        if c13_shifts is not None:
            c13_result = analyzer.analyze_nmr_c13(c13_shifts,
                                                    [{"shift": s, "assignment": a} 
                                                     for s, a in zip(c13_shifts, c13_assignments)])
            print(f"\n  📊 RMN ¹³C ({c13_result['num_carbons']} carbones)")
            for sig in c13_result['signals']:
                print(f"    δ {sig['shift']:.1f} ppm | {sig['type']}")

        # ---- Classification IA ----
        predictions = classifier.predict(
            detected_bands=ir_result.get("bands", []),
            functional_groups=ir_result.get("functional_groups", []),
            top_k=3,
        )
        print(f"\n  🤖 CLASSIFICATION IA (Hybride Expert + Réseau de Neurones)")
        for i, pred in enumerate(predictions):
            conf = pred['probability'] * 100
            bar = "█" * int(conf / 5)
            marker = " ✓" if pred['molecule'] == mol_key else ""
            print(f"    #{i+1} {pred['name']} ({pred['formula']}): {conf:.1f}% {bar}{marker}")

    # Résumé
    print(f"\n{'=' * 70}")
    print("  ✓ Démonstration terminée avec succès!")
    print("  ✓ Molécules testées:", len(demos))
    print("  ✓ Techniques: IR, UV-Vis, RMN ¹H, RMN ¹³C, IA")
    print(f"\n  Pour lancer l'interface web: python app.py")
    print(f"  Documentation: voir README.md")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
