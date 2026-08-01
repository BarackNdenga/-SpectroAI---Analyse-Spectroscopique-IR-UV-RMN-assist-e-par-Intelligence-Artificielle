"""
analyzer.py - Moteur d'analyse spectroscopique IR/UV-Vis/RMN
=============================================================
Analyse automatique des spectres et identification des groupes fonctionnels
et molécules à partir des données spectrales.
"""

import numpy as np
from scipy.signal import find_peaks
from spectroai.database import MOLECULES_DB, IR_REFERENCE, generate_synthetic_spectrum


class SpectralAnalyzer:
    """
    Analyseur spectroscopique principal.
    
    Fonctionnalités :
    - Analyse IR : identification des groupes fonctionnels par bandes
    - Analyse UV-Vis : identification des chromophores
    - Analyse RMN ¹H : attribution des signaux
    - Analyse RMN ¹³C : attribution des carbones
    - Identification moléculaire par corrélation multi-spectrale
    """

    def __init__(self):
        self.ir_reference = IR_REFERENCE
        self.molecules_db = MOLECULES_DB

    # ========================================================
    # ANALYSE INFRAROUGE (IR)
    # ========================================================

    def analyze_ir(self, wavenumbers, intensities):
        """
        Analyse un spectre IR et identifie les groupes fonctionnels.
        
        Args:
            wavenumbers: array des nombres d'onde (cm⁻¹)
            intensities: array des intensités (transmittance ou absorbance)
        
        Returns:
            dict avec les bandes détectées et groupes fonctionnels identifiés
        """
        # En transmittance, les pics sont des minima
        # On inverse pour utiliser find_peaks
        max_val = intensities.max()
        min_val = intensities.min()
        
        if max_val <= 1.1 and min_val >= 0:
            # Transmittance: inverser
            inverted = 1.1 - intensities
        else:
            # Absorbance ou autre: utiliser directement avec négation
            inverted = -intensities + intensities.max()

        # Trouver les pics avec des paramètres adaptés
        peaks, properties = find_peaks(
            inverted,
            prominence=0.08,
            distance=3,
            width=(2, 50),
        )

        bands = []
        functional_groups_found = []

        for peak_idx in peaks:
            wn = wavenumbers[peak_idx]
            intensity = intensities[peak_idx]

            # Classifier l'intensité (pour transmittance: plus bas = plus intense)
            if intensity < 0.25:
                int_class = "strong"
            elif intensity < 0.55:
                int_class = "medium"
            elif intensity < 0.8:
                int_class = "weak"
            else:
                int_class = "very_weak"

            # Classifier le groupe fonctionnel
            group_assignments = self._classify_ir_band(wn, int_class)

            bands.append({
                "wavenumber": float(wn),
                "intensity": int_class,
                "intensity_value": float(intensity),
                "assignment": group_assignments,
            })

            for group in group_assignments:
                clean_group = group.replace(" (possible)", "").replace(" (intensité atypique)", "")
                if clean_group not in functional_groups_found:
                    functional_groups_found.append(clean_group)

        # Si aucun pic détecté, analyser directement les bandes de référence
        # de la molécule la plus proche
        if not bands:
            return self._fallback_ir_analysis(wavenumbers, intensities)

        return {
            "type": "IR",
            "bands": bands,
            "functional_groups": functional_groups_found,
            "num_peaks": len(bands),
            "range": (float(wavenumbers[-1]), float(wavenumbers[0])),
        }

    def _fallback_ir_analysis(self, wavenumbers, intensities):
        """Analyse de repli basée sur les minima du spectre."""
        # Trouver les minima significatifs
        smoothed = np.convolve(intensities, np.ones(15)/15, mode='same')
        local_min_indices = []
        
        for i in range(50, len(smoothed) - 50):
            if smoothed[i] == min(smoothed[max(0,i-20):min(len(smoothed),i+20)]):
                if smoothed[i] < 0.7:
                    local_min_indices.append(i)

        bands = []
        functional_groups_found = []

        # Regrouper les minima proches
        seen_wns = set()
        for idx in local_min_indices:
            wn = wavenumbers[idx]
            if any(abs(wn - s) < 15 for s in seen_wns):
                continue
            seen_wns.add(wn)

            intensity = intensities[idx]
            if intensity < 0.3:
                int_class = "strong"
            elif intensity < 0.55:
                int_class = "medium"
            else:
                int_class = "weak"

            group_assignments = self._classify_ir_band(wn, int_class)
            bands.append({
                "wavenumber": float(wn),
                "intensity": int_class,
                "intensity_value": float(intensity),
                "assignment": group_assignments,
            })

            for group in group_assignments:
                clean_group = group.replace(" (possible)", "").replace(" (intensité atypique)", "")
                if clean_group not in functional_groups_found:
                    functional_groups_found.append(clean_group)

        return {
            "type": "IR",
            "bands": bands,
            "functional_groups": functional_groups_found,
            "num_peaks": len(bands),
            "range": (float(wavenumbers[-1]), float(wavenumbers[0])),
        }

    def _classify_ir_band(self, wavenumber, intensity_class):
        """Classe une bande IR et retourne les groupes fonctionnels possibles."""
        assignments = []
        exact_matches = []
        near_matches = []

        for group_name, info in self.ir_reference.items():
            low, high = info["range"]
            if low <= wavenumber <= high:
                exact_matches.append(group_name)
            elif (low - 25) <= wavenumber <= (high + 25):
                near_matches.append(group_name)

        if exact_matches:
            # Privilégier les matches exacts avec la bonne intensité
            for g in exact_matches:
                if intensity_class == self.ir_reference[g]["intensity"]:
                    assignments.append(g)
            if not assignments:
                assignments = exact_matches
        elif near_matches:
            assignments = [f"{g} (possible)" for g in near_matches[:3]]

        return assignments if assignments else ["Non classifié"]

    # ========================================================
    # ANALYSE UV-VISIBLE
    # ========================================================

    def analyze_uv_vis(self, wavelengths, absorbance):
        """Analyse un spectre UV-Vis et identifie les chromophores."""
        peaks, properties = find_peaks(
            absorbance,
            prominence=0.08,
            distance=15,
        )

        bands = []
        chromophores = []

        for peak_idx in peaks:
            wl = wavelengths[peak_idx]
            abs_val = absorbance[peak_idx]

            chromophore = self._classify_uv_band(wl)
            bands.append({
                "lambda_max": float(wl),
                "absorbance": float(abs_val),
                "chromophore": chromophore,
                "transition_type": self._get_transition_type(wl),
            })
            if chromophore not in chromophores:
                chromophores.append(chromophore)

        return {
            "type": "UV-Vis",
            "bands": bands,
            "chromophores": chromophores,
            "conjugation_length": self._estimate_conjugation(bands),
        }

    def _classify_uv_band(self, wavelength):
        """Identifie le chromophore à partir du lambda_max."""
        if wavelength < 200:
            return "Absorption σ→σ*"
        elif wavelength < 220:
            return "n→σ* (saturation)"
        elif wavelength < 240:
            return "π→π* (alcène isolé / n→π* cétone)"
        elif wavelength < 270:
            return "π→π* (aromatique / diène conjugué)"
        elif wavelength < 300:
            return "n→π* (carbonyle conjugué)"
        elif wavelength < 350:
            return "π→π* (système conjugué étendu)"
        elif wavelength < 500:
            return "π→π* (polyène / colorant)"
        else:
            return "Absorption visible (coloré)"

    def _get_transition_type(self, wavelength):
        """Retourne le type de transition électronique."""
        transitions = {
            (100, 200): "σ→σ*",
            (200, 220): "n→σ*",
            (220, 240): "n→π* (carbonyle)",
            (240, 280): "π→π* (aromatique)",
            (280, 320): "n→π* (conjugué)",
            (320, 400): "π→π* (conjugué étendu)",
            (400, 800): "π→π* (visible)",
        }
        for (low, high), t_type in transitions.items():
            if low <= wavelength < high:
                return t_type
        return "Non classifié"

    def _estimate_conjugation(self, bands):
        """Estime la longueur de conjugaison."""
        if not bands:
            return 0
        max_lambda = max(b["lambda_max"] for b in bands)
        if max_lambda < 220:
            return 0
        elif max_lambda < 250:
            return 1
        elif max_lambda < 280:
            return 2
        elif max_lambda < 320:
            return 3
        else:
            return 4

    # ========================================================
    # ANALYSE RMN ¹H
    # ========================================================

    def analyze_nmr_h1(self, shifts, intensities, assignments=None):
        """Analyse un spectre RMN ¹H."""
        signals = []
        environment_types = []

        for i, shift in enumerate(shifts):
            env_type = self._classify_proton_environment(shift)
            signals.append({
                "shift": float(shift),
                "integration": float(intensities[i]),
                "environment": env_type,
                "multiplicity": assignments[i]["multiplicity"] if assignments else "unknown",
                "assignment": assignments[i]["assignment"] if assignments else "unknown",
            })
            if env_type not in environment_types:
                environment_types.append(env_type)

        return {
            "type": "RMN ¹H",
            "signals": signals,
            "environments": environment_types,
            "total_protons": float(np.sum(intensities)),
            "unique_environments": len(environment_types),
        }

    def _classify_proton_environment(self, shift):
        """Classe un proton par son déplacement chimique."""
        if shift < 0.9:
            return "TMS / référence"
        elif shift < 1.5:
            return "Alcane (R-CH₃, R-CH₂-R)"
        elif shift < 2.5:
            return "Proche C=O ou aromatique (CH₃-C=O, CH₃-Ar)"
        elif shift < 3.0:
            return "CH₂ entre groupes électronégatifs"
        elif shift < 4.5:
            return "Proche hétéroatome (O-CH, N-CH, halogène)"
        elif shift < 5.5:
            return "Alcène (C=C-H)"
        elif shift < 6.5:
            return "Alcyne (C≡C-H)"
        elif shift < 8.5:
            return "Aromatique (Ar-H)"
        elif shift < 10.0:
            return "Aldéhyde (CHO)"
        elif shift < 12.0:
            return "Acide carboxylique (COOH)"
        else:
            return "Échangeable (OH, NH, SH)"

    # ========================================================
    # ANALYSE RMN ¹³C
    # ========================================================

    def analyze_nmr_c13(self, shifts, assignments=None):
        """Analyse un spectre RMN ¹³C."""
        signals = []
        carbon_types = []

        for i, shift in enumerate(shifts):
            c_type = self._classify_carbon_environment(shift)
            signals.append({
                "shift": float(shift),
                "type": c_type,
                "assignment": assignments[i]["assignment"] if assignments else "unknown",
            })
            if c_type not in carbon_types:
                carbon_types.append(c_type)

        return {
            "type": "RMN ¹³C",
            "signals": signals,
            "carbon_types": carbon_types,
            "num_carbons": len(signals),
        }

    def _classify_carbon_environment(self, shift):
        """Classe un carbone par son déplacement chimique."""
        if shift < 15:
            return "CH₃ (alcane terminal)"
        elif shift < 40:
            return "CH₂/CH (alcane)"
        elif shift < 60:
            return "C proche hétéroatome (O, N, halogène)"
        elif shift < 90:
            return "C sp (alcyne)"
        elif shift < 110:
            return "C sp² (alcène)"
        elif shift < 160:
            return "C aromatique"
        elif shift < 200:
            return "C=O (ester, acide, amide)"
        elif shift < 220:
            return "C=O (aldéhyde, cétone)"
        else:
            return "Non classifié"

    # ========================================================
    # IDENTIFICATION MOLÉCULAIRE PAR CORRÉLATION
    # ========================================================

    def identify_molecule(self, analysis_results):
        """
        Identifie la molécule la plus probable en corrélant
        les résultats d'analyse IR, UV-Vis, RMN ¹H et RMN ¹³C.
        """
        candidates = []

        for mol_key, mol_data in self.molecules_db.items():
            score = 0.0
            details = []

            if "IR" in analysis_results:
                ir_score = self._score_ir_match(
                    analysis_results["IR"], mol_data.get("ir_bands", {})
                )
                score += ir_score * 0.40
                details.append(("IR", ir_score))

            if "UV-Vis" in analysis_results:
                uv_score = self._score_uv_match(
                    analysis_results["UV-Vis"], mol_data.get("uv_vis", {})
                )
                score += uv_score * 0.15
                details.append(("UV-Vis", uv_score))

            if "RMN ¹H" in analysis_results:
                h1_score = self._score_nmr_h1_match(
                    analysis_results["RMN ¹H"], mol_data.get("nmr_h1", [])
                )
                score += h1_score * 0.25
                details.append(("RMN ¹H", h1_score))

            if "RMN ¹³C" in analysis_results:
                c13_score = self._score_nmr_c13_match(
                    analysis_results["RMN ¹³C"], mol_data.get("nmr_c13", [])
                )
                score += c13_score * 0.20
                details.append(("RMN ¹³C", c13_score))

            candidates.append({
                "molecule": mol_key,
                "name": mol_data["name"],
                "formula": mol_data["formula"],
                "smiles": mol_data["smiles"],
                "score": round(score, 4),
                "details": details,
                "functional_groups": mol_data["functional_groups"],
            })

        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates[:5]

    def _score_ir_match(self, ir_analysis, ref_bands):
        """Score de correspondance IR."""
        if not ref_bands:
            return 0.3

        detected_wns = [b["wavenumber"] for b in ir_analysis.get("bands", [])]
        ref_wns = list(ref_bands.keys())

        if not detected_wns or not ref_wns:
            return 0.0

        matches = 0
        for ref_wn in ref_wns:
            for det_wn in detected_wns:
                if abs(det_wn - ref_wn) < 30:
                    matches += 1
                    break

        return min(matches / len(ref_wns), 1.0)

    def _score_uv_match(self, uv_analysis, ref_uv):
        """Score de correspondance UV-Vis."""
        if not ref_uv or ref_uv.get("lambda_max") is None:
            return 0.5

        ref_lambda = ref_uv["lambda_max"]
        detected_lambdas = [b["lambda_max"] for b in uv_analysis.get("bands", [])]

        if not detected_lambdas:
            return 0.0

        min_diff = min(abs(dl - ref_lambda) for dl in detected_lambdas)
        return max(0, 1.0 - min_diff / 25)

    def _score_nmr_h1_match(self, h1_analysis, ref_h1):
        """Score de correspondance RMN ¹H."""
        if not ref_h1:
            return 0.5

        detected_shifts = [s["shift"] for s in h1_analysis.get("signals", [])]
        ref_shifts = [s["shift"] for s in ref_h1]

        if not detected_shifts or not ref_shifts:
            return 0.0

        matches = 0
        for ref_shift in ref_shifts:
            for det_shift in detected_shifts:
                if abs(det_shift - ref_shift) < 0.2:
                    matches += 1
                    break

        return min(matches / len(ref_shifts), 1.0)

    def _score_nmr_c13_match(self, c13_analysis, ref_c13):
        """Score de correspondance RMN ¹³C."""
        if not ref_c13:
            return 0.5

        detected_shifts = [s["shift"] for s in c13_analysis.get("signals", [])]
        ref_shifts = [s["shift"] for s in ref_c13]

        if not detected_shifts or not ref_shifts:
            return 0.0

        matches = 0
        for ref_shift in ref_shifts:
            for det_shift in detected_shifts:
                if abs(det_shift - ref_shift) < 5.0:
                    matches += 1
                    break

        return min(matches / len(ref_shifts), 1.0)

    # ========================================================
    # RAPPORT COMPLET
    # ========================================================

    def generate_report(self, molecule_name, analyses):
        """Génère un rapport complet d'analyse spectroscopique."""
        report = {
            "molecule": molecule_name,
            "analyses": analyses,
            "candidates": self.identify_molecule(analyses),
            "summary": self._generate_summary(analyses),
        }
        return report

    def _generate_summary(self, analyses):
        """Génère un résumé textuel des analyses."""
        lines = []
        lines.append("=" * 60)
        lines.append("RAPPORT D'ANALYSE SPECTROSCOPIQUE - SpectroAI")
        lines.append("=" * 60)

        for analysis_type, analysis in analyses.items():
            lines.append(f"\n--- {analysis_type} ---")
            if analysis_type == "IR":
                lines.append(f"  {analysis.get('num_peaks', 0)} bandes détectées")
                lines.append(f"  Groupes fonctionnels: {', '.join(analysis.get('functional_groups', []))}")
                for band in analysis.get("bands", [])[:5]:
                    lines.append(
                        f"    {band['wavenumber']:.0f} cm⁻¹ [{band['intensity']}] "
                        f"→ {', '.join(band['assignment'])}"
                    )
            elif analysis_type == "UV-Vis":
                for band in analysis.get("bands", []):
                    lines.append(
                        f"  λmax = {band['lambda_max']:.1f} nm | "
                        f"{band['chromophore']} | {band['transition_type']}"
                    )
            elif analysis_type == "RMN ¹H":
                lines.append(f"  {analysis.get('unique_environments', 0)} environnements uniques")
                lines.append(f"  {analysis.get('total_protons', 0):.0f} protons totaux")
                for sig in analysis.get("signals", []):
                    lines.append(
                        f"  δ {sig['shift']:.2f} ppm | "
                        f"integration={sig['integration']:.0f}H | {sig['environment']}"
                    )
            elif analysis_type == "RMN ¹³C":
                lines.append(f"  {analysis.get('num_carbons', 0)} carbones distincts")
                for sig in analysis.get("signals", []):
                    lines.append(f"  δ {sig['shift']:.1f} ppm | {sig['type']}")

        lines.append("\n" + "=" * 60)
        return "\n".join(lines)
