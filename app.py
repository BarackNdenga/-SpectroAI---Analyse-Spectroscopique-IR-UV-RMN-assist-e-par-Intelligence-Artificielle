#!/usr/bin/env python3
"""
SpectroAI - Application Web d'Analyse Spectroscopique avec IA
==============================================================

Application interactive d'analyse spectroscopique IR, UV-Vis et RMN
assistée par Intelligence Artificielle (réseaux de neurones).

Usage:
    python app.py

Ouvre un navigateur avec l'interface web interactive.

Auteur: SpectroAI Team
Licence: MIT
Version: 1.0.0
"""

import json
import base64
import io
import sys
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import webbrowser
import threading
import os

# Ajout du chemin pour l'import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from spectroai.database import (
    MOLECULES_DB, IR_REFERENCE,
    get_all_molecules, get_molecule,
    generate_synthetic_spectrum, generate_nmr_h1_data,
    generate_nmr_c13_data, generate_uv_vis_spectrum
)
from spectroai.analyzer import SpectralAnalyzer
from spectroai.neural_network import MolecularClassifier


# ============================================================
# HTML TEMPLATE POUR L'INTERFACE WEB
# ============================================================

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SpectroAI - Analyse Spectroscopique IA</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
            color: #e0e0e0;
            min-height: 100vh;
        }
        .header {
            background: linear-gradient(90deg, #1a1a2e, #16213e);
            padding: 20px 40px;
            border-bottom: 3px solid #00d4ff;
            display: flex;
            align-items: center;
            justify-content: space-between;
            box-shadow: 0 4px 20px rgba(0, 212, 255, 0.3);
        }
        .header h1 {
            font-size: 2.2em;
            background: linear-gradient(90deg, #00d4ff, #7b2ff7);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
        }
        .header .version {
            color: #00d4ff;
            font-size: 0.9em;
            opacity: 0.8;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 30px;
        }
        .tabs {
            display: flex;
            gap: 5px;
            margin-bottom: 20px;
            background: #1a1a2e;
            border-radius: 12px;
            padding: 5px;
        }
        .tab {
            padding: 12px 25px;
            border: none;
            background: transparent;
            color: #aaa;
            cursor: pointer;
            border-radius: 8px;
            font-size: 0.95em;
            font-weight: 600;
            transition: all 0.3s;
        }
        .tab:hover { color: #00d4ff; }
        .tab.active {
            background: linear-gradient(135deg, #00d4ff, #7b2ff7);
            color: #fff;
            box-shadow: 0 4px 15px rgba(0, 212, 255, 0.4);
        }
        .panel {
            display: none;
            background: #1a1a2e;
            border-radius: 16px;
            padding: 30px;
            margin-bottom: 20px;
            border: 1px solid #2a2a4a;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        }
        .panel.active { display: block; }
        .panel h2 {
            color: #00d4ff;
            margin-bottom: 20px;
            font-size: 1.5em;
            border-bottom: 2px solid #7b2ff7;
            padding-bottom: 10px;
        }
        .molecule-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 12px;
            margin-bottom: 20px;
        }
        .molecule-btn {
            padding: 15px;
            background: linear-gradient(135deg, #2a2a4a, #1a1a3e);
            border: 1px solid #3a3a6a;
            border-radius: 10px;
            color: #e0e0e0;
            cursor: pointer;
            transition: all 0.3s;
            text-align: center;
        }
        .molecule-btn:hover {
            border-color: #00d4ff;
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(0, 212, 255, 0.2);
        }
        .molecule-btn.selected {
            border-color: #7b2ff7;
            background: linear-gradient(135deg, #3a2a6a, #2a1a5e);
        }
        .molecule-btn .name { font-weight: 700; font-size: 1.05em; }
        .molecule-btn .formula { color: #aaa; font-size: 0.85em; margin-top: 5px; }
        .btn-analyze {
            padding: 15px 40px;
            background: linear-gradient(135deg, #00d4ff, #7b2ff7);
            border: none;
            border-radius: 10px;
            color: white;
            font-size: 1.1em;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.3s;
            margin-top: 15px;
        }
        .btn-analyze:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(0, 212, 255, 0.4);
        }
        .results {
            margin-top: 25px;
            padding: 20px;
            background: #0f0f2a;
            border-radius: 12px;
            border: 1px solid #3a3a6a;
        }
        .results h3 {
            color: #7b2ff7;
            margin-bottom: 15px;
        }
        .result-item {
            padding: 12px;
            background: #1a1a3e;
            border-radius: 8px;
            margin-bottom: 10px;
            border-left: 4px solid #00d4ff;
        }
        .result-item .score { color: #00d4ff; font-weight: 700; }
        .result-item .name { font-size: 1.1em; }
        .result-item .formula { color: #aaa; }
        .loading {
            text-align: center;
            padding: 30px;
            color: #00d4ff;
        }
        .loading::after {
            content: '';
            animation: dots 1.5s infinite;
        }
        @keyframes dots {
            0%, 20% { content: '.'; }
            40% { content: '..'; }
            60%, 100% { content: '...'; }
        }
        .chart-container {
            width: 100%;
            min-height: 400px;
            margin: 20px 0;
            background: #0f0f2a;
            border-radius: 12px;
            padding: 10px;
        }
        .info-box {
            background: #1a1a3e;
            border-radius: 10px;
            padding: 20px;
            margin: 15px 0;
            border-left: 4px solid #7b2ff7;
        }
        .info-box h4 { color: #7b2ff7; margin-bottom: 10px; }
        .band-table {
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }
        .band-table th {
            background: #2a2a5a;
            color: #00d4ff;
            padding: 10px;
            text-align: left;
        }
        .band-table td {
            padding: 10px;
            border-bottom: 1px solid #2a2a4a;
        }
        .band-table tr:hover { background: #2a2a4a; }
        .upload-area {
            border: 2px dashed #3a3a6a;
            border-radius: 12px;
            padding: 40px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s;
            margin: 20px 0;
        }
        .upload-area:hover {
            border-color: #00d4ff;
            background: rgba(0, 212, 255, 0.05);
        }
        .upload-area input { display: none; }
        footer {
            text-align: center;
            padding: 20px;
            color: #666;
            font-size: 0.85em;
            border-top: 1px solid #2a2a4a;
            margin-top: 40px;
        }
    </style>
</head>
<body>
    <div class="header">
        <div>
            <h1>🔬 SpectroAI</h1>
            <span class="version">v1.0.0 | Analyse Spectroscopique assistée par IA</span>
        </div>
        <div style="color:#aaa; font-size:0.85em;">
            IR | UV-Vis | RMN ¹H | RMN ¹³C
        </div>
    </div>

    <div class="container">
        <div class="tabs">
            <button class="tab active" onclick="switchTab('explore')">🧪 Explorer</button>
            <button class="tab" onclick="switchTab('analyzer')">📊 Analyser</button>
            <button class="tab" onclick="switchTab('ai')">🤖 IA Classifier</button>
            <button class="tab" onclick="switchTab('database')">📚 Base de données</button>
            <button class="tab" onclick="switchTab('about')">ℹ️ À propos</button>
        </div>

        <!-- PANEL: EXPLORER -->
        <div id="panel-explore" class="panel active">
            <h2>Explorer les Spectres de Référence</h2>
            <p style="color:#aaa; margin-bottom:20px;">
                Sélectionnez une molécule pour visualiser ses spectres IR, UV-Vis et RMN de référence.
            </p>
            <div class="molecule-grid" id="molecule-grid"></div>
            <button class="btn-analyze" onclick="analyzeMolecule()">🔍 Analyser cette molécule</button>
            <div id="explore-results" class="results" style="display:none;"></div>
            <div id="explore-charts" class="chart-container" style="display:none;"></div>
        </div>

        <!-- PANEL: ANALYZER -->
        <div id="panel-analyzer" class="panel">
            <h2>Analyse de Spectre Inconnu</h2>
            <p style="color:#aaa; margin-bottom:20px;">
                Importez ou générez un spectre pour l'analyser automatiquement.
            </p>
            <div class="upload-area" onclick="document.getElementById('file-input').click()">
                <p>📁 Cliquez pour importer un fichier de spectre (.csv, .txt, .spc)</p>
                <input type="file" id="file-input" accept=".csv,.txt,.spc,.dat" onchange="handleFileUpload(this)">
            </div>
            <div style="margin:20px 0;">
                <label style="color:#aaa;">Type de spectre:</label>
                <select id="spectrum-type" style="padding:8px 15px; background:#2a2a4a; color:#e0e0e0; border:1px solid #3a3a6a; border-radius:6px; margin-left:10px;">
                    <option value="IR">Infrarouge (IR)</option>
                    <option value="UV">UV-Visible</option>
                    <option value="RMN_H">RMN ¹H</option>
                    <option value="RMN_C">RMN ¹³C</option>
                </select>
            </div>
            <button class="btn-analyze" onclick="analyzeUnknown()">⚡ Analyser le spectre</button>
            <div id="analyzer-results" class="results" style="display:none;"></div>
        </div>

        <!-- PANEL: AI -->
        <div id="panel-ai" class="panel">
            <h2>Classification par Intelligence Artificielle</h2>
            <p style="color:#aaa; margin-bottom:20px;">
                Le réseau de neurones analyse le spectre et identifie la molécule la plus probable.
            </p>
            <div class="molecule-grid" id="ai-molecule-grid"></div>
            <button class="btn-analyze" onclick="runAI()">🤖 Lancer l'IA</button>
            <div id="ai-results" class="results" style="display:none;"></div>
        </div>

        <!-- PANEL: DATABASE -->
        <div id="panel-database" class="panel">
            <h2>Base de Données Spectrales</h2>
            <p style="color:#aaa; margin-bottom:20px;">
                Consultez la base de données de spectres de référence intégrée.
            </p>
            <div id="database-table" class="chart-container" style="overflow-x:auto;"></div>
        </div>

        <!-- PANEL: ABOUT -->
        <div id="panel-about" class="panel">
            <h2>À propos de SpectroAI</h2>
            <div class="info-box">
                <h4>🧠 Intelligence Artificielle appliquée à la Spectroscopie</h4>
                <p>SpectroAI utilise un réseau de neurones profond (MLP) pour identifier automatiquement
                des molécules à partir de leurs spectres IR, UV-Vis et RMN. Le modèle est entraîné sur
                des spectres synthétiques générés à partir d'une base de données de molécules de référence.</p>
            </div>
            <div class="info-box">
                <h4>📊 Technologies utilisées</h4>
                <p>Python | NumPy | SciPy | Plotly | TensorFlow/Keras (optionnel)<br>
                Interface web HTML/CSS/JavaScript | Réseau de neurones MLP natif</p>
            </div>
            <div class="info-box">
                <h4>🎯 Cas d'utilisation</h4>
                <p>• Laboratoires d'analyse : identification rapide de composés<br>
                • Industrie pharmaceutique : contrôle qualité<br>
                • Éducation : apprentissage interactif de la spectroscopie<br>
                • Recherche : analyse de grands volumes de spectres</p>
            </div>
            <div class="info-box">
                <h4>📄 Licence</h4>
                <p>SpectroAI est distribué sous licence MIT. Voir le fichier LICENSE pour plus de détails.</p>
            </div>
        </div>
    </div>

    <footer>
        SpectroAI v1.0.0 | Open Source | Analyse Spectroscopique assistée par IA | MIT License
    </footer>

    <script>
        let selectedMolecule = null;
        let molecules = [];

        // Charger la liste des molécules
        async function loadMolecules() {
            const response = await fetch('/api/molecules');
            molecules = await response.json();
            renderMoleculeGrid();
            renderAIGrid();
            renderDatabaseTable();
        }

        function renderMoleculeGrid() {
            const grid = document.getElementById('molecule-grid');
            grid.innerHTML = molecules.map(m => `
                <div class="molecule-btn" onclick="selectMolecule('${m.key}')" id="mol-${m.key}">
                    <div class="name">${m.name}</div>
                    <div class="formula">${m.formula}</div>
                </div>
            `).join('');
        }

        function renderAIGrid() {
            const grid = document.getElementById('ai-molecule-grid');
            grid.innerHTML = molecules.map(m => `
                <div class="molecule-btn" onclick="selectAI('${m.key}')" id="ai-${m.key}">
                    <div class="name">${m.name}</div>
                    <div class="formula">${m.formula}</div>
                </div>
            `).join('');
        }

        function renderDatabaseTable() {
            const container = document.getElementById('database-table');
            let html = '<table class="band-table"><thead><tr>';
            html += '<th>Molécule</th><th>Formule</th><th>SMILES</th><th>Groupes</th><th>Masse (g/mol)</th>';
            html += '</tr></thead><tbody>';
            molecules.forEach(m => {
                html += `<tr>
                    <td><strong>${m.name}</strong></td>
                    <td>${m.formula}</td>
                    <td><code>${m.smiles}</code></td>
                    <td>${m.functional_groups.join(', ')}</td>
                    <td>${m.mw}</td>
                </tr>`;
            });
            html += '</tbody></table>';
            container.innerHTML = html;
        }

        function selectMolecule(key) {
            selectedMolecule = key;
            document.querySelectorAll('#molecule-grid .molecule-btn').forEach(b => b.classList.remove('selected'));
            document.getElementById('mol-' + key).classList.add('selected');
        }

        function selectAI(key) {
            selectedMolecule = key;
            document.querySelectorAll('#ai-molecule-grid .molecule-btn').forEach(b => b.classList.remove('selected'));
            document.getElementById('ai-' + key).classList.add('selected');
        }

        async function analyzeMolecule() {
            if (!selectedMolecule) {
                alert('Veuillez sélectionner une molécule.');
                return;
            }
            const resultsDiv = document.getElementById('explore-results');
            resultsDiv.style.display = 'block';
            resultsDiv.innerHTML = '<div class="loading">Analyse en cours</div>';

            const response = await fetch('/api/analyze/' + selectedMolecule);
            const data = await response.json();

            let html = '<h3>🔍 Résultats d\\'Analyse</h3>';
            html += '<div class="info-box"><h4>Molécule: ' + data.name + ' (' + data.formula + ')</h4>';
            html += '<p>SMILES: <code>' + data.smiles + '</code> | Masse: ' + data.mw + ' g/mol</p>';
            html += '<p>Groupes fonctionnels: ' + data.functional_groups.join(', ') + '</p></div>';

            // Bandes IR
            if (data.ir_bands) {
                html += '<h4 style="margin-top:15px;">Bandes IR détectées:</h4>';
                html += '<table class="band-table"><thead><tr><th>ν (cm⁻¹)</th><th>Intensité</th><th>Attribution</th></tr></thead><tbody>';
                for (const [wn, info] of Object.entries(data.ir_bands)) {
                    html += `<tr><td>${wn}</td><td>${info.intensity}</td><td>${info.assignment}</td></tr>`;
                }
                html += '</tbody></table>';
            }

            // RMN H1
            if (data.nmr_h1) {
                html += '<h4 style="margin-top:15px;">RMN ¹H:</h4>';
                html += '<table class="band-table"><thead><tr><th>δ (ppm)</th><th>Multiplicité</th><th>Intégration</th><th>Attribution</th></tr></thead><tbody>';
                data.nmr_h1.forEach(s => {
                    html += `<tr><td>${s.shift}</td><td>${s.multiplicity}</td><td>${s.integration}H</td><td>${s.assignment}</td></tr>`;
                });
                html += '</tbody></table>';
            }

            // UV-Vis
            if (data.uv_vis && data.uv_vis.lambda_max) {
                html += '<h4 style="margin-top:15px;">UV-Vis:</h4>';
                html += `<p>λmax = ${data.uv_vis.lambda_max} nm | ε = ${data.uv_vis.epsilon} | Transition: ${data.uv_vis.transition}</p>`;
            }

            resultsDiv.innerHTML = html;

            // Afficher les graphiques
            const chartDiv = document.getElementById('explore-charts');
            chartDiv.style.display = 'block';
            chartDiv.innerHTML = '<iframe src="/charts/' + selectedMolecule + '" style="width:100%; height:800px; border:none; border-radius:12px;"></iframe>';
        }

        async function runAI() {
            if (!selectedMolecule) {
                alert('Veuillez sélectionner une molécule.');
                return;
            }
            const resultsDiv = document.getElementById('ai-results');
            resultsDiv.style.display = 'block';
            resultsDiv.innerHTML = '<div class="loading">Le réseau de neurones analyse le spectre</div>';

            const response = await fetch('/api/ai/predict/' + selectedMolecule);
            const data = await response.json();

            let html = '<h3>🤖 Résultats de l\\'IA (Réseau de Neurones)</h3>';
            html += '<div class="info-box"><h4>Top 5 prédictions:</h4>';
            data.predictions.forEach((pred, i) => {
                const conf = (pred.probability * 100).toFixed(1);
                const bar = '█'.repeat(Math.round(pred.probability * 20));
                html += `<div class="result-item">
                    <div class="name">#${i+1} ${pred.name}</div>
                    <div class="formula">${pred.formula} | SMILES: ${pred.smiles}</div>
                    <div><span class="score">${conf}%</span> <span style="color:#7b2ff7;">${bar}</span></div>
                </div>`;
            });
            html += '</div>';

            // Résultat de l'analyse spectrale classique
            if (data.analysis) {
                html += '<div class="info-box"><h4>📊 Analyse spectrale classique:</h4>';
                if (data.analysis.ir_groups) {
                    html += '<p><strong>IR:</strong> ' + data.analysis.ir_groups.join(', ') + '</p>';
                }
                if (data.analysis.uv_chromophores) {
                    html += '<p><strong>UV-Vis:</strong> ' + data.analysis.uv_chromophores.join(', ') + '</p>';
                }
                if (data.analysis.candidates) {
                    html += '<p><strong>Identification multi-critères:</strong></p>';
                    data.analysis.candidates.slice(0, 3).forEach(c => {
                        html += `<div class="result-item"><span class="score">${(c.score*100).toFixed(1)}%</span> ${c.name} (${c.formula})</div>`;
                    });
                }
                html += '</div>';
            }

            resultsDiv.innerHTML = html;
        }

        async function analyzeUnknown() {
            const type = document.getElementById('spectrum-type').value;
            const resultsDiv = document.getElementById('analyzer-results');
            resultsDiv.style.display = 'block';
            resultsDiv.innerHTML = '<div class="loading">Analyse en cours</div>';

            const response = await fetch('/api/analyze_type/' + type);
            const data = await response.json();

            let html = '<h3>📊 Résultats d\\'Analyse ' + type + '</h3>';
            if (data.message) html += '<p>' + data.message + '</p>';
            if (data.bands) {
                html += '<table class="band-table"><thead><tr><th>Paramètre</th><th>Valeur</th></tr></thead><tbody>';
                for (const [key, val] of Object.entries(data.bands)) {
                    html += `<tr><td>${key}</td><td>${JSON.stringify(val)}</td></tr>`;
                }
                html += '</tbody></table>';
            }
            resultsDiv.innerHTML = html;
        }

        function handleFileUpload(input) {
            if (input.files.length > 0) {
                const file = input.files[0];
                console.log('Fichier sélectionné:', file.name);
                // Envoi au serveur pour traitement
                const formData = new FormData();
                formData.append('file', file);
                formData.append('type', document.getElementById('spectrum-type').value);
                fetch('/api/upload', { method: 'POST', body: formData })
                    .then(r => r.json())
                    .then(data => {
                        const resultsDiv = document.getElementById('analyzer-results');
                        resultsDiv.style.display = 'block';
                        resultsDiv.innerHTML = '<h3>📊 Fichier analysé</h3><pre>' + JSON.stringify(data, null, 2) + '</pre>';
                    });
            }
        }

        function switchTab(tabName) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
            event.target.classList.add('active');
            document.getElementById('panel-' + tabName).classList.add('active');
        }

        // Initialisation
        loadMolecules();
    </script>
</body>
</html>"""


# ============================================================
# SERVEUR HTTP AVEC API
# ============================================================

class SpectroAIHandler(SimpleHTTPRequestHandler):
    """Handler HTTP personnalisé pour SpectroAI."""

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == '/' or path == '/index.html':
            self._send_html(HTML_TEMPLATE)
        elif path.startswith('/api/molecules'):
            self._handle_get_molecules()
        elif path.startswith('/api/analyze/'):
            mol_key = path.split('/api/analyze/')[-1]
            self._handle_analyze(mol_key)
        elif path.startswith('/api/ai/predict/'):
            mol_key = path.split('/api/ai/predict/')[-1]
            self._handle_ai_predict(mol_key)
        elif path.startswith('/api/analyze_type/'):
            spectrum_type = path.split('/api/analyze_type/')[-1]
            self._handle_analyze_type(spectrum_type)
        elif path.startswith('/charts/'):
            mol_key = path.split('/charts/')[-1]
            self._handle_charts(mol_key)
        elif path.startswith('/api/table_ir'):
            self._handle_ir_table()
        elif path.startswith('/api/table_nm'):
            self._handle_nm_table()
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == '/api/upload':
            self._handle_upload()
        else:
            self.send_error(404)

    def _send_json(self, data, status=200):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def _send_html(self, html):
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(html.encode('utf-8'))

    def _handle_get_molecules(self):
        molecules = []
        for key, data in MOLECULES_DB.items():
            molecules.append({
                "key": key,
                "name": data["name"],
                "formula": data["formula"],
                "smiles": data["smiles"],
                "mw": data["mw"],
                "functional_groups": data["functional_groups"],
                "cas": data.get("cas", ""),
            })
        self._send_json(molecules)

    def _handle_analyze(self, mol_key):
        mol = MOLECULES_DB.get(mol_key)
        if not mol:
            self._send_json({"error": "Molécule non trouvée"}, 404)
            return

        # Analyse IR
        wns, spectrum = generate_synthetic_spectrum(mol_key, noise_level=0.005)
        analyzer = SpectralAnalyzer()
        ir_analysis = analyzer.analyze_ir(wns, spectrum)

        result = {
            "name": mol["name"],
            "formula": mol["formula"],
            "smiles": mol["smiles"],
            "mw": mol["mw"],
            "functional_groups": mol["functional_groups"],
            "cas": mol.get("cas", ""),
            "ir_bands": mol.get("ir_bands", {}),
            "nmr_h1": mol.get("nmr_h1", []),
            "nmr_c13": mol.get("nmr_c13", []),
            "uv_vis": mol.get("uv_vis", {}),
            "ir_analysis": ir_analysis,
        }
        self._send_json(result)

    def _handle_ai_predict(self, mol_key):
        mol = MOLECULES_DB.get(mol_key)
        if not mol:
            self._send_json({"error": "Molécule non trouvée"}, 404)
            return

        # Générer le spectre IR de la molécule
        wns, spectrum = generate_synthetic_spectrum(mol_key, noise_level=0.02)

        # Analyse classique
        analyzer = SpectralAnalyzer()
        ir_analysis = analyzer.analyze_ir(wns, spectrum)

        # Analyse UV-Vis
        wls, uv_spectrum = generate_uv_vis_spectrum(mol_key, noise_level=0.01)
        uv_analysis = None
        if uv_spectrum is not None:
            uv_analysis = analyzer.analyze_uv_vis(wls, uv_spectrum)

        # Classification IA
        classifier = MolecularClassifier()
        classifier.train(verbose=False)
        ai_predictions = classifier.predict(
            detected_bands=ir_analysis.get("bands", []),
            functional_groups=ir_analysis.get("functional_groups", []),
            top_k=5,
        )

        # Identification multi-critères
        analyses = {"IR": ir_analysis}
        if uv_analysis:
            analyses["UV-Vis"] = uv_analysis
        candidates = analyzer.identify_molecule(analyses)

        result = {
            "molecule": mol["name"],
            "formula": mol["formula"],
            "predictions": ai_predictions,
            "analysis": {
                "ir_groups": ir_analysis["functional_groups"],
                "uv_chromophores": uv_analysis["chromophores"] if uv_analysis else [],
                "candidates": candidates[:3],
            }
        }
        self._send_json(result)

    def _handle_analyze_type(self, spectrum_type):
        result = {}
        if spectrum_type == "IR":
            result = {
                "message": "Analyse IR - Sélectionnez une molécule et analysez-la via l'onglet Explorer.",
                "bands": {
                    "zone_fonctionnelle": "4000-1500 cm⁻¹",
                    "zone_empreinte": "1500-400 cm⁻¹",
                    "technique": "FTIR (transformée de Fourier)",
                }
            }
        elif spectrum_type == "UV":
            result = {
                "message": "Analyse UV-Vis - Chromophores et transitions électroniques.",
                "bands": {
                    "range": "200-800 nm",
                    "technique": "Spectrophotométrie UV-Visible",
                }
            }
        elif spectrum_type == "RMN_H":
            result = {
                "message": "Analyse RMN ¹H - Environnements protoniques.",
                "bands": {
                    "range": "0-15 ppm",
                    "technique": "RMN du proton (400 MHz)",
                }
            }
        elif spectrum_type == "RMN_C":
            result = {
                "message": "Analyse RMN ¹³C - Environnements carbonés.",
                "bands": {
                    "range": "0-220 ppm",
                    "technique": "RMN du carbone-13 (100 MHz)",
                }
            }
        self._send_json(result)

    def _handle_charts(self, mol_key):
        mol = MOLECULES_DB.get(mol_key)
        if not mol:
            self.send_error(404)
            return

        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=("Spectre IR", "Spectre UV-Vis", "RMN ¹H", "RMN ¹³C"),
            shared_xaxes=False,
        )

        # Spectre IR
        wns, ir_spectrum = generate_synthetic_spectrum(mol_key, noise_level=0.008)
        if ir_spectrum is not None:
            fig.add_trace(
                go.Scatter(x=wns, y=ir_spectrum, mode='lines',
                           name='IR', line=dict(color='#00d4ff', width=2)),
                row=1, col=1
            )
            fig.update_xaxes(title_text="Nombre d'onde (cm⁻¹)", row=1, col=1)
            fig.update_yaxes(title_text="Transmittance", row=1, col=1)
            # Inverser l'axe x pour l'IR
            fig.update_xaxes(autorange="reversed", row=1, col=1)

        # Spectre UV-Vis
        wls, uv_spectrum = generate_uv_vis_spectrum(mol_key, noise_level=0.005)
        if uv_spectrum is not None:
            fig.add_trace(
                go.Scatter(x=wls, y=uv_spectrum, mode='lines',
                           name='UV-Vis', fill='tozeroy',
                           line=dict(color='#7b2ff7', width=2)),
                row=1, col=2
            )
            fig.update_xaxes(title_text="Longueur d'onde (nm)", row=1, col=2)
            fig.update_yaxes(title_text="Absorbance", row=1, col=2)

        # RMN ¹H
        h1_shifts, h1_intensities, h1_assignments = generate_nmr_h1_data(mol_key)
        if h1_shifts is not None:
            colors = ['#ff6b6b', '#4ecdc4', '#45b7d1', '#96ceb4', '#ffeaa7']
            for i in range(len(h1_shifts)):
                fig.add_trace(
                    go.Scatter(
                        x=[h1_shifts[i]], y=[h1_intensities[i]],
                        mode='markers+text',
                        marker=dict(size=20, color=colors[i % len(colors)]),
                        text=[f"δ {h1_shifts[i]:.2f}\n{h1_assignments[i]}"],
                        textposition="top center",
                        name=h1_assignments[i],
                    ),
                    row=2, col=1
                )
            fig.update_xaxes(title_text="Déplacement chimique δ (ppm)", row=2, col=1,
                            autorange="reversed")
            fig.update_yaxes(title_text="Intégration", row=2, col=1)

        # RMN ¹³C
        c13_shifts, c13_assignments = generate_nmr_c13_data(mol_key)
        if c13_shifts is not None:
            colors_c = ['#e17055', '#00cec9', '#6c5ce7', '#fdcb6e', '#e84393']
            for i in range(len(c13_shifts)):
                fig.add_trace(
                    go.Scatter(
                        x=[c13_shifts[i]], y=[1],
                        mode='markers+text',
                        marker=dict(size=20, color=colors_c[i % len(colors_c)]),
                        text=[f"δ {c13_shifts[i]:.1f}"],
                        textposition="top center",
                        name=c13_assignments[i],
                    ),
                    row=2, col=2
                )
            fig.update_xaxes(title_text="Déplacement chimique δ (ppm)", row=2, col=2,
                            autorange="reversed")
            fig.update_yaxes(title_text="Signal", showticklabels=False, row=2, col=2)

        fig.update_layout(
            title=dict(
                text=f"<b>SpectroAI</b> - {mol['name']} ({mol['formula']})",
                font=dict(size=18, color='#00d4ff')
            ),
            template='plotly_dark',
            height=800,
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.3,
                xanchor="center",
                x=0.5,
            ),
            plot_bgcolor='#0f0f2a',
            paper_bgcolor='#1a1a2e',
            font=dict(color='#e0e0e0'),
        )

        html_content = fig.to_html(full_html=True, include_plotlyjs='cdn')
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(html_content.encode('utf-8'))

    def _handle_upload(self):
        self._send_json({"message": "Upload reçu. Traitement en cours..."})

    def _handle_ir_table(self):
        self._send_json(IR_REFERENCE)

    def _handle_nm_table(self):
        result = {}
        for key, mol in MOLECULES_DB.items():
            result[key] = {
                "name": mol["name"],
                "nmr_h1": mol.get("nmr_h1", []),
                "nmr_c13": mol.get("nmr_c13", []),
            }
        self._send_json(result)

    def log_message(self, format, *args):
        """Silencer les logs du serveur."""
        pass


# ============================================================
# SCRIPT DE DÉMONSTRATION (ligne de commande)
# ============================================================

def run_demo():
    """Exécute une démonstration en ligne de commande."""
    print("=" * 70)
    print("  SpectroAI - Démonstration d'Analyse Spectroscopique IA")
    print("=" * 70)

    analyzer = SpectralAnalyzer()
    classifier = MolecularClassifier()

    # Démonstration sur chaque molécule
    molecules = ["acetone", "benzene", "ethanol", "benzaldehyde", "acetic_acid"]

    for mol_key in molecules:
        mol = MOLECULES_DB[mol_key]
        print(f"\n{'─' * 50}")
        print(f"  📊 {mol['name']} ({mol['formula']}) - {mol['smiles']}")
        print(f"{'─' * 50}")

        # Générer et analyser le spectre IR
        wns, spectrum = generate_synthetic_spectrum(mol_key, noise_level=0.015)
        ir_analysis = analyzer.analyze_ir(wns, spectrum)

        print(f"\n  🔬 Analyse IR:")
        print(f"     {ir_analysis['num_peaks']} bandes détectées")
        print(f"     Groupes: {', '.join(ir_analysis['functional_groups'][:5])}")

        # Analyser UV-Vis
        wls, uv = generate_uv_vis_spectrum(mol_key, noise_level=0.008)
        if uv is not None:
            uv_analysis = analyzer.analyze_uv_vis(wls, uv)
            print(f"\n  🔬 Analyse UV-Vis:")
            for band in uv_analysis["bands"]:
                print(f"     λmax = {band['lambda_max']:.0f} nm | {band['chromophore']}")

        # Classification IA
        classifier.train(verbose=False)
        predictions = classifier.predict(
            detected_bands=ir_analysis.get("bands", []),
            functional_groups=ir_analysis.get("functional_groups", []),
            top_k=3,
        )
        print(f"\n  🤖 Prédiction IA (Top 3):")
        for i, pred in enumerate(predictions):
            bar = "█" * int(pred["probability"] * 20)
            print(f"     #{i+1} {pred['name']} ({pred['formula']}): {pred['probability']*100:.1f}% {bar}")

    print(f"\n{'=' * 70}")
    print("  Démonstration terminée! Lancez 'python app.py' pour l'interface web.")
    print(f"{'=' * 70}")


# ============================================================
# POINT D'ENTRÉE PRINCIPAL
# ============================================================

def main():
    """Point d'entrée principal."""
    import argparse

    parser = argparse.ArgumentParser(
        description="SpectroAI - Analyse Spectroscopique IR/UV-Vis/RMN assistée par IA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples:
  python app.py              # Lancer l'interface web
  python app.py --demo       # Exécuter la démonstration en ligne de commande
  python app.py --port 8080  # Lancer sur un port spécifique

Technologies:
  Python 3.8+ | NumPy | SciPy | Plotly | Réseaux de neurones MLP
        """
    )
    parser.add_argument("--demo", action="store_true", help="Exécuter la démonstration")
    parser.add_argument("--port", type=int, default=8000, help="Port du serveur (défaut: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Ne pas ouvrir le navigateur")

    args = parser.parse_args()

    if args.demo:
        run_demo()
    else:
        print("\n" + "=" * 60)
        print("  🔬 SpectroAI v1.0.0")
        print("  Analyse Spectroscopique IR/UV-Vis/RMN assistée par IA")
        print("=" * 60)
        print(f"\n  🌐 Interface web: http://localhost:{args.port}")
        print(f"  📁 API: http://localhost:{args.port}/api/molecules")
        print(f"\n  💡 Commande démo: python app.py --demo")
        print("  ❌ Arrêter: Ctrl+C")
        print("\n  Chargement de l'interface...")

        server = HTTPServer(('0.0.0.0', args.port), SpectroAIHandler)

        # Ouvrir le navigateur
        if not args.no_browser:
            threading.Timer(1.5, lambda: webbrowser.open(f'http://localhost:{args.port}')).start()

        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n\n  🔬 SpectroAI arrêté. Merci!")
            server.server_close()


if __name__ == "__main__":
    main()
