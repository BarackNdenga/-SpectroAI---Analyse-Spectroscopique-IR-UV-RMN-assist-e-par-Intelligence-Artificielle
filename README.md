<div align="center">

# 🔬 SpectroAI - Analyse Spectroscopique IR/UV/RMN assistée par Intelligence Artificielle

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Deep Learning](https://img.shields.io/badge/AI-Deep%20Learning-red.svg)](https://www.tensorflow.org/)
[![Open Source](https://img.shields.io/badge/Open%20Source-Yes-green.svg)](https://github.com)

**Outil open-source d'analyse spectroscopique qui utilise des réseaux de neurones profonds pour identifier automatiquement des molécules à partir de spectres IR, UV-Vis et RMN.**

[Installation](#installation) • [Utilisation](#utilisation) • [Fonctionnalités](#fonctionnalités) • [Architecture IA](#architecture-ia) • [Contribution](#contributions) • [Soutien](#soutien)

</div>

---

## 📖 À propos

**SpectroAI** révolutionne l'analyse spectrale en combinant la rigueur de la spectroscopie analytique avec la puissance des réseaux de neurones profonds. Conçu pour les laboratoires de recherche, l'industrie pharmaceutique et l'éducation, cet outil permet d'identifier rapidement des composés chimiques à partir de leurs signatures spectrales.

Contrairement aux logiciels propriétaires coûteux (comme ChemDraw à $300+/an), SpectroAI est entièrement **gratuit, open-source et accessible**. Il répond aux tendances actuelles de la "Green Chemistry" et de l'IA appliquée aux sciences pour 2026.

## 🌟 Fonctionnalités

- **Analyse Infrarouge (IR)** : Identification automatique des groupes fonctionnels par détection des bandes caractéristiques.
- **Analyse UV-Visible** : Détection des chromophores et estimation de la longueur de conjugaison.
- **Analyse RMN (¹H et ¹³C)** : Attribution des environnements protoniques et carbonés.
- **Réseau de Neurones (IA)** : Classification moléculaire par Multi-Layer Perceptron (MLP) entraîné sur des spectres synthétiques.
- **Interface Web Interactive** : Visualisation des spectres en temps réel avec Plotly.
- **Base de données intégrée** : Plus de 15 molécules de référence avec spectres complets.

## 🚀 Installation

SpectroAI nécessite Python 3.8 ou supérieur. Aucune base de données externe n'est requise, tout est inclus dans le projet.

### 1. Cloner le dépôt
```bash
git clone https://github.com/VOTRE_NOM_UTILISATEUR/SpectroAI.git
cd SpectroAI
```

### 2. Installer les dépendances
```bash
pip install -r requirements.txt
```
*(Note : Le réseau de neurones est implémenté en Python pur avec NumPy pour éviter les dépendances lourdes comme TensorFlow, mais il est compatible avec Keras/TensorFlow si vous souhaitez l'étendre).*

## 💻 Utilisation

### Lancer l'interface web
Pour lancer l'application web interactive :
```bash
python app.py
```
Cela ouvrira automatiquement votre navigateur à l'adresse `http://localhost:8000`.

### Exécuter la démonstration en ligne de commande
Pour voir l'IA en action sans interface graphique :
```bash
python app.py --demo
```

### Options de démarrage
```bash
python app.py --port 8080    # Lancer sur un port spécifique
python app.py --no-browser   # Ne pas ouvrir le navigateur automatiquement
```

## 🧠 Architecture IA

SpectroAI utilise un **Réseau de Neurones Multi-Couches (MLP)** pour la classification :
- **Entrée** : Vecteur spectral normalisé (ex: 3600 points pour l'IR).
- **Couches cachées** : 3 couches denses (256, 128, 64 neurones) avec activation ReLU et Dropout (0.2) pour éviter le surapprentissage.
- **Sortie** : Couche Softmax générant une probabilité pour chaque molécule de la base de données.

Le modèle est entraîné *on-the-fly* (à la volée) lors de l'analyse pour s'adapter aux nouvelles données.

## 🤝 Contributions

Les contributions sont les bienvenues ! SpectroAI est un projet open-source et toute aide pour l'améliorer est appréciée.

Pour contribuer :
1. Fork ce dépôt (bouton "Fork" en haut à droite).
2. Créez votre branche de fonctionnalité (`git checkout -b feature/AmazingFeature`).
3. Committez vos changements (`git commit -m 'Add some AmazingFeature'`).
4. Poussez vers la branche (`git push origin feature/AmazingFeature`).
5. Ouvrez une Pull Request.

## ☕ Soutien

Si vous trouvez ce projet utile, n'hésitez pas à le soutenir !

- ⭐ **Étoilez ce projet sur GitHub** (c'est gratuit et ça aide beaucoup !)
- 🐛 **Signalez des bugs** en ouvrant une Issue.
- 💡 **Proposez des idées** de nouvelles molécules ou techniques spectroscopiques.
- 📢 **Partagez** ce projet avec vos collègues et sur vos réseaux sociaux.

## 📄 Licence

Distribué sous la licence MIT. Voir le fichier `LICENSE` pour plus d'informations.

---
<div align="center">
  <p>Fait avec ❤️ pour la communauté scientifique mondiale.</p>
</div>
