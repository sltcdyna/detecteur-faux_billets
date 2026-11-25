**Équipe : Dyna Bezzaou (82608924) · Melissa Bali (82504825)**

# Rapport de résultats — Projet MLP

> Généré par `01_Code_source_Python/src/run_project.py` à partir du jeu de données fourni. Les durées
> dépendent de la machine et ne sont pas des constantes du modèle.

## 1. Exploration et analyse des données

Le fichier contient **1372 observations** et **5 variables** (4 variables explicatives et une cible). Les cinq premières lignes sont dans `Annexes/apercu_5_premieres_lignes.csv`; les statistiques sont dans `Annexes/statistiques_descriptives.csv`. Aucun champ n'est manquant. La classe 0 compte 762 observations (55.5%) et la classe 1 en compte 610 (44.5%). Voir `Figures/distributions_variables.png`.

**Pourquoi une classification supervisée ?** Chaque observation possède quatre mesures en entrée et une étiquette connue (0 ou 1); l'apprentissage consiste à apprendre la relation entrée-étiquette pour prédire la classe d'exemples nouveaux.

**Pourquoi ces quatre variables sont-elles explicatives ?** Ce sont les quatre caractéristiques numériques décrivant chaque billet et elles sont disponibles avant la prédiction; la dernière colonne est la classe à prédire et ne doit pas être utilisée comme entrée.

**Pourquoi étudier la distribution des classes ?** Elle permet de repérer un éventuel déséquilibre pouvant biaiser l'apprentissage et l'interprétation de l'exactitude, et de choisir une séparation stratifiée pour conserver les proportions.

## 2. Prétraitement

On sépare `X = [variance, skewness, curtosis, entropy]` et `y = class`. La séparation stratifiée 80/20 avec `random_state=42` produit 1097 observations d'apprentissage et 275 de test. `StandardScaler` est ajusté sur `X_train` uniquement, puis appliqué à `X_train` et `X_test`. Dimensions : `X_train=[1097, 4]`, `X_test=[275, 4]`, `y_train=[1097]`, `y_test=[275]`.

**Pourquoi normaliser ?** Les caractéristiques ont des échelles et dispersions différentes; la standardisation place chaque entrée à une échelle comparable, ce qui facilite l'optimisation par gradient.

**Différence apprentissage/test ?** L'apprentissage sert à ajuster les paramètres; le test sert à estimer la généralisation sur des observations tenues à l'écart.

**Pourquoi ajuster le scaler sur l'apprentissage seulement ?** Ajuster sur toutes les données transmettrait au prétraitement de l'information statistique du test (fuite de données) et rendrait l'évaluation moins indépendante.

## 3. Architecture du MLP

Le réseau étudié est **4→8→1**. Il possède `4×8 + 8×1 = 40` poids et `8+1 = 9` biais, soit 49 paramètres entraînables. Les matrices de poids sont `W1 ∈ R^(4×8)` et `W2 ∈ R^(8×1)`; les biais ont les dimensions `(1×8)` et `(1×1)`. La couche d'entrée reçoit les quatre variables; la couche cachée apprend des combinaisons non linéaires via ReLU; la sortie produit une probabilité via sigmoid.

**Pourquoi sigmoid en sortie ?** Sa sortie est comprise entre 0 et 1, ce qui s'interprète comme une probabilité pour la classe positive et s'associe à la BCE binaire.

## 4. Propagation avant

Les poids sont initialisés de façon reproductible par une initialisation He (graine 43 à 47 pour les cinq expériences, déduite de `random_state=42`) et les biais à zéro. Le code applique successivement `Z1=XW1+b1`, `H=ReLU(Z1)`, `Z2=HW2+b2`, `ŷ=sigmoid(Z2)`. Les cinq premières probabilités et décisions de la configuration de référence 4→8→1 figurent dans `Annexes/predictions_initiales.csv`.

## 5. Fonction de coût

La binary cross-entropy est calculée avec clipping numérique uniquement pour éviter `log(0)`. La courbe d'apprentissage de chaque configuration manuelle est enregistrée dans `../02_Graphiques_cout/courbes_cout.png`; les pertes initiales et finales figurent aussi dans le tableau. La référence manuelle 4→8→1 passe de 0.973204 à 0.300882 pour l'expérience 8 neurones et η=0.01.

## 6. Rétropropagation et descente de gradient

L'implémentation suit les équations du sujet : `δ2=ŷ−y`; `dW2=Hᵀδ2/m`, `db2=Σδ2/m`; `δ1=(δ2W2ᵀ)⊙1[Z1>0]`; `dW1=Xᵀδ1/m`, `db1=Σδ1/m`. À chaque époque, les gradients sont calculés avant la mise à jour simultanée des quatre paramètres par `θ ← θ−η∇θJ`. La perte est enregistrée à chaque époque et après la dernière mise à jour.

## 7. Évaluation à seuil 0,5

Les métriques de chaque modèle sont calculées sur le test avec `ŷ≥0.5` pour prédire 1. Le taux d'erreur est la proportion de prédictions fausses (`1−exactitude`). La matrice est présentée dans l'ordre des lignes vrai 0/1 et colonnes prédit 0/1 : [[132, 21], [16, 106]] pour le MLP manuel de référence.

**Le modèle classe-t-il correctement les deux catégories ?** Pour le modèle manuel de référence, la spécificité (rappel de la classe 0) est 0.8627 et le rappel de la classe 1 est 0.8689. Il classe donc correctement des exemples des deux classes; la matrice ci-dessus donne les effectifs exacts et permet de voir les erreurs résiduelles.

**Proportion de fausses prédictions ?** 0.1345 (13.5%) sur le test pour la référence 4→8→1.

**Pourquoi l'exactitude seule peut-elle être insuffisante ?** Elle agrège les deux classes et peut masquer de mauvais résultats sur une classe minoritaire; précision, rappel, F1 et matrice de confusion détaillent les erreurs et les compromis.

**Interprétation de la matrice ?** La diagonale contient vrais négatifs et vrais positifs; les cases hors diagonale sont les faux positifs et faux négatifs. Ici, lignes = classe réelle et colonnes = classe prédite.

## 8. Expérimentations

Les cinq expériences exigées sont réalisées avec 1000 époques, même partition, et graines d'initialisation déterministes. Le meilleur résultat selon F1 test parmi ces cinq configurations est **8 neurones, η=0.1** (F1=0.9959, exactitude=0.9964). Ce classement est descriptif sur le test; pour un choix hyperparamétrique sans biais, il faudrait une validation distincte ou une validation croisée.

| Modèle/expérience | Neurones cachés | η | Exactitude | Précision | Rappel | F1 | Erreur | Temps entraînement (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP manuel | 4 | 0.01 | 0.7455 | 0.7889 | 0.5820 | 0.6698 | 0.2545 | 0.118141 |
| MLP manuel | 8 | 0.01 | 0.8655 | 0.8346 | 0.8689 | 0.8514 | 0.1345 | 0.142078 |
| MLP manuel | 16 | 0.01 | 0.9345 | 0.8881 | 0.9754 | 0.9297 | 0.0655 | 0.194261 |
| MLP manuel | 8 | 0.1 | 0.9964 | 0.9919 | 1.0000 | 0.9959 | 0.0036 | 0.145643 |
| MLP manuel | 16 | 0.1 | 0.9927 | 0.9839 | 1.0000 | 0.9919 | 0.0073 | 0.214512 |
| Scikit-learn MLPClassifier | 8 | Adam | 0.9818 | 0.9606 | 1.0000 | 0.9799 | 0.0182 | 0.437537 |

**Effet du taux d'apprentissage.** Les expériences η=0.01 et η=0.1 sont comparées pour 8 et 16 neurones dans le tableau. Un taux plus élevé peut accélérer les mises à jour, mais peut aussi rendre l'optimisation instable ou dépasser un minimum; les courbes de coût permettent d'observer le comportement effectivement obtenu.

**Effet du nombre de neurones.** Plus de neurones augmentent la capacité de représentation et le nombre de paramètres; cela peut aider à apprendre des relations plus complexes, mais accroît le coût et le risque d'ajustement excessif. Le tableau montre les performances observées ici.

**Détecter le surapprentissage.** Il faut comparer les pertes et métriques d'apprentissage à celles d'un ensemble de validation au fil des époques; un écart qui se creuse (perte train qui baisse tandis que perte validation augmente) signale un surapprentissage. Ce projet conserve un jeu de test final séparé et n'effectue pas de validation ni de sélection d'époque.

**Améliorer la généralisation.** Utiliser validation croisée, régularisation L2, arrêt anticipé selon validation, plus de données pertinentes, ou réduire la capacité du réseau; toute sélection doit rester indépendante du test final.

## 9. Comparaison avec Scikit-learn

Le modèle demandé utilise `MLPClassifier(hidden_layer_sizes=(8,), activation='relu', solver='adam', max_iter=1000, random_state=42)`. Les valeurs mesurées apparaissent dans le tableau; matrice de confusion sklearn : [[148, 5], [0, 122]]. Le MLP manuel de référence a un temps d'entraînement de 0.142078 s et sklearn 0.437537 s dans cette exécution : sklearn est plus lent. Ces temps dépendent de la machine et de la charge. Les différences de score et d'optimisation sont plausiblement liées à l'optimiseur (descente batch simple contre Adam), à l'initialisation et aux détails d'implémentation; elles ne constituent pas une comparaison contrôlée des seuls algorithmes si le nombre d'itérations effectives diffère.

## Livrables organisés

- `01_Code_source_Python/src/run_project.py` : code Python complet et commenté.
- `02_Graphiques_cout/` : courbe BCE et historique numérique par époque.
- `03_Matrices_confusion/` : matrices de confusion des six modèles.
- `04_Tableau_comparatif/` : métriques comparatives et résultats détaillés.
- `05_Rapport/` : ce rapport, ses annexes et la figure d'exploration.
- `06_Presentation_Beamer/` : source Beamer et figures.
- `00_Sources/` : sujet PDF et données brutes fournies.

## Reproductibilité et limites

Le découpage est déterministe (`random_state=42`), les initialisations manuelles sont déterministes (graines 43 à 47), et le modèle sklearn reçoit `random_state=42`. Les durées varient selon l'environnement. L'ensemble de test sert uniquement au rapport final; les expériences demandées sont donc des comparaisons descriptives, non une procédure de sélection généralisable. La matrice, les chiffres et les conclusions empiriques proviennent de l'exécution du script.
