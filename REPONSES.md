# Réponses aux questions du TP

## Partie 1

1. **Pourquoi DVC est-il utile ici ?** DVC suit les fichiers de données volumineux hors Git tout en versionnant les métadonnées et le graphe reproductible. Il permet de rattacher une donnée exacte à chaque modèle.
2. **Que se passe-t-il si une donnée est modifiée ?** DVC détecte un écart dans `dvc status`; `dvc repro` rejoue les étapes dont les entrées ou paramètres ont changé.
3. **Pourquoi sortir sur le code 1 lors d'une erreur de qualité ?** Pour empêcher DVC, le pipeline CI ou toute orchestration de poursuivre avec des données invalides.

## Partie 2

1. **Pourquoi faire une validation croisée ?** Elle estime la capacité de généralisation avec plusieurs découpages et réduit la dépendance à une seule séparation.
2. **Pourquoi choisir la validation croisée plutôt que seulement l'accuracy test ?** `acc_test` mesure une seule partition; `cv_mean` moyenne plusieurs plis et offre une comparaison plus stable.
3. **Quelle configuration a été retenue dans cet environnement ?** Avec Python 3.14 et scikit-learn 1.10, la meilleure configuration observable est `n_estimators=50`, `max_depth=3`, avec `cv_mean=0.986207`. Le guide cite `100/6` pour son ancien jeu de versions; les versions doivent rester identiques entre entraînement et déploiement. À égalité, la règle du script retient la forêt avec le plus petit nombre d'arbres puis la profondeur la plus faible.
4. **Pourquoi enregistrer dans un registre ?** Le registre centralise les versions, les aliases, les descriptions et les artefacts déployables; l'alias `champion` sépare clairement le modèle actuellement retenu.

## Partie 3

1. **Pourquoi charger le modèle au démarrage ?** Le chargement une seule fois évite une lecture disque et une désérialisation coûteuse à chaque prédiction.
2. **Pourquoi fixer l'ordre des caractéristiques ?** Les arbres n'apprennent pas les noms; ils attendent les colonnes dans l'ordre exact utilisé pendant l'entraînement.
3. **Pourquoi pydantic doit-il interdire les champs supplémentaires ?** Pour éviter que des entrées inattendues soient ignorées silencieusement et pour faire respecter exactement le contrat à 13 caractéristiques.

## Partie 4

1. **Pourquoi `proline` peut ne pas être détectée comme dérivée ?** L'ajout d'un bruit gaussien de moyenne nulle modifie surtout la variance locale, pas suffisamment la forme globale pour dépasser les seuils sur ce lot. Le test est sensible à l'échelle de la modification et à l'échantillonnage.
2. **Pourquoi le PSI du lot normal n'est-il pas nul ?** Même deux échantillons tirés de la même distribution diffèrent légèrement à cause du tirage aléatoire. Zero serait trop strict et ferait générer des alertes pour des variations normales.
3. **Comment vérifier la dégradation réelle du modèle ?** Avec de vraies étiquettes de production, on calcule l'accuracy, le rappel ou le coût métier sur les anciens et nouveaux lots, puis on compare les valeurs avant/après dérive.
4. **Pourquoi faut-il rechercher la cause avant de ré-entraîner ?** Une dérive peut être un changement d'unité, une panne de capteur, un défaut d'échantillonnage ou une vraie évolution du processus. Réentraîner sur une donnée erronée peut figer une erreur.

## Partie 5

1. **Que se passe-t-il si `cv_mean = 0.955` ?** Le seuil absolu de 0.90 est franchi, mais le champion réellement obtenu dans cet environnement vaut 0.986207. Le nouveau modèle est inférieur de 0.031207, soit davantage que la tolérance de 0.005 : il est donc refusé. Avec la référence théorique de 0.972 donnée dans le guide, 0.955 serait également refusé, car il est inférieur à 0.967.
2. **Pourquoi une tolérance de 0.005 ?** Elle évite de refuser une nouvelle forêt pour une dégradation marginale tout en limitant la perte autorisée à un demi-point de pourcentage.
3. **Améliorations possibles pour un projet réel :**
   - serveur MLflow partagé et remote DVC versionné;
   - évaluation par sous-groupe pour détecter les biais;
   - déploiement canary avec mesure du risque;
   - rollback automatique sur dégradation;
   - surveillance planifiée des données et du modèle;
   - stockage des artefacts Docker immuables et signatures d'images;
   - secrets externalisés et promotion explicite entre environnements.
