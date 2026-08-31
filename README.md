# Lab : Algorithmes d'Ensemble


## Résultats

| Modèle            | Accuracy (Test) | Temps (s) | Observations / Surapprentissage                  |
|-------------------|-----------------|-----------|--------------------------------------------------|
| Arbre Seul        | 0.9333          | 0.025     | Fort surapprentissage (Train = 1.000)           |
| Bagging manuel    | 0.9760          | 0.916     | Belle réduction de variance                      |
| Random Forest     | 0.9867          | 0.140     | Très bon + diversité grâce à max_features         |
| AdaBoost          | 0.9693          | 0.513     | Correct                                          |
| XGBoost           | 0.9827          | 0.220     | Excellent rapport performance / vitesse          |
| Voting Hard       | 0.9920          | 0.393     | Très bon                                         |
| Voting Soft       | 0.9920          | 0.387     | Identique au Hard                                |
| Stacking          | 0.9947          | 11.951    | Meilleur score                             |


 `lab.py` : code complet


## Auteur
[TOMBOTOLOTRA Andoniaina Daniella]