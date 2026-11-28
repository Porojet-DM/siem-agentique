# Robustesse de l'Agent 2 : rapport complémentaire

Ce rapport répond à trois objections soulevées lors de la revue du projet. Il ne
modifie pas les résultats officiels, il les **qualifie**. Données brutes :
`docs/robustness_metrics.json`.

## 1. Le GRU dépend-il de l'ordre du fichier ?

Le test a été réévalué après avoir mélangé ses 82 332 lignes (même modèle, mêmes
pondérations). Les fenêtres de 10 sont reconstruites *après* mélange.

| Évaluation | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| GRU, ordre d'origine | 98.55 % | 98.14 % | 99.25 % | 98.69 % |
| GRU, test mélangé | 62.57 % | 61.51 % | 85.54 % | 71.56 % |

Chute : **35.98 points d'accuracy**. Lignes consécutives de même label :
100.00 % dans le test, contre 50.51 % attendu aléatoirement.

**Conclusion.** Le score de 98.55 % vient en grande partie de
l'ordre du fichier. UNSW-NB15 n'a ni IP ni horodatage : ces « séquences » sont des
lignes consécutives, pas des sessions réseau. Le GRU doit donc être présenté comme
un détecteur de motifs sur fenêtres ordonnées, **pas comme une preuve de détection
temporelle temps réel**.

## 2. Non-linéarité ou vrai effet séquence ?

| Modèle | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| GRU (fenêtre 10) | 98.55 % | 98.14 % | 99.25 % | 98.69 % |
| Random Forest (200 arbres, événements isolés) | 88.75 % | 84.10 % | 98.12 % | 90.57 % |

Écart : +9.80 points d'accuracy en faveur du GRU. Le Random Forest, sans
aucune notion de voisinage, explique déjà une grande partie du résultat : le gain
du GRU n'est pas uniquement temporel.

## 3. L'Agent 1 comme filtre rapide (justification de la cascade)

Le catalogue du projet demande explicitement au binôme « Naive Bayes / Régression
Logistique » un **filtrage rapide de paquets**. L'Agent 1 est donc justifié par son
rôle de filtre, pas par un gain d'accuracy : la cascade est même légèrement moins
précise que le GRU seul, mais elle est plus précise que l'Agent 1 seul et déclenche
moins de vérifications coûteuses.

| Mesure | Valeur |
|---|---:|
| Événements signalés par l'Agent 1 | 58,582 / 82,332 (71.15 %) |
| Appels GRU évités si l'on filtre | 28.85 % |
| Temps GRU sur tous les événements | 1.456 s |
| Temps GRU sur les seuls événements signalés | 0.949 s |
| Gain de temps potentiel | 34.8 % |
| Accuracy de la cascade filtrée | 97.30 % |

Attention : le pipeline actuel appelle encore le GRU sur **tous** les événements.
Le gain de temps ci-dessus est une mesure de ce que permettrait le filtre si la
cascade était réellement implémentée. C'est un argument de conception, conforme au
sujet (« filtrage rapide de paquets »), pas une optimisation déjà en production.
Le gain est limité ici (71.15 % d'événements signalés) ; il
serait plus important avec un seuil Agent 1 plus élevé.

## Reproduire

```bash
python -m src.evaluate_robustness
```

Référence : Moustafa, N. et Slay, J., « UNSW-NB15: a comprehensive data set for
network intrusion detection systems », MilCIS 2015.
