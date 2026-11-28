# Agent 2 – Behavioral Analysis Agent : notes pour le rapport technique

## 1. Rôle dans le système
L'Agent 1 juge chaque flux réseau isolément : il est rapide et détecte presque toutes les attaques
(Recall 97,6 %), mais il génère beaucoup de fausses alertes (Precision 75,5 %).
L'Agent 2 apporte du **contexte** : il analyse une séquence d'événements consécutifs pour confirmer ou
rejeter les alertes de l'Agent 1. Sa sortie alimente l'Agent 3 (Decision Tree).

```
Flux réseau → Agent 1 (flux isolé) → alerte ? → Agent 2 (séquence de 10 flux) → confirmé ? → Agent 3 (décision)
```

## 2. Données
- Dataset : UNSW-NB15 (partition officielle apprentissage / test).
- Apprentissage : 175 341 enregistrements. Test : 82 332 enregistrements.
- Colonnes supprimées : `id`, `attack_cat`. Cible : `label` (0 = normal, 1 = attaque).
- Prétraitement identique à l'Agent 1 : One-Hot Encoding (`proto`, `service`, `state`) + StandardScaler.

## 3. Construction des séquences
- Fenêtre glissante de **10 événements consécutifs** : pour la ligne *i*, la séquence contient les lignes
  *i-9 … i*, et son label est celui de la ligne *i*.
- Les 9 premières lignes sont complétées par des zéros (la valeur moyenne après standardisation), afin que
  chaque ligne ait une fenêtre complète et que la sortie reste alignée avec celle de l'Agent 1.
- Les fenêtres sont générées à la volée (batch par batch) pour limiter la mémoire.

## 4. Modèle
- GRU (64 unités) → Dropout (0,3) → Dense (32, ReLU) → Dense (1, Sigmoïde).
- Optimiseur Adam (taux d'apprentissage 1e-3), perte `binary_crossentropy`.
- Early Stopping sur la perte de validation (patience 3, restauration des meilleurs poids).
- Variantes disponibles pour comparaison : SimpleRNN et LSTM (`--cell simple|lstm|gru`).
- Choix du GRU : un RNN simple apprend mal les dépendances longues ; le GRU est plus stable et plus rapide
  que le LSTM pour des performances comparables.

## 4 bis. Validation
Les 15 % **dernières** lignes du jeu d'apprentissage servent de validation (pas de tirage aléatoire) :
les fenêtres se chevauchent, donc un tirage aléatoire ferait fuiter des fenêtres quasi identiques entre
apprentissage et validation et gonflerait artificiellement les scores.

## 5. Pipeline Agent 1 + Agent 2
Un événement est une **attaque confirmée** (`confirmed_attack`) si l'Agent 1 l'a signalé **et** si
l'Agent 2 est d'accord. Le fichier `data/agent2_results.csv` (82 332 lignes, même ordre que le jeu de test)
contient : `agent1_prediction`, `agent1_attack_probability`, `agent2_prediction`,
`agent2_attack_probability`, `confirmed_attack`.

## 6. Résultats (jeu de test) — à compléter avec les valeurs réelles
| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Agent 1 (Logistic Regression) | 81,23 % | 75,48 % | 97,63 % | 85,14 % |
| Agent 2 (GRU seul) | XX % | XX % | XX % | XX % |
| Pipeline (Agent 1 + Agent 2) | XX % | XX % | XX % | XX % |

Matrice de confusion du pipeline : à insérer (figure du notebook).

Points à commenter :
- La Precision du pipeline a-t-elle augmenté par rapport à l'Agent 1 (moins de fausses alertes) ?
- Quel est le coût en Recall (attaques réelles rejetées par l'Agent 2) ?
- Comparaison SimpleRNN / LSTM / GRU (optionnel).

## 7. Limites
- Les fichiers UNSW-NB15 d'apprentissage/test ne contiennent ni adresse IP ni horodatage : les séquences sont
  des **lignes consécutives du fichier**, et non le trafic d'une même source dans le temps. Le diagnostic
  `check_order` (premières lignes de l'exécution) indique si l'ordre du fichier est informatif :
  valeur observée sur le jeu d'apprentissage = XX, sur le jeu de test = XX (aléatoire ≈ 0,50).
- Pour de vraies séquences par adresse IP, il faudrait utiliser les fichiers bruts `UNSW-NB15_1..4.csv`
  (colonnes `srcip` et `stime`), beaucoup plus volumineux.
- Seuil de décision fixé à 0,5 : il peut être ajusté pour privilégier le Recall ou la Precision.

## 8. Référence
Moustafa, N. et Slay, J. « UNSW-NB15: a comprehensive data set for network intrusion detection systems »,
MilCIS, 2015.
