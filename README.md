# Classification des fichiers du corpus CRIT selon leur niveau d'identifiabilité

Projet ATL, Master Sciences du Langage, Université d'Orléans (2026-2027).
Commanditaires : CRIT, Université de Besançon.
Partie classification : Fatemeh Ghezelbash.

## Objectif

Les 54 entretiens du corpus ne présentent pas tous le même risque de ré-identification. Le script `classification.py` donne à chaque fichier un score de sensibilité de 0 à 6 et le range dans un groupe :

| Score | Groupe | Traitement proposé |
|---|---|---|
| 0 à 2 | 1 vert | détection automatique, relecture de la liste des candidats, codage standard |
| 3 à 4 | 2 orange | en plus : relecture du texte aux endroits signalés, vérification à la main des petites villes, des lieux introuvables et des quartiers |
| 5 à 6 | 3 rouge | lecture complète, généralisation en plus du codage, contrôle des 3 critères du CEPD, décision avec les clientes si besoin |

Le classement sert à décider dans quel ordre et avec quel soin traiter les fichiers. Chaque fichier reste vérifié par un membre de l'équipe.

## Les trois critères

| Critère | Mesure | Points |
|---|---|---|
| Quantité d'informations identifiantes | nombre d'informations différentes (personnes, villes, autres lieux, institutions, entreprises, âges, dates) pour 1000 mots, détectées par GLiNER | 0, 1 ou 2 selon que le fichier se situe dans le tiers bas, moyen ou haut des fichiers traités |
| Lieux à risque | nombre de villes petites (moins de 10 000 habitants) ou introuvables dans GeoNames, et de quartiers | 0 si aucun, 1 pour 1 ou 2, 2 pour 3 ou plus |
| Thèmes sensibles | fréquence des mots liés à la politique, la religion, les démarches administratives, la santé et la famille, la discrimination, pour 1000 mots (fichiers lexique) | 0, 1 ou 2 selon le tiers des fichiers traités |

Chaque critère correspond à un risque :
- la quantité d'informations correspond aux quasi-identifiants (Nguyen, 2014) : plus il y en a, plus on peut isoler une personne ;
- la taille des lieux reprend l'idée du k-anonymat : dans une petite ville ou un quartier, peu de personnes partagent la même information ;
- les thèmes renvoient aux catégories de données sensibles du RGPD (article 9) et au risque d'inférence.

Les métiers ne sont pas utilisés : les commanditaires les gardent dans le corpus, et leur détection n'a pas été évaluée. Une information citée plusieurs fois dans un fichier compte une seule fois. Les pays et les continents ne comptent pas.

## Comment les lieux sont traités

GLiNER cherche trois étiquettes séparées :
- `city` (ville) : la ville est cherchée dans GeoNames, qui donne sa population, donc sa taille ;
- `country` (pays) : ne compte pas dans les informations ;
- `location` (autre lieu : région, quartier, rue...) : compte comme information. Si GeoNames connaît ce nom comme une ville, il est traité comme une ville. S'il figure dans la liste des quartiers, il compte comme lieu à risque.

Avant la recherche, les petits mots du début sont retirés (« à Montréal » devient « montréal »), ainsi que les accents et la ponctuation. Les erreurs connues de GLiNER (noms communs ou régions pris pour des villes, institution prise pour un lieu) sont corrigées par des listes modifiables, décrites plus bas.

## Organisation du dossier

```
corpus_privacy_project/
├── classification.py               le script de classification
├── main.py, corpus_privacy/        code de détection (lecture des fichiers, GLiNER, règles)
├── config/settings.json            réglages de la détection
├── input/                          fichiers .txt du corpus          (CONFIDENTIEL, jamais sur Git)
├── themes/                         fichiers lexique de Mélissa      (CONFIDENTIEL, jamais sur Git)
├── data/
│   └── cities500.txt               GeoNames, à télécharger           (pas sur Git)
└── output/
    ├── lot/                        détections GLiNER par fichier     (CONFIDENTIEL, jamais sur Git)
    └── criteres/                   résultats chiffrés
```

## Installation

1. Python 3, puis dans le dossier du projet :
   ```
   python -m pip install -r requirements.txt
   ```
2. Télécharger `cities500.zip` sur https://download.geonames.org/export/dump/, le dézipper et mettre `cities500.txt` dans `data/`.
3. Mettre les fichiers `.txt` du corpus dans `input/` et les fichiers `*_lexique_*.csv` directement dans `themes/` (sans sous-dossier).
4. Au début de la partie 1 du script, remplacer la ligne `path = ...` par le chemin du dossier du projet sur votre ordinateur (avec `/` à la fin).

Au premier lancement, le modèle GLiNER xxl (environ 6 Go) est téléchargé, puis gardé sur l'ordinateur ; le corpus, lui, ne quitte jamais l'ordinateur. Le script a tourné sous macOS avec Python 3.14. Les avertissements de torch et de huggingface au chargement du modèle peuvent être ignorés.

## Utilisation

Depuis le dossier du projet :

```
python classification.py
```

Le script enchaîne six parties, signalées par des titres en commentaire :

| Partie | Rôle | Durée |
|---|---|---|
| 1. Outils et règles | fonctions de nettoyage (`norm`, `sans_article`, `famille`), règles modifiables, chargement de GeoNames, fonction `taille` | quelques secondes |
| 2. Préparation | charge le code du projet, choisit le modèle et les étiquettes, liste les fichiers de `input/` | quelques secondes |
| 3. Détection GLiNER | 3 fichiers par chargement du modèle ; les fichiers déjà traités sont sautés | 3 à 5 min par fichier |
| 4. Critères 1 et 2 | nettoie les détections, compte les informations différentes et les lieux par taille | quelques secondes |
| 5. Critère 3 | compte les mots des thèmes sensibles dans les lexiques | quelques secondes |
| 6. Score et groupe | calcule les points, le score et le groupe, puis affiche le classement | immédiat |

Pour ajouter des fichiers : les mettre dans `input/` et relancer le script. Seuls les nouveaux fichiers passent par GLiNER.

Après une modification des règles, relancer le script suffit : la détection n'est pas refaite et les calculs prennent quelques secondes.

## Ce qu'on peut modifier

Dans la partie 1 du script, sous le commentaire `# RÈGLES À MODIFIER` :

| Nom | Rôle | Exemple |
|---|---|---|
| `SEUIL` | confiance minimale de GLiNER par famille | `"personne": 0.60` |
| `STOP_PERSONNE` | mots à ne jamais compter comme une personne | `"monsieur"`, `"oui"` |
| `MIN_LONG` | nombre minimal de lettres | `3` |
| `GRANDE`, `MOYENNE` | seuils d'habitants | `100000`, `10000` |
| `PAYS_CONTINENTS` | pays et continents, à ignorer | `"algérie"`, `"europe"` |
| `NON_VILLES` | noms communs, régions et lieux non habités pris pour des villes, à ignorer | `"village"`, `"schengen"`, `"nord du quebec"` |
| `QUARTIERS` | quartiers, comptés comme lieux à risque | `"cote des neiges"` |
| `CHANGER_FAMILLE` | mots classés dans la mauvaise famille par GLiNER ; ils restent comptés comme information | `"ceetum": "institution"`, `"lorraine": "institution"` |
| `COMPLEMENT` | villes absentes ou mal écrites dans GeoNames, avec leur nombre d'habitants | `"casa": 3000000` |

Les mots de ces listes peuvent être écrits avec ou sans accents : ils sont normalisés avant la comparaison.

Dans la partie 5 : les listes de mots de chaque thème (`THEMES`).
Dans la partie 6 : les seuils des groupes et `ALERTE`, pour forcer un fichier en rouge (par exemple un entretien jugé trop confidentiel pour être publié).

## Fichiers produits

| Fichier | Contenu | Partageable |
|---|---|---|
| `output/criteres/classement.csv` | score et groupe de chaque fichier | oui (codes courts et chiffres) |
| `output/criteres/profils_fichiers.csv` | informations par famille et lieux par taille, pour chaque fichier | dans l'équipe seulement (noms complets des fichiers, avec les initiales) |
| `output/criteres/themes_fichiers.csv` | mots sensibles par thème, pour chaque fichier | oui (codes courts et chiffres) |
| `output/lot/<fichier>/candidates_PRIVE.csv` | toutes les détections de GLiNER | non |
| `output/criteres/<fichier>_rejetes_PRIVE.csv` | détections écartées et raison du rejet | non |

Les fichiers marqués `PRIVE` reprennent du texte réel du corpus : ils restent sur l'ordinateur.

## Limites

- Les points des critères 1 et 3 dépendent des fichiers traités : après l'ajout de fichiers, un fichier peut changer de groupe. Des valeurs très proches peuvent aussi recevoir des points différents (2,77 et 2,75 pour 1000 mots sur les 6 premiers fichiers).
- Le nombre d'informations est divisé par la longueur de l'entretien : un entretien très long peut avoir un score bas alors qu'il contient beaucoup d'informations en valeur absolue (la colonne `infos_total` le montre).
- GLiNER fait des erreurs (faux noms de personnes, noms communs pris pour des lieux) et peut rater des informations. Les fichiers de rejets sont à relire.
- GeoNames ne contient pas les localités de moins de 500 habitants, ni toutes les orthographes des transcriptions, surtout pour les villes maghrébines.
- GeoNames contient aussi des homonymes : une région, un nom commun ou un espace politique peut porter le nom d'une petite localité ailleurs dans le monde (Lorraine, Schengen, Chalet). Sur les 6 premiers fichiers, 3 des 6 lieux à risque trouvés automatiquement étaient de tels homonymes. Chaque lieu à risque est donc vérifié à la main, et chaque erreur ajoutée à `NON_VILLES` ou à `CHANGER_FAMILLE` (partie 1).
- Les thèmes reposent sur des listes de mots : un mot peut être ambigu, et un sujet abordé avec d'autres mots passe inaperçu.

## Sources et licences

- GLiNER, modèle `gliner-community/gliner_xxl-v2.5` (Hugging Face).
- GeoNames, fichier `cities500` : https://www.geonames.org, licence CC BY 4.0.
- Fichiers lexique du corpus : Mélissa Menclé (groupe projet CRIT).
- Nguyen, B. (2014). Techniques d'anonymisation. *Statistique et Société*, 2(4), 53-60.
- Règlement (UE) 2016/679 (RGPD), article 9.
