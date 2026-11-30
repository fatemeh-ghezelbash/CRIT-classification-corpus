# Classification des fichiers du corpus CRIT selon leur niveau d'identifiabilité
# Projet ATL, Master Sciences du Langage, Université d'Orléans (2026-2027)
# Auteure : Fatemeh Ghezelbash
#
# Lancement, depuis le dossier du projet :  python classification.py
# Voir README.md pour l'installation et les réglages.

import os
import re
import sys
import time
from pathlib import Path
import pandas as pd


# ======================================================================
# 1. OUTILS ET RÈGLES (nettoyage, familles, GeoNames)
# ======================================================================
path = "/Users/fateme/Documents/M2/projet/me/corpus_privacy_project/"
os.chdir(path)


accents = {"é": "e", "è": "e", "ê": "e", "ë": "e", "à": "a", "â": "a", "ä": "a",
           "î": "i", "ï": "i", "ô": "o", "ö": "o", "ù": "u", "û": "u", "ü": "u", "ç": "c"}

PETITS_MOTS = ["a", "au", "aux", "en", "de", "du", "des", "le", "la", "les", "l", "d"]

def norm(mot):
    mot = str(mot).lower()
    for a in accents:
        mot = mot.replace(a, accents[a])
    mot = re.sub(r"[^a-z0-9]+", " ", mot)     # tirets, apostrophes, espaces multiples
    return mot.strip()


def sans_article(n):
    mots = n.split(" ")
    while len(mots) > 1 and mots[0] in PETITS_MOTS:
        mots = mots[1:]
    return " ".join(mots)

# l'ordre compte
mots_famille = [["personne", ["pers", "name"]],
                ["pays", ["countr", "pays"]],
                ["lieu", ["city", "ville"]],
                ["autre_lieu", ["locat", "place", "region", "gpe", "lieu"]],
                ["institution", ["univ", "school", "ecole", "institut", "organi"]],
                ["entreprise", ["compan", "entrep"]],
                ["date", ["date", "year", "annee"]],
                ["age", ["age"]],
                ["metier", ["job", "metier", "profession"]]]

def famille(label):
    label = norm(label)
    for fam, mots in mots_famille:
        for m in mots:
            if m in label:
                return fam
    return "autre"

# RÈGLES À MODIFIER
SEUIL = {"personne": 0.60, "lieu": 0.40, "autre_lieu": 0.40, "institution": 0.40}
STOP_PERSONNE = ["monsieur", "madame", "docteur", "oui", "non"]
MIN_LONG = 3
GRANDE = 100000  # habitants
MOYENNE = 10000
FAMILLES = ["personne", "lieu", "autre_lieu", "institution", "entreprise", "age", "date"]
PAYS_CONTINENTS = ["france", "algérie", "maroc", "tunisie", "canada", "espagne", "italie", "portugal",
    "belgique", "suisse", "allemagne", "royaume-uni", "angleterre", "grande-bretagne", "irlande", "pays-bas",
    "hollande", "luxembourg", "autriche", "grèce", "turquie", "russie", "ukraine", "pologne", "roumanie",
    "bulgarie", "suède", "norvège", "danemark", "finlande", "états-unis", "usa", "mexique", "brésil",
    "argentine", "colombie", "pérou", "chili", "cuba", "haïti", "sénégal", "mali", "mauritanie", "niger",
    "côte d'ivoire", "cameroun", "congo", "gabon", "égypte", "libye", "liban", "syrie", "irak", "iran",
    "israël", "palestine", "jordanie", "arabie saoudite", "qatar", "émirats arabes unis", "chine", "japon",
    "inde", "pakistan", "indonésie", "vietnam", "australie", "europe", "afrique", "asie", "amérique",
    "maghreb", "orient", "moyen-orient"]
NON_VILLES = ["village", "ville", "pays", "monde", "quartier", "region", "campagne",
              "atlantique", "mediterranee", "everest",
              "amerique latine", "nord du quebec", "grand nord", "nord", "sud",
              "quebecois", "quebecoise", "schengen", "chalet"]
QUARTIERS = ["cote des neiges", "maisonneuve", "petit maghreb"]
CHANGER_FAMILLE = {"ceetum": "institution", "lorraine": "institution"}
COMPLEMENT = {}     # villes ajoutées à la main, ex. {"casa": 3000000}


IGNORER = []
for x in PAYS_CONTINENTS + NON_VILLES:
    IGNORER.append(norm(x))

# un dictionnaire nom de ville
path_gn = path + "data/cities500.txt"
lookup = {}
nb = 0
try:
    f_in = open(path_gn, "r", encoding="utf-8")
except IOError:
    print ("le fichier GeoNames n'existe pas :", path_gn)
else:
    for ligne in f_in:
        col = ligne.rstrip("\n").split("\t")
        nb = nb + 1
        try:
            pop = int(col[14])
        except ValueError:
            pop = 0
        pays = col[8]
        variantes = [col[1], col[2]] + col[3].split(",")
        for v in variantes:
            cle = norm(v)
            if len(cle) >= 3:
                if cle not in lookup or pop > lookup[cle][0]:
                    lookup[cle] = (pop, pays)
    f_in.close()

for nom in COMPLEMENT:
    lookup[norm(nom)] = (COMPLEMENT[nom], "manuel")

#grande, moyenne ou petite
def taille(nom):
    if nom in QUARTIERS:
        return "quartier"
    if nom in IGNORER:
        return "ignoré"
    if nom not in lookup:
        return "introuvable"
    pop = lookup[nom][0]
    if pop == 0:
        return "introuvable"
    elif pop >= GRANDE:
        return "grande"
    elif pop >= MOYENNE:
        return "moyenne"
    else:
        return "petite"

print ("GeoNames :", nb, "lieux chargés")


# ======================================================================
# 2. PRÉPARATION (code du projet, modèle GLiNER, liste des fichiers)
# ======================================================================
if not os.path.exists(path + "main.py"):
    print ("ce n'est pas le dossier du projet :", path)


sys.path.insert(0, path)
from corpus_privacy.configuration import read_config
from corpus_privacy.parsing import read_document, make_windows
from corpus_privacy.detectors import local_detections, gliner_detections, choose_device

# choisir le modèle et les étiquettes
MODEL = "gliner-community/gliner_xxl-v2.5"
config = read_config(Path(path + "config/settings.json"))
config["detection"]["engine"] = "hybrid"
config["detection"]["models"] = [MODEL]
config["detection"]["dtype"] = "fp32"

nouvelles = {"university": "institution", "school": "institution", "age": "age",
             "date": "date", "job title": "job_title"}
for label in nouvelles:
    if label not in config["detection"]["labels"]:
        config["detection"]["labels"].append(label)
    if label not in config["detection"]["label_map"]:
        config["detection"]["label_map"][label] = nouvelles[label]


config["detection"]["label_map"]["city"] = "city"
config["detection"]["label_map"]["country"] = "country"
config["detection"]["label_map"]["location"] = "location"

device = choose_device("auto")      # "mps" = la puce graphique du Mac
proc = config["processing"]
encoding = proc.get("encoding", "utf-8-sig")


path_in = path + "input/"
fichiers = []
for fName in sorted(os.listdir(path_in)):
    if fName.endswith(".txt"):
        fichiers.append(fName)

i = 1
for fName in fichiers:
    print (i, fName)
    i = i + 1
print ("Appareil :", device)
os.makedirs(path + "output/criteres", exist_ok=True)


# ======================================================================
# 3. DÉTECTION GLiNER (étape longue, les fichiers déjà traités sont sautés)
# ======================================================================
LOT = 3      # nombre de fichiers par chargement du modèle

taille_fenetre = int(proc.get("max_window_chars", 700))
chevauchement = int(proc.get("txt_window_overlap_chars", 90))
path_lot = path + "output/lot/"
os.makedirs(path_lot, exist_ok=True)


a_faire = []
for fName in fichiers:
    nom = fName.replace(".txt", "")
    if not os.path.exists(path_lot + nom + "/candidates_PRIVE.csv"):
        a_faire.append(fName)
print (len(fichiers), "fichiers,", len(a_faire), "à traiter par GLiNER")

# le modèle se charge une seule fois par lot
for k in range(0, len(a_faire), LOT):
    groupe = a_faire[k:k + LOT]
    docs = []
    fenetres = []
    for fName in groupe:
        doc = read_document(Path(path_in + fName), encoding=encoding, text_column=None)
        docs.append(doc)
        fenetres.append(make_windows(doc, max_chars=taille_fenetre, overlap=chevauchement))

    t0 = time.time()
    resultats = gliner_detections(docs, fenetres, config, [MODEL], device)


    for j in range(len(groupe)):
        nom = groupe[j].replace(".txt", "")
        detections = local_detections(docs[j], fenetres[j], config) + resultats[j]
        lignes = []
        for c in detections:
            if c.start is not None:
                position = str(c.start) + "-" + str(c.end)
            else:
                position = ""
            lignes.append({"label": c.label, "value": c.value,
                           "confidence": round(float(c.confidence), 3),
                           "origin": c.origin, "position": position})
        os.makedirs(path_lot + nom, exist_ok=True)
        chemin = path_lot + nom + "/candidates_PRIVE.csv"
        resultat = pd.DataFrame(lignes, columns=["label", "value", "confidence", "origin", "position"])
        resultat.to_csv(chemin, index=False, encoding="utf-8")
        os.chmod(chemin, 0o600)          # fichier lisible seulement par toi
        print ("  enregistré :", nom, "-", len(lignes), "candidats")
    print ("lot", k // LOT + 1, "terminé en", round((time.time() - t0) / 60, 1), "min")


# ======================================================================
# 4. CRITÈRES 1 ET 2 : quantité d'informations et lieux à risque
# ======================================================================
stop = []
for x in STOP_PERSONNE:
    stop.append(norm(x))


def compter_mots(fName):
    f_in = open(path_in + fName, "r", encoding=encoding, errors="ignore")
    texte = f_in.read()
    f_in.close()
    return len(re.findall(r"\w+", texte))


def traiter(fName):
    nom = fName.replace(".txt", "")
    nb_mots = compter_mots(fName)
    d = pd.read_csv(path_lot + nom + "/candidates_PRIVE.csv", dtype={"value": str}, keep_default_na=False)

    rejetes = []
    vus = {}
    for i, ligne in d.iterrows():
        fam = famille(ligne["label"])
        n = norm(ligne["value"])
        if fam == "lieu" or fam == "autre_lieu":
            n = sans_article(n)
        if n in CHANGER_FAMILLE:
            fam = CHANGER_FAMILLE[n]
        if fam == "autre_lieu" and n not in IGNORER and n in lookup and lookup[n][0] > 0:
            fam = "lieu"
        try:
            conf = float(ligne["confidence"])
        except ValueError:
            conf = 0


        raison = ""
        if len(n) < MIN_LONG:
            raison = "trop court"
        elif fam in SEUIL and conf < SEUIL[fam]:
            raison = "confiance < " + str(SEUIL[fam])
        elif fam == "personne" and n in stop:
            raison = "liste d'exclusion"
        if raison != "":
            rejetes.append({"label": ligne["label"], "value": ligne["value"],
                            "confidence": conf, "famille": fam, "rejet": raison})
            continue


        if fam in FAMILLES:
            cle = fam + "|" + n
            if cle not in vus:
                if fam == "lieu":
                    vus[cle] = taille(n)              # grande, moyenne, petite, introuvable, quartier, ignoré
                elif fam == "autre_lieu" and n in QUARTIERS:
                    vus[cle] = "quartier"
                elif fam == "autre_lieu" and n in IGNORER:
                    vus[cle] = "ignoré"
                else:
                    vus[cle] = ""

    pd.DataFrame(rejetes).to_csv(path + "output/criteres/" + nom + "_rejetes_PRIVE.csv", index=False)


    resultat = {"fichier": nom, "mots": nb_mots}
    for fam in FAMILLES:
        resultat[fam] = 0
    villes = {"grande": 0, "moyenne": 0, "petite": 0, "introuvable": 0, "quartier": 0}
    total = 0
    for cle in vus:
        fam = cle.split("|")[0]
        if vus[cle] == "ignoré":          # pays, continent, nom commun : pas compté
            continue
        resultat[fam] = resultat[fam] + 1
        total = total + 1
        if vus[cle] in villes:
            villes[vus[cle]] = villes[vus[cle]] + 1
    resultat["infos_total"] = total
    resultat["infos_pour_1000_mots"] = round(1000 * total / nb_mots, 2)
    for t in villes:
        resultat["villes_" + t] = villes[t]
    resultat["villes_a_risque"] = villes["petite"] + villes["introuvable"] + villes["quartier"]
    return resultat


profils = []
for fName in fichiers:
    nom = fName.replace(".txt", "")
    if os.path.exists(path_lot + nom + "/candidates_PRIVE.csv"):
        profils.append(traiter(fName))

profils = pd.DataFrame(profils)
profils.to_csv(path + "output/criteres/profils_fichiers.csv", index=False)
print ("Profils enregistrés :", len(profils), "fichier(s)")


# ======================================================================
# 5. CRITÈRE 3 : thèmes sensibles (fichiers lexique)
# ======================================================================
path_themes = path + "themes/"

# LISTES À ADAPTER
THEMES = {
    "politique": ["politique", "politiques", "régime", "gouvernement", "manifestation", "manifestations",
                  "révolution", "président", "élections", "militant", "parti", "armée", "militaire",
                  "terrorisme", "terroriste", "terroristes", "guerre", "islamistes", "police", "prison"],
    "religion": ["religion", "religieux", "religieuse", "islam", "musulman", "musulmane", "musulmans",
                 "prière", "ramadan", "mosquée", "voile", "foi", "chrétien", "juif", "juifs"],
    "administratif": ["visa", "visas", "papiers", "préfecture", "consulat", "naturalisation", "citoyenneté",
                      "nationalité", "régularisation", "expulsion", "asile", "réfugié", "clandestin"],
    "sante_famille": ["malade", "maladie", "décédé", "décès", "hôpital", "cancer", "divorce", "enceinte", "handicap"],
    "discrimination": ["racisme", "raciste", "racistes", "discrimination", "harcèlement", "insulte", "insultes"],
}

def code(nom):
    m = re.search(r"E\d+(-\d)?", nom)
    if m:
        return m.group()
    return nom

themes = []
for fName in sorted(os.listdir(path_themes)):
    if "_lexique_" in fName and fName.endswith(".csv"):

        f_in = open(path_themes + fName, "r", encoding="utf-8-sig")
        lignes = f_in.readlines()
        f_in.close()
        freq = {}
        total = 0
        for ligne in lignes[1:]:
            col = ligne.strip().split(";")
            if len(col) == 2:
                freq[col[0].lower()] = int(col[1])
                total = total + int(col[1])


        resultat = {"code": code(fName)}
        somme = 0
        for theme in THEMES:
            nb = 0
            for mot in THEMES[theme]:
                if mot in freq:
                    nb = nb + freq[mot]
            resultat[theme] = nb
            somme = somme + nb
        resultat["themes_pour_1000_mots"] = round(1000 * somme / total, 2)
        themes.append(resultat)

if len(themes) == 0:
    print ("aucun fichier lexique trouvé dans", path_themes)
themes = pd.DataFrame(themes)
themes.to_csv(path + "output/criteres/themes_fichiers.csv", index=False)
print ("Thèmes calculés :", len(themes), "fichiers")


# ======================================================================
# 6. SCORE ET GROUPE
# ======================================================================
profils = pd.read_csv(path + "output/criteres/profils_fichiers.csv")
themes = pd.read_csv(path + "output/criteres/themes_fichiers.csv")

# un dictionnaire code
score_themes = {}
for i, ligne in themes.iterrows():
    score_themes[ligne["code"]] = ligne["themes_pour_1000_mots"]

t = pd.DataFrame()
t["code"] = profils["fichier"].map(code)
t["infos_pour_1000_mots"] = profils["infos_pour_1000_mots"]
t["villes_a_risque"] = profils["villes_a_risque"]
t["themes_pour_1000_mots"] = t["code"].map(score_themes).fillna(0)


def points_rang(rang):
    if rang <= 1/3:
        return 0
    elif rang <= 2/3:
        return 1
    else:
        return 2


def points_villes(n):
    if n == 0:
        return 0
    elif n <= 2:
        return 1
    else:
        return 2


t["pts_infos"] = t["infos_pour_1000_mots"].rank(pct=True).map(points_rang)
t["pts_themes"] = t["themes_pour_1000_mots"].rank(pct=True).map(points_rang)
t["pts_villes"] = t["villes_a_risque"].map(points_villes)
t["score"] = t["pts_infos"] + t["pts_villes"] + t["pts_themes"]

ALERTE = {}   # forcer en rouge

def groupe(code, score):
    if code in ALERTE:
        return "3 rouge"
    elif score >= 5:
        return "3 rouge"
    elif score >= 3:
        return "2 orange"
    else:
        return "1 vert"

groupes = []
alertes = []
for i, ligne in t.iterrows():
    groupes.append(groupe(ligne["code"], ligne["score"]))
    alertes.append(ALERTE.get(ligne["code"], ""))
t["groupe"] = groupes
t["alerte"] = alertes

t.to_csv(path + "output/criteres/classement.csv", index=False)
print ()
print (t.sort_values("score", ascending=False).to_string(index=False))
