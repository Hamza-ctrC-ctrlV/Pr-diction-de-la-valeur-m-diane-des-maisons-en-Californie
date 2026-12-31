import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CIBLE = "median_house_value"

def charger(chemin):
    df = pd.read_csv(chemin)
    # cible_plafonnee est dérivée de la cible : à retirer absolument de X
    return df.drop(columns=[CIBLE, "cible_plafonnee"]), df[CIBLE]

def ajouter_variables(X):
    X = X.copy()
    X["pieces_par_menage"] = X.total_rooms / X.households
    X["chambres_par_piece"] = X.total_bedrooms / X.total_rooms
    X["personnes_par_menage"] = X.population / X.households
    return X

def preparation():
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat = OneHotEncoder(handle_unknown="ignore")
    colonnes = ColumnTransformer([("cat", cat, ["ocean_proximity"])], remainder=num)
    return make_pipeline(FunctionTransformer(ajouter_variables), colonnes)
