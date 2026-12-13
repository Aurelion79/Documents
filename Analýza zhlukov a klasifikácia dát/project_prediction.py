# -*- coding: utf-8 -*-
"""
Created on Tue Apr 14 13:30:00 2026

@author: Marek
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import os, webbrowser

import re

data = pd.read_csv("C://Users//Marek//OneDrive//Desktop//VŠ_UK//Magisterský//AZKD//project//dataset.csv//dataset.csv")

# print(data.head())
# print(data.columns)
# print(data['track_name'])
# print(data.shape)

data["artists"] = data["artists"].str.strip().str.lower()
data["track_name"] = data["track_name"].str.strip().str.lower()

# print(data.head())
# print(data['track_name'])

dup_counts = (data.groupby(["artists", "track_name"])
                .size()
                .reset_index(name="count")
                .query("count > 1")
                .sort_values("count", ascending=False))
# print(dup_counts)


data = data.drop_duplicates(subset=["artists", "track_name"], keep="first").reset_index(drop=True)

# print(data.shape)

# print(data.columns)

#now get rid of the useless stats
ds_cut = data.drop(columns=['Unnamed: 0', 'track_id', 'album_name', 'duration_ms', 'explicit', 'time_signature'])

# print(ds_cut.head())
# print(ds_cut.shape)
# print(ds_cut.columns)


allowed = r"^[A-Za-z0-9 &\-\.,'()/]+$"   # adjust allowed punctuation as you like

mask = (
    ds_cut["artists"].astype(str).str.fullmatch(allowed, na=False) &
    ds_cut["track_name"].astype(str).str.fullmatch(allowed, na=False)
)

bad = ds_cut.loc[~mask, ["artists", "track_name"]]
working_df = ds_cut.loc[mask].copy()

# print(working_df.shape)
# print(working_df.columns)

# print(working_df.head())

#-------------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------


PATTERNS = [
    ("rock",       r"\b(metal|rock|punk|grunge|emo|hardcore|alt[- ]?rock|indie|grindcore|metalcore|goth|rockabilly|alternative)\b"),
    ("hiphop",     r"\b(hip[- ]?hop|rap|trap|r[- ]?n[- ]?b|trip[- ]?hop)\b"),
    ("electronic", r"\b(edm|house|techno|trance|dubstep|dnb|drum|bass|electro|dub|electronic|idm|garage|club|industrial|ambient|chill|trip[- ]?hop|breakbeat|disco|j-dance|hard[- ]?style|dub|dance|groove)\b"),
    ("jazz_blues", r"\b(jazz|swing|bebop|blues|funk|soul|gospel)\b"),
    ("classical",  r"\b(classical|opera|piano|violin|orchestra|baroque|romantic)\b"),
    ("pop",        r"\b(pop|k[- ]?pop|j[- ]?pop|idol|show[- ]?tunes|party)\b"),
    ("reggae",     r"\b(reggae|ska|dancehall)\b"),
    ("country",    r"\b(country|bluegrass|honky[- ]?tonk)\b"),
    ("latin",      r"\b(latin|salsa|bachata|reggaeton|brazil|mpb|tango|forro|sertanejo|pagode|samba|latino|spanish)\b"),
    ("mood",       r"\b(happy|sad|romance|study|chill|sleep|new[- ]?age|comedy)\b"),
    ("folk",       r"\b(acoustic|folk|singer[- ]?songwriter|guitar)\b"),
    ("world-wide", r"\b(iranian|malay|british|french|german|swedish|turkish|indian|world-music|afrobeat|mandopop|cantopop)\b"),
    ("children",    r"\b(anime|kids|children|disney)\b"),
]
COMPILED = [(label, re.compile(pat, flags=re.I)) for label, pat in PATTERNS]

def guess_group(g: str) -> str:
    g = str(g).strip().lower()
    for label, rx in COMPILED:
        if rx.search(g):
            return label
    return "other"

working_df["genre_group"] = working_df["track_genre"].map(guess_group)


mapped_df = working_df.copy()
mapped_df["track_genre_original"] = mapped_df["track_genre"]
mapped_df["track_genre"] = mapped_df["genre_group"]   # overwrite with grouped label
mapped_df = mapped_df.drop(columns=["genre_group"])

# print(mapped_df[["track_genre_original", "track_genre"]].head())
# print(mapped_df["track_genre"].value_counts())
# print(mapped_df.head())
# print(mapped_df.columns)
# print(mapped_df.shape)



mapped_df = mapped_df.sample(frac=1, random_state=42).reset_index(drop=True)

# ── 1. Define feature columns (drop text/identifier columns) ──────────────────
drop_cols = ["artists", "track_name", "track_genre_original", "track_genre"]

X = mapped_df.drop(columns=drop_cols)
y = mapped_df["track_genre"]          # target: the grouped genre label

print("Feature columns:", X.columns.tolist())
print("Class distribution:\n", y.value_counts())

# ── 2. Encode the target label (string → integer) ─────────────────────────────
le = LabelEncoder()
y_enc = le.fit_transform(y)
print("Classes:", le.classes_)        # so you can decode predictions later

# ── 3. Stratified train / test split (80% train, 20% test) ───────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc,
    test_size=0.20,
    random_state=42,
    stratify=y_enc        # keeps class proportions in both splits
)

print(f"Train: {X_train.shape[0]} rows")
print(f"Test:  {X_test.shape[0]} rows")

# ── 4. Scale features ─────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)   # fit ONLY on train
X_test_sc  = scaler.transform(X_test)        # just transform test



#-------------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------

#forest and random forest methods

# Define the CV strategy
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Define hyperparameter search space
param_dist = {
    "n_estimators":      [100, 200, 300, 500],
    "max_depth":         [None, 10, 20, 30, 40],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf":  [1, 2, 4],
    "max_features":      ["sqrt", "log2"],
    "bootstrap":         [True, False],
}

# Set up the search
rand_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_distributions=param_dist,
    n_iter=40,
    cv=cv,
    scoring="accuracy",
    random_state=42,
    n_jobs=-1,
    verbose=2,
    refit=True           # refit best model on full X_train after search
)

# Just pass the training set — it does everything internally
rand_search.fit(X_train_sc, y_train)

print("Best params:", rand_search.best_params_)
print("Best CV accuracy:", rand_search.best_score_)

best_rf = rand_search.best_estimator_

test_preds = best_rf.predict(X_test_sc)
print("Test Accuracy:", accuracy_score(y_test, test_preds))
print(classification_report(y_test, test_preds, target_names=le.classes_))

# #DECISION TREE
# # ── Train ──
# #find the highest accuracy
# results = []
# for i in range(2, 11):
#     acscore2 = []
#     for j in range(2, 21):
#         dt1 = DecisionTreeClassifier(random_state=0, max_depth=j, min_samples_split=i)
#         dt1.fit(X_train_sc, y_train)
#         y_val_pred = dt1.predict(X_val_sc)
#         acscore2.append(accuracy_score(y_val, y_val_pred))
    
#     # Find max accuracy and its corresponding max_depth
#     max_acc = max(acscore2)
#     best_depth = acscore2.index(max_acc) + 5  # +5 because j starts at 5
    
#     results.append({
#         "min_samples_split": i,
#         "max_depth": best_depth,
#         "val_accuracy": max_acc
#     })
# #maximum accuracy for splits=2, depth=14
# results_df = pd.DataFrame(results)
# print(results_df)

# # Find the overall best
# best_row = results_df.loc[results_df["val_accuracy"].idxmax()]
# print(f"\n✓ Best parameters:")
# print(f"  min_samples_split: {int(best_row['min_samples_split'])}")
# print(f"  max_depth: {int(best_row['max_depth'])}")
# print(f"  val_accuracy: {best_row['val_accuracy']:.4f}")
# #so far 11, 2: 0.46988973706530957
# #So we will use decision tree model with max_depth of 11 and min_samples_splits of 2

# dt = DecisionTreeClassifier(random_state=0, max_depth=11, min_samples_split=2)  # max_depth prevents overfitting
# dt.fit(X_train_sc, y_train)

# # ── Predict ──
# y_train_pred = dt.predict(X_train_sc)
# y_val_pred   = dt.predict(X_val_sc)
# y_test_pred  = dt.predict(X_test_sc)

# # ── Evaluate ──
# print("Train accuracy:", accuracy_score(y_train, y_train_pred))
# print("Val accuracy:  ", accuracy_score(y_val, y_val_pred))
# print("Test accuracy: ", accuracy_score(y_test, y_test_pred))

# print("\nClassification Report (Test):")
# print(classification_report(y_test, y_test_pred, target_names=le.classes_))

# # Confusion matrix
# conf_matrix = confusion_matrix(y_test, y_test_pred)
# print("\nConfusion Matrix:\n", conf_matrix)

# cm_normalized = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]

# # Plot
# plt.figure(figsize=(12, 10))
# sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues', 
#             xticklabels=le.classes_, 
#             yticklabels=le.classes_,
#             cbar_kws={'label': 'Frequencies'})
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.title('Confusion matrix for decision tree calssifier')
# plt.tight_layout()
# plt.savefig('confusion_matrix.png', dpi=100, bbox_inches='tight')
# plt.show()


# #RANDOM FOREST
# #finding best parameters for random forest
# results = []

# for n_est in range(50, 301, 50):  # n_estimators: 50, 100, 150, 200, 250, 300
#     for max_d in range(5, 26, 5):  # max_depth: 5, 10, 15, 20, 25
#         for min_split in range(2, 11, 2):  # min_samples_split: 2, 4, 6, 8, 10
            
#             rf = RandomForestClassifier(
#                 n_estimators=n_est,
#                 max_depth=max_d,
#                 min_samples_split=min_split,
#                 random_state=42,
#                 n_jobs=-1
#             )
#             rf.fit(X_train_sc, y_train)
#             y_val_pred = rf.predict(X_val_sc)
#             val_acc = accuracy_score(y_val, y_val_pred)
            
#             results.append({
#                 "n_estimators": n_est,
#                 "max_depth": max_d,
#                 "min_samples_split": min_split,
#                 "val_accuracy": val_acc
#             })
            
#             print(f"n_est={n_est:3d} | max_d={max_d:2d} | min_split={min_split:2d} | val_acc={val_acc:.4f}")

# # Convert to DataFrame
# results_df = pd.DataFrame(results)

# # Find the best combination
# best_row = results_df.loc[results_df["val_accuracy"].idxmax()]

# print(f"\n{'='*60}")
# print(f"✓ BEST PARAMETERS (Random Forest):")
# print(f"  n_estimators: {int(best_row['n_estimators'])}")
# print(f"  max_depth: {int(best_row['max_depth'])}")
# print(f"  min_samples_split: {int(best_row['min_samples_split'])}")
# print(f"  val_accuracy: {best_row['val_accuracy']:.4f}")
# print(f"{'='*60}")
# #best model with n_estimators=300, max_depth=20, min_sample_split=6, val_accuracy = 0.5458

# # ── Train Random Forest ──
# rf = RandomForestClassifier(n_estimators=300, random_state=42, max_depth=20, min_samples_split = 6, n_jobs=-1)
# rf.fit(X_train_sc, y_train)

# # ── Predict ──
# y_train_pred = rf.predict(X_train_sc)
# y_val_pred   = rf.predict(X_val_sc)
# y_test_pred  = rf.predict(X_test_sc)

# # ── Evaluate ──
# print("Train accuracy:", accuracy_score(y_train, y_train_pred))
# print("Val accuracy:  ", accuracy_score(y_val, y_val_pred))
# print("Test accuracy: ", accuracy_score(y_test, y_test_pred))

# print("\nClassification Report (Test):")
# print(classification_report(y_test, y_test_pred, target_names=le.classes_))

# # ── Confusion Matrix ──
# conf_matrix = confusion_matrix(y_test, y_test_pred)
# cm_normalized = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]

# # ── Plot ──
# plt.figure(figsize=(12, 10))
# sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues', 
#             xticklabels=le.classes_, 
#             yticklabels=le.classes_,
#             cbar_kws={'label': 'Frequencies'})
# plt.xlabel('Predicted')
# plt.ylabel('True')
# plt.title('Confusion matrix for random forest classifier')
# plt.tight_layout()
# plt.savefig('confusion_matrix_rf.png', dpi=100, bbox_inches='tight')
# plt.show()
#-------------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------
#For example we will merge those genres that have the largest confusion coefficients


#Apply PCA on the data

# scaler = StandardScaler()
# Xz = scaler.fit_transform(working_df)     # standardized X (zero mean, unit variance per feature)


# pca = PCA(n_components = None, random_state=0)

# Y = pca.fit_transform(Xz)  

# V = pca.components_.T

# eigenvalues = pca.explained_variance_          
# eigenvectors = pca.components_  
# evr = pca.explained_variance_ratio_

# pc1_pct = evr[0]
# pc2_pct = evr[1]
# pc3_pct = evr[2]

# arrows = V[:,:2]
# arrows_corr = V[:, :2] * np.sqrt(eigenvalues[:2])