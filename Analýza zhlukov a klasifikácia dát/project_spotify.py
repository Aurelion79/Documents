# -*- coding: utf-8 -*-
"""
Created on Fri Apr 10 13:56:48 2026

@author: Marek
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
import umap

from sklearn.metrics import silhouette_samples
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import os, webbrowser

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import plot_tree
from sklearn.tree import _tree

import re

data = pd.read_csv("C://Users//Marek//OneDrive//Desktop//VŠ_UK//Magisterský//AZKD//project//dataset.csv//dataset.csv")

print(data.head())
print(data.columns)
print(data['track_name'])
print(data.shape)

data["artists"] = data["artists"].str.strip().str.lower()
data["track_name"] = data["track_name"].str.strip().str.lower()

print(data.head())
print(data['track_name'])

dup_counts = (data.groupby(["artists", "track_name"])
                .size()
                .reset_index(name="count")
                .query("count > 1")
                .sort_values("count", ascending=False))
print(dup_counts)


data = data.drop_duplicates(subset=["artists", "track_name"], keep="first").reset_index(drop=True)

print(data.shape)

print(data.columns)

#now get rid of the useless stats
ds_cut = data.drop(columns=['Unnamed: 0', 'track_id', 'album_name', 'duration_ms', 'explicit', 'time_signature', 'track_genre'])

# print(ds_cut.head())
# print(ds_cut.shape)
# print(ds_cut.columns)


allowed = r"^[A-Za-z0-9 &\-\.,'()/]+$"   # adjust allowed punctuation as you like

mask = (
    ds_cut["artists"].astype(str).str.fullmatch(allowed, na=False) &
    ds_cut["track_name"].astype(str).str.fullmatch(allowed, na=False)
)

bad = ds_cut.loc[~mask, ["artists", "track_name"]]
ds_clean = ds_cut.loc[mask].copy()

print(ds_clean.shape)
print(ds_clean.columns)

working_df = ds_clean.drop(columns=['artists', 'track_name'])
print(working_df.shape)
print(working_df.columns)
#(47158, 12)

#Apply PCA on the data

scaler = StandardScaler()
Xz = scaler.fit_transform(working_df)     # standardized X (zero mean, unit variance per feature)


pca = PCA(n_components = None, random_state=0)

Y = pca.fit_transform(Xz)  

V = pca.components_.T

eigenvalues = pca.explained_variance_          
eigenvectors = pca.components_  
evr = pca.explained_variance_ratio_

pc1_pct = evr[0]
pc2_pct = evr[1]
pc3_pct = evr[2]

arrows = V[:,:2]
arrows_corr = V[:, :2] * np.sqrt(eigenvalues[:2])

# # print(evr)

#----------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------
# PCA -> reduce to 2D

#plotting 2D PC1VSPC2 biplot
feature_names = list(working_df.columns)
arrow_scale = 5   # try 3, 5, 10, ...
arrows_plot = arrows * arrow_scale
# 2D scatter (songs)
fig = go.Figure(go.Scatter(
    x=Y[:, 0],
    y=Y[:, 1],
    mode="markers",
    marker=dict(size=4, opacity=0.25, color="rgb(30,200,160)"),
    hoverinfo="skip"
))

# --- add arrow shafts as one line trace (with None separators) ---
x_lines = []
y_lines = []
for i in range(arrows.shape[0]):
    x_lines += [0, arrows_plot[i, 0], None]
    y_lines += [0, arrows_plot[i, 1], None]

fig.add_trace(go.Scatter(
    x=x_lines, y=y_lines,
    mode="lines",
    line=dict(color="black", width=2),
    hoverinfo="skip",
    showlegend=False
))

# --- add arrowheads + labels using annotations ---
label_factor = 1.08  # 8% beyond tip
arrow_annotations = []
for i in range(arrows_plot.shape[0]):
    arrow_annotations.append(dict(
        x=arrows_plot[i, 0], y=arrows_plot[i, 1],  # arrow tip
        ax=0, ay=0,                                # tail at origin
        xref="x", yref="y",
        axref="x", ayref="y",
        showarrow=True,
        arrowhead=3,
        arrowsize=1,
        arrowwidth=2,
        arrowcolor="black",
        text=""                                    # IMPORTANT: no label text in annotation
    ))

fig.update_layout(annotations=arrow_annotations)

label_factor = 1.08  # push labels 8% beyond arrow tip (adjust to taste)

fig.add_trace(go.Scatter(
    x=arrows_plot[:, 0] * label_factor,
    y=arrows_plot[:, 1] * label_factor,
    mode="text",
    text=[str(s) for s in feature_names],
    textposition="middle right",   # try: "top center", "middle left", etc.
    textfont=dict(size=12, color="black"),
    hoverinfo="skip",
    showlegend=False
))

# --- your layout ---
fig.update_layout(
    width=1100,
    height=700,
    plot_bgcolor="rgb(230,230,230)",   # inside axes
    paper_bgcolor="rgb(230,230,230)",             # outside axes / margins
    xaxis=dict(
        gridcolor="black",
        zerolinecolor="black",
        showline=True,
        linecolor="black",
    ),
    yaxis=dict(
        gridcolor="black",
        zerolinecolor="black",
        showline=True,
        linecolor="black",
    ),
    xaxis_title=f"PC1: {pc1_pct*100:.2f}%",
    yaxis_title=f"PC2: {pc2_pct*100:.2f}%",
    # xaxis_title_font_color="white",
    # yaxis_title_font_color="white",
    # xaxis_tickfont_color="white",
    # yaxis_tickfont_color="white",
    showlegend=False,
)

# Open in browser
#out_file = "pca_2d.html"
#fig.write_html(out_file, include_plotlyjs="cdn")
#webbrowser.open("file:///" + os.path.abspath(out_file))
#fig.write_image('pca_2D.pdf', width = 800, height=600, scale=5)
#---------------------------------------------------------------------------------------------------------------
#---------------------------------------------------------------------------------------------------------------
# PCA -> reduce to 3D
# --- arrows (loadings) in 3D ---
arrows = pca.components_.T  # (n_features, 3)
feature_names = list(working_df.columns)

arrow_scale = 5
arrows_plot = arrows * arrow_scale

# --- 3D scatter (songs) ---
fig = go.Figure(go.Scatter3d(
    x=Y[:, 0], y=Y[:, 1], z=Y[:, 2],
    mode="markers",
    marker=dict(size=1.5, opacity=0.15, color="rgb(50,240,200)"),
    hoverinfo="skip",
    showlegend=False
))

# --- arrow shafts in 3D (with None separators) ---
x_lines, y_lines, z_lines = [], [], []
for i in range(arrows_plot.shape[0]):
    x_lines += [0, arrows_plot[i, 0], None]
    y_lines += [0, arrows_plot[i, 1], None]
    z_lines += [0, arrows_plot[i, 2], None]

fig.add_trace(go.Scatter3d(
    x=x_lines, y=y_lines, z=z_lines,
    mode="lines",
    line=dict(color="black", width=6),
    hoverinfo="skip",
    showlegend=False
))

# --- labels: push them OUT beyond the arrow tip + add a white "halo" marker ---
# Make labels much farther out than 1.08 in 3D to avoid occlusion by the point cloud.
label_factor = 1.35  # try 1.2 .. 1.8 depending on your data density
label_xyz = arrows_plot * label_factor

fig.add_trace(go.Scatter3d(
    x=label_xyz[:, 0],
    y=label_xyz[:, 1],
    z=label_xyz[:, 2],
    mode="markers+text",
    text=[str(s) for s in feature_names],
    textposition="middle right",
    textfont=dict(size=13, color="black"),
    # "halo" marker behind the text to keep it readable
    hoverinfo="skip",
    showlegend=False
))

# --- layout ---
fig.update_layout(
    width=1100,
    height=750,
    scene_camera=dict(
        eye=dict(x=0, y=1, z=1)
    ),
    scene=dict(
        xaxis=dict(
            showbackground=True,
            backgroundcolor="rgb(230,230,230)",
            gridcolor="white",
            zerolinecolor="white",),
        yaxis=dict(
            showbackground=True,
            backgroundcolor="rgb(230,230,230)",
            gridcolor="white",
            zerolinecolor="white",),
        zaxis=dict(
            showbackground=True,
            backgroundcolor="rgb(230,230,230)",
            gridcolor="white",
            zerolinecolor="white",),
        xaxis_title=f"PC1: {pc1_pct:.2f}%",
        yaxis_title=f"PC2: {pc2_pct:.2f}%",
        zaxis_title=f"PC3: {pc3_pct:.2f}%",
    )
)

#out_file = "pca_3d.html"
#fig.write_html(out_file, include_plotlyjs="cdn")
#webbrowser.open("file:///" + os.path.abspath(out_file))
#fig.write_image('pca_3Dyz.pdf', width = 800, height=600, scale=5)
#----------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------
#CLUSTER ANALYSIS
#K-Means
#using elbow plot


def optimise_k_means(data, max_k):
    means = []
    inertias = []
    
    for k in range(1, max_k):
        kmeans = KMeans(n_clusters=k)
        kmeans.fit(data)
        
        means.append(k)
        inertias.append(kmeans.inertia_)
        
    fig=plt.subplots(figsize=(10,5))
    plt.plot(means, inertias, 'o-')
    plt.xlabel('Number of clusters')
    plt.ylabel('Inertia')
    plt.grid(True)
    plt.show()

optimise_k_means(Y, 20) #3 or 5 clusters


#using silhouette plot

# Generating the sample data from make_blobs
# This particular setting has one distinct cluster and 3 clusters placed close
# together.


range_n_clusters = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15]

def silhouette_plot(data, range_of_clusters):
    for n_clusters in range_of_clusters:
        # Create a subplot with 1 row and 2 columns
        fig, ax = plt.subplots(1, 1)
        fig.set_size_inches(18, 7)
    
        # The 1st subplot is the silhouette plot
        # The silhouette coefficient can range from -1, 1 but in this example all
        # lie within [-0.1, 1]
        ax.set_xlim([-0.1, 1])
        # The (n_clusters+1)*10 is for inserting blank space between silhouette
        # plots of individual clusters, to demarcate them clearly.
        ax.set_ylim([0, len(Y) + (n_clusters + 1) * 10])
    
        # Initialize the clusterer with n_clusters value and a random generator
        # seed of 10 for reproducibility.
        clusterer = KMeans(n_clusters=n_clusters, random_state=10)
        cluster_labels = clusterer.fit_predict(data)
    
        # The silhouette_score gives the average value for all the samples.
        # This gives a perspective into the density and separation of the formed
        # clusters
        silhouette_avg = silhouette_score(data, cluster_labels)
        print(
            "For n_clusters =",
            n_clusters,
            "The average silhouette_score is :",
            silhouette_avg,
        )
    
        # Compute the silhouette scores for each sample
        sample_silhouette_values = silhouette_samples(data, cluster_labels)
    
        y_lower = 10
        for i in range(n_clusters):
            # Aggregate the silhouette scores for samples belonging to
            # cluster i, and sort them
            ith_cluster_silhouette_values = sample_silhouette_values[cluster_labels == i]
    
            ith_cluster_silhouette_values.sort()
    
            size_cluster_i = ith_cluster_silhouette_values.shape[0]
            y_upper = y_lower + size_cluster_i
    
            color = cm.nipy_spectral(float(i) / n_clusters)
            ax.fill_betweenx(
                np.arange(y_lower, y_upper),
                0,
                ith_cluster_silhouette_values,
                facecolor=color,
                edgecolor=color,
                alpha=0.7,
            )
    
            # Label the silhouette plots with their cluster numbers at the middle
            ax.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
    
            # Compute the new y_lower for next plot
            y_lower = y_upper + 10  # 10 for the 0 samples
    
        #ax.set_title("The silhouette plot for the various clusters.")
        ax.set_xlabel("The silhouette coefficient values")
        ax.set_ylabel("Cluster label")
    
        # The vertical line for average silhouette score of all the values
        ax.axvline(x=silhouette_avg, color="red", linestyle="--")
    
        ax.set_yticks([])  # Clear the yaxis labels / ticks
        ax.set_xticks([-0.1, 0, 0.2, 0.4, 0.6, 0.8, 1])
    
    plt.show()


#silhouette_plot(Y[:,:1], range_n_clusters) #2 or 5 clusters... 5 has higher silhouette score... So probably go with 5
#maybe let silhouette run for higher cluster numbers

#plotting clusters using elbow plot number of clusters and silhouette number of clusters

plt.figure()
Y_dataframe = pd.DataFrame(Y, columns=[f'feature{i}' for i in range(12)])
kmeans = KMeans(n_clusters=8)
kmeans.fit(Y_dataframe)
Y_dataframe['cluster'] = kmeans.labels_

colors = ['red', 'blue', 'black', 'orange', 'pink', 'green', 'brown', 'grey']
cmap = ListedColormap(colors)

scatter = plt.scatter(x=Y_dataframe['feature0'], y=Y_dataframe['feature1'],
                      c=Y_dataframe['cluster'], cmap=cmap, vmin=-0.5, vmax=6.5)

plt.title('Zhlukovanie - 8 zhlukov', fontsize=20)
plt.xlabel(f"PC1: {pc1_pct*100:.2f}%", fontsize=18)
plt.ylabel(f"PC2: {pc2_pct*100:.2f}%", fontsize=18)
plt.xticks(fontsize=13)
plt.yticks(fontsize=13)


patches = [mpatches.Patch(color=colors[i], label=f'Cluster {i}') for i in range(8)]
plt.legend(handles=patches, title="Cluster", fontsize=13, title_fontsize=14)
plt.tight_layout()
plt.show()

#DBSCAN:
#urobíme dve nezávislé operácie: DBSCAN a U-Map. S tým že na pôvodné mnohorozmerné dáta aplikujeme
#DBSCAN a potom na pôvodné dáta aplikujeme U-map a pozrieme sa na oddelené štítky z DBSCANu a
#zobrazíme ich v U-map grafe


#Xz sú štandradizované pôvodné dáta
#najskôr použijeme nearest neighbors algoritmus na nájdenie optimálneho počtu eps pre DBSCAN
Xz_dataframe = pd.DataFrame(Xz, columns=[f'feature{i}' for i in range(12)])
nn = NearestNeighbors(n_neighbors=10)
nn.fit(Xz_dataframe)
distances, indices = nn.kneighbors(Xz_dataframe)
k_distances = distances[:, -1]
k_distances_sorted = np.sort(k_distances)

plt.figure(figsize=(10, 6))
plt.plot(k_distances_sorted, color='royalblue', lw=2)
plt.title('K-distance Plot pre výber EPS (k = 10)', fontsize=14)
plt.xlabel('Body zoradené podľa vzdialenosti', fontsize=12)
plt.ylabel('Vzdialenosť k 10. susedovi (Eps)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

#Hodnota EPS je nejasná, skúsime vyhodnotiť DBSCAN a U-map pre rôzne hodnoty EPS
umap_proj = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
X_umap = umap_proj.fit_transform(Xz)

eps_values = [1.9, 1.8, 1.7, 1.6, 1.3, 1]

fig, axes = plt.subplots(2, 3, figsize=(20,6))
axs = axes.flatten()
for ax, eps in zip(axs, eps_values):
    dbscan = DBSCAN(eps = eps, min_samples = 10)
    labels = dbscan.fit_predict(Xz)
    
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    
    scatter = ax.scatter(X_umap[:, 0], X_umap[:, 1], c=labels, cmap='tab20', s=5, alpha=0.7)
    ax.set_title(f'EPS = {eps}\nZhluky: {n_clusters} | Šum: {n_noise}')
    
    # if n_clusters < 15:
    #     legend = ax.legend(*scatter.legend_elements(), title = "Zhluky", loc="upper right", markerscale=2)
    #     ax.add_artist(legend)
        
plt.tight_layout()
plt.show()

#Teraz t-SNE
tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_jobs=-1)
X_tsne = tsne.fit_transform(Xz)


dbscan = DBSCAN(eps=1.8, min_samples= 25)
labels = dbscan.fit_predict(Xz)

plt.figure(figsize=(11, 8)) # Trochu sme rozšírili obrázok kvôli veľkej legende

unique_labels = np.sort(np.unique(labels))

moje_farby = [
    '#e6194B', '#f58231', '#ffe119', '#bfef45', '#3cb44b',  # Modrá, oranžová, zelená, červená, fialová
    '#42d4f4', '#4363d8', '#911eb4', '#f032e6', '#000000',  # Hnedá, ružová, olivová, tyrkysová, sýta červená
    '#469990', '#4daf4a', '#984ea3', '#000075', '#ffff33'   # Ďalšie odtiene pre maximálny kontrast
]

# 2. Vytvoríme mapovanie: pre každý REÁLNY zhluk (okrem -1) priradíme jednu farbu z nášho zoznamu
real_clusters = [l for l in unique_labels if l != -1]

# Slovníková komprehenzia, ktorá spáruje ID zhluku s tvojou farbou
# (ak by bolo zhlukov náhodou viac ako 15, operátor % zabezpečí, že farby pôjdu odznova)
color_mapping = {cluster_id: moje_farby[i % len(moje_farby)] for i, cluster_id in enumerate(real_clusters)}

# 3. Vykresľovanie v cykle
for cluster_id in unique_labels:
    is_member = (labels == cluster_id)
    
    if cluster_id == -1:
        cluster_name = "Šum (-1)"
        cluster_color = '#A0A0A0'  # Šum necháme neutrálny sivý
        alpha_val = 0.25
        marker_size = 5
    else:
        cluster_name = f"Zhluk {cluster_id}"
        cluster_color = color_mapping[cluster_id]  # Použije tvoju vlastnú farbu
        alpha_val = 0.8
        marker_size = 12
        
    plt.scatter(
        X_tsne[is_member, 0], 
        X_tsne[is_member, 1], 
        color=cluster_color, 
        label=cluster_name, 
        s=marker_size, 
        alpha=alpha_val,
        edgecolors='none'
    )

plt.title('t-SNE projekcia pre DBSCAN zhlukovanie pre eps = 1.8, minPts = 25', fontsize=14)
plt.xlabel('t-SNE 1', fontsize=12)
plt.ylabel('t-SNE 2', fontsize=12)

plt.legend(title="Zhluky a Šum", loc="upper left", bbox_to_anchor=(1.02, 1), markerscale=2.0, scatterpoints=1)
plt.grid(True, linestyle='--', alpha=0.3)
plt.tight_layout()
plt.show()

unique_elements, counts_elements = np.unique(labels, return_counts=True)

print("Početnosti v jednotlivých zhlukoch:")
print("-" * 35)
for cluster_id, count in zip(unique_elements, counts_elements):
    if cluster_id == -1:
        print(f"Šum (-1):   {count} pesničiek")
    else:
        print(f"Zhluk {cluster_id}:  {count} pesničiek")
#==============================================================================================
#Nový model: Predikovanie žánru na základe ostatných parametrov
#==============================================================================================
#naspäť vrátime genre do datasetu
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
ds_clean = ds_cut.loc[mask].copy()

print(ds_clean.shape)
print(ds_clean.columns)

working_df = ds_clean.drop(columns=['artists', 'track_name'])
print(working_df.shape)
print(working_df.columns)

print(working_df['track_genre'].unique())
print(working_df['track_genre'].value_counts().head(20))
print(working_df['track_genre'].value_counts().min)

PATTERNS = [
    ("rock",       r"\b(metal|rock|punk|grunge|emo|hardcore|alt[- ]?rock|indie|grindcore|metalcore|goth|rockabilly|alternative)\b"),
    ("hiphop",     r"\b(hip[- ]?hop|rap)\b"),
    ("electronic", r"\b(edm|house|techno|trance|dubstep|dnb|drum|bass|electro|dub|electronic|idm|garage|club|industrial|ambient|chill|breakbeat|disco|j-dance|hard[- ]?style|dub|dance|groove|trap|r[- ]?n[- ]?b|trip[- ]?hop)\b"),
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


print(working_df["genre_group"].value_counts())

# Zakódovanie žánrov na čísla
le = LabelEncoder()
y_genre = le.fit_transform(working_df["genre_group"])
X_genre = working_df.drop(columns=["track_genre", "genre_group", "popularity"])

X_train_g, X_test_g, y_train_g, y_test_g = train_test_split(
    X_genre, y_genre, test_size=0.2, random_state=42, stratify=y_genre
)

rfc = RandomForestClassifier(
    n_estimators=100,
    max_depth = 60,
    min_samples_leaf = 1,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
rfc.fit(X_train_g, y_train_g)

y_pred_g = rfc.predict(X_test_g)

celkove_f1 = f1_score(y_test_g, y_pred_g, average='macro')
print(f"Celkové F1-score: {celkove_f1:.4f}")
celkove_accuracy = accuracy_score(y_test_g, y_pred_g)
print(f"Celkové accuracy_score: {celkove_accuracy:.4f}")
celkove_precision = precision_score(y_test_g, y_pred_g, average='weighted')
print(f"Celkové precision_score: {celkove_precision:.4f}")
celkove_recall = recall_score(y_test_g, y_pred_g, average='weighted')
print(f"Celkové recall_score: {celkove_recall:.4f}")

print(classification_report(y_test_g, y_pred_g, target_names=le.classes_))

# 2. Vykreslenie matice zámien
plt.figure(figsize=(12, 10))
cm = confusion_matrix(y_test_g, y_pred_g, normalize = 'true')
sns.heatmap(cm, annot=True, fmt='.2%', xticklabels=le.classes_, yticklabels=le.classes_, cmap='Blues')
plt.xlabel('Predikovaný žáner')
plt.ylabel('Skutočný žáner')
plt.title('Confusion Matrix')
plt.show()

#vizualizácia random forest modelu
#decision boundaries
from matplotlib.colors import ListedColormap

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_g)


pca = PCA(n_components=2, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)


#obmedzíme max_depth, aby boli územia ešte čistejšie a reprezentovali globálny trend
rfc_pca = RandomForestClassifier(
    n_estimators=100, 
    max_depth=10, 
    class_weight="balanced", 
    random_state=42, 
    n_jobs=-1
)
rfc_pca.fit(X_train_pca, y_train_g)


x_min, x_max = X_train_pca[:, 0].min() - 1, X_train_pca[:, 0].max() + 1
y_min, y_max = X_train_pca[:, 1].min() - 1, X_train_pca[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1), np.arange(y_min, y_max, 0.1))


Z = rfc_pca.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

#vykreslenie
plt.figure(figsize=(13, 9))
plt.contourf(xx, yy, Z, alpha=0.3, cmap='tab20')

VZORKA = 1000
scatter = plt.scatter(
    X_train_pca[:VZORKA, 0], 
    X_train_pca[:VZORKA, 1], 
    c=y_train_g[:VZORKA], 
    cmap='tab20', 
    edgecolors='black', 
    linewidths=0.5,
    s=25, 
    alpha=0.8
)


plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variability)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variability)')
plt.title('Rozhodovacie územia Random Forestu v priestore PCA', fontsize=14, fontweight='bold')


cbar = plt.colorbar(scatter, ticks=range(len(le.classes_)))
cbar.set_label('Žánrové skupiny', fontweight='bold')
cbar.set_ticklabels(le.classes_)

plt.tight_layout()
plt.show()


#Ešte spravím logistickú regresiu a porovnám to s Random forestom, len aby som mal nejaký
#model na porovnanie
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_g)
X_test_scaled = scaler.transform(X_test_g)

log_reg = LogisticRegression(
    max_iter=1000, 
    random_state=42,
    class_weight='balanced')

log_reg.fit(X_train_scaled, y_train_g)

y_pred_log = log_reg.predict(X_test_scaled)

celkove_f1 = f1_score(y_test_g, y_pred_log, average='macro')
print(f"Celkové F1-score: {celkove_f1:.4f}")
celkove_accuracy = accuracy_score(y_test_g, y_pred_log)
print(f"Celkové accuracy_score: {celkove_accuracy:.4f}")
celkove_precision = precision_score(y_test_g, y_pred_log, average='weighted')
print(f"Celkové precision_score: {celkove_precision:.4f}")
celkove_recall = recall_score(y_test_g, y_pred_log, average='weighted')
print(f"Celkové recall_score: {celkove_recall:.4f}")



print(classification_report(y_test_g, y_pred_log, target_names=le.classes_))