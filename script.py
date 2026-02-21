import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import prince



# Chargement
url = "https://vincentarelbundock.github.io/Rdatasets/csv/ggplot2/mpg.csv"
df = pd.read_csv(url, index_col=0)


# Simplification de la transmission (auto vs manual)
df['trans_simple'] = df['trans'].apply(lambda x: 'auto' if 'auto' in x else 'manual')


# Variable 1 : Cylindrée (Engine Size)
df['engine_group'] = pd.cut(df['displ'], bins=[0, 2.5, 4.5, 10], labels=['Small Engine', 'Medium Engine', 'Large Engine'])

# Variable 2 : Efficacité (Highway MPG)
df['efficiency_group'] = pd.qcut(df['hwy'], q=3, labels=['Low Efficiency', 'Medium Efficiency', 'High Efficiency'])

# Création du dataframe final pour l'ACM (uniquement qualitatif)
X = df[['class', 'drv', 'fl', 'trans_simple', 'engine_group', 'efficiency_group']]
X.columns = ['class', 'drv', 'fuel_type', 'trans', 'engine', 'efficiency']

print(f"Dataset prêt : {X.shape[0]} individus, {X.shape[1]} variables.")

# 2. DISTRIBUTIONS (Comme page 4-6 du rapport modèle)


def plot_distribution(data, column, title):
    plt.figure(figsize=(8, 5))
    order = data[column].value_counts().index
    sns.countplot(x=data[column], order=order, palette="viridis")
    plt.title(f"Distribution des modalités de {column}")
    plt.ylabel("Nombre d'individus")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

for col in X.columns:
    plot_distribution(X, col, col)

# 3. CALCUL ACM ET CORRECTION DE BENZÉCRI 


mca = prince.MCA(n_components=5, n_iter=3, random_state=42)
mca = mca.fit(X)

# Récupération des valeurs propres brutes
eigenvalues = mca.eigenvalues_
p = X.shape[1] # nombre de variables
J = len(mca.column_coordinates(X)) # nombre total de modalités
threshold = 1/p

# Calcul de la correction de Benzécri
benzecri_ev = []
for ev in eigenvalues:
    if ev >= threshold:
        corrected = ((p / (p - 1)) * (ev - threshold)) ** 2
        benzecri_ev.append(corrected)
    else:
        benzecri_ev.append(0)

total_benzecri = sum(benzecri_ev)
benzecri_percent = [(x / total_benzecri)*100 for x in benzecri_ev]

# Affichage style "Terminal" (Screenshot Page 7)
print("\n====== Valeurs propres après correction de Benzécri ======")
print(f"|      Variance  % of var  Cumulative %")
cumul = 0
for i, (ev, per) in enumerate(zip(benzecri_ev, benzecri_percent)):
    cumul += per
    print(f"Dim.{i+1}   {ev:.3f}    {per:.3f}     {cumul:.3f}")

# Graphique : Comparaison Eigenvalues (Raw vs Benzécri)
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
# Raw
ax[0].bar(range(1, len(eigenvalues)+1), eigenvalues, color='tab:blue')
ax[0].axhline(y=threshold, color='r', linestyle='--', label='Seuil 1/p')
ax[0].set_title("Valeurs propres avant correction")
ax[0].legend()
# Benzécri
ax[1].bar(range(1, len(benzecri_ev)+1), benzecri_ev, color='tab:blue')
ax[1].set_title("Valeurs propres corrigées (Benzécri)")
plt.show()


# 4. ANALYSE DES VARIABLES : CONTRIBUTIONS 


# Récupération des coordonnées et calcul manuel des contributions pour être précis
coords = mca.column_coordinates(X)
# Calcul des masses (fréquences relatives)
masses = pd.get_dummies(X).mean()
# Contribution = masse * coord^2 / eigenvalue
contribs = pd.DataFrame(index=coords.index)
for i in range(2): # Pour Dim 1 et Dim 2
    contribs[f'Dim {i+1}'] = (masses.values * coords[i]**2) / eigenvalues[i]
    contribs[f'Dim {i+1}'] = contribs[f'Dim {i+1}'] / contribs[f'Dim {i+1}'].sum() * 100

def plot_contributions(contrib_df, dim, color_bar):
    data = contrib_df.sort_values(by=f'Dim {dim}', ascending=False)
    mean_contrib = 100 / len(contrib_df)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(x=data[f'Dim {dim}'], y=data.index, color=color_bar)
    plt.axvline(x=mean_contrib, color='red', linestyle='--', label='Contribution moyenne')
    plt.title(f"Contribution des modalités à la dimension {dim}")
    plt.xlabel("Contribution (%)")
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_contributions(contribs, 1, 'rebeccapurple')
plot_contributions(contribs, 2, 'green')

# 5. PLAN FACTORIEL VARIABLES + COS2 


# Calcul du Cos2 = coord^2 / dist_origine^2
# Dist origine pour une modalité j = 1/freq_j - 1
dist_sq = (1/masses) - 1
cos2 = pd.DataFrame(index=coords.index)
for i in range(2):
    cos2[f'Dim {i+1}'] = coords[i]**2 / dist_sq

# Graphique à bulles
plt.figure(figsize=(12, 10))
# On multiplie cos2 par 1000 pour la taille des points
plt.scatter(coords[0], coords[1], s=cos2['Dim 1']*1000, c=cos2['Dim 1'], cmap='viridis', alpha=0.7)

for i, txt in enumerate(coords.index):
    plt.annotate(txt, (coords.iloc[i, 0], coords.iloc[i, 1]), fontsize=9)

plt.axhline(0, color='grey', linestyle='--')
plt.axvline(0, color='grey', linestyle='--')
plt.xlabel(f"Dim 1 ({benzecri_percent[0]:.2f}%)")
plt.ylabel(f"Dim 2 ({benzecri_percent[1]:.2f}%)")
plt.title("Qualité de représentation (cos²) des modalités (Taille = Cos2 Dim 1)")
plt.colorbar(label='Cos2 Dim 1')
plt.show()

# 6. ANALYSE DES INDIVIDUS (Comme pages 11-12)


ind_coords = mca.row_coordinates(X)

n = len(X)
ind_contribs = pd.DataFrame(index=X.index)
for i in range(2):
    ind_contribs[f'Dim {i+1}'] = ((1/n) * ind_coords[i]**2) / eigenvalues[i] * 100


plt.figure(figsize=(10, 8))
sc = plt.scatter(ind_coords[0], ind_coords[1], 
                 c=ind_contribs['Dim 1'], cmap='coolwarm', s=40, alpha=0.8)
plt.axhline(0, color='k', linestyle='--')
plt.axvline(0, color='k', linestyle='--')
plt.xlabel(f"Dim 1 ({benzecri_percent[0]:.2f}%)")
plt.ylabel(f"Dim 2 ({benzecri_percent[1]:.2f}%)")
plt.title("Contribution des individus aux axes factoriels")
plt.colorbar(sc, label='Contribution Dim 1')
plt.show()