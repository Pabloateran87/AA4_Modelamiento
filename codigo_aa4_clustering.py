import pandas as pd
import numpy as np
from openpyxl import load_workbook
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.neighbors import NearestNeighbors
from scipy.cluster.hierarchy import linkage, dendrogram
import matplotlib.pyplot as plt
from pathlib import Path

base = Path('/mnt/data')
figdir = base/'figuras_aa4'
figdir.mkdir(exist_ok=True)

# Lectura del archivo convertido a CSV desde el Excel original
# Nota: en un entorno local se puede reemplazar por pd.read_excel('Online Retail.xlsx').
df = pd.read_csv(base/'csvconv'/'Online Retail.csv', parse_dates=['InvoiceDate'])

# Exploracion inicial
initial_shape = df.shape
missing = df.isna().sum()

# Limpieza
clean = df.copy()
clean = clean.dropna(subset=['CustomerID'])
clean = clean[(clean['Quantity'] > 0) & (clean['UnitPrice'] > 0)]
clean['TotalAmount'] = clean['Quantity'] * clean['UnitPrice']
clean['InvoiceDate'] = pd.to_datetime(clean['InvoiceDate'])
analysis_date = clean['InvoiceDate'].max() + pd.Timedelta(days=1)

# Agregacion por cliente: RFM + variables de comportamiento
customer = clean.groupby('CustomerID').agg(
    Recency=('InvoiceDate', lambda x: (analysis_date - x.max()).days),
    Frequency=('InvoiceNo', 'nunique'),
    Monetary=('TotalAmount', 'sum'),
    AvgTicket=('TotalAmount', 'mean'),
    TotalQuantity=('Quantity', 'sum'),
    ProductDiversity=('StockCode', 'nunique'),
    CountryCount=('Country', 'nunique')
).reset_index()
customer['CustomerID'] = customer['CustomerID'].astype(int)

# Tratamiento de atipicos mediante winsorizacion para no eliminar clientes validos extremos
features = ['Recency','Frequency','Monetary','AvgTicket','TotalQuantity','ProductDiversity','CountryCount']
X = customer[features].copy()
for col in features:
    low, high = X[col].quantile([0.01, 0.99])
    X[col] = X[col].clip(lower=low, upper=high)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA
pca_full = PCA(random_state=42)
pca_full.fit(X_scaled)
cum_var = np.cumsum(pca_full.explained_variance_ratio_)
n_components = int(np.argmax(cum_var >= 0.90) + 1)
pca = PCA(n_components=n_components, random_state=42)
X_pca = pca.fit_transform(X_scaled)
pca2 = PCA(n_components=2, random_state=42)
X_pca2 = pca2.fit_transform(X_scaled)

# Graficos PCA varianza
plt.figure(figsize=(8,5))
plt.plot(range(1, len(cum_var)+1), cum_var, marker='o')
plt.axhline(0.90, linestyle='--')
plt.xlabel('Numero de componentes principales')
plt.ylabel('Varianza explicada acumulada')
plt.title('Seleccion de componentes mediante PCA')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(figdir/'pca_varianza.png', dpi=200)
plt.close()

# KMeans: codo y silueta
ks = range(2, 11)
inertias, silhouettes = [], []
for k in ks:
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = km.fit_predict(X_pca)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_pca, labels, sample_size=min(1200, len(labels)), random_state=42))

best_k = list(ks)[int(np.argmax(silhouettes))]
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=50)
kmeans_labels = kmeans.fit_predict(X_pca)

plt.figure(figsize=(8,5))
plt.plot(list(ks), inertias, marker='o')
plt.xlabel('Numero de clusters K')
plt.ylabel('Inercia')
plt.title('Metodo del codo para K-means')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(figdir/'kmeans_codo.png', dpi=200)
plt.close()

plt.figure(figsize=(8,5))
plt.plot(list(ks), silhouettes, marker='o')
plt.xlabel('Numero de clusters K')
plt.ylabel('Indice de silueta')
plt.title('Indice de silueta para K-means')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(figdir/'kmeans_silueta.png', dpi=200)
plt.close()

plt.figure(figsize=(8,6))
plt.scatter(X_pca2[:,0], X_pca2[:,1], c=kmeans_labels, s=14, alpha=0.75)
plt.xlabel('Componente principal 1')
plt.ylabel('Componente principal 2')
plt.title(f'Segmentacion K-means en PCA 2D (K={best_k})')
plt.tight_layout()
plt.savefig(figdir/'kmeans_pca2d.png', dpi=200)
plt.close()

# DBSCAN: eps basado en k-distancia; probar percentiles
min_samples = max(5, 2*n_components)
nn = NearestNeighbors(n_neighbors=min_samples)
nn.fit(X_pca)
distances, _ = nn.kneighbors(X_pca)
kdist = np.sort(distances[:, -1])
plt.figure(figsize=(8,5))
plt.plot(kdist)
plt.xlabel('Observaciones ordenadas')
plt.ylabel(f'Distancia al vecino {min_samples}')
plt.title('Grafico k-distancia para seleccionar eps en DBSCAN')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(figdir/'dbscan_kdistancia.png', dpi=200)
plt.close()

candidates = np.percentile(kdist, [70,75,80,85,90,92,95])
best_db = None
for eps in candidates:
    db = DBSCAN(eps=float(eps), min_samples=min_samples)
    lab = db.fit_predict(X_pca)
    non_noise = lab != -1
    ncl = len(set(lab[non_noise]))
    noise_pct = (lab == -1).mean()*100
    if ncl >= 2 and non_noise.sum() > 10:
        sil = silhouette_score(X_pca[non_noise], lab[non_noise], sample_size=min(1200, non_noise.sum()), random_state=42)
        score = (sil, -abs(noise_pct-10), ncl)
        if best_db is None or score > best_db[0]:
            best_db = (score, eps, lab, sil, ncl, noise_pct)
if best_db is None:
    eps = float(np.percentile(kdist, 90))
    db = DBSCAN(eps=eps, min_samples=min_samples)
    db_labels = db.fit_predict(X_pca)
    db_sil = np.nan
    db_ncl = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    db_noise = (db_labels == -1).mean()*100
else:
    _, eps, db_labels, db_sil, db_ncl, db_noise = best_db

plt.figure(figsize=(8,6))
plt.scatter(X_pca2[:,0], X_pca2[:,1], c=db_labels, s=14, alpha=0.75)
plt.xlabel('Componente principal 1')
plt.ylabel('Componente principal 2')
plt.title(f'DBSCAN en PCA 2D (eps={eps:.3f}, min_samples={min_samples})')
plt.tight_layout()
plt.savefig(figdir/'dbscan_pca2d.png', dpi=200)
plt.close()

# Jerarquico como tercer contraste sobre muestra si es pesado para dendrograma; clustering completo sobre PCA
hier = AgglomerativeClustering(n_clusters=best_k, linkage='ward')
hier_labels = hier.fit_predict(X_pca)
# dendrograma con muestra de 250
sample_n = min(250, X_pca.shape[0])
rng = np.random.default_rng(42)
idx = rng.choice(X_pca.shape[0], sample_n, replace=False)
Z = linkage(X_pca[idx], method='ward')
plt.figure(figsize=(10,5))
dendrogram(Z, no_labels=True, color_threshold=None)
plt.title('Dendrograma del clustering jerarquico (muestra)')
plt.xlabel('Clientes de muestra')
plt.ylabel('Distancia')
plt.tight_layout()
plt.savefig(figdir/'jerarquico_dendrograma.png', dpi=200)
plt.close()

# metricas
models = []
def add_metrics(name, labels, ignore_noise=False):
    mask = np.ones(len(labels), dtype=bool)
    labs = labels
    if ignore_noise:
        mask = labels != -1
        labs = labels[mask]
    ncl = len(set(labs)) - (1 if -1 in set(labs) else 0)
    noise = float((labels==-1).mean()*100) if -1 in set(labels) else 0.0
    if ncl >= 2 and mask.sum()>10:
        sil = silhouette_score(X_pca[mask], labs, sample_size=min(1200, mask.sum()), random_state=42)
        dbi = davies_bouldin_score(X_pca[mask], labs)
        ch = calinski_harabasz_score(X_pca[mask], labs)
    else:
        sil, dbi, ch = np.nan, np.nan, np.nan
    models.append({'Modelo':name,'Clusters':ncl,'Ruido_%':noise,'Silueta':sil,'Davies_Bouldin':dbi,'Calinski_Harabasz':ch})

add_metrics(f'K-means (K={best_k})', kmeans_labels)
add_metrics(f'DBSCAN (eps={eps:.3f})', db_labels, ignore_noise=True)
add_metrics(f'Jerarquico Ward (K={best_k})', hier_labels)
metrics = pd.DataFrame(models)

# perfiles por KMeans
customer_result = customer.copy()
customer_result['Cluster_KMeans'] = kmeans_labels
profile = customer_result.groupby('Cluster_KMeans')[features].agg(['count','mean','median']).round(2)
# simplify mean table
profile_mean = customer_result.groupby('Cluster_KMeans')[features].mean().round(2)
profile_mean['Clientes'] = customer_result.groupby('Cluster_KMeans').size()
profile_mean = profile_mean[['Clientes']+features]

# resumen dataset
summary = {
    'initial_rows': initial_shape[0],
    'initial_cols': initial_shape[1],
    'clean_rows': clean.shape[0],
    'customers': customer.shape[0],
    'removed_rows': initial_shape[0]-clean.shape[0],
    'start_date': clean['InvoiceDate'].min().date(),
    'end_date': clean['InvoiceDate'].max().date(),
    'n_components': n_components,
    'pca_var_2': float(pca2.explained_variance_ratio_.sum()),
    'pca_var_n': float(cum_var[n_components-1]),
    'best_k': best_k,
    'min_samples': min_samples,
    'eps': float(eps)
}

# guardar tablas
metrics.to_csv(base/'metricas_modelos.csv', index=False)
profile_mean.to_csv(base/'perfil_clusters.csv')
customer_result.to_csv(base/'clientes_segmentados.csv', index=False)
with open(base/'resumen_resultados.txt','w',encoding='utf-8') as f:
    for k,v in summary.items(): f.write(f'{k}: {v}\n')
    f.write('\nmetricas\n'); f.write(metrics.to_string(index=False))
    f.write('\n\nperfil\n'); f.write(profile_mean.to_string())
print(summary)
print(metrics)
print(profile_mean)
