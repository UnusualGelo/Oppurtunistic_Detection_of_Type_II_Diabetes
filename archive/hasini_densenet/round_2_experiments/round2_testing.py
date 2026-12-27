"""Reproducible Round 2 experiments using saved DenseNet embeddings.
Same 190 held-out test images as Round 1; training-only model selection.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
z = np.load(ROOT / 'outputs' / 'densenet_embeddings.npz')
names = z['image_names']
image_folder = ROOT / 'frontal xrays'
print("Folder path:", image_folder)
print("Folder exists:", image_folder.exists())

image_files = {file.name for file in image_folder.rglob('*.png')}

print("PNG files in folder:", len(image_files))
print("Images in embeddings:", len(names))
print("Folder images without embeddings:", len(image_files - set(names)))

print("Images in embeddings:", len(names))

print("Unique image names:", len(set(names)))

print("Duplicate image names:", len(names) - len(set(names)))
emb = z['embeddings']
clinical = pd.read_csv(ROOT / 'data' / 'Clinical_Data_Included_Missing_SDI.csv')
print("Clinical CSV rows:", len(clinical))

print("Unique clinical image names:", clinical['image_name'].nunique())

missing_images = set(clinical['image_name'].dropna()) - set(names)

print("Clinical images without embeddings:", len(missing_images))
print("Missing image names:", sorted(missing_images))
image_folder = ROOT / 'frontal xrays' / 'frontal xrays'
print("Subfolders:")
for folder in image_folder.iterdir():
    if folder.is_dir():
        print(folder.name)

image_files = {file.name for file in image_folder.glob('*.png')}

print("PNG files in folder:", len(image_files))
print("Images in embeddings:", len(names))
print("Folder images without embeddings:", len(image_files - set(names)))
print("Clinical images missing from folder:", len(missing_images - image_files))
clinical = clinical.dropna(subset=['image_name']).drop_duplicates('image_name').set_index('image_name').reindex(names)
assert clinical.T2D.notna().all()
y = clinical.T2D.astype(int).to_numpy()
test_old = pd.read_csv(ROOT / 'outputs' / 'test_predictions.csv')
test_mask = np.isin(names, test_old.image_name)
assert test_mask.sum() == len(test_old) == 190
assert set(names[test_mask]) == set(test_old.image_name)
assert dict(zip(names,y)).keys() >= set(test_old.image_name)
assert all(dict(zip(names,y))[n] == label for n,label in zip(test_old.image_name,test_old.actual_T2D))
train_idx = np.where(~test_mask)[0]
test_idx = np.where(test_mask)[0]
groups = np.array([n.split('_')[0] for n in names])

train_patients = set(groups[train_idx])
test_patients = set(groups[test_idx])

overlap = train_patients.intersection(test_patients)

print("Training patients:", len(train_patients))
print("Testing patients:", len(test_patients))
print("Patients in both:", len(overlap))

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

# Keep model-selection choices inside training data. Never tune on the held-out test set.
def run_experiment(title, extras, c_values):
    X = np.column_stack([emb] + [clinical[c].to_numpy(dtype=float) for c in extras]) if extras else emb
    model = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(class_weight='balanced', solver='liblinear', max_iter=1500, random_state=42))
    ])
    grid = GridSearchCV(model, {'clf__C':c_values}, scoring='roc_auc', cv=cv, n_jobs=1)
    grid.fit(X[train_idx], y[train_idx], groups=groups[train_idx])
    # Cross-validated training-only probabilities for choosing F1 threshold.
    oof = cross_val_predict(grid.best_estimator_, X[train_idx], y[train_idx], groups=groups[train_idx], cv=cv, method='predict_proba', n_jobs=1)[:,1]
    thresholds = np.linspace(.1,.9,161)
    threshold = float(max(thresholds, key=lambda t: (f1_score(y[train_idx], oof>=t, zero_division=0), -abs(t-.5))))
    probs = grid.best_estimator_.predict_proba(X[test_idx])[:,1]
    pred = (probs>=threshold).astype(int)
    tn,fp,fn,tp = confusion_matrix(y[test_idx],pred,labels=[0,1]).ravel()
    row = {'experiment':title,'inputs':'X-ray features' + ((' + ' + ' + '.join(extras)) if extras else ''),
           'cv_auc':grid.best_score_,'best_C':grid.best_params_['clf__C'],'threshold':threshold,
           'accuracy':accuracy_score(y[test_idx],pred),'precision':precision_score(y[test_idx],pred,zero_division=0),
           'recall':recall_score(y[test_idx],pred,zero_division=0),'f1':f1_score(y[test_idx],pred,zero_division=0),
           'roc_auc':roc_auc_score(y[test_idx],probs),'tn':tn,'fp':fp,'fn':fn,'tp':tp}
    predictions = pd.DataFrame({'image_name':names[test_idx],'actual_T2D':y[test_idx], 'predicted_T2D':pred,'probability_T2D':probs,'experiment':title})
    print(title,row,flush=True)
    return row,predictions

if __name__ == '__main__':
    results=[]; preds=[]
    for title,extras,cs in [
        ('E2: X-ray + SDI',['SDI'],[.01,.1,1,10]),
        ('E3: X-ray + age + SDI',['age','SDI'],[.01,.1,1,10]),
        ('E4: tuned X-ray-only logistic regression',[],[.001,.01,.1,1,10,100]),
    ]:
        row,pred = run_experiment(title,extras,cs)
        results.append(row);preds.append(pred)
    pd.DataFrame(results).to_csv(ROOT/'round2_experiment_metrics.csv',index=False)
    pd.concat(preds,ignore_index=True).to_csv(ROOT/'round2_experiment_predictions.csv',index=False)
    print('SAVED',flush=True)
