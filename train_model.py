import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from xgboost import XGBClassifier

columns = [
    'duration','protocol_type','service','flag','src_bytes','dst_bytes','land','wrong_fragment',
    'urgent','hot','num_failed_logins','logged_in','num_compromised','root_shell','su_attempted',
    'num_root','num_file_creations','num_shells','num_access_files','num_outbound_cmds',
    'is_host_login','is_guest_login','count','srv_count','serror_rate','srv_serror_rate',
    'rerror_rate','srv_rerror_rate','same_srv_rate','diff_srv_rate','srv_diff_host_rate',
    'dst_host_count','dst_host_srv_count','dst_host_same_srv_rate','dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate','dst_host_srv_diff_host_rate','dst_host_serror_rate',
    'dst_host_srv_serror_rate','dst_host_rerror_rate','dst_host_srv_rerror_rate',
    'label','difficulty'
]

print("Reading datasets...")
train_data = pd.read_csv("KDDTrain+.txt", names=columns)
test_data = pd.read_csv("KDDTest+.txt", names=columns)

train_data.drop("difficulty", axis=1, inplace=True)
test_data.drop("difficulty", axis=1, inplace=True)

data = pd.concat([train_data, test_data])

print("Dataset Shape:", data.shape)

attack_mapping = {
    'normal':'Normal',
    'back':'DoS','land':'DoS','neptune':'DoS','pod':'DoS','smurf':'DoS','teardrop':'DoS',
    'ipsweep':'Probe','nmap':'Probe','portsweep':'Probe','satan':'Probe',
    'ftp_write':'R2L','guess_passwd':'R2L','imap':'R2L','multihop':'R2L',
    'phf':'R2L','spy':'R2L','warezclient':'R2L','warezmaster':'R2L',
    'buffer_overflow':'U2R','loadmodule':'U2R','perl':'U2R','rootkit':'U2R'
}

data['label'] = data['label'].map(attack_mapping)

print("Generating target & feature distributions...")
plt.figure(figsize=(10,5))
data['label'].value_counts().head(10).plot(kind='bar')
plt.title("Attack Type Distribution")
plt.savefig("attack_type_distribution.png", bbox_inches='tight')
plt.close()

plt.figure(figsize=(6,4))
sns.countplot(x=data['protocol_type'])
plt.title("Protocol Distribution")
plt.savefig("protocol_distribution.png", bbox_inches='tight')
plt.close()

plt.figure(figsize=(12,6))
data['service'].value_counts().head(10).plot(kind='bar')
plt.title("Top Network Services")
plt.savefig("top_services_distribution.png", bbox_inches='tight')
plt.close()

categorical_cols = ['protocol_type','service','flag']
encoders = {}

print("Encoding categorical columns...")
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    encoders[col] = le

label_encoder = LabelEncoder()
data['label'] = label_encoder.fit_transform(data['label'])

print("Generating correlation heatmap...")
plt.figure(figsize=(14,10))
sns.heatmap(data.corr(), cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.savefig("feature_correlation_heatmap.png", bbox_inches='tight')
plt.close()

X = data.drop("label", axis=1)
y = data["label"]
feature_names = X.columns.tolist()

print("Scaling data...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("Training model...")
model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    objective='multi:softmax',
    num_class=5
)

model.fit(X_train, y_train)

print("Evaluating model...")
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))

print("Generating evaluation visualizations...")
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7,5))
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix.png", bbox_inches='tight')
plt.close()

importances = model.feature_importances_
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x='Importance', y='Feature', data=importance_df.head(15))
plt.title("Top Important Features")
plt.savefig("top_important_features.png", bbox_inches='tight')
plt.close()

print("Saving artifacts...")
model.save_model("ids_model.xgb")
joblib.dump(encoders, "categorical_encoders.joblib")
joblib.dump(label_encoder, "target_encoder.joblib")
joblib.dump(scaler, "scaler.joblib")
joblib.dump(feature_names, "feature_names.joblib")

print("Training complete! Artifacts saved.")

print("Testing SHAP Explainer...")
explainer = shap.TreeExplainer(model)
shap_explanation = explainer(X_test)

sample_idx = 1000

pred_idx = int(model.predict(X_test[sample_idx:sample_idx+1])[0])

pred_label = label_encoder.inverse_transform([pred_idx])[0]

exp = shap_explanation[sample_idx]

shap_vals = exp.values[:, pred_idx]

import numpy as np
top_indices = np.argsort(np.abs(shap_vals))[-4:][::-1]

feature_names_list = X.columns.tolist()

print("Network Traffic Analysis Result:\n")

if pred_label == 'Normal':
    print("Attack detected: No")
else:
    print("Attack detected: Yes\n")
    print("Explanation:")
    print(f"The Detected Attack was {pred_label}.")

    feature_explanations = []
    for i in top_indices:
        val = shap_vals[i]
        feat_name = feature_names_list[i]
        direction = "High" if val > 0 else "Low/Abnormal"
        feature_explanations.append(f"-{direction} {feat_name} (impact: {val:.3f})")
    print("It is because of...\n" + "\n".join(feature_explanations) + ".")

