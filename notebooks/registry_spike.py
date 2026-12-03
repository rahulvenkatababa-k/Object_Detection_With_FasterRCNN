import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

TRAINING_RUN_ID = "5a001f7b59834d55852dbbb8b98e0c57"  # beautiful-worm-830
NAME = "gun-detector-spike"  # throwaway name: delete it afterwards
SOURCE = f"runs:/{TRAINING_RUN_ID}/model"

client = MlflowClient()
print("Tracking URI:", mlflow.get_tracking_uri())  # must be http://127.0.0.1:5000

# 0. What exactly did training log under model/ ?
for artifact in client.list_artifacts(TRAINING_RUN_ID, "model"):
    print("artifact:", artifact.path, artifact.file_size, "bytes")

# 1. The registered model = the named slot (fails harmlessly if it already exists)
try:
    client.create_registered_model(NAME)
    print("created registered model", NAME)
except MlflowException as e:
    print("create_registered_model:", e.error_code)

# 2. Low-level: "version N's files are at SOURCE"
try:
    mv = client.create_model_version(name=NAME, source=SOURCE, run_id=TRAINING_RUN_ID)
    print("create_model_version ->", "version", mv.version, "| source", mv.source, "| status", mv.status)
except Exception as e:
    print("create_model_version FAILED:", type(e).__name__, e)

# 3. High-level helper: same idea, but may check that SOURCE is an MLflow Model
try:
    mv2 = mlflow.register_model(SOURCE, NAME)
    print("register_model ->", "version", mv2.version, "| source", mv2.source, "| status", mv2.status)
except Exception as e:
    print("register_model FAILED:", type(e).__name__, e)
