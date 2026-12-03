import mlflow

mlflow.set_experiment("Testing_mlflow")

params = {"learning_rate": 0.01, "epochs": 5}

with mlflow.start_run(run_name="manual_logging"):
    # Piece 2: log all params in one call
    mlflow.log_params(params)

    # Piece 3: log a metric once per epoch
    loss = 1.0
    for epoch in range(1, params["epochs"] + 1):
        loss = loss * 0.7  # pretend training made the loss smaller
        mlflow.log_metric("loss", loss)
        print(epoch)

    # Piece 4: create a file, then log it
    with open("notes.txt", "w") as f:
        f.write(f"final loss: {loss}\n")
    mlflow.log_artifact("notes.txt")
