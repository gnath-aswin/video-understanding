import os
import mlflow

class MLflowLogger:
    def __init__(self, experiment_name: str, params: dict):
        mlflow.set_experiment(experiment_name)
        self.run = mlflow.start_run()
        mlflow.log_params(params)

    def log_metrics(self, metrics: dict, step: int):
        for k, v in metrics.items():
            mlflow.log_metric(k, v, step=step)

    def log_artifact(self, path: str):
        if os.path.exists(path):
            mlflow.log_artifact(path)

    def set_tag(self, key: str, value: str):
        mlflow.set_tag(key, value)

    def close(self):
        mlflow.end_run()