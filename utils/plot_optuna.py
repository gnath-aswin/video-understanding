import optuna
from optuna.visualization import plot_optimization_history
from optuna.visualization import plot_param_importances
from optuna.visualization import plot_parallel_coordinate
from optuna.visualization import plot_slice

storage = "sqlite:////media/beegfs/home/y222/y222585/video-understanding/optuna_study.db"

summaries = optuna.study.get_all_study_summaries(storage=storage)
print("Studies found:", len(summaries))
for s in summaries:
    print(f"- name={s.study_name!r}  trials={s.n_trials}  direction={s.direction}  best={s.best_trial.value if s.best_trial else None}")

study = optuna.load_study(
    study_name="ikea_resnet18_gru",
    storage=storage
)

plot_optimization_history(study).show()
plot_param_importances(study).show()
plot_parallel_coordinate(study).show()
plot_slice(study).show()