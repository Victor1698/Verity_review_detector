import pandas as pd

from src.reporting import reports


def test_saved_predictions_rebuild_metrics_and_ablation_plot(tmp_path):
    data = pd.DataFrame({"y":[0,0,1,1]})
    for model in ("M0","M1","M2","M3","M4"):
        data[model] = [.05,.4,.6,.9]
    data.to_csv(tmp_path/"test_predictions.csv",index=False)
    pd.DataFrame({"removed_group":["None","Readability"],"auc_change":[0,-.02]}).to_csv(
        tmp_path/"ablation_results.csv",index=False)
    reports(tmp_path)
    assert pd.read_csv(tmp_path/"model_metrics.csv").accuracy.tolist() == [1.]*5
    assert (tmp_path/"plots/fig_ablation.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path/"latex/table_perf.tex").is_file()

