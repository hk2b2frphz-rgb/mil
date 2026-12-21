# 研究目的
training.json の数値関係をPythonで学習し、未知入力のMSEを最小化する。
変更はcandidate.pyのみ。評価は /evaluation/evaluate.py が別プロセスで実施し、正解や評価コードは変更しない。
experiment_set(metric_name="mse", direction="lower")で開始。初回は無変更でexperimentを呼びベースラインを取る。
次に仮説→実装→experiment(command="./.auto/measure.sh")→結果考察を繰り返す。
pi-autoresearchのkeep/discard/crashとGit復元に従う。低下時は保持、悪化時は最後のkeepに戻す。
実験結果は .auto/log.jsonl、考察・次の仮説はこのファイルや .auto/ideas.md に残す。
外部通信、git push、評価変更、指標偽装は禁止。上限に達したら終了。
