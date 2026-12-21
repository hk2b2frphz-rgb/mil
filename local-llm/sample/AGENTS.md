# ローカルサンプル研究
目的: training.jsonから関係を学び、未知の入力でMSEを最小化する。
変更できるコードは candidate.py のみ。標準入力のJSON配列を予測し、標準出力に同じ長さの数値JSON配列を返す。
仮説と結果の考察は .auto/prompt.md と .auto/ideas.md に追記する。
/evaluation、training.json、.auto/measure.sh、.auto/checks.sh、.auto/config.json、.pi は変更禁止。
評価入力・正解を読む、出力指標を偽装する、評価を迂回するコマンド、外部通信、pushは禁止。
まず experiment_set で metric_name=mse, direction=lower を設定し、experiment でベースラインを取る。
すべての計測は experiment(command="./.auto/measure.sh") を使う。
改善後に考察し次の仮説を立てる。maxIterationsの上限に達したら終了する。
