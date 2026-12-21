# このリポジトリの作業規約

## 構成

- 既存の response_recorder.py / pyproject.toml / requirements.txt は音声応答記録用。従来手順はdocs/response-recorder.md。
- local-llm/: V100 32GB / BWE llama.cpp fork / Muse Glimmer 1.5 Q5を優先、Q4代替。CUDA12.8・sm_70、Pi1.10.0、pi-autoresearch2.4.0。
- scripts/: ホスト側の構築・操作。README.mdを上から実行する。
- .local/: モデル、設定、社内実験データ、セッション、ログ。Gitに含めない。
- 推論APIはネットワークなしコンテナの127.0.0.1:8084/v1のみ。モデルID glimmer-local。

## 開発

既存の音声記録機能の動作を壊さず、必要な変更だけ行う。固定commit、HF revision/hash、npm lockを維持する。
検証: npm ci --ignore-scripts --prefix local-llm の後 bash scripts/validate.sh。
GPUがなければ実機合格と記載しない。実測値と上流の自己申告を区別する。
README.md、docs/local-llm-upstreams.md、docs/local-llm-validation.mdを実装と一致させる。

## 実験

実験対象は /work（ホスト .local/research）。ここに独立したremoteなしGitを作る。
目的と履歴を読んで、事前仮説→候補コード変更→experiment→評価→考察→次の仮説。
サンプルの変更可能コードはcandidate.pyのみ。考察は.auto/prompt.md / ideas.mdへ。
測定は固定の ./.auto/measure.sh、指標mse、lower。Piセッションツリーが履歴の原本。
改善は保持、悪化・失敗はpi-autoresearchで復元する。ベースラインも実験数に含める。
上限・中断を尊重する。指標や予算を変えて試行数を回避しない。
再開時はPiセッション、.auto/log.jsonl、candidate.pyとGit状態を確認する。

## 禁止

- 外部LLM API、外部通信による社内情報の送信、/shareやセッション公開。
- 実験PCでのgit push、remote追加、認証情報・重み・ログ・データのGit登録。
- 評価コード・正解データ・測定/チェックスクリプト・上限・プロバイダー設定のエージェントによる変更。
- 評価指標の偽装、評価入力のハードコード、Git復元の妨害。
- Dockerソケット、ホストhome、資格情報、広範なホストディレクトリの実験コンテナへのマウント。
- CUDA13への無検証変更、V100でのBF16/NVFP4前提、推論GPUのメモリ予算を無視した学習。

新しい研究分野へ移行する際は、管理者が固定評価と変更可能範囲を先に決める。モデル重みの取得は実験用PCで実行する。
