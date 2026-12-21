# mil: V100上のローカルLLM・自律実験環境

Tesla V100 32GB ×1で **Muse Glimmer 1.5 30B GGUF → BWE llama-server → Pi → pi-autoresearch** を実行するための構築コードです。READMEの順に実験用PCで実行してください。日本語の推論・構造化Tool Calling・速度測定を先に行い、その後にエージェントと小規模実験へ進みます。

**現時点の検証範囲:** GPUのない開発環境で静的検証と、実際のPi／pi-autoresearch＋ローカルモックAPIによる結合テストに合格しました。V100でのCUDAビルド・重み読み込み・実モデルのTool Calling・速度・VRAM・DFlash2は実機受入試験が必要です。「構築スクリプトを提供済み」と「実機で動作確認済み」を区別してください。詳細は [検証記録](docs/local-llm-validation.md) にあります。

既存の `response_recorder.py`、`requirements.txt`、`pyproject.toml` は維持しています。従来の音声応答記録機能は [従来のREADME](docs/response-recorder.md) を参照してください。以下の環境は従来のPython依存環境とは独立したコンテナです。

## 0. 構成と要件

- ホスト: Ubuntu 22.04/24.04を想定、x86_64、V100 32GB（sm_70）。推奨RAM 32GB以上、空きディスク65GiB以上（余裕を見て100GiB）。
- NVIDIA Linuxドライバ **570.26以上** を本構成の基準とします。CUDA 12.8.1をコンテナで使用。ホストのCUDA Toolkitは不要です。CUDA 13はVoltaのビルド対象を廃止しているため使いません。
- Docker Engine、NVIDIA Container Toolkit、Python 3、`flock` がホストに必要です。
- Q5: `UD-Q5_K_XL`（21,777,060,128 bytes、Q5/Q6/Q8混合）。代替Q4: `UD-Q4_K_XL`（15,686,273,120 bytes）。Q5が一律5bitという意味ではありません。
- 初期設定: コンテキスト8192、1スロット、f16 KV、GPU全層、DFlash2無効。視覚用mmprojは取得しないテキスト構成です。
- BWEのソースcommit・HFモデルrevision・SHA-256、Pi 1.10.0／pi-autoresearch 2.4.0とnpm依存lockを固定しています。[上流調査](docs/local-llm-upstreams.md) を参照。

開発用PCからはコードのみcommit/pushします。実験用PCはpullと必要な依存・重みのダウンロードのみ行います。実行時の推論・Pi・Python実験は `--network none` の単一コンテナ内で動作します。ホストのポート公開、認証情報、ホーム、Dockerソケットのマウントはありません。APIの `127.0.0.1:8084` は**コンテナ内**です。ホストのブラウザからは直接アクセスしません。

## 1. コード取得とホストの準備

実験用PCで初回:

```bash
git clone https://github.com/hk2b2frphz-rgb/mil.git
cd mil
# この機能がmainへ取り込まれる前は以下のブランチを使用
git switch feat/local-glimmer-autoresearch
git pull --ff-only
bash scripts/check_env.sh
```

`check_env.sh` はOS、指定GPUの名前・Compute Capability・メモリ・ドライバ、ホストCUDA、Docker、RAM、ディスクを調べ、`.local/logs/environment.json` に保存します。要件を満たさないと終了コード1です。ドライバを自動変更しません。

DockerやContainer Toolkitが未導入の場合、管理者がNVIDIAドライバの導入・`nvidia-smi`の成功を確認したうえで:

```bash
bash scripts/bootstrap_host.sh
# Dockerグループ反映のため、一度ログアウト・ログインする
bash scripts/check_env.sh
```

`bootstrap_host.sh` はsudoでUbuntuパッケージとNVIDIA公式Container Toolkitリポジトリを導入し、Dockerを再起動します。既存コンテナへの影響があるので作業時間を確保してください。dockerグループは強いホスト権限を持ちます。社内管理方式がある場合は管理者による同等の導入で代替できます。ドライバ導入や再起動は管理者が実施してください。

## 2. Phase 1: ビルド・モデル取得

```bash
bash scripts/setup.sh
bash scripts/download_model.sh
```

`setup.sh` がコンテナ内にgcc/g++14、CMake、Ninja、Python、Nodeとnpm依存を導入し、BWEを `CMAKE_CUDA_ARCHITECTURES=70-real` でビルドします。CUDAドライバAPI用のリンク設定も含みます。ビルド中にGPUが見える必要はありません。最後にGPUコンテナの `nvidia-smi` で実際のドライバ連携を試します。初回は時間とホストRAMを使います。RAM不足時は `.local/config.env` の `BUILD_JOBS=1` で再実行してください。

モデルは実験用PCの `.local/models/` にダウンロードし、固定revisionのファイルサイズとSHA-256を照合します。取得途中は `.part`、検証後に正式名へrenameします。中断した取得は次回最初からやり直し、正常な既存ファイルは再利用します。モデルのGit登録はしません。ダウンロード時のみHugging Faceへの通信が必要です。

設定は `local-llm/config/default.env` を初期値として `.local/config.env` にコピーします。以後の変更は **`.local/config.env`** に記入してください。シェルとして読み込むため信頼した内容だけを書きます。環境変数の一時指定よりこのファイルが優先します。

## 3. Phase 1: API起動・受入試験

```bash
bash scripts/start_server.sh
bash scripts/test_inference.sh
```

起動はコンテナ内 `http://127.0.0.1:8084/v1`、モデルID `glimmer-local` のOpenAI互換APIです。起動スクリプトは `/health` が成功するまで待ちます。サーバーはバックグラウンドで継続します。テストでは:

1. ウォームアップ1回、その後3回の日本語ストリーム生成。
2. 最初の生成トークン（reasoningを含む）のTTFT、最初の本文までの時間、完了トークン数、全体tok/s、概算decode tok/s、サーバーtimings（返却時）。
3. `nvidia-smi`を約200ms間隔でサンプリングし、観測VRAM最大値を保存。瞬間ピークを保証する値ではありません。
4. `add(17,25)` の構造化 `tool_calls` を検査し、関数をローカル実行、`role=tool` を送り返し、最終回答42までを確認。ATEMのテキスト出力だけでは合格にしません。

結果は `.local/logs/inference-Q5-dflash0-日時/` の `inference.json` / `inference.md` / `metrics.txt` / `props.txt` / `config.env`、サーバーログは `.local/logs/server.log` に残ります。概算decode速度はクライアント観測なので純粋なGPU decode速度とは異なります。日本語テストの自動判定は本文とかな文字の有無までで、内容の妥当性は人も確認してください。失敗時は終了コード非0です。

コンテナ内のPythonからの利用例:

```bash
docker exec mil-glimmer python3 -c 'import urllib.request,json; b={"model":"glimmer-local","messages":[{"role":"user","content":"日本語で挨拶してください"}],"max_tokens":256,"chat_template_kwargs":{"reasoning_effort":"low"}}; r=urllib.request.Request("http://127.0.0.1:8084/v1/chat/completions",data=json.dumps(b).encode(),headers={"Content-Type":"application/json"}); print(urllib.request.urlopen(r).read().decode())'
```

停止と設定変更:

```bash
bash scripts/stop_server.sh
# .local/config.env を編集
bash scripts/start_server.sh
```

既存コンテナがある状態のstartは失敗させます。停止・再作成して設定を反映します。モデル・履歴は保持されます。

### メモリ不足時

`.local/config.env` の項目を順に調整し、停止→再起動→推論テストを行ってください。

| 項目 | 初期値 | OOM時の候補 |
|---|---:|---|
| `CTX` | 8192 | 4096（Piの入力＋出力に注意） |
| `BATCH` / `UBATCH` | 512 / 256 | 256 / 128 |
| `DFLASH` | 0 | 1なら0へ戻す |
| `QUANT` | Q5 | Q4へ変更後、download_model.shを再実行 |
| `GPU_LAYERS` | 99 | 40などに下げCPUへ一部移動（遅くなる、ホストRAMが必要） |

他プロセスのVRAM使用も確認してください。V100一枚で推論と大きな学習を同時実行できるとは限りません。最初のサンプル実験はCPUのみで、推論用VRAMを圧迫しません。長い文脈をいきなり有効化しないでください。

### DFlash2の比較

BWEにはMuse対応DFlash2とVolta向けカーネルがあります（上流の自己申告・ソース確認）。実測の加速はこの手順で判定します。

```bash
# 上記のDFLASH=0のテストに合格してから
bash scripts/stop_server.sh
# .local/config.env の DFLASH=1 に変更
bash scripts/download_model.sh  # 追加のQ4_K_M drafter約1.75GiBもSHA-256検証
bash scripts/start_server.sh
bash scripts/test_inference.sh
```

`/props`・起動ログでdraftの読み込み、サーバーのspeculative/acceptance統計を確認し、同じCTX/量子化/測定回数でTTFT・tok/s・VRAMを比較してください。日本語・ツール往復テストにも再合格が必要です。上流の100tok/s等は本プロジェクトの保証値ではありません。OOMや品質・互換性問題があれば `DFLASH=0` に戻します。

## 4. Phase 2: Piの確認と対話操作

```bash
bash scripts/test_agent.sh
bash scripts/start_agent.sh
```

Piはコンテナに固定バージョンで導入済みです。外部APIへのlogin・鍵の入力は不要です。`test_agent.sh` は専用作業ディレクトリでPythonの誤実装を作らせ、テスト失敗の解析・修正・再実行・ファイル出力を確認します。生成されたコードも人が確認してください。ログは `.local/logs/agent-smoke.log` に保存します。

`start_agent.sh` は `/work`（ホストの `.local/research/`）でPiを起動します。`read` / `write` / `edit` / `bash` を利用できます。例:

> AGENTS.mdとtraining.jsonを読んで、candidate.pyの仕様を説明してください。

Piのプロバイダーは `local`、IDは `glimmer-local` に固定。`.local/agent/models.json` に実際のOpenAI互換設定を生成し、CTXに合わせて文脈・出力上限を指定します。`PI_OFFLINE=1` とネットワーク名前空間で外部通信を止めています。Piの全内蔵プロバイダーコードは依存に含まれますが、外部資格情報を渡しません。

## 5. Phase 3: 小規模な自律研究

```bash
bash scripts/start_research.sh
bash scripts/research_results.sh
```

初回は `.local/research/` にremoteのない独立Gitを作ります。サンプルは `training.json` の関係を学んで `candidate.py` の予測MSEを小さくするCPU実験です。Piが目的・履歴を読んで仮説→コード変更→`experiment`で測定→考察を繰り返し、pi-autoresearchが改善のcommit、悪化・クラッシュ時の保存と復元を行います。

- `MAX_ITERATIONS=5`: ベースラインも含む実験数の上限。`.auto/config.json`とガードで制限します。
- `MAX_SECONDS=1800`: 1回のstart_research呼出しの実時間上限。推論・リトライ・シェル実行も含み、監視プロセスがPiのプロセスグループを停止します。再開のたびに時間枠が新しくなります。
- `MIN_FREE_VRAM_MB=512`: 監視で空きVRAMが閾値を下回る、またはGPU監視不能になれば研究を停止します。推論サーバーは維持します。
- Piの一時的なAPIエラーは3回まで指数バックオフで再試行。実験コードの失敗はpi-autoresearchが記録・復元し、次の仮説で再試行します。同じ壊れたコードを無限再実行しません。

変更は `.local/config.env` に記入し、サーバー停止→再起動で回数上限などを反映してください。上限を増やす場合は例として `MAX_ITERATIONS=10` にします。上限は履歴全体の実験数で、新しい呼出しの追加回数ではありません。

`Ctrl+C`で停止できます。リモート実行では切断時の伝達が保証されないため、別端末で以下も使えます:

```bash
docker exec mil-glimmer sh -c 'kill -INT $(cat /state/logs/research-supervisor.pid)'
```

同じ `bash scripts/start_research.sh` で保存済みPiセッション・`.auto`履歴から再開します。回数上限に到達済みなら上限を増やす必要があります。Pi SDK経由で拡張機能の開始と継続完了を待ち、printモードの非同期開始による早期終了を避けています。同時起動はflockで拒否します。

### 保存先

| 保存先（ホスト） | 内容 |
|---|---|
| `.local/research/.git/` | 保持コード、試行の復元用Git参照。remoteなし・pre-push拒否 |
| `.local/research/.auto/log.jsonl` | 実験のローカルミラー履歴 |
| `.local/agent/research-sessions/` | Piの権威あるセッションツリー、ツール結果、再開用情報 |
| `.local/research/.auto/prompt.md` / `ideas.md` | 研究目的、考察、次の仮説 |
| `.local/logs/research-report.md` | 実験一覧のMarkdownレポート |
| `.local/logs/research-console.log` | Piのツール実行記録（追記） |
| `.local/logs/research-status.json` / `gpu.jsonl` | 停止理由・時間とGPU監視履歴 |

ホストの `.local` 全体を社内ストレージへバックアップしてください。Piセッションだけ・JSONLだけのバックアップでは履歴の整合性が失われます。コンテナを強制停止した場合、最後の未完了試行は記録されないことがあります。再開前にcandidate.pyの差分とGit状態を確認し、必要なら最後の保持commitへ手動で戻してください。

### 評価の保護と適用範囲

`/evaluation` の評価コード・正解、`training.json`、測定/チェック用スクリプト、上限config、Piプロバイダー設定はコンテナのread-only mountで保護します。候補コードは評価プロセスにimportせず、別プロセスへ入力を渡し、数値出力を検査してMSEを計算します。ガードは実験ツールの測定コマンドと指標も固定します。

Piはコンテナ内でシェルを実行するため、この構成は信頼した社内実験用です。同一UIDの悪意あるコードに対する完全なサンドボックスや評価不正の証明ではありません。GPUドライバ・ホスト管理者は信頼境界に含まれます。ホストから `.local` を編集すれば保護は変更できるため、運用で評価担当者と編集権限を分けてください。

音声認識・音声対話・LLM学習への拡張では、別のサンプル/データ、変更可能ファイル、固定評価、計測コマンド・指標を管理者が定義し、`init_state.py` と `guard.ts` のMSE固定契約を変更します。現在の既定サンプルは数値回帰専用です。大規模学習は推論とGPUを共有する予算を検討し、必要なら別GPUに分離してください。karpathy/autoresearchのH100用学習コードはそのまま導入していません。

## 6. 開発用PCでの検証・更新

GPUなしで:

```bash
npm ci --ignore-scripts --no-audit --no-fund --prefix local-llm
bash scripts/validate.sh
```

テストはローカルHTTPモックと実際のPiを使用します。外部LLM APIは使いません。依存取得のnpm通信は必要です。変更のcommit/pushは開発用PCで明示的に行ってください。実験用スクリプトにはpush処理がありません。`.local/`・音声・重み・秘密情報をGit登録しないでください。`git add .` でignore済みファイルを強制登録しないでください。

上流更新時は固定commit/revision/依存lockをレビューして更新し、モック検証→V100ビルド→日本語/Tool Calling→Pi→サンプル研究の順に再試験してください。
