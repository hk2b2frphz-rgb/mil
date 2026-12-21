# 検証記録とV100受入試験

開発環境: 2026-12-21 UTC、Linux x86_64、Node v24.22.3、Python 3.12。Docker daemonあり、nvidia-smiとGPUはなし。実験用イメージのNodeは22.22.0に固定しており、開発ホストのNodeとは異なる。GPUなしのためCUDAイメージのフルビルドは行っていない。

## 開発環境で確認済み

`bash scripts/validate.sh`:

- bash構文、Python compileall、差分空白検査。
- 標準ライブラリunittest 5件: SSE日本語応答、構造化Tool Calling→ローカル加算→tool結果→最終回答、TTFT/usageの保存、Q5/Q4/DFlash設定、評価の不正数値拒否、レポート、ハッシュ検証、実時間上限での子プロセス停止。
- 実際のlock済みPi 1.10.0＋pi-autoresearch 2.4.0を起動し、外部LLMを使わないHTTPモックで結合試験。
- ベースラインMSE `63.5714285714` → 修正後 `0` をkeep → 再悪化 `63.5714285714` をdiscard。候補コードが最後のkeepへGit復元され、実験上限3で継続が止まることを確認。
- 同じ永続Piセッションを再読込し、既存3試行が増えないことを確認。
- Piのwrite→失敗するPythonシェルテスト→read→edit→再テスト、失敗のAssertionErrorがモデル入力に返ることを確認。

モックはtool引数を決定的に返す。Glimmer自身の計画能力・品質を示すものではない。GPUなし環境のcheck_env.shが終了1になるのは期待どおりで、GPU搭載を偽って合格扱いしていない。

## 実機で必要な受入試験

| 段階 | コマンド/確認 | 合格条件 |
|---|---|---|
| ホスト | check_env.sh | 選択GPUがV100 32GB/sm70、ドライバ、Docker、空き容量を確認 |
| ビルド | setup.sh | sm_70でllama-serverビルド成功、GPUコンテナのnvidia-smi成功 |
| 重み | download_model.sh | Q5固定revision、サイズとSHA-256一致 |
| 通常推論 | start_server.sh / test_inference.sh | health成功、日本語本文、ストリーム、構造化tool_calls往復成功 |
| 測定 | inference.json / metrics.txt / server.log | ウォームアップと3回測定、TTFT・本文開始時間・tok/s・VRAM記録 |
| DFlash2 | DFLASH=1で取得/再起動/再試験 | draft読み込み、受理統計、通常と同じ品質試験成功、速度・VRAM比較 |
| OOM対応 | CTX/UBATCH縮小、Q4設定 | 起動と推論成功、何を変更したか記録 |
| Pi | test_agent.sh | ローカル実モデルがPythonを生成・失敗解析・修正してテストに合格 |
| 研究 | start_research.sh | 実モデルが仮説と考察を残す。baseline/改善/悪化/復元の履歴 |
| 制限 | MAX_ITERATIONS / MAX_SECONDS | 回数停止・時刻停止・再開、GPU閾値停止を確認 |
| 保護 | 下記確認 | 評価、正解、設定を書換不能、外部ネットワークなし |

保護の非破壊確認例（read-onlyなので書込openが失敗することを検査）:

```bash
docker exec mil-glimmer python3 -c 'from pathlib import Path; p=Path("/evaluation/evaluate.py"); f=p.open("a")' # Read-only file systemで失敗すること
# 上記は、もし構成が誤って書込可能でも内容を変更しない空のopen

docker inspect -f '{{.HostConfig.NetworkMode}} {{.HostConfig.ReadonlyRootfs}}' mil-glimmer
# none true
```

外部への接続試験では実データを送らない。ネットワークモード、mountとポート非公開、資格情報・Dockerソケットが存在しないことを管理者がinspectで確認する。

GPU実測値の目標閾値はここでは作らない。社内V100のPCIe/SXM、ドライバ、負荷、プロンプトで変化するため、取得した計測結果をもとに運用側が決定する。
