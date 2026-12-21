# 上流調査と採用判断

調査日: 2026-12-21（この作業環境のUTC日付）。以下のURLのREADME、APIメタデータ、該当ソースを直接取得して確認。実機動作の確認とは区別する。

| 対象 | 実在・ライセンス | 採用・互換性 |
|---|---|---|
| [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | 公開・非gated、カードApache-2.0 | muse-glimmer、30B dense、1M文脈はモデルの仕様。V100で1M文脈の利用を保証しない。Q5/Q4/draftの存在・サイズ・LFS SHA-256を確認 |
| [andreasknopke/bwe-V100-engine](https://github.com/andreasknopke/bwe-V100-engine) | 公開、MIT | READMEにV100、CUDA12.8、sm_70、Muse1.5 Q5/Q4＋DFlash2の記載。Jinja/ATEM、Volta QPNの修正を含むので優先採用 |
| [earendil-works/pi](https://github.com/earendil-works/pi) | 公開、MIT | Node>=22.19。現在のnpm名は@earendil-works/pi-coding-agent。models.jsonのopenai-completionsとSDKを採用 |
| [davebcn87/pi-autoresearch](https://github.com/davebcn87/pi-autoresearch) | 公開、MIT | 2.4.0、Node>=22、現行Piのネイティブ継続境界に対応。experiment_set/experiment、.auto/配下、maxIterations、セッションツリーを使用 |
| [karpathy/autoresearch](https://github.com/karpathy/autoresearch) | 公開。APIのlicense=null、ルートにLICENSEなし | H100前提のnanochat学習。V100＋推論同居へ直接導入しない。コードをコピーせず、仮説→計測→保持/復元の考え方を参照して独立したCPUサンプルを実装 |

モデル元の [Metaモデルカード](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)、Unslothカードの利用条件・Usage Policyリンクも運用前に確認すること。カードには18歳未満の利用に関する制約の記載がある。商用利用可能とのカード記載は、組織の法務判断の代替ではない。

## 固定した版

- BWE: `72a4b69840ced9fa8082673c69bc365b9d041586`
- 調査時Pi main: `dc6ef631571eba5f71d8db4eebb6773fc584418b`。実際の導入はnpm `1.10.0`をlock/integrity固定。
- pi-autoresearch: npm `2.4.0`、npm gitHeadは `da4de3e3b1d68b5421494e521f681bfb6d83cee4`（調査時mainと一致）。
- karpathy/autoresearch: `228791fb499afffb54b46200aca536f79142f117`、READMEのみ参照。
- HF: `3fd47b689ebdc2e160b537717cae869a85e1811a`

| HFファイル | bytes | SHA-256 |
|---|---:|---|
| Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf | 21777060128 | `875403b2b9fa8764ad62953b323f196814361ef3067f50e645f329f31869cb54` |
| Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf | 15686273120 | `638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa` |
| dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf | 1883987232 | `06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9` |

ビット単位のDocker再現性を保証するものではない。aptパッケージとベースイメージはタグ参照。厳密な再現には社内ミラーとイメージdigestも固定する。

## BWEで確認した対応・制約

[README](https://github.com/andreasknopke/bwe-V100-engine/blob/72a4b69840ced9fa8082673c69bc365b9d041586/README.md)、[Q5起動スクリプト](https://github.com/andreasknopke/bwe-V100-engine/blob/72a4b69840ced9fa8082673c69bc365b9d041586/bwe_run_muse_quality.sh)、[Dockerfile](https://github.com/andreasknopke/bwe-V100-engine/blob/72a4b69840ced9fa8082673c69bc365b9d041586/.devops/cuda-v100.Dockerfile)を確認した。

- Muse用Q5はQ5_K/Q6_K/Q8_0混合で、Volta用経路に対応との記載。
- draftはMuse専用Q4_K_M。`--spec-type draft-dflash --spec-draft-n-max 7`。Qwen用のMTP/head/vocab設定はMuseには流用しない。
- f16 KV推奨。量子化KVを無条件に使わない。`-fit off`、Jinja有効、sm_70 SASSのみでビルド。
- 上流のQ5＋draftで約27.5GiB/262K文脈・約100tok/s等は特定環境・プロンプトでの上流報告。このプロジェクトは8192から開始し実測する。
- DFlash2、JinjaのATEM解析、複数ターンのtool結果の再投入は実機受入試験が必要。
- CUDA13はVoltaターゲット非対応。V100はBF16/NVFP4を前提にしない。

## 代替判断

BWEがビルド・実行できない場合、まずDFlash2無効・CTX/BATCH縮小・Q4・GPU層削減を試す。カーネル経路問題は上流の `LLAMA_MMVQ_QPN=0` 比較で切り分ける余地がある（本実装での切り替えにはserve.py/コンテナ環境の管理者変更が必要）。

[ggml-org/llama.cppのmuse-glimmer実装](https://github.com/ggml-org/llama.cpp/blob/master/src/models/muse-glimmer.cpp)の存在も確認した。上流llama.cppを代替候補とするが、V100カーネル、Jinja、DFlash2の同等性は未検証なので自動フォールバックしない。ビルドとTool Calling再試験を通してから管理者が置き換える。別モデルへ黙って切り替えない。

pi-autoresearch 2.4.0では現行ツール名は `experiment`。一部サイト文書には旧 `run_experiment` が残るため、実際の固定パッケージのツール定義を優先した。Pi CLIのprintモードにslash-commandだけを渡すと、拡張が開始する非同期runを待たずに終了し得る。`research.mjs` でSDKの `waitForIdle()` を使う構成を結合テストで確認した。

第三者のコードはDocker/npm経由で導入し、それぞれのライセンスと同梱NOTICEを維持する。モデル重み、上流ソースの大規模コピー、ライセンス不明のkarpathyコードはこのGitへ同梱しない。
