# LRC-03I ｜ 実行・検証記録

[親の版 05bfd2e](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/05bfd2e15a4745ee71c980320e5dd1bc83e78340/experiments/lrc03) · [計画 0f5dd27](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/0f5dd278f9448d3a7dd4574c8a557988b7f4141f/experiments/lrc03i) · [実行版 232201d](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/232201d1d1a10b8093fe95d0eeaf2a7193c15720/experiments/lrc03i) · [実行版のCI](https://github.com/RyoSpiralArchitect/latent-response-cartography/actions/runs/50838028963)

## 探索の順序

03を読んだ後、03Bの出力を開く前に[計画](protocol.md)と[対象](pairs.py)を固定し、続いて[交換](intervene.py)と[採点](effects.py)を固定した。03Bでどの距離が強かったかによる選別はしていない。03, 03B と同じ入力を再利用する。観測した配置への介入であり、再現率の推定には使わない。

- 重みを使わない[小型モデル試験](check_hooks.py)。未学習の6層、幅32、4ヘッドで全5配置の交換を検査した。キャッシュを使わず2入力を直接与え、実際に異なる位置から交換箇所を決める片方向の実装でも、両方向の一括処理と課題・無関係語の対数オッズと首位が一致した。全出力の数値対照での最大絶対差は 3.89×10⁻¹⁶。
- [単体テスト](test_effects.py)は初回に1/8件失敗。8値 (6,4,4,6,4,6,6,4) を逆順にすると、各対は逆向きになる。期待値を正から負に直した。集計コードは変えず、両機で8/8件が通った。学習済みモデルへの介入前の修正。
- 211,200行の作業用の合成表で、3層目の E_G を0.75とした場合の検出を確認。さらにこの表について、実際の例示列から正解を復元し、順序6通りを直接数える[別の計算](rebuild.py)でも一致した。

## 試行1

2026-12-21 15:54:52〜16:18:17 UTC（日本時間12月22日）。Furnace の独立作業ツリーで Python 3.12.14、torch 2.12.1+cpu、CPU 8スレッド、eager FP64。依存ロック、38パッケージ、重み、トークナイザー、両配置と選択した入力を照合。終了0、試行1回、欠損・除外なし。

| 検査 | 入力数 | 最大絶対 logit 差 |
|---|---:|---:|
| 全長計算とキャッシュ計算の比較、未介入 | 960 | 8.67×10⁻¹³ |
| 同じ比較、ブロック3で G を交換 | 640 | 8.81×10⁻¹³ |
| キーより前の挿入語を交換し、未介入と比較 | 7,040 | 0 |
| 問いの全位置を交換し、相手の未介入と比較 | 42,240 | 0 |

いずれも単独首位 ID の不一致は0。検査用の全長計算と全位置の交換は標本数に足さない。キーの前に挿入語を置く before はバッチごとの最大誤差を保存。[実行記録](data/run.json) の readouts_sha256 は[圧縮表](data/readouts.csv.gz)を展開した CSV のハッシュ 7b66ee086e5d311fa3bc3a46e25f7a6ab1dbc9e07f5673f32e415de024a84e00。実行機の CSV と Mac の gzip に対する集計で、4個の CSV と decision.json がバイト単位で一致。未介入の42,240入力は、元の03・03Bの対応する行と L の最大絶対差0、首位 ID の不一致0だった。図だけは Matplotlib 3.10.6 で python3 -I experiments/lrc03i/figure.py を実行する。

## 保存行からの再現

リポジトリのルートから Python 3.12 標準ライブラリで実行する。出力先には未使用の名前を指定する。

~~~sh
python3 -I -m unittest discover -s experiments/lrc03i -v
python3 -I experiments/lrc03i/verify.py
python3 -I experiments/lrc03i/effects.py experiments/lrc03i/data runs/score03i
~~~

[verify.py](verify.py) は[ハッシュ](evidence.sha256)、実行版、重複・欠落・数値対照の全記録を確認し、派生表を作り直す。[rebuild.py](rebuild.py) は元の観測行と照合し、例示に書かれた正解を使って交換効果を再計算する。3群の全ての交換順序、主判定の再抽出区間、方向と正答数も検査する。全語彙分布や内部状態の全成分は保存しない。JS と全ロジット誤差の独立再測定にはモデルが要る。

- [観測行](data/readouts.csv.gz) の先頭6列は元の観測表と結合するキー。panel は計画表の呼称で、block は交換直前のブロック番号。lo は X 対 Y の対数オッズ、top は全語彙で単独首位の ID。G_js は介入前後の JS。G1〜G4 は pair4 に限るため他では空欄。
- [pairs.csv](data/pairs.csv) は提示順をそろえて割当を全交換した対ごとに集約。B は4個の大小関係、four と top は2列それぞれの4問、hits と changed は計8問を数える。flipped は二択の符号が逆になった件数、constant は8問が同じ側にそろう指標。s, D, J, E, phi は nat 単位。
- [summaries.csv](data/summaries.csv) は4配置 × 5層の集計。fixed は B_clean と constant_clean が同時に1だった対の数。fixed_identical_G はそのうち G 交換後も8問とも元の候補を選んだ対。[units.csv](data/units.csv) は解析単位ごとの平均、[effects.csv](data/effects.csv) は再抽出区間・正の単位数・1単位除外の平均の範囲。

## 重みからの独立再現

[実行版](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/232201d1d1a10b8093fe95d0eeaf2a7193c15720) の新しい Linux x86-64 作業ツリーで、[02の環境構築](../lrc02/attempts.md)と同じ依存ロック、重み、トークナイザーを使う。別機種では数値の末尾桁が異なる可能性がある。

~~~sh
.venv/bin/python -I experiments/lrc03i/check_hooks.py
.venv/bin/python -I experiments/lrc03i/intervene.py runs/143000.safetensors runs/tokenizer.json runs/replay03i
.venv/bin/python -I experiments/lrc03i/effects.py runs/replay03i runs/replay03i-score
~~~
