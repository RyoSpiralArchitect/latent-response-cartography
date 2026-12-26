# LRC-04 ｜ 実行と検算

[親の03H](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/79168242f8ffacf60a5ee43851b67f8c1f30da14/experiments/lrc03h) · [実験計画と配置](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/834c18072a9c194ecf3263b79b3381359e85d9b2/experiments/lrc04) · [実行・主集計版](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/60399059dbfd4ae3f6d3d9bc9a8261ff06c70c4b/experiments/lrc04)

## 計測まで

- 03H の全結果を読んだ後、03H の事後所見から2個のヘッドと距離を指定した。byte の継続バイト44種は再利用し、各対、断片、キー、挿入語を入れ替えた。word は新しい英字トークンを用いた。トークナイザーだけで2候補 × 98,560列 = 197,120列の往復とバイト一致を確認。Linux、Mac の両方で入力と配置のハッシュが一致した。
- 未学習の小型モデルを使った[試験](smoke04.py)の初回に、前回のフックが共有する先頭部分を80位置に固定していたため、長さが異なる2条件で停止することが分かった。03H は変更せず、83,89トークンのときだけ [variable_prefix](measure04.py) で先頭77,83位置と末尾6位置を分けた。全長検査は元の経路を使う。全条件でキーは末尾6位置の中にある。短い問いでは直前の例示の終わりも含むが、その部分は交換相手と同じ。
- 修正後の未学習モデルで、全交換条件と位置の対照、全長とキャッシュ、有効な K,V の交換位置を照合。別経路では第2ブロック後に実際のキー位置を交換し、第3ブロック末尾の対象ヘッドだけを反映させた。比較した logit の最大絶対差は1.0×10⁻¹⁵未満。Linux と Mac の両方で12件の単体試験に通った。全入力に合成値を与え、あらかじめ設定した問い依存と例示依存を区別できた。ここまで対象の重みによる新規出力を使っていない。

## 試行1

2026-12-26 17:36:09〜18:13:35 UTC。Linux x86-64 CPU 8スレッド。計測版のツリー `3272d32e598a22a67cb565223f3cda5b8dcf3868` で実行。新しい98,560入力が1試行で完走し、除外は0。交換の照合で最大絶対差0、キャッシュと全長の比較で9.439×10⁻¹¹以下。全比較で単独首位が一致した。展開した CSV の SHA-256 は `514474fa7c7496db66407fccb692b116892947e5989d91622bd46771f907cb4c`。Linux と Mac の両方で全8派生ファイルを再生成し、バイト単位で一致を確認した。

- [run.json](data/run.json) の control_checks は全1,232バッチで、末尾6位置の第3ブロック出力を交換した全 logit を相手の未介入出力と比較する。標準の四隅、176バッチではさらにヘッド2,7それぞれで末尾6位置の Q,K,V の交換を、末尾の出力交換と比較した。direct_checks は224バッチ比較（17,920入力分、同じ入力を複数条件で使う）。未介入と単独・全ヘッド、四隅の K,V 同時交換、数値・位置対照を含む。各比較で全語彙の最大絶対差と単独首位一致を検査した。
- 起動後、結果を読む前に[追加照合の方針](https://github.com/RyoSpiralArchitect/latent-response-cartography/blob/419c63ca7ff5aefd924e7e2c5fe6372e5cc465b8/experiments/lrc04/checks.md)と[別計算](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/f6615f8d243e617c8833d363d47881a8e08773df)を保存。元の実行ツリーは完走まで動かさなかった。例示中で同じキーと末尾を持つ2箇所から正解 ID を直接探し、実際のキー順、割当、対照、選択を復元する。符号を決めるコードを主集計と共有せず、入力の組み立ては共有する。主判定の全区間と各枠の J, E、二択と首位の件数を照合する。重みから独立に再計測したものではない。
- 起動後、標準ライブラリ単独のテストで、以前の抽出語を再生成する処理が torch に依存していると判明。対象の重みの読み出しや事前判定には関係しない。[テストだけを修正](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/9082e194a7b6a120dc82d2f8b0ea0a055466ae8a)した。01までの除外用10,670 ID を [legacy.txt](legacy.txt) に保存し、後続の配置を含めた24,815個の整数とともに、両機で元の処理との集合一致を確認した。整数には語彙以外の値もあり、候補を保守的に除外する。検算側の追加6件を含めて18件。全長の合成表で、同点や大きな共通変動を含めても独立の件数と判定が一致した。

## 保存した値

| ファイル | 単位と読み方 |
|---|---|
| [readouts.csv.gz](data/readouts.csv.gz) | 98,560入力。先頭10列は枠、系列、距離 d,q、位置 u,v、末尾、割当、順序、問い。各モードで X 対 Y の対数オッズ lo、語彙内の単独首位 ID top（同点−1）、未介入との差 JS（nat）。計画外のモードは空欄。基準自身の JS は0。 |
| [units.csv](data/units.csv) | 枠・配置・交換ごとの J と E。soft, shift の E の基準はそれぞれの未介入。 |
| [grid.csv](data/grid.csv) | 2系列 × 28配置。estimate, low, high, positive, loo_min, loo_max は H の推定、区間、正の枠数と1枠ずつ除外した平均範囲。winner は主判定と同じ条件での2対7の比較。 |
| [effects.csv](data/effects.csv) | 未介入の J、各交換の E、2と7の効果差 H と再抽出区間。 |
| [decision.json](data/decision.json) | standard は (1,1),(1,4),(4,1),(4,4) の順。null は保留。位置対照が未確定か標準と異なる場合は d,q,u,v を列挙。 |
| [behavior.csv](data/behavior.csv) | 各配置・交換の課題キー352問（88列）。correct は二択正答、hits は首位正答、four_choice, four_top は4問全正答の列数。flipped は二択反転、changed は首位 ID の変化、unchanged はどちらも単独で不変。JS は課題キーの平均。 |
| [checks.csv](data/checks.csv) | [補助解析](checks.md)の対比、未補正の課題成分と無関係語成分。距離・位置欄が空の行は標準四隅を合わせた対比。 |
| [head_ranks.csv](data/head_ranks.csv) | 標準四隅で E が最大の単一ヘッド。top は0始まりのヘッド番号。同値なら小さい番号とし unique=0。 |
| [numerics.csv](data/numerics.csv) | 標準四隅で通常計算とのずれ。末尾の数字が交換したヘッド。n は無関係語込み、max_abs_lo は最大対数オッズ差、top と choice は首位と二択の変化数。 |

未介入は clean。h0〜h7 は末尾の単独ヘッド、rest2, rest7 はその番号を除く7個、all は注意8個、terminal は第3ブロックの出力全体の末尾。k2, v2, kv2 はヘッド2のキー位置の K,V の片方または両方を交換する。7も同様。soft は注意の正規化だけ FP64、shift は回転位置の添字だけ一律 +32。保存した JS や全 logit の照合誤差を測り直すにはモデルが要る。

## 検算

報告版のルートから Python 3.12 標準ライブラリで実行。--history は計画と実行時の Git オブジェクトがある場合の追加検査。記録された時刻とツリーの整合性を見るもので、第三者の時刻証明ではない。

~~~sh
python3 -I -S -m unittest discover -s experiments/lrc04
python3 -I -S experiments/lrc04/verify.py
python3 -I -S experiments/lrc04/verify.py --history
python3 -I -S experiments/lrc04/posthoc04.py
~~~

最後の枠別集計は観測後の追加。matches は16配置中で H の符号が予測に合う数、positive はそのうち J と予測側の E も正の数。これに関するテスト2件を後から加え、全20件。

内訳の再計算には次を使う。まだ存在しない出力先を指定する。図の再描画には別途 Matplotlib 3.10.6 を使った。

~~~sh
python3 -I experiments/lrc04/analyze04.py experiments/lrc04/data runs/recalc04
python3 -I experiments/lrc04/audit04.py experiments/lrc04/data runs/recalc04 runs/recalc04
python3 -I experiments/lrc04/figure.py
~~~

## 重みからの測定手順

[実行版](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/60399059dbfd4ae3f6d3d9bc9a8261ff06c70c4b)の新しい Linux x86-64 作業ツリーで[02の環境](../lrc02/attempts.md)と同じ依存ロック、重み、トークナイザーを使う。元の結果や確認実験を上書きしない。他の環境で数値の完全一致を保証しない。

~~~sh
.venv/bin/python -I experiments/lrc04/smoke04.py
.venv/bin/python -I experiments/lrc04/measure04.py runs/143000.safetensors runs/tokenizer.json runs/replay04
.venv/bin/python -I experiments/lrc04/analyze04.py runs/replay04 runs/score04
~~~

報告版で旧 ID の再生成を確認する場合は、同じ依存環境で `.venv/bin/python -I experiments/lrc04/prior04.py` を使う。
