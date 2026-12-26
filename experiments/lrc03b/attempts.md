# LRC-03B ｜ 実行・検証記録

[親の版 ad84372](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/ad8437252372817d0ef707f98a7e9e316366a136/experiments/lrc03) · [計画 e992d30](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/e992d3071ddaac949f8faa99ba17e39befe61444/experiments/lrc03b) · [実行版 5b1fd83](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/5b1fd83e201e8461b926c030e802696412b08171/experiments/lrc03b) · [実行版のCI](https://github.com/RyoSpiralArchitect/latent-response-cartography/actions/runs/50834413255)

## 測定前

- 03 の測定中、出力を開く前に距離・並び・割当・判定・44枠の全 ID を公開した。03 を読んだ後、03B の実測前に[実行](run_spans.py)と[集計](distance.py)を固定。計画、[配置](spans.py)、[全 ID](frames.json) に変更はない。
- [テスト6件](test_distance.py)を両機で実行し、入力の重複、例示列の構造、問いの位置、末尾2トークンの出現回数、無関係語と割当の対照、再抽出の単位を検査した。実行前に、例示を正しく引いた場合の合成値で96条件の採点が通った。
- 実行環境は03と共通。重み、トークナイザー、ロックと38パッケージ、入力列を照合。文字の成立する条件はどちらの答えを加えた全文でも ID 列が一致し、ASCII 直後の継続バイトは不成立となることを確認した。

## 試行1

2026-12-21 15:31:16〜15:51:41 UTC（日本時間12月22日）。Furnace の独立作業ツリーで Python 3.12.14、torch 2.12.1+cpu、CPU 8スレッド、eager FP64。675,840入力、終了0、試行1回、欠落・重複・除外なし。事前指定の48バッチ3,840入力を例示のキャッシュを使わない全長計算と照合。全出力 logit の最大絶対差は 1.137×10⁻¹²、候補順位・二択の符号・首位 ID の不一致は0。照合は新しい観測に数えない。

[実行メタデータ](data/run.json) の readouts_sha256 は[圧縮表](data/readouts.csv.gz)を展開した CSV のハッシュ 14f00f399586139c0e965ec01bc5e37e2d816a0fdff7ac585e6792e3c8120507。実行機の CSV と Mac の gzip で、cells.csv、frames.csv、arms.csv、comparisons.csv、decision.json の5ファイルがバイト単位で一致した。

## 保存行からの再現

リポジトリのルートから Python 3.12 標準ライブラリで実行する。出力先は未使用の名前を指定する。

~~~sh
python3 -I -m unittest discover -s experiments/lrc03b -v
python3 -I experiments/lrc03b/verify.py
python3 -I experiments/lrc03b/distance.py experiments/lrc03b/data runs/score03b
python3 -I experiments/lrc03/exchange.py experiments/lrc03b/data runs/score03b/exchange.csv
python3 -I experiments/lrc03b/motion.py experiments/lrc03b/data runs/score03b/motion.csv
~~~

[verify.py](verify.py) は[ハッシュ](evidence.sha256)、実行版、重複・欠落を検査し、全派生表を作り直す。さらに[独立再計算](../lrc03/recount.py)は、例示の実際の ID 列から正解を復元し、両候補の log p と首位 ID から96条件、16,896対の集計と主判定の点推定を検査する。全語彙 JS は保存した両候補の確率からの下限と ln 2 の上限を検査。全分布は保存しない。JS の厳密な再計算と順位・首位の再測定にはモデルが要る。図だけは Matplotlib 3.10.6 で python3 -I experiments/lrc03b/figure.py を実行する。

- [観測行](data/readouts.csv.gz) の arm は課題、例示の間隔 d と問いの間隔 q、提示順の型、先に示す断片、最後に問う断片を示す。その他の列と D_mask は[03 と同じ定義](../lrc03/attempts.md)。
- [cells.csv](data/cells.csv) は1列20入力で33,792列。[frames.csv](data/frames.csv) は1枠8列、[arms.csv](data/arms.csv) は各352列と176対の集計。B は joint。率の単位は0〜1。
- [comparisons.csv](data/comparisons.csv) は demo, query, both がそれぞれ (1,0), (0,1), (1,1) と (0,0) の差。demo_minus_query は (1,0) と (0,1) の差、interaction は差の差、matched は1,2,4語で対角と非対角の平均の差、far_minus_near は (4,4) と (1,1) の差。
- [exchange.csv](data/exchange.csv) は03の結果を読んだ後に考えた補助集計で、03Bの事前の判定に含めない。schedule 列は regular または mixed となる。

- [motion.csv](data/motion.csv) は03Bの出力を見た後の[共通移動とキー交換の集計](motion.md)。両割当を比較した176対単位のカウントと、断片ごとの352比較を分けた。n_six は6語で補正した704比較、D_ は無関係語側の同じ指標。事後に合成試験を4件追加し、合計10件を検査した。

## 重みからの独立再現

新しい Linux x86-64 作業ツリーを [5b1fd83](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/5b1fd83e201e8461b926c030e802696412b08171) で用意し、[02の環境構築](../lrc02/attempts.md)と同じ依存ロック、重み、トークナイザーを使う。別機種では数値の末尾桁が異なる可能性がある。

~~~sh
.venv/bin/python -I experiments/lrc03b/spans.py runs/tokenizer.json > runs/frames03b.json
cmp runs/frames03b.json experiments/lrc03b/frames.json
.venv/bin/python -I experiments/lrc03b/run_spans.py runs/143000.safetensors runs/tokenizer.json runs/replay03b
.venv/bin/python -I experiments/lrc03b/distance.py runs/replay03b runs/replay03b-score
~~~
