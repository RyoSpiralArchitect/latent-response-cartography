# LRC-03 ｜ 実行・検証記録

[親の版 77355b1](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/77355b19706a23bdcd624e33a9119289b205f399/experiments/lrc02x) · [凍結版 ad84372](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/ad8437252372817d0ef707f98a7e9e316366a136/experiments/lrc03) · [凍結版のCI](https://github.com/RyoSpiralArchitect/latent-response-cartography/actions/runs/50832415334)

## 測定前

- 重みを使わずに、トークナイザーだけで [44枠](frames.json)を作成した。文字が成立する場合の全文の符号化と、ASCII 直後での継続バイトの不成立を照合。全337,920行で重複、末尾の再出現、例示と答えの対応、隣接からの位置交換を検査した。
- [合成試験10件](test_gap.py)は両機で通った。全行に例示どおりの首位を与えた作業用の合成表でも、全24条件の集計を確認した。未学習の別の小型モデル（2層、幅64、4ヘッド）で、例示56トークンをまとめて計算する経路と通常計算との最大 logit 差は 5.55×10⁻¹⁶。共通のはずの例示を一つ壊すと処理が停止した。これは測定対象モデルの観測ではない。
- [計画](contract.md)、入力、実行、採点と合成試験をリモートへ置いた後、実行機に同じ commit と tree があることを照合。38パッケージの各バージョンと依存ロックのダイジェスト、重み、トークナイザー、入力を照合した。親の測定は繰り返していない。

## 試行1

2026-12-21 15:20:21〜15:27:16 UTC（日本時間12月22日）。Furnace の独立作業ツリーで Python 3.12.14、torch 2.12.1+cpu、CPU 8スレッド、eager FP64。337,920入力、終了0、欠落・重複・除外なし。試行は1回。事前指定の48バッチ3,840入力で全長計算と比較した。全 logit 最大絶対差は 1.1724×10⁻¹²、候補順位・二択の符号・首位 ID の不一致は0。照合は同じ入力の計算方法の確認で、別の観測数には含めていない。

[実行メタデータ](data/run.json)にある readouts_sha256 は[圧縮表](data/readouts.csv.gz)を展開した CSV のハッシュ f7cacc3c13ab84674d511a77f39107086b4b8e0689369b4b5ac1b6425007cbbb。実行機の CSV と Mac の gzip で、cells.csv、frames.csv、arms.csv、comparisons.csv、decision.json の5ファイルがバイト単位で一致。exchange.csv は測定後に追加した。派生表は前向き計算を伴わない。

- readouts の各行は1入力。arm は課題、挿入条件、問いの挿入語番号、先に示す断片、問う断片を下線でつなぐ。m は P の向き、o はキー順。a, b, d0…d7 は課題の2語と無関係な8語。lo は X 対 Y の対数オッズ。js は同じ例示・キーで P と Q の分布を比較し、Q 行だけに保存した。
- [cells.csv](data/cells.csv) は20入力を1列分に集約した16,896行。D_mask の下位4ビットは4組の無関係語で両方向に従った組を示す。割当交換時に同じ組を照合する。[frames.csv](data/frames.csv) は1枠16列の集計、[arms.csv](data/arms.csv) は条件別。[comparisons.csv](data/comparisons.csv) の差は fresh から reference を引いた値。率は0〜1の単位。
- [exchange.csv](data/exchange.csv) は割当交換前後で同じ問いを比較した事後集計。all_toward は4問の対数オッズが全て正解側に動いた対、joint は両割当に沿った対、joint_all_X / joint_all_Y はそのうち8問が同じ候補を選んだ対である。

## 保存行からの再現

リポジトリのルートで Python 3.12 標準ライブラリを使う。再集計先は未使用の名前を指定する。

~~~sh
python3 -I -m unittest discover -s experiments/lrc03 -v
python3 -I experiments/lrc03/verify.py
python3 -I experiments/lrc03/evaluate.py experiments/lrc03/data runs/score03
python3 -I experiments/lrc03/exchange.py experiments/lrc03/data runs/score03/exchange.csv
~~~

[verify.py](verify.py) は[ハッシュ](evidence.sha256)、実行版、重複・欠落を確認して派生表を再作成する。[recount.py](recount.py) は例示中に4回現れるキーと、その後に実際にあった答えから正解を再構成し、保存した log p と首位 ID を参照して、8,448対の集計と主判定の点推定を別計算で検査する。全語彙 JS は X、Y、その他に集約した下限と ln 2 の上限を検査。全分布は保存しない。JS の厳密な再計算と順位・首位の再測定にはモデルが要る。図だけは Matplotlib 3.10.6 で python3 -I experiments/lrc03/figure.py を実行する。

## 重みからの独立再現

新しい Linux x86-64 の作業ツリーを [ad84372](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/ad8437252372817d0ef707f98a7e9e316366a136) で用意し、[02の環境構築](../lrc02/attempts.md)の仮想環境、依存ロック、重みとトークナイザーの取得手順を使う。測定には次を使う。別機種では数値の末尾桁が異なる可能性がある。

~~~sh
.venv/bin/python -I experiments/lrc03/gap.py runs/tokenizer.json > runs/frames03.json
cmp runs/frames03.json experiments/lrc03/frames.json
.venv/bin/python -I experiments/lrc03/acquire.py runs/143000.safetensors runs/tokenizer.json runs/replay03
.venv/bin/python -I experiments/lrc03/evaluate.py runs/replay03 runs/replay03-score
~~~
