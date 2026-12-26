# LRC-03C ｜ 実行・検証記録

[親の版 9773ce4](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/9773ce4eb0c6af9a8481cb549d8bf6a5d3f96edd/experiments/lrc03b) · [計画 8356139](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/8356139f1af8c48ae61f3287b4c8da942f4fc57c/experiments/lrc03c) · [実行版 6cd2bd7](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/6cd2bd738d7f4d1ad4813a717da3e554aa2fda7b/experiments/lrc03c) · [実行版のCI](https://github.com/RyoSpiralArchitect/latent-response-cartography/actions/runs/50841884546) · [補助読出し 2b8b51d](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/2b8b51dce519da59795e30e4c01e2e0dd2962163/experiments/lrc03c)

## 測定前

03Bの事後解析から計画。03Iの内部状態の交換実験が進行中で、その出力を開く前に計画・全 ID、実行・集計、補助読出しの順に固定した。主判定には[当初の4量](contract.md)を使う。

- 例示のキーと答えを別々に交換した。文字に戻して再び符号化したとき、全225,280入力にどちらの答えを足しても同じ ID 列に戻った。候補と断片は03Bから全て引き継いだ。例示順序の抽出は44枠で44通り、逆順を加えると86通りだった。
- [テスト8件](test_matched.py)を両機で実行。全入力で重複、長さ、末尾2トークンの出現回数、実際に変わった ID の位置と組、合成データで識別と符号の違い、同点処理、主判定を検査した。
- 例示から正解を読み取って logit 差が正解側に2 nat となる合成表を作った。22,528比較の再集計が通り、4量は順に2、0.5、1、2になった。変更前後の ID 列から比較対象を復元する[別計算](audit.py)も一致した。[補助の合成試験4件](test_precision.py)は交換に対する不変性、丸めと共通の動きに関するもの。これらの試験に対象モデルを使っていない。

## 試行1

2026-12-21 16:20:18〜16:28:23 UTC、Furnace の Linux x86-64 CPU、8スレッド。Pythia-70M step143000、eager、eval。モデルと読出しは FP64。固定ライブラリでは注意 softmax と回転位置の周波数計算に FP32 を使う。新規の測定は1試行で完了した。終了コード0、全225,280入力を採用し、再試行と除外はない。

- [実行記録](data/run.json)と未圧縮 CSV の SHA-256 を照合した。指定の32バッチ（2,560入力）を全長計算と比べ、全語彙 logit 最大絶対差は5.97×10⁻¹³以下。候補順位、二択の符号、単独首位 ID は全件一致。Linux と macOS で主集計の4ファイルがバイト単位で一致した。
- 解析・作図時に、補助表の書出し完了前に図を作ろうとしてファイル未生成で停止した。補助表の生成を確認してから作図した。検算準備時に同名の出力先をもう一度指定したため、上書き禁止で停止した。既存の表を保持し、別の一時ディレクトリで再計算して照合した。どちらも測定と主集計への変更はない。
- 主判定を見た後で、[1列だけを使う解析](https://github.com/RyoSpiralArchitect/latent-response-cartography/blob/d63a2b7ff17e3699ddacd5017c5e72e073164d3c/experiments/lrc03c/single.md)を追加した。03H は測定中で選択結果も開く前だった。割当を当てる符号と変化の強さの違いを[合成試験4件](test_single.py)で検査した。さらに全列で例示 ID から正解を読み、log p と首位の記録から各組の正誤と両組同時の得点を計算し直した。

## 保存行からの再現

リポジトリのルートから Python 3.12 標準ライブラリで実行する。出力先は未使用の名前を指定する。

~~~sh
python3 -I -m unittest discover -s experiments/lrc03c -v
python3 -I experiments/lrc03c/verify.py
python3 -I experiments/lrc03c/assess.py experiments/lrc03c/data runs/score03c
python3 -I experiments/lrc03c/precision.py experiments/lrc03c/data runs/score03c/precision.csv
python3 -I experiments/lrc03c/single.py experiments/lrc03c/data runs/score03c/single.csv
~~~

[verify.py](verify.py) は[ハッシュ](evidence.sha256)、実行版、欠損と重複を検査し、派生表を作り直す。[audit.py](audit.py) は各ブロックで16列から2列を選ぶ全ての組合せを見て、実際に4か所だけ異なる対を抽出する。例示に書かれた正解と保存した log p から列ごとの対比、動きと正答、選択不変部分集合と主判定の全区間を別に検算する。首位と順位の再測定、全語彙 JS の厳密な再計算にはモデルが要る。

- [観測行](data/readouts.csv.gz) の tag は間隔、提示順、問いの断片。state_ab, state_cd は2組の状態番号。lo は X 対 Y の対数オッズ。js は同じ列とキーで P と Q の出力を比較した JS で Q 行に保存した。
- [switches.csv](data/switches.csv) は22,528対、group=0 は (a,b) の割当を替え、1 は (c,d) を替えた対。plus と minus は対象組の P に対する正負の割当。[summaries.csv](data/summaries.csv) は16条件で各1,408対。correct_log, correct_choice, correct_top は識別の合計点で、同点は0.5点。same_both は全8問の二択と首位 ID が列間で不変の対。log_points_same_both はその部分集合で対数オッズを使った識別の合計点。
- target_u, other_abs_u, advantage, opposite_u, target_abs_h, other_abs_h, residual と2つの JS は対あたりの平均（nat）。adjusted はもう一組の平均移動分、adjusted_unseen は未提示6語の平均移動分を差し引いた場合の4問の動き。adjusted_other は維持した組に向きの自由を与えた対照。move は生の4問の動き。B は両割当での正しい大小関係。
- four と four_top は両列を別々に数えるので、各条件で分母は2,816。eight と eight_top は両列の全問正答で分母1,408。hits, pair_hits は対象の1問ごとの首位と二択の正答数で分母11,264。列はどちらの組を対象にするかで再利用する。上記の分母は独立な標本の数を表さない。
- [units.csv](data/units.csv) は22組単位の平均。ending_interaction は逆割当側にだけ保存した。[precision.csv](data/precision.csv) は[補助読出し](readouts.md)の比較で、accuracy は同点を半分数えた比率。stable は丸め誤差の向きによらず判定が変わらない十分条件を満たす対の数。
- [single.csv](data/single.csv) は1列だけで割当を当てる追加解析。groups は組数で、correct, ties, wrong の和になる。both_points は両組の得点の積の合計。two_list_points は元の2列を使う変更箇所の識別で、どちらも分母は1,408。

## 重みからの独立再現

[実行版](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/6cd2bd738d7f4d1ad4813a717da3e554aa2fda7b) の新しい Linux x86-64 作業ツリーで、[02の環境構築](../lrc02/attempts.md)と同じ依存ロック、重み、トークナイザーを使う。別機種では数値の末尾桁が異なる可能性がある。

~~~sh
.venv/bin/python -I experiments/lrc03c/matched.py runs/tokenizer.json > runs/frames03c.json
cmp runs/frames03c.json experiments/lrc03c/frames.json
.venv/bin/python -I experiments/lrc03c/run_matched.py runs/143000.safetensors runs/tokenizer.json runs/replay03c
.venv/bin/python -I experiments/lrc03c/assess.py runs/replay03c runs/replay03c-score
~~~
