# LRC-02X ｜ 実行記録

[親の報告 f47e32e](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/f47e32e39d335bde873a35977e96d8ef1c43f238/experiments/lrc02)の診断を見て設計した探索。観測前に[追加測定の計画とコード ed33ecf](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/ed33ecff242b3913abfbc82907c6dac5133627f5/experiments/lrc02x)を公開し、リモートの枝、実行機の commit と tree が一致することを確認した。[同版の CI](https://github.com/RyoSpiralArchitect/latent-response-cartography/actions/runs/50803407073) は重みを使わない。

## 配置の作成と試行

最初の生成作業は一時作業ディレクトリから親のモジュールを参照できず停止した。作業用の参照を直した。配置の生成はトークナイザーだけで行った。Mac と Furnace で合成テスト5件を通過。実行機で配置を再生成し、frames.json、全入力のハッシュ、重み、トークナイザー、依存ロックのハッシュ、38パッケージのバージョンを照合した。親の測定と旧確認は繰り返していない。

試行1は2026-12-21 12:44:59〜12:53:12 UTC。Furnace の独立作業ツリーで Python 3.12.14、torch 2.12.1+cpu、CPU 8スレッド、FP64。84,480入力で終了状態0。実測はこの1回で、欠落・重複・除外なし。展開した観測表の SHA-256 は c13c580ee505207b534ef389e6d9edb8b452bdb6838cf41b7fb5439197f35bcc。

[実行メタデータ](data/run.json)の readouts_sha256 は[圧縮表](data/readouts.csv.gz)を展開した CSV が対象。ヘッダは [LRC-02 と共通](../lrc02/panel.py)。k は枠番号、family は候補と直前トークンの種類、arm の最後の2要素は例示の先頭 P/Q と問いの末尾 P/Q。m は P の割当、o はキーの提示順。d0〜d7 が D1〜D8。lo は X 対 Y の対数オッズ。js は同じ例示・キーで P と Q を比較し、Q の行だけに保存した。

[凍結した採点器](analyze.py)で実行機の CSV と Mac の gzip からそれぞれ集計し、[cells.csv](data/cells.csv) と [summary.json](data/summary.json) をバイト比較した。cells.csv は P と Q を横に並べた4,224行。single の行では片方が例示に一致し、もう片方は例示にない。single の対応比較ではテスト側の断片を固定して、first だけ違う2行を突き合わせる。

[方向の集計](directions.py)は測定開始後、出力を開く前に追加した。凍結集計を読んだ後、同じ表に各問の正答の首位数と順位・対数確率の中央値を加えた。契約外の記述であり、[表](data/directions.csv)を凍結集計から分けた。凍結した条件、入力、実行・採点コード、親の判定は変更していない。

## 保存した観測からの検算

Python 3.12 の標準ライブラリを使い、リポジトリのルートで実行する。出力先には新しい名前を使う。

~~~sh
python3 -I -m unittest discover -s experiments/lrc02x -v
python3 -I experiments/lrc02x/verify.py
python3 -I experiments/lrc02x/analyze.py experiments/lrc02x/data runs/lrc02x-score
python3 -I experiments/lrc02x/directions.py runs/lrc02x-score/directions.csv
~~~

[verify.py](verify.py) は[ハッシュ](evidence.sha256)、実行版、重複・欠落を検査し、3ファイルを再生成して照合する。さらに、提示した例示から答えを取り出し、保存した log p を比べて56個の合計値を検算する。単独首位は保存した出力 ID と照合する。JS は X、Y、その他にまとめた下限から ln 2 までの範囲を確認する。全語彙の分布は保存しない。JS の厳密な再計算、首位や順位の再測定にはモデルが必要。

## 独立した再実行

別のクリーンな Linux x86-64 で、[親の環境構築](../lrc02/attempts.md)と同じ依存ロック、重み、トークナイザーを使う。次の版の作業ツリー内で、親の手順の環境構築とダウンロードのみ行い、測定にはこちらを使う。別機種、別ビルドでは末尾桁が異なる可能性がある。

~~~sh
git worktree add --detach ../lrc02x-replay ed33ecff242b3913abfbc82907c6dac5133627f5
cd ../lrc02x-replay
# Set up .venv, runs/143000.safetensors and runs/tokenizer.json here.
.venv/bin/python -I experiments/lrc02x/cross.py runs/tokenizer.json > runs/rebuilt.json
cmp runs/rebuilt.json experiments/lrc02x/frames.json
.venv/bin/python -I experiments/lrc02x/collect.py runs/143000.safetensors runs/tokenizer.json runs/replay-x
.venv/bin/python -I experiments/lrc02x/analyze.py runs/replay-x runs/replay-x-score
~~~
