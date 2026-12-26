# LRC-02 の実行と検証

計画・候補・判定・実行コードを [b73b025](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/b73b0256fdeaa8c78239a1650cbaebf8253c44de) で固定し、観測前にリモートの枝と実行機の作業ツリーでこの版を照合した。[凍結時のCI](https://github.com/RyoSpiralArchitect/latent-response-cartography/actions/runs/50799694070) は合成データのテストと旧記録の検証を含む。モデルは CI では動かさない。

## 測定前

- LRC-01 のID抽出を再生成し、SHA-256 が保存された計画と一致した。LRC-00-B の確認も LRC-01 のモデル実行も繰り返していない。
- トークナイザーだけで設計した。最初の草案（分割0）で1文字を足した後の ID 列を調べると、NFC で文字自体が変わって単一IDになる例が候補表に9通りあった。例えば「Å」と「Å」。バイト列も一致するよう制限し、各対象候補に少なくとも2個の検査用断片がある分割5を採用した。ID 212 と断片136が結合記号となりキーの符号化に影響した2枠も全キー照合で修正した。[契約](contract.md)参照。モデル出力に基づく候補の選び直しはない。
- 実行機で38個のインストール済みパッケージのバージョン、依存ロックのダイジェスト、重み、トークナイザー、抽出 ID、全文の符号化、入力列のハッシュを照合した。ロックのパッケージごとの配布物ハッシュはインストール時の指定であり、実行時は各バージョンを検査する。合成データによる12テストは両マシンで通過した。

## 試行 1

2026-12-21 12:23:08〜12:32:41 UTC、[凍結版 b73b025](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/b73b0256fdeaa8c78239a1650cbaebf8253c44de)、Furnace の独立作業ツリー。Python 3.12.14、torch 2.12.1+cpu、CPU 8スレッド、FP64。出力182,720行、終了状態0、欠落・重複・除外なし。実測はこの1回。初期の語彙検査と合成試験はモデル観測を伴わない。

[実行記録](data/run.json)のダイジェストは[圧縮表](data/readouts.csv.gz)を展開した CSV が対象。展開した表の SHA-256 は db8702fa8775bb1881c8d29e7a9c808ef37aecbc62ce38e5f72b03557c173544。実行機で CSV、Mac で gzip から採点し、arms.csv、quartets.csv、transitions.csv、decision.json の4ファイルがバイト単位で一致。観測後に対応表、検算と図を追加した。補足実験の計画後、変更前の失敗例を比較する事後集計も別表に加えた。事前の採点コード、閾値、候補、判定は変更していない。

## 保存行からの再集計

リポジトリのルートから Python 3.12 標準ライブラリで実行できる。新しい出力先を使う。

```sh
python3 -I -m unittest discover -s experiments/lrc02 -v
python3 -I experiments/lrc02/verify.py
python3 -I experiments/lrc02/score.py experiments/lrc02/data runs/lrc02-score
python3 -I experiments/lrc02/cases.py runs/lrc02-score/cases.csv
python3 -I experiments/lrc02/recovery.py runs/lrc02-score/recovery.json
```

[verify.py](verify.py) は凍結ファイルと記録の[ハッシュ](evidence.sha256)、実行版、重複・欠落、比較内の入力差分と断片の均衡を検査する。凍結した採点器で集計表を作り直し、対応表と事後集計も生成してバイト比較する。さらに、保存した log p の差から主判定6量の点推定と獲得・喪失を独立に再計算する。JS は X、Y、その他に集約した下限と ln 2 の上限を照合する。全出力の分布そのものは保存しない。JS の厳密な再計算、語彙順位・首位の再測定にはモデルが必要。文章と図の見た目は自動検査しない。

## 重みからの独立再現

別のクリーンな Linux x86-64 の clone で同じ版を使う例。機種・ビルドによる末尾桁の違いはあり得る。保存済みの試行1と混ぜない。

```sh
git worktree add --detach ../lrc02-replay b73b0256fdeaa8c78239a1650cbaebf8253c44de
cd ../lrc02-replay
mkdir -p runs/wheels
python3.12 -m venv .venv
.venv/bin/python -m pip download --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.12.1+cpu' -d runs/wheels
.venv/bin/python -m pip install --require-hashes --find-links runs/wheels -r experiments/lrc00b/requirements.lock
base=https://huggingface.co/EleutherAI/pythia-70m/resolve/step143000
curl -fLsS "$base/model.safetensors" -o runs/143000.safetensors
curl -fLsS "$base/tokenizer.json" -o runs/tokenizer.json
.venv/bin/python -I experiments/lrc02/panel.py runs/tokenizer.json > runs/rebuilt.json
cmp runs/rebuilt.json experiments/lrc02/panel.json
.venv/bin/python -I experiments/lrc02/measure.py runs/143000.safetensors runs/tokenizer.json runs/replay
.venv/bin/python -I experiments/lrc02/score.py runs/replay runs/replay-score
```
