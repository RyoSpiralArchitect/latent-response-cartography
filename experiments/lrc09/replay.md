# LRC-09　記録と再計算

本番の測定は [計画](https://github.com/RyoSpiralArchitect/latent-response-cartography/blob/a4c555dd85cb008ccdcdde49d9a652ec0a0cc1a3/experiments/lrc09/protocol.md) と [入力・採点・監査](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/5f95ffcdd6246d49ca1345824d33a83cb90675e3/experiments/lrc09) を順に保存してから行った。[測定前の検査](preflight.md) と [コミット一覧](timeline.json) を参照。GitHub にあるのは照合と再集計のための記録で、全語彙の logit やモデル本体は含めていない。

## 保存した値から検査する

リポジトリのルートから、Python 3.12 で実行する。標準ライブラリだけを使い、外部サービスや学習済みモデルには接続しない。

```sh
python3 -I -S -m unittest discover -s experiments/lrc09
python3 -I -S experiments/lrc09/verify.py --published
# To check the order and identity of the actual commits in a full clone:
python3 -I -S experiments/lrc09/verify.py --published --history
```

[固定資料](frozen.sha256) と [公開時に追加した資料](evidence.sha256) のハッシュとファイル範囲を確認する。検証器は各原表の行順・個数・ID・有限性・比較回数・照合限界を調べる。確認できるのは保存した出力から先である。全語彙の首位や JS がモデルの計算から正しく得られたことを原表だけで独立に証明することはできない。探索と設計のシミュレーション、トークナイザの往復検査、未学習モデルの試走、図の描画を CI で再実行することもない。

- [語の選択](select09.py) は、候補の続き、首位と2位の差、余弦、JS から、採用されなかった候補も含めて選び直す。
- [独立採点](audit09.py) は両方の鍵の実際の割当から半差の向きを決め、[係数の検査](audit_fits09.py)、[地図の作り直しと採否](audit_maps09.py)、[補助集計](audit_details09.py) を行う。FIND の回帰の係数をそのまま信じず、残差と全ての説明変数の直交性を点検する。3つの地図の選択、票、両端の対、二つの関門、五つの区間と読みを照合する。一次データの読み込み、幾何の表、一覧生成は共通である。
- `--history` は設計時の親、測定に使ったツリー、段階間の親子関係、各測定開始時にその段階の結果が未収録だったこと、原表保存時と判定保存時のファイルを照合する。

## 表の単位

| 場所 | 一行が表すもの |
|---|---|
| [solo/solo.csv.gz](data/solo/solo.csv.gz) | 開始トークンの有無と候補 ID。綴りはトークナイザの文字列を JSON として格納。Ġ は先頭の空白 |
| [solo/cosines.csv.gz](data/solo/cosines.csv.gz) | 続きの条件を満たした全候補の一対。全体・上位30・上位8方向の余弦 |
| [solo/same.csv.gz](data/solo/same.csv.gz) | そのうち続きが等しい一対。全語彙にわたる JS（nat） |
| [solo/selection.json](data/solo/selection.json) | 四つ組を採用順に列挙。各組は V、W、U、U′ の ID |
| [solo/distances.csv.gz](data/solo/distances.csv.gz) | 採用語の一対。開始トークンなし・ありの JS |
| [solo/places.csv.gz](data/solo/places.csv.gz) と [keys.csv.gz](data/solo/keys.csv.gz) | 各採用語・鍵の30座標、各鍵と採用語の二つの余弦 |
| [find/responses.csv.gz](data/find/responses.csv.gz) と [confirm/responses.csv.gz](data/confirm/responses.csv.gz) | 同じ鍵の組・文脈・問いに対する2本の一覧。X 対 Y の logit 差2個、全語彙での首位2個、両分布の JS |
| [find/locked.json](data/find/locked.json) | FIND の関門、地図の選択と係数、比較対と補助集計の固定値 |
| [find/map.csv.gz](data/find/map.csv.gz) | 四つ組の採用順に V・W・U・U′ と並べたときの語の通し番号 i、j（0始まり）と3枚の地図の投票の重み。単純な一致率はこの重みに変換する前の値 |
| [confirm/decision.json](data/confirm/decision.json) | 関門、5つの区間（点推定、下限、上限）、判定、補助集計。T・O・S と一致率は百分率、Δ はポイント。JS は nat、余弦は無次元 |
| [confirm/ends.csv](data/confirm/ends.csv) と [bins.csv](data/confirm/bins.csv) | FIND で選んだ対ごとの一致率と、全対の重みを20段に分けた値 |

## 実行環境と段階の順序

新たなモデル応答を得る手順と上記の再集計は別である。再現実験には新しい作業場所を使用する。登録した測定を延長したり再採点の際に測り直したりしない。

- Linux x86-64 CPU、Python 3.12.14、[依存ロック](../lrc00b/requirements.lock) の全38件。Pythia-70M の step143000 とトークナイザは [計画の SHA-256](protocol.md#順序規模環境) に一致するファイルを別に用意する。計算の実装は [07c](../lrc07/projection/data/run.json) と照合する。
- `W`、`T` はそれぞれ重みとトークナイザへの絶対パス。`D=experiments/lrc09` とする。環境変数は `OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1`。以下の処理は出力先を上書きしない。

```sh
D=experiments/lrc09
python -I "$D/plan09.py" "$T" runs/roundtrip
python -I "$D/smoke09.py" "$T" runs/random
python -I "$D/validate09.py" "$W" "$T" runs/worlds.json
python -I "$D/rehearse09.py" "$W" "$T"
```

学習済みモデルを用いる場合は [コミット一覧](timeline.json) で `prepared`、`solo`、`find` に記録した3つの時点の独立したクリーンな作業場所で、順に `python -I "$D/measure09.py" STAGE "$W" "$T" runs/NEW` を使う。`STAGE` はそれぞれ `solo`、`find`、`confirm`。各回とも直前までの確定済みの入力と選択を使う。直前の結果も再生成する場合は、その原表、採用語と地図を自分の実験のものに固定し、実行元の履歴を分ける。`runs/NEW` から保存するのは `start.json`、`run.json`、後者の `sha256` に列挙した出力だけである。

採点だけを再生成するには、学習済みモデルの計算を省き、保存済みの行を使える。ロック済みの NumPy を使って次を実行する。出力先は比較用の新しいディレクトリにする。CONFIRM では公開済みの FIND の係数と地図を参照する。

```sh
python -I "$D/score09.py" find runs/replay-find
python -I "$D/score09.py" confirm runs/replay-confirm
```

設計時の読み直しとシミュレーションを確認する場合は、ロック済みの環境で `python "$D/stock09.py" "$T"`、`python "$D/lookback09.py" "$W" "$T"`、`python "$D/power09.py" "$W" "$T" 100`。これらが読むのは保存値と入力埋め込みまでで、モデルを通した新規測定はしない。

## 二語と一覧を見る

[閲覧ファイルの生成器](reader09.py) は、[画面のひな型](viewer09.html) に公開済みの表から必要な値を埋め込む。リポジトリのルートから次のどちらかを実行し、できた HTML を手元のブラウザで開く。通信は不要。出力先は新しいファイルを指定する。

```sh
mkdir -p runs
python3 -B -I -S experiments/lrc09/reader09.py runs/words.html
# Optional, with the original tokenizer for additional readable labels
python3 -B -I -S experiments/lrc09/reader09.py runs/labeled.html --tokenizer "$T"
```

- 既定では入力語とその続きに綴りが付き、鍵や答えなどは ID で表示する。指定したトークナイザのハッシュが一致すれば、例示に登場する語や実際の首位のうち表示できるものにも綴りを付ける。␠ は先頭の空白。入力の見出し語・答えはすべて空白付きで、表示では省く。
- 最初の二つのボタンは FIND で選んだ近い対と遠い対。語を選び直すと自由選択に移る。各マスは CONFIRM の鍵の組で、番号は原表と同じ192〜383。矢印キーでも移動できる。一致率は①の A と②の B、①の B と②の A を両方比べた割合。
- 「予測」はもう一方の文脈での残り367語の側から計算した票の符号。「側」は同じ文脈における補正後の相対位置。どちらも1が鍵1側、2が鍵2側。半差と二択に使う値は補正前の対数オッズ。首位は全語彙のうち X、Y またはそれ以外のトークン。12行を展開すると入れ替えた4か所を確認できる。
- 表示前に、予測の全体の的中率と80対の各一致率を保存値と照合する。選んだ一対・一文脈の表示は記録を読むためのものである。個々の対についての検定はしていない。

## 採点後の数値確認

[別計算](crosscheck09.py) は判定を保存した後に加えた照合用の処理。FIND で選んだ数えた地図について、語と鍵の ID から二つの段階を読み直し、文脈ごとの最小二乗を元の長方形行列から特異値分解で解く。語ごとの係数、全対の重み、CONFIRM の的中率を照合する。閲覧ファイルも指定すると、FIND と CONFIRM の側および予測の符号それぞれ141,312件を一件ずつ比べる。NumPy 2.2.3 を使う。

```sh
python3 -I -W error experiments/lrc09/crosscheck09.py --viewer runs/words.html
```

最初に macOS でこの別計算を試したとき、NumPy の行列積がゼロ除算・オーバーフロー・無効値を警告した。そこで同じ積を添字ごとに足し、警告と浮動小数点例外をエラーとして計算し直した。非有限値はなく、初版と修正版、公開表から復元した符号は全件一致。保存した係数との差は最大約1.01 × 10⁻¹³、投票の重みとの差は約8.53 × 10⁻¹⁴ だった。警告の発生源は特定していない。Linux での登録済みの採点と判定には変更がない。

## 図を描き直す

[図の生成器](figure.py) は `data/confirm/` の CSV 2点と判定表だけを使う。描画はモデルの環境から分け、Matplotlib 3.10.6 と付属の DejaVu Sans を使用した。PNG のバイト列は描画環境によって変わりうる。

```sh
python3 -I experiments/lrc09/figure.py runs/figures09
```
