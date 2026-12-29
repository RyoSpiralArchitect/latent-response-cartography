# LRC-06 ｜ 再計算と測定記録

[単独の距離選び](pilot.md) · [二つの例示の識別](protocol.md) · [列数と丸め](resolution.md) · [未知の方向の復元](rotation/protocol.md) · [三つの役割](roles/protocol.md) · [一式置換](transfer/protocol.md)

## 重みのない環境

リポジトリ直下で Python 3.12。保存値から再計算する。依存ライブラリ、モデル、ネットワーク、既存の作業ディレクトリは不要。履歴の照合だけは下記のコミットを含むチェックアウトで行う。

~~~sh
D=experiments/lrc06
python3 -I -S -m unittest discover -s "$D"
python3 -I -S -m unittest discover -s "$D/rotation"
python3 -I -S -m unittest discover -s "$D/roles"
python3 -I -S -m unittest discover -s "$D/transfer"
python3 -I -S "$D/verify.py"
# フルクローンでは上の検証の代わりに次も使える
python3 -I -S "$D/verify.py" --history
~~~

[検証器](verify.py) は各原表の非圧縮 SHA-256 と [配布物のハッシュ](evidence.sha256)、実行環境、行順と数、単独出力の辺間一致、各条件の組合せ、キャッシュ検査の範囲、座標の制約を検査する。派生表は別ディレクトリに作り、全バイトを照合する。ハッシュだけからモデルの計算が正しいと証明できるわけではない。

- 06a の距離選択を再実行する。06b の主計算は二点を引いてから向きをそろえる。[別の計算](audit06.py) は例示キーの3位置後に置かれた答えを読み、各点で対比を取ってから引く。両方で全辺の対比、両群の判定、各枠除外、適格数、2万回の再抽出の区間と採否を照合する。例示テンプレートの生成と保存された測定値は共通。
- 06c は[復元関数](rotation/estimate_rot.py)に正解や9本目を渡さず、係数をファイルにする。[採点](rotation/score_rot.py)時に d, e, z と9本目を読む。全推定成分を例示のスロットから再構成し照合する。合成試験では正解ファイルを退避して推定し、9本目だけ両端を逆にしても係数ファイルが変わらないことも検査する。
- 06d は [配置表](roles/inventory.json)に従って8条件を再構成し、各点で対比を取る方法とも照合する。06e は06cと同じ計算を実行し、対応するパネルで単独の観測、真値と幾何のハッシュが06cに一致することを確かめる。
- Git 履歴の検証は記録された時刻、親子関係と該当バージョンにおけるファイルの内容を調べる。時刻に第三者の証明はない。実際に出力を見た時刻の証明にもならない。

### 版と順序

| 段階 | 固定した内容 |
|---|---|
| [06a](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/f543dd87eebc604f55d59f673d7a827f1b9cc834) | 距離選びの規則と実測コード |
| [06b の計画](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/9e7ad4697643955aec85fc2624ddae5da2750b0a) | 06a の記録、配置、規模、対照、判定 |
| [06b の実行](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/05d7f40d6a167480ea8aef40dd131ed5fc80c951) | 測定、主集計、試験 |
| [06c の計画](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/21aebfb461919b06e4b207023eb2f5276a5b2bf2) | 回転した配置と判定、06b の検算 |
| [06c の実行](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/9d966733cc9f6aa1be29b4d2bc96fd8b911afb5e) | 測定、推定、採点、試験 |
| [06b の補助集計](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/bfa7a0ac4dd919a1e4f02c400911438e3e4f144d) | 予算と丸め、両近距離の照合 |

06c の計画・実行と 06b の補助集計の3版は06bの走行中、完了前に別の作業ツリーで固定した。走行中には進捗、実行環境と出力先のサイズのみを確認した。06b の定義、実行中の作業ツリー、主判定には変更を加えていない。

| 段階 | 固定した内容 |
|---|---|
| [06c の推定](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/01f4bbd860ad724a7b4f4713a1330ee3d8220a89) | 係数を採点前に分離 |
| [06d の計画](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/e6a3cc866640799f7779a0c0c878214aaa0c5c2c) | 語彙を役割ごとに替える八条件と比較の規則 |
| [06d の実行](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/bcef23d2c946ff0e9ae58699814d038063fbd96d) | 測定と集計、試験 |
| [06e の計画](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/78be819dc6b51cfc036f8156e0df96a9195492c6) | 一式置換と別の96組での再検査 |
| [06e の実行](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/0e9b0e31b570747b6b8f4c327ead5995d7b6a105) | 両パネルの計測、推定、採点、試験 |
| [06e の補助集計](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/84ac4a369edfbfc7a678a6767061af297af33469) | 課題中も全列で選択が同じ成分の内訳、測定中に追加 |
| [06e の推定](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/3021285853d3da5e9ad78b970d4e0c5304dfeb13) | 採点前に両パネルの係数を固定 |

06d は06bを読んだ後、06e は06cを読んだ後に追加した。06e の置換方法は06d の走行中に固定した。判定に使う推定器と閾値を06cから引き継いだ。

## 行の読み方

- [06a](pilot/solo.csv) と [06b](data/solo.csv) の単独入力は辺ごとに1行。pos, neg は変わる座標の正と負の点番号。gap は次点との差。点を共有する2辺で値が一致する。06c の [単独入力](rotation/data/solo.csv) は j=0…7 が既知の測定方向、8が検査専用の z。
- [06b の文脈原表](data/context.csv.gz) は1入力1行。plane と frame は0始まり、枠0〜3が A、4〜7が B。axis と arm は例示条件。k は辺長を R×2⁻ᵏ としたときの指数。lo は L、top は首位、margin は次点との差。map の js_u, js_w はその方向の相手と比べた JS で、ほかの条件は空欄。物理列で1回だけ測る flat は w の列を u の m 反転として参照する。
- [辺別](data/edges.csv) の Gc と Gr はそれぞれ辺を横切る軸ともう一方の軸での符号付き対比、Uc と Ur は絶対値の平均。success は両群の軸と正の符号の一致、stable はそれが元と全ての1枠除外でも続くこと。split は名目上の軸の一致、split_positive は符号も正の場合。same_binary, same_top, close は各辺、各列の両端で一致した件数（各64対）。unchanged は三つとも64の辺、strict はさらに全列で通常 ID と首位差も満たす辺。single は群内16回の1列比較で軸が合った数。
- [要約](data/summary.csv) は all、単独適格 eligible、二つの近距離に共通の適格辺 common、課題出力でさらに絞った unchanged と strict。[一問の成績](data/choices.csv) は map 全点を1回ずつ、組・距離・間隔・群ごとに128問で数える。辺の数と分母が異なる。[列数と精度](data/resolution.csv) の inputs は1辺・1群での入力数、[同じ辺の追跡](data/trace.json) の paired は辺×群。
- [06c の対](rotation/data/pairs.csv.gz) は両端の L と首位を1行に記録。[推定値](rotation/data/estimates.csv) の G は不適格なら0で、weight は単位化後の成分。[真の係数](rotation/data/targets.csv) は別ファイル。[組別](rotation/data/groups.csv) の A_cos は推定と d、A_split は対照と d、A_advantage は両者のうち後者だけ絶対値にした差。between は2群で得た推定どうしの内積。z_sign は新しい方向への射影の符号、z_response は群 B での応答符号の予測。両方とも推定には群 A だけを使用。

- [06d の文脈原表](roles/data/context.csv.gz) の code は左から答え、末尾記号、その他のトークン。[条件別](roles/data/summary.csv) は1行1条件・1集合。[移動](roles/data/switches.csv) は成功する辺が両方・元だけ・置換後だけ・どちらでもないの順。両端の条件だけで split を測った。[各役割の寄与](roles/data/effects.csv) は他の二役を固定した4通りの増減の和。
- 06e の [対応する96組](transfer/data/paired/) と [新しい96組](transfer/data/new/) の行は06c と同じ定義。[変化](transfer/data/change.json) は対応する組から06cを引いている。採点を再実行する場合は出力先と推定済みの係数のディレクトリを同じにする。

## 重みから測る場合

各測定は表の「実行」の版を独立の清潔な作業ツリーに用意する。06a は「06a」の版。[環境ロック](../lrc00b/requirements.lock)を満たす Linux x86-64 CPU、Python 3.12.14。既存の step143000 の重みファイルと tokenizer.json を W, T に絶対パスで指定する。ハッシュは [06a](pilot/run.json)、[06b](data/run.json)、[06c](rotation/data/run.json)、[06d](roles/data/run.json)、[06e](transfer/data/run.json) に記録。トークナイザーから配列を再生成し、保存した全 ID と比較する。出力先は未使用の runs/ 配下。ダウンロードは行わない。CPU、ライブラリの違いによる丸めの差は別記録にする。

~~~sh
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
D=experiments/lrc06

# 各該当版で実行
python3 -I "$D/pilot06.py" "$W" "$T" runs/new-06a
python3 -I "$D/smoke06.py"
python3 -I "$D/measure06.py" "$W" "$T" runs/new-06b
python3 -I "$D/rotation/smoke_rot.py"
python3 -I "$D/rotation/measure_rot.py" "$W" "$T" runs/new-06c
python3 -I "$D/roles/smoke_roles.py"
python3 -I "$D/roles/measure_roles.py" "$W" "$T" runs/new-06d
python3 -I "$D/transfer/smoke_transfer.py"
python3 -I "$D/transfer/measure_transfer.py" "$W" "$T" runs/new-06e
~~~

旧版の runs/ のうち数値ファイルと run.json だけを移せば、報告版で集計できる。アーカイブの場合は入力ディレクトリを 各段階の data に替える。

~~~sh
D=experiments/lrc06
python3 -I -S "$D/analyze06.py" runs/new-06b runs/tables-06b
python3 -I -S "$D/resolution06.py" runs/new-06b runs/tables-06b
mkdir runs/tables-06c
python3 -I -S "$D/rotation/estimate_rot.py" runs/new-06c runs/tables-06c/estimates.csv
python3 -I -S "$D/rotation/score_rot.py" runs/new-06c runs/tables-06c/estimates.csv runs/tables-06c
python3 -I -S "$D/roles/score_roles.py" runs/new-06d runs/tables-06d
python3 -I -S "$D/transfer/score_transfer.py" estimate runs/new-06e runs/tables-06e
python3 -I -S "$D/transfer/score_transfer.py" score runs/new-06e runs/tables-06e

# この補助集計は報告版の原表と係数を使う
python3 -I -S "$D/transfer/unchanged.py" runs/unchanged.csv
~~~

原表の圧縮には gzip -n を用いた。図は [figure.py](figure.py) と Matplotlib 3.10.6 を使う。確認のための未学習モデルと別バッチ・全文計算は入力数に加算しない。
