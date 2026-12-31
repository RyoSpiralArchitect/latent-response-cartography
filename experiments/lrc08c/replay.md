# 再計算と測定の記録

[報告](README.md) · [事前の計画](protocol.md) · [推移の定義](../lrc08b/tracing.md) · [位置の定義](../lrc08b/locations.md) · [表示と原表](../lrc08b/reader.md)

## 既存の記録を照合する

リポジトリ直下で Python 3.12 の標準ライブラリを使う。モデルとネットワーク接続は不要。通常の checkout では最初の3行。元のコミット履歴がある場合は最後の行で版の順も確認できる。

~~~sh
python3 -I -S -m unittest discover -s experiments/lrc08b
python3 -I -S -m unittest discover -s experiments/lrc08c
python3 -I -S experiments/lrc08c/verify.py
python3 -I -S experiments/lrc08c/verify.py --history
~~~

[検証器](verify.py) は、[証拠一覧](evidence.sha256)、[開始記録](data/start.json)、[終了記録](data/run.json)、入力、出力、旧データとの対応を照合する。終了記録中の sha256 は展開後の CSV の値。証拠一覧は配布ファイルのままで検査する。標準ライブラリによる幾何の検算では、8次元係数から割当軸と妨害軸への内積、直交残差、対照の軸、対応する角度と距離を求め直す。512次元での入力全体は測定時に [vectors.json](../lrc08b/vectors.json) との完全一致を要求した。

[前回5距離の集計](../lrc08b/lookback.csv)と[08の同じ角度で長さを替えた集計](previous/README.md)、08C の全派生表を一時ディレクトリで再計算してバイト比較する。推移の検証では、予定した65点または513点の格子から、異なる状態を挟む区間だけを二分し、未測定・予定外の点がないか調べる。再評価の行は、目盛り、二択の符号、首位、次点、候補外の ID と差の整合性を調べる。

[audit.py](../lrc08b/audit.py) はプロジェクト内の他の Python ファイルを読み込まずに、候補 ID と首位 ID から二分木、入口と出口、各側の変化と18対比を再構成する。復元抽出も一様乱数から添字を計算し、分散を二次モーメントから照合する。独立なのは計算法で、いずれも同じ測定原本を使う。全語彙での差と JS は計測時に集計した。全 logit は保存していないため、この二つを全50,304次元の分布から計算し直すには再測定が必要になる。

[停止と数値検査の検証](attempts.py) では、最初の試行の公開ログ、1枠の診断記録、最初の注意確率の相違と両向きの置換、7区間の精度差、予算の計算を調べる。非公開の途中の応答は通常の検証で使わない。試行が途切れた位置を途中のファイルから確かめる方法は [停止記録](../lrc08b/stopped/README.md) にある。

履歴を使う検査はコミットの親子関係、固定ファイルの内容、開始・終了時刻と採点順の整合性を調べる。外部の第三者による盲検を保証するものではない。

## 版の順序

| 版 | 記録 |
|---|---|
| [出発点](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/48c1e328fbc51d9d151d35b34fae645b0baf5892) | LRC-08 の四隅、5距離と既出3例 |
| [主計画](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/ad61c7451dafa778133fb837a51915e923e61ad7) | 保存済み5距離の探索と、競合する予想、10経路、18対比、停止条件 |
| [入力](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/e98bc7806bd2cd004725fd78e5e749919d1ac519) | ラベル、順序、座標、固定点と二分法。未学習モデルでの照合 |
| [08B の測定版](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/c21c87fc8acb2ed22c93fde7953a825c4865bedc) | 固定格子のハッシュ、採点、照合と予算を保存。この試行は実行中に停止 |
| [推移の記述](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/0fda20bf3a82150fa37740e6ada817f8fdf0d627) | 再入、首位の遅れ、候補外の競合、細かい格子との比較 |
| [補助集計](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/cfb8f86739abfc9d66501dda3713f7d14d7fe3fb) | 推移の実装、測定木と区間を別に復元する計算 |
| [表示](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/82526a2a2486d9ac60f918526a61ed047a2279c0) | 実測点をたどる表示と図の検査 |
| [位置の記述](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/0d9eca210bee96bbd85e1cdb772a74e37de81726) | 入口の位置の比較と4配置の区間の重なり |
| [座標計算](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/0fc233e6c6e5f58cc4383029dca775335e0fca62) | 位置とキーへの関係を表示し、同じ座標の4配置を照合 |
| [停止と数値検査の計画](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/5af9a3de25aa9fc2a40577a56d03ae26dabf71c8) | 08B は照合違反で終了。途中の応答は封印 |
| [08B-N の測定版](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/dd3e3c8b16137eb2b94a72beb3aea405343b493e) | 1枠の数値検査。課題の成績を出さない |
| [診断結果](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/20182c07ba226aa3072cdf539f74805d55650d87) | 停止した差の再現と精度による選択の違い |
| [08C の計画](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/2d966286e4f86cd34b93781838893958c22e030d) | 注意を FP64 にし、前回の精度でも7経路の始終点と全検出区間の4幅を確認 |
| [08C の測定版](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/d2b4b284509a95ea8f0be4b1f3acd05e7c445c1d) | 計算精度別の照合、入力の予算、集計と検査を固定 |
| [08C の原本](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/9a1dc13dd9d95358387a0f9b126d13141f1a1f26) | 採点に先立って開始・終了記録と14本のCSVを保存 |
| [集計](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/8726a7010f2eb2ab2cdcd16114490b5b4cce5a83) | 事前の18対比、補助集計、独立再計算 |

各試行の測定中、実行側の版は動かさず、進捗、稼働、終了状態だけを確認した。推移と位置に関する補助集計は08Bの実行中に決め、08Cでは測定前に固定済み。08C の開始前には08B-Nで組66の hold の一部の精度差が判明していた。全96組を主判定に使い、組66を外した点推定も示した。結果を受けて行う解釈は報告で区別する。

## 入力と件数

Pythia-70M の step143000。乱数種 208082000。Linux x86-64 CPU、8スレッド。モデル計算は FP64、回転周波数は FP32。08B の注意 softmax は FP32。08C はこの softmax を FP64 にしたものを本試行とし、別に旧設定で始終点と検出区間を照合した。ロックの38パッケージ、モデル実装、チェックポイント、トークナイザーを照合した。出力層の全50,304 ID を首位判定と JS の対象とする。

[入力](../lrc08b/inputs.json)と[事前の検査](../lrc08b/preflight.md)を参照。48トークンの例示を共有し、連続入力とコロンを足した全50トークンの最終出力を比較した。1枠に4配置。各列の m は割当の符号、o はキー順の符号。ラベルの m と中点の位置を表す m は別の量。frame は組内の枠、plane は方向を共有する組、cell は配置。推定係数がゼロの19組でも例示末尾の問いは両方とも同じ Rv として実際に計算し、全ての分母に含めた。active のみの表は分けた。

[測定記録](data/run.json) は 2026-12-31T13:53:37+00:00 から 2026-12-31T17:35:19+00:00 まで（UTC）。完了した08Cの回答位置を数えた。例示48トークンのみの前置計算は含まない。

| 内容 | 入力数 |
|---|---:|
| 共通65点と追加の固定点 | 5,477,632 |
| 二分で測った 222,343 点 | 444,686 |
| 22,453 区間の両側・両問を再評価 | 89,812 |
| 全文再計算 7,008 入力とその比較用の共有計算 | 14,016 |
| 注意 FP64 の計 | 6,026,146 |
| 旧精度で前回と共有する始終点 | 86,016 |
| 旧精度での4幅の再測定 | 359,248 |
| **総数 / 上限** | **6,471,410 / 7,659,728** |

二分と検出区間の費用の合計は 2N + 20K = 893,746 / 2,071,600。同じ注意 FP64 で全文を再計算した点の全 logit の最大絶対差は 7.3669e-11、二択と首位は全て一致。区間を再評価したときの L の最大絶対差は 3.8881e-11 nat。入力の配置誤差は追加の二分点を含め最大 1.1848e-15。旧精度での前回との L の最大絶対差は 1.3642e-12 nat、JS は 1.1921e-13 nat。いずれも事前の許容差内。

08C の実行前に、両方の試行に関係する合成テスト計39件を2環境で照合した。512次元の未学習モデルで、組66の hold の全経路を試した。未学習モデルで変化は検出されず、別に ray の目盛り1569を含む4幅を指定して旧精度で照合した。FP64 注意での最大 logit 差は約2.72×10⁻¹⁵。全3,840対を模した格子でも旧精度の表を加える前後で従来の集計が全て一致することを確かめた。

最初の合成テストで CSV の空行を重複行と一緒にしてしまい、検査が想定外の IndexError で止まった。学習済みモデルでの実行前に両者を分け、どちらも拒否するようにした。測定中に別途行った集計用の模擬試験では、生成した模擬データが別経路に共通な点で一致せず、検査が停止した。模擬データの生成を直して全件の推移を照合した。これらの試験の観測を実験に混ぜていない。

## 表の読み方

- [組ごとの値](data/groups.csv)、[対比](data/effects.csv)、[判定](data/decision.json) は事前の主判定。各書式で全96組を対応させて2万回復元抽出した。ci は個別区間、sim は18対比の同時区間。率の差は100倍でポイント差。hold の1組は8対で、他の書式の16対に対し半分のため、組ごとの分子と分母を2倍して再抽出の集計単位をそろえた。実際の対の数は増えていない。
- [共通65点](data/profile.csv) では binary と leader は一問ずつ、both と both_top は二問とも正答した対の数。reverse と top_reverse は両問の選択が逆。outside は候補外首位の問数。[比較](data/comparisons.csv) は同じ列の同じ側での選択の不一致数。正答率の差とは異なる。
- [各列の推移](data/trials.csv)、[変化した側](data/events.csv)、[座標](data/locations.csv) と再評価原表の対応は [読取り手順](../lrc08b/reader.md) に記した。[代表3例](data/examples.csv) は10経路の始終と変化区間の左右。推定方向が読めた77組のほか、推定ゼロ、前回の追跡群、四隅で D のみ、B のみの内訳を含む集計では区分が重なる。
- [成否の推移](data/episodes.csv) の entries と losses は区間数、returns は成功を失って再び成功した対の数。[経路](data/routes.csv) の AB などは途中を含めて成功を一度でも測った対の数。neither_alone は AB と AC のどちらでも成功しなかった対で、D での成功は条件にしていない。
- [両問の二択成功から首位まで](data/delay.csv) の within_episode は最初の二択成功が続く間に首位にも達した対。later_episode はいったん二択で外れた後に達した対。進み具合は入力の位置を示し、モデル内の処理時間とは関係がない。[半差と偏り](data/components.csv) は始点では二択不成功で途中で成功した対。difference は半差だけ、bias は偏りだけを置き換えて正解条件が成立、either は片方ずつどちらでも成立、together は双方の置換が必要だったもの。
- [区間と側](data/switches.csv) の brackets は検出区間数、changes は変化した側の総数。binary と leader は simultaneous を共有する。tiny_binary と tiny_leader は差の小さい変化の数。これらを除外していない。[直線による近似](data/secants.csv) の誤差と [入口の照合](data/matching.csv) の誤差は全長を1とした位置の差。[4配置](data/frames.csv) の single_4 は推移 01 が4配置でそろった枠、no_common はそのうち入口4区間が共通部分を持たない枠。
- [密度の点検](data/density.csv) の grid は指定分割で見える変化の数、refined は二分後の数。systematic と selected は抽出方法が異なり重複もある。extra は細かい格子だけで見つかった変化の数、with_extra はそれを含む対の数。

- [旧精度を使った始終の比較](data/endpoints.csv) の pairs は対、binary_changed と leader_changed は側別の不一致数。分母は pairs の2倍。max_abs_L と max_abs_JS は08C本試行と旧精度との比較。これに対し終了記録の max_abs_L と max_abs_JS は、旧精度での再測定と08の表との比較。
- [幅の比較](data/precision.csv) の changed は目盛り1の区間で変化した側の総数。首位と二択に重複がある。幅を広げると FP64 の両端が狭い区間の両端と異なり得る。その場合は different_fp64_ends に数え、残る eligible のうち、旧精度でも左右それぞれの選択が合う側が agreed、合わない側が different。「精度」には例示の共有と全文計算という違いも含む。[組66を外した値](data/drop66.csv) は各書式95組の点推定、all_96 が主判定の値。

[本集計の後に調べた内訳](after/README.md)は、選んだ例の二問の首位を一緒に照合した表と、同じ対で回転前後の成否を比べた表。[landmarks.py](landmarks.py) が確定済みの表と原本から作る。検証器はこれらも別に再計算する。

[順序を替えた比較](order/README.md)も事後集計。[order.py](order.py) が確定した各枠の例示を組み直して4トークンずつ照合する。arc の測定表、成否の推移、旧精度の4幅の表から5つの CSV を再計算する。08C の18対比の採否や測定には加えていない。

## 測定を再現する場合

08C の測定には表の [08C の測定版](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/d2b4b284509a95ea8f0be4b1f3acd05e7c445c1d)を使う。[依存ロック](../lrc00b/requirements.lock) に合う Python 3.12 と CPU 環境、ハッシュの一致する重みとトークナイザーのファイルを用意し、絶対パスを W と T に指定する。元の測定版の変更のない作業ツリーから、新しい出力先を使う。再測定した場合は別の試行として残す。

~~~sh
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
D=experiments/lrc08b
C=experiments/lrc08c
mkdir -p runs
python3 -I -S "$D/plan.py" runs/inputs08b.json
cmp runs/inputs08b.json "$D/inputs.json"
python3 -I -S -m unittest discover -s "$D"
python3 -I -S -m unittest discover -s "$C"
python3 -I "$C/smoke_c.py"
python3 -I "$C/measure_c.py" "$W" "$T" runs/new08c
~~~

原本を確定してから集計する。同じ測定版に全ての集計が含まれる。ラベルは CSV のまま、10経路と close、bridge、widths の原表は配布時に gzip -n -6 で圧縮してある。集計の入力は展開済みと圧縮済みのどちらにも対応し、二重に存在すれば停止する。

~~~sh
D=experiments/lrc08b
C=experiments/lrc08c
python3 -I -S "$D/primary.py" runs/new08c runs/tables08c
python3 -I -S "$D/describe.py" runs/new08c runs/tables08c
python3 -I -S "$D/audit.py" runs/new08c runs/tables08c
python3 -I -S "$D/locations.py" runs/new08c runs/tables08c
python3 -I -S "$C/widths.py" runs/new08c runs/tables08c
~~~

停止した版と別の数値検査は上の手順には必要ない。両方の実装は保存してある。08B-N の再測定には、表の [08B-N の測定版](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/dd3e3c8b16137eb2b94a72beb3aea405343b493e)で同じ環境変数を設定し、以下を使う。出力には選択した ID や課題の正答率を含めない。

~~~sh
python3 -I experiments/lrc08b/precision.py --smoke
python3 -I experiments/lrc08b/precision.py "$W" "$T" runs/new08bn
~~~

公開表から図を作るときは報告を含む版と Matplotlib 3.10.6 を使う。画像の描画環境による差は表の照合から分けている。

~~~sh
python3 -I experiments/lrc08c/display.py --figures runs/figures08c
~~~
