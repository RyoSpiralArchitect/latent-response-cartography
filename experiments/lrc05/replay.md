# LRC-05 ｜ 保存した行の読み方と検算

[計画](protocol.md) · [実装と照合範囲](execution.md) · [別計算の方針](checks.md) · [過去の記録の復元](revisit/README.md)

## 重みの要らない手順

この報告版のリポジトリ直下で Python 3.12 を使う。全データを読み、一時領域で派生ファイルを作り直す。計測機や非公開の資料への接続は使わない。

~~~sh
python3 -I -S experiments/lrc05/revisit/verify_revisit.py
python3 -I -S -m unittest discover -s experiments/lrc05
python3 -I -S experiments/lrc05/verify.py
~~~

計画、実行、別計算、[測定開始後の補助集計](square.md)の Git オブジェクトがある場合は履歴も照合できる。記録された時刻の整合性を見るもので、第三者の時刻証明を与えるものではない。合成データによる通し検査は実測と別に行える。

~~~sh
python3 -I -S experiments/lrc05/verify.py --history
python3 -I -S experiments/lrc05/synthetic05.py
~~~

出力を手元に残す場合は存在しない出力先を指定する。順に主集計、例示位置からの照合、補助集計。過去実験の再点検は別のディレクトリに置いた。

~~~sh
python3 -I -S experiments/lrc05/analyze05.py experiments/lrc05/data runs/score05
python3 -I -S experiments/lrc05/audit05.py experiments/lrc05/data runs/score05
python3 -I -S experiments/lrc05/details05.py runs/score05 runs/details05
python3 -I -S experiments/lrc05/square05.py runs/score05 runs/square05
~~~

## 重みから測る場合

[実行版](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/70d67e989a82073fac0025041b847f1b1ecf9ce0) の新しい Linux x86-64 作業ツリーで、[02の手順](../lrc02/attempts.md)と同じ依存ロック、重み、トークナイザーを使う。出力先は新規の runs/ 配下。旧確認試行や報告版のデータには混ぜない。前二行は対象の重みを使わない。最後の行は新規実測で、オフラインの検算には不要。別の機器での完全一致を保証しない。

~~~sh
.venv/bin/python -I experiments/lrc05/plan05.py runs/tokenizer.json runs/newplace05.json
.venv/bin/python -I experiments/lrc05/smoke05.py --width 512
.venv/bin/python -I experiments/lrc05/measure05.py runs/143000.safetensors runs/tokenizer.json runs/rerun05
~~~

## 単位と添字

- plane は0始まりの独立な乱数の組。frame は文脈枠。0〜3が群A、4〜7が群B。q または gap は問いの挿入語数。各枠の例示は1語挿入。axis は答えを分ける軸 u,w。edge は2点間で符号の変わる座標。両者が同じなのが cross、違うのが hold。
- 点0,1,2,3は順に (++),(−+),(−−),(+−) の四隅。点4,5,6,7は u+,w+,u−,w− の例示キー。辺0–1、2–3は u 方向、0–3、1–2は w 方向。表示する組・辺の順は数え上げ用で、距離順や成績順ではない。
- 条件 arm と割当 m、キー順 o は[計画](protocol.md)の通り。物理列は map と split が各8列、flat が4列。flat は w,m に対応する u,−m の値を使う。同じ入力に二つの読み方があるため、flat で両軸を合わせた「問数」は延べ数。対応を仮定しない対照2種で方向を表す数には、便宜上 map と同様の極性を当てた。
- 介入の番号は0始まり。pc は PC1、random と aligned は pc と同じ長さの対照、rest は残り全体、full は第3ブロック後の末尾状態全体、h2 と h7 は末尾の1ヘッド。

## 実測行

[data/run.json](data/run.json) は元の CSV の SHA-256、実行・環境、検査値と時刻を含む。pc1_sha256 は符号固定後の軸、vector_sha256 は各組の8点と直交対照方向を組番号順に連結した値。テンソルは行優先のリトルエンディアン FP64。direct の各行は組・枠・物理列群（単独は枠−1、3番目が BOS の有無）、未介入、全位置交換 u,w、続いて u の7交換、w の7交換の最大誤差。checks は組ごとの幾何、バッチ数、書き戻し、同量対照、単独での全交換の検査。

- [単独](data/solo.csv.gz)は1,536入力。[群A](data/panel_A.csv.gz)と[群B](data/panel_B.csv.gz)は各122,880入力。lo は logit(X)−logit(Y)、top は全語彙首位 ID、margin は1位と2位の logit 差、entropy は全語彙のエントロピー。
- u_, w_ は交換相手の決め方。distance は未介入の第3ブロック末尾の差の長さ、projection はその PC1 への符号付き射影、h2_length, h7_length は各交換による残差の移動量。js_pair は未介入の相手との全語彙 JS。
- さらにモード名の付く top と lo は交換後。js は交換前の自分、js_partner は交換前の相手と比較した JS。後者は単独のみ。中点の介入欄は空欄。JS と対数オッズの単位は nat。全 logit は保存しない。

## 保存行から再計算する20ファイル

| ファイル | 単位と用途 |
|---|---|
| [solo_edges](data/solo_edges.csv) | 単独と BOS付きの各辺。share は二乗距離比。単独首位、分布、しきい値を変えた場合の語条件。 |
| [solo_moves](data/solo_moves.csv) | 双方向の交換。stay は元の首位を保つ、arrive は相手の首位になる。元と相手が同じなら重複する。 |
| [responses](data/responses.csv) | 枠・軸・間隔・点ごとの F。map の binary, tops は4列での幾何上の候補との一致数。無指定の2中点は空欄。 |
| [assignment](data/assignment.csv) | 各組・間隔・軸・群の J と、対照の大きい方を引く D。D は枠内で引いた後に平均。 |
| [gates](data/gates.csv) | 軸も平均した96組と対応再抽出の区間。positive は平均が正の組数。 |
| [pairs](data/pairs.csv) | 組・間隔・軸・辺の全件。A1,A2,B1,B2 は両群両端の中央値。status は弱さ、対照、ばらつきの順で調べた最初の未達理由。A,B は各群での判定、replicated は両群の関係。leave_one の左から枠0〜7を除いた結果。robust は応答の安定性、candidate, case, retained は語条件も掛けた候補、再現、全除外後の事例。oriented は両端の応答が座標と合って再現したかを示す。 |
| [choices](data/choices.csv) | map のみ。1問ずつと、同じ例示列での四隅4問または既出キー2問を全て満たすかの別集計。 |
| [units](data/units.csv) | 組ごとの交換効果。down は名目上の正方向へのオッズが下がった問、flipped は二択の反転、changed は全語彙首位の交代、unchanged はどちらも不変。tied は介入前後どちらかの二択同点。pc_longer は PC1 成分の長さが直交成分より長い問。 |
| [effects](data/effects.csv) | 全96組の平均、件数の合計、組内中央値の中央値。E は未介入と介入後の J の差の半分。 |
| [heads](data/heads.csv) | E₇−E₂ の群と軸を合わせた組別の差を使う区間。 |
| [decision](data/decision.json) | 見立てごとの分母、候補、再現、全除外後の事例と組番号、支持または保留。cross は語条件を外して両軸の応答を合わせた件数。 |
| [screen](data/screen.csv) | 語条件と辺の向き別の通過・未達の内訳。endpoints は点の延べ数で、辺数の2倍が分母。 |
| [route](data/route.csv) | 同じ辺を両軸で比べる。cross_only は横切る場合だけ逆符号、hold_only はその逆。両軸で評価できない場合も残す。 |
| [ring](data/ring.csv) | 例示が使う座標を共通にして並べた8点別の F と選択。全ての符号は実際の F、abs は枠内で絶対値を先に取った量。 |
| [comparisons](data/comparisons.csv) | 同じ組での E の差の区間、対数オッズの絶対変化と JS の差。順序は first から second を引く。 |
| [leads](data/leads.csv) | 四隅の単独首位 ID ごとの点数。同じ点が属する辺は二つで、ここでは一度だけ数える。 |
| [surface](data/surface.csv) | 単独の語条件を変えた内訳。BOS は語条件にだけ使用し、文脈内の F は共通。 |
| [geometry](data/geometry.csv) | 単独と BOS付きでの移動量、全語彙 JS の中央値、首位の件数。辺数と方向別の数を分けている。 |
| [square](data/square.csv) | [四隅の分解](square.md)。組、軸、間隔、条件、群、成分別に、4枠で平均した値と先に二乗した値の平均。 |
| [products](data/products.csv) | 4成分ごとの二乗平均、同じ組と組を違えた場合の群間の積の平均、その差。frames は軸を含む延べ数。 |

## 図と検算の範囲

[作図コード](figure.py)は Matplotlib 3.10.6 を使う。リポジトリ直下で `python3 -I experiments/lrc05/figure.py` とすると、配置の模式図、[8点](data/ring.csv)と[対比](data/gates.csv)、[同じ点を両群に入れた場合](data/pairs.csv)の図を再描画できる。組、座標、例示の軸、間隔が等しい点は2辺に属するので、両方の行で同じ値を確認し、1点だけ描く。検算の一致は保存した数値と判定ファイルを対象とし、描画環境による画像の差を含めない。

[試験](test_tables05.py)で最初に BOS の識別子の比較が失敗した。表に書き出す直前の整数を CSV 読み込み後の文字列と比較していたためで、試験側を整数にそろえた。測定・集計の処理は変更していない。

## 2種類の再計算と最初の不一致

2026-12-26 19:17:31〜20:09:34 UTC、Linux x86-64 CPU で試行1が完了。実行時の作業ツリーは [70d67e9](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/70d67e989a82073fac0025041b847f1b1ecf9ce0)。実測が終わるまで固定した。計画とこの版は実測の前に GitHub でも照合した。[実行版のCI](https://github.com/RyoSpiralArchitect/latent-response-cartography/actions/runs/51995736636)は従来の実験の検算。05 の実測を CI では行わない。[別計算](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/a39995ce6f238143d26d882781fc921a6f0f2fbb)をローカルで作成したのは測定開始前、GitHub への反映は開始後。[補助表と四隅の分解](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/6f0b76bf890a5b11fb83a6e9fb51e5ebae057baa)は測定開始後、実測値の集計前。

- Linux で元の CSV を採点し、別計算で照合。24ファイルを移し、全ファイルの SHA-256 を照合した。3本の gzip は元の CSV に展開した内容も [run.json](data/run.json) と照合する。重みや機器内のパスは収録していない。
- Mac で最初に行った全20ファイルのバイト比較は `solo_moves.csv` で停止した。各表を残して比較すると、18ファイルが完全一致し、残り2表で違いは以下の5セルだけ。どれも [effects05.lengths](effects05.py) が読み出し後に計算した直交成分の長さ。モデルに加えたベクトル自体は [circuit05](circuit05.py) で直接計算済みで、この表示用の長さを使わない。入出力、F、J、交換後の値、JS、選択、区間、採否は全て一致した。
- 同一の浮動小数点数でも Python の `x**2` が `x*x` と末尾1単位だけ違う場合がある。例として組15では射影の絶対値 52.77127521009757 の二乗が Mac のべき乗で 2784.807487299858、Linux のべき乗と両機の乗算で 2784.8074872998586。二つの二乗の差の平方根を取るため、長さでの差は最大 2.31×10⁻¹⁴ となった。

| 表と行（見出しが1行目） | 列 | 保存した Linux の値 | Mac | 両機の乗算 |
|---|---|---:|---:|---:|
| solo_moves 1713, 1720 | step | 10.066109239304085 | 10.066109239304108 | 10.066109239304085 |
| solo_moves 2539, 2546 | step | 7.054625500378589 | 7.05462550037859 | 7.05462550037859 |
| units 4212 | median_step | 2.0512827912965084 | 2.051282791296508 | 2.0512827912965084 |

元の測定値、Linux の全表、事前の採点コードをそのまま残した。[照合の補足](rounding05.py)では、元の距離と射影から単独1,536方向と文脈1,152個の中央値（各256方向）を独立に計算し直す。実行機の採点値がその機器のべき乗で計算した値と全て完全一致することを確かめる。両表で rest の長さだけを乗算で表した別のコピーをメモリ内に作り、全バイトと[両機で一致したハッシュ](portable.sha256)を比較する。他の欄は置き換えない。元表には別に[全ファイルのハッシュ](evidence.sha256)がある。数値の許容幅は加えていない。

当初のバイト比較も要求する場合は `python3 -I -S experiments/lrc05/verify.py --native` を使う。上記の Mac では意図どおり失敗する。
