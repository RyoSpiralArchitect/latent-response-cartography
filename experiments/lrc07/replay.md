# LRC-07 ｜ どの情報をいつ使ったか、どこから再計算するか

## 保存行からの再計算

Python 3.12、標準ライブラリのみ。リポジトリ直下。計測時の仮想環境やネットワーク、重み、トークナイザーは使用しない。

~~~sh
D=experiments/lrc07
python3 -I -S -m unittest discover -s "$D"
python3 -I -S -m unittest discover -s "$D/words"
python3 -I -S -m unittest discover -s "$D/projection"
python3 -I -S -m unittest discover -s "$D/reuse"
python3 -I -S "$D/verify.py"
# 該当履歴を含むチェックアウトでは次も実行できる
python3 -I -S "$D/verify.py" --history
~~~

[検証器](verify.py) は、[配布物のハッシュ](evidence.sha256)、実測時の実装・環境、原表の非圧縮ハッシュ、列順、対応表、重複、許容差、実測の順序を照合する。出力先を一時ディレクトリにして、解読と集計を最初から行う。記録された採否、係数と選択の照合、派生表はバイト単位で比較する。履歴を付ける場合は、コミットの親子関係、実測直前の実装や制御表と現在のファイルとの一致、記録された時刻の順序を追加で調べる。時刻に第三者による証明はない。

### 07a ｜ 連続入力

- 旧表は [05の二つの群](../lrc05/data/) のみを読み、[再集計](revisit07.py)で [prior.csv](prior.csv) を生成した。ここでは単に大小を比較する。新規検査では 1e−7 nat を超える差を求める。
- 96組の [L の例示](frames.json) と [記号だけを U に替えた例示](marked.json)。2回の測定のうち [L](data/) と [U](marked/) で同じ labels.csv、actions.csv、連続入力のハッシュであることを要求する。labels は試行番号から組、枠、例示条件、割当とキー順を引く表。actions は各操作を構成する8方向の係数。repeat だけは正解の係数を使う。0本の場合を除き small と read は同一係数、半径上の移動幅が違う。
- [解読器](decode07.py) は各 output.csv の対数オッズ2個から predictions.csv の bit を出す。bit=+1 は正キーが X、−1 は Y、0 は保留。評価する入力の順序が既知で、割当が未知。ログの両端での二択の勝者も別々に記す。合成試験ではラベルを除いて実行する。
- [主集計](score07.py) は予測を保存した後に labels と結合し、例示列から正解を再構成する。summary.csv の分母は1手法・1条件につき1,536対、二択と首位なら3,072問。both は二択の両端正答、reverse は両端逆、leader は全語彙首位で正解した問いの数、silent は二択と首位が同じ対。split には一貫した正解がないため名目上の符号を使う。active.csv は方向を返した組に限る補助表。paired.csv は同じ列での対照との比較、groups.csv はその組別集計。
- [反転の比較](contrast07.py) は相対的な反転を指示できる設定で、4列1組ごとに一つの正誤を記録。[quartets.csv](quartets.csv) は組ごとの成功数（各4枠）。[contrast.json](contrast.json) の eight のキーは推定時の語彙、利用時の記号の順で2文字。marker_change は推定器を固定して記号 U から L を引いた変化量。共通分母32問に換算して区間を計算した。単列の判定に混ぜない。

### 07b ｜ 実在するキーの選択

- [計画](words/protocol.md)と[在庫](words/inventory.json)から、選択用と検証用の例示を再構成する。例示側は常に実在トークン。較正時だけ、問いのキー1位置を近接二点の連続入力または辞書そのもののトークンにする。適格判定には [単独入力](words/data/calibrate/solo.csv) を使う。
- [選択器](words/select_words.py) は単独と support.csv のみを読み、selected.csv を保存する。モデルや計画のモジュールを読み込まない。direction は辞書内で先のキーが正なら +1。returned=0 の場合には、復元は不成功、評価は固定した対0の1個目を正とする。blind は初めからこの規則を使い、選択を返した件数は0。
- [採点](words/score_words.py) は、[32組の選択用標本](words/data/pilot/)で採用した書式と、[検証用96組の選択](words/data/calibrate/selected.csv)を固定し、[評価の全候補](words/data/apply/test.csv.gz)から指定の行を取り出す。reading.csv は1行が同じ例示の二つの問い、groups.csv は組ごとの合計、summary.csv は全組。available は適格な対の中に正解が含まれたか、exact は対と向きの復元、foil は割当が一定でないもう一対の選択、top_both と top_reverse は全語彙で両端とも正答と両端とも逆の対の数。rank は2問の相対値を使う別の診断。
- [独立の数え直し](audit07.py) はほかの研究用コードを取り込まない。07a は二つの出力を望む ID と直接突き合わせる。07b は二点の差を先に取る代わりに、点ごとに符号をそろえてから引き、選択する対と向きを照合する。別の手順で既知の乱順を再生成し、評価用の map の対比を最初から数え、[内訳](audit/applied.csv)を保存する。元の測定と割当の設計は共通。

### 07c ｜ 辞書にない語での利用

- [計画](projection/protocol.md)と[候補の ID](projection/prepared/pool.json)に対応する[全450,816行](projection/prepared/scores.csv.gz)を使って、候補の射影値と各元キーへの類似度から[対の選択](projection/prepared/queries.csv)をやり直す。二つの語が異なる制約がある。各側の上位2件に絞り、1件目が衝突する場合も2組以上で比べる。同点は記録値の和を正確に比較してから ID 順で決める。埋め込みからの数値の計算にはモデルを使う。
- [採点](projection/score_projection.py)は07bの較正で選んだ対番号と向きを、両法の全候補で共有する。原表は [射影](projection/data/projection.csv.gz) と [近傍](projection/data/neighbor.csv.gz) に各24,576行。07b の test.csv と同じ列で、2回の問いで1行。shifted は選んだ番号だけをずらす。binary_reverse は二択の順序を逆にして数えるので、同点を自動的に成功にしない。二問の読出しには両側の差の半分で 1e−7 nat を超えることを要求する。二択・首位は実際の1回ずつの出力で判定する。
- [照合と内訳](outer07.py)は07bと07cの全群の near の各条件を、原表から別の方法で数える。07c は対照も含めて同様に照合する。例示の再現だけは07bの生成器を使う。[両法の一致と語形](projection/audit/breakdown.csv)の各層は near による区分。unique_near_keys は該当する組で near に使った異なる語の数。exact の内訳は補助の事後集計。表の単位は組、pair は1列2問、leader は首位の正答数、hit は二問の読出し。
- トークン文字列の再生成には固定版のトークナイザーを使う。次は結果と全ての原表がそろった版で行う。通常の検証は記録した ID の表示表を使うので、表示用の例と文字列の再確認にはこの追加手順が必要。全入力の往復は測定時に確認する。

~~~sh
D=experiments/lrc07
python3 -I "$D/words/example_words.py" runs/literal-examples --tokenizer "$T"
python3 -I "$D/outer07.py" runs/extra-examples --tokenizer "$T"
diff -r "$D/words/examples" runs/literal-examples
diff -r "$D/projection/audit" runs/extra-examples
~~~

### 07d ｜ 元の推定を使った書式の比較

- [計画](reuse/protocol.md)と[生成器](reuse/plan_reuse.py)は06eの new の推定、答え、旧ベクトルのハッシュを照合する。群 A の推定以外に、比較に使う特権的参照だけは真の係数を読む。[準備](reuse/prepared/)に係数表、587語に対する全内積、選んだ語の ID を保存。この内積から最大と最小の ID を再選択し、全ての入力テンプレートを再構成する。係数と例示の入力ベクトルそのものを作り直すにはモデル実測用の環境が必要。
- [原表](reuse/data/output.csv.gz)では匿名の試行番号と操作の名前だけが出力と一緒に渡る。07aと同じ解読器で両端の符号と予測を保存する。[採点](reuse/score_reuse.py)は初めてここで[ラベル](reuse/data/labels.csv)を使って匿名の番号を解く。割当を実際の例示から検算し、各読出しは2通りの数え方を照合する。1行が同じ列の2入力で、110,592行。短い列と埋め草つきの列で同じ推定、同じ例示の割当を使う。
- [判定](reuse/data/decision.json) は組当たり32問の分母にそろえて復元抽出し、対ごとの率は分母と分子を半分に戻して保存。binary は二択、leader は首位、hit は二問のうちどちらが相対的に X 寄りかから割当を当てた数。silent は二択と全語彙首位がそれぞれ二点で一致。interaction は short − padded を read について求め、そこから turn での同じ差を引いたもの。真の方向を使う場合は truth。実測時に元の06eの入力ベクトルのハッシュも照合した。
- [推定に利用した過去の列との接続](reuse/source_groups.py) は、[06eの推定器](../lrc06/rotation/estimate_rot.py)に当時の群 A の原表と適格条件を渡す。再構成した全成分の G と係数の一致を確認し、[群 A の選択の変化](reuse/audit/source.csv)を、改めて07d の組の結果と照合する。07dの応答を見る前に52組とその他を特定した[追加の記述集計](reuse/source-groups.md)。
- [事後の対応表](reuse/trace_reuse.py) は、同じ組、同じ例示のまま small の結果で区分し、別の操作の出力を数えたもの。small_read 列の silent は二択と首位の両方が一致した対。silent_hit はそのうち差の符号が正解と一致した対。groups_both_top は該当の対で一つ以上の両端首位正答があった組数。表示語は下記のトークナイザーで確認できる。

~~~sh
D=experiments/lrc07/reuse
python3 -I "$D/trace_reuse.py" runs/paired-example --tokenizer "$T"
for name in surfaces.json transitions.csv; do cmp "$D/audit/$name" "runs/paired-example/$name"; done
~~~

## 実行順

| 版 | 記録と、この版で行った測定 |
|---|---|
| [07a の計画](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/08f26f52332f4fddd544a374f6b86636d5513eef) | 旧表の再集計、2種の推定、2種の末尾記号、2・8入力と一問ごとの採否 |
| [07a の計測と採点コード](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/6c59029dcea58fb0e54dc4cd6e1f0e3af649f948) | L と U を同じ版で1回ずつ計測 |
| [07a の単列予測](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/3d04b1d3c5e5a2f1999610bbf13e47a550626e40) | どちらの判定も開く前に両方の予測を保存 |
| [07a の結果](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/6a4d38eed519a7ad4505d7da152e8f90f889bd68) | 全96組での採点と補助集計 |
| [07b の計画](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/671bac217f2c70d05d909fd25908799581c458be) | 語の在庫、書式と標本の選択、対照、採否 |
| [07b の測定と採点コード](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/903587e534e9b0955708f18973634d77fd1785be) | 32組の選択用標本を測定 |
| [07c の計画](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/33d607c3abda0886229b467e89e2b2c08eb02ec4) | 07b の選択用標本を測定中、採点前に追加の比較を決定 |
| [07b の書式を固定](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/08566ce0bda9bc5f1e804e8f071f3511442929b0) | 残り96組の単独と較正を測定 |
| [07b の利用先を固定](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/82c85ddfc44c8ce6054394e701de5b52acf93d85) | 96組でどのキーを使うかを記録した後に別枠で評価 |
| [07b の結果](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/c2947411d493437fa3940dfd23544e47dfeb6409) | 検証96組の結果と事前に決めた例 |
| [07c の測定と採点コード](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/53a7624c0b94400de2780e6258d1fd7ef5fb1cd4) | 入力埋め込みで候補を選ぶ。モデル応答は0件 |
| [07c の問いを固定](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/c47839e709161fdd043c164f24b79acdc30c90c3) | 2法の全候補を保存、表記上の重なりの内訳を決め、その後に07cの評価を実施 |
| [07c の結果](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/1355fac740e5209692bbe1b6649fbed830a77774) | 辞書外の語の比較と別手順の集計 |
| [07d の計画](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/1edbc83f840e3f3a1737663903c9f88b16360b00) | 07cまでの採点後、06eの別の係数を使う検査と停止条件を決定 |
| [07d の測定と採点コード](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/1c7df16947a63654706a037e5a7b1856aaabe5e2) | 応答を得る前に、係数を取り出し各語への射影を計算 |
| [07d の入力を固定](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/995402542c0c6e7b237b94c952c715f05372b964) | 短い書式と埋め草ありの書式で全221,184入力を測定 |
| [推定元での選択](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/a0aace046659e66fffe3a90c0a1d965bc7b5dcf4) | 07d の測定中に06eでの変化の有無を集計し、52・25・19組を区分 |
| [07d の単列予測](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/54e60a8da104b51f733fc4f88d4301840f7b61e4) | 正解と結び付ける前に全ての二問の判定を保存 |

## モデルから測る場合

各測定は上表の該当版を個別にチェックアウトして行う。リポジトリ直下で W と T に、ローカルの step143000 の重みと tokenizer.json の絶対パスを設定する。新しい出力先を使う。[依存ロック](../lrc00b/requirements.lock)と [実装のハッシュ](data/run.json) は06と同じ。Linux x86-64 CPU、Python 3.12.14。FP64、attention の softmax と回転周波数は FP32。未学習モデルの照合を先に行った。

~~~sh
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
D=experiments/lrc07
WDS="$D/words"
python3 -I "$D/smoke07.py"
python3 -I "$D/measure07.py" "$W" "$T" runs/new-07a
python3 -I "$D/measure07.py" "$W" "$T" runs/new-marked --swap
python3 -I "$WDS/smoke_words.py"
python3 -I "$WDS/measure_words.py" "$W" "$T" runs/new-pilot pilot
# 以降は該当する過去の固定コミットで、元の書式と選択を使用する
python3 -I "$WDS/measure_words.py" "$W" "$T" runs/new-calibrate calibrate
python3 -I "$WDS/measure_words.py" "$W" "$T" runs/new-apply apply
P="$D/projection"
python3 -I "$P/smoke_projection.py"
python3 -I "$P/prepare_projection.py" "$W" "$T" runs/new-queries
# 保存した queries.csv が版に含まれる状態でのみ測定する
python3 -I "$P/measure_projection.py" "$W" "$T" runs/new-projection
R="$D/reuse"
python3 -I "$R/smoke_reuse.py"
python3 -I "$R/measure_reuse.py" "$W" "$T" runs/new-07d-prep prepare
# 07dの入力を固定した版から全問を一度だけ送る
python3 -I "$R/measure_reuse.py" "$W" "$T" runs/new-07d run
python3 -I -S "$R/score_reuse.py" predict runs/new-07d runs/new-07d
# 予測を固定してから採点する
python3 -I -S "$R/score_reuse.py" score runs/new-07d runs/new-07d
~~~

選択から再試行する場合は新しい系列として、pilot の書式を固定した版で calibrate に進み、選択結果も固定してから apply に進む。既存の証拠は上書きしない。配布用の原表は一部 gzip -n で圧縮。図は [figure.py](figure.py) と Matplotlib 3.10.6 を使う。
