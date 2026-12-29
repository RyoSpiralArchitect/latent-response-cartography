# 再計算と測定の記録

[問いと結果](README.md) · [事前の判定](protocol.md) · [記述集計の決め方](secondary.md)

## データから計算する

リポジトリ直下で Python 3.12 の標準ライブラリのみを使う。モデル、認証情報、ネットワーク接続は不要。通常の checkout では最初の2行。元の履歴がある場合は3行目でも版の順を確認できる。

~~~sh
python3 -I -S -m unittest discover -s experiments/lrc08
python3 -I -S experiments/lrc08/verify.py
python3 -I -S experiments/lrc08/verify.py --history
~~~

[検証器](verify.py) は、[証拠一覧](evidence.sha256)、実行環境、入力と出力のハッシュ、計測の行数、全96組の構成を検査する。07d の照合対象は24,576対。原表から匿名の予測を作り直し、全ての派生表と判定を一時ディレクトリで再生成してバイト比較する。独立の [audit08.py](audit08.py) も実行する。こちらはプロジェクト内の他の Python ファイルを import せず、割当の符号、実際の ID の一致数、81行の対比の点推定、24対比の個別区間・同時区間を別の式と抽出手順で照合する。主解析は choices、独立確認は一様乱数から添字を直接計算する。

~~~sh
python3 -I -S experiments/lrc08/audit08.py
~~~

追加の --history は親子関係、計画・測定・予測・採点の各版とファイルの内容、Git のコミット時刻と測定の開始・終了記録を照合する。これは記録同士の整合性の確認で、外部による盲検の保証はない。履歴の浅いチェックアウトを使うCIでは通常の検証を実行する。

## 表の読み方

- [inputs.json](inputs.json) と [vectors.json](vectors.json) は刺激の生成パラメータ、表のハッシュ、連続入力のハッシュ。名目上の m と h は推定に成功した77組に適用する。残る19組は全て Rv。表の zero は推定失敗を無視した成績に置き換えないために残す。
- [run.json](data/run.json) は測定時の版、依存ロック、精度、重み、時刻、入力件数、キャッシュを使わない計算との最大差を持つ。sha256 は各 CSV を展開したバイト列についての値。[証拠一覧](evidence.sha256) は保存したファイルのままで照合する。
- [labels.csv](data/labels.csv) の trial が同じなら例示、正負の割当、正解の語は同じ。0〜6143 は07dと共通。6144〜9215 は fresh。plane は組、frame は枠。**ラベル表の m は割当の符号**で、幾何を表す inputs.json の中点係数 m とは異なる。o はキー順の符号。polarity が +1 なら正側の目標は X、負側は Y。−1 なら逆。split は途中で反転させた対照なので名目の符号。
- [出力原表](data/output.csv.gz) のキーは trial と method。後者は幾何名と read または turn を下線で結んだもの。lo_p、lo_n は正負それぞれでの X と Y の logit 差、top_p、top_n は全50,304出力での首位 ID、js は同じ列の二出力間の Jensen–Shannon ダイバージェンス。単位 nat。**出力層の全 ID** と、トークナイザーが使用する ID 集合を混同しない。
- [予測](data/predictions.csv.gz) は上の二つの logit 差だけから計算した二問での符号 bit と、各端の二択の符号。bit が0なら保留。候補の符号が0なら不正解。首位は常に一意であることを計測時に確認する。
- [全条件の集計](data/summary.csv) は各行1,536対。binary と leader は3,072問あたりの二択・首位正答数。pairs、hit、tie、both、reverse、both_top、top_reverse、silent は対単位。順にペアの総数、二問から割当を当てた数、保留、両端とも二択正答・両端逆、両端とも首位正答・両端逆、二択と首位が正負で一致した数。silent_hit はその中で二問の符号を読めた数。reversed_top は目標を交換した場合の首位正答数。binary_tie は少なくとも一方の二択が同点のペアの数。中央値の g と |b| は別々に取る。
- [組別表](data/groups.csv) は A〜D で各行16対。[対比](data/effects.csv) の read は map の二択、minus_turn はそこから map の回転対照を、minus_split は同じ read の split を引いた値を元にしている。estimate、ci_low/high、sim_low/high の単位は比率で、ポイント差は100倍する。前者の区間は個別、後者は24主対比の同時区間。2経路の平均の分子は半整数を取りうる。採否は [decision.json](data/decision.json)。
- [区分別](data/subsets.csv) の all は全96組、active は実際に入力を動かせる77組、zero は19組。source_unchanged は06eの推定で選択が変わらなかった52組、both_unchanged はさらに各書式で A_read の二択と首位が同じ対。turn でも read で定義した同じ対を追う。[遷移](data/paths.csv) の A、B、C、D は各操作で metric を満たせば1、満たさなければ0。例えば D で両端とも首位正答した対のうち、B と C ではともに達しなかった対を数えるには、metric を both_top、B=0、C=0、D=1 にして A の値を問わず pairs を合計する。
- [5距離](data/profiles.csv) は両中点での全測定点。[角度と長さ](data/polar.csv) は end から start を引いた差。fixed は固定した角度の名前または長さの名前。いずれも個別区間。[既存3例](data/examples.csv) は07dの trial を鍵にした比較。
- [変わった問いの内訳](data/changes.csv) は主判定を見た後で追加した記述集計。[flips08.py](flips08.py) で同じ trial の同じ側を比較した。changed は選択が変わった数、gain は誤答から正答、loss は正答から誤答、other は異なる誤答の間の変化。gain − loss が正答数の差に一致することを確かめる。全体の正答率の差が小さいときに、相殺された変化も区別できる。

## 版の順序

検証器の初回テストで、測定開始と終了で geometry の型が異なることに気づいた。[開始時](data/start.json) は18条件のリスト、[終了時](data/run.json) は最大配置誤差。最初の検証器が同じ引数を二重に渡して停止したので、開始時の記録も炉から回収し、両者の役割を分けて検査した。開始時の原本を配布に加えたのは集計後。対応する入力条件とベクトルのハッシュは測定前に保存済み。測定、予測、判定、原表に変更はない。再測定もしていない。

| 版 | 記録 |
|---|---|
| [親](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/a6dddfc6d7b7dae1a32cdb57bcbb2acf5f072c90) | #11、#12 を順に取り込んだ main |
| [事前の計画](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/9f6407c33422436bc032005b625b16d933cabb2e) | 競合する予想、操作と対照、採否、停止条件 |
| [入力](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/b2d928a7ff2fe949e5bb9c5cb4c371bc629f0bd1) | 全条件の生成と未学習モデルによる照合。重みを使わず幾何を確定 |
| [測定版](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/3b97e206ebeb6699540b471830029439063a474d) | ベクトルのハッシュ、採点、合成テストを保存してから測定 |
| [補助集計](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/cb7773ee3ad0c50a278b1b87eff62c1d815f5114) | 測定中に角度・端点の長さの表と既存3例、独立検証を追加。測定側は測定版のまま |
| [採点前](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/89f0cca0107ecc9db5fd0b4b80b9668ac17b6582) | 33万1,776対の原表、予測、ラベル、実行記録 |
| [集計](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/8173b1eb553a3da13d5326967d7107140ddd9842) | 全条件の採点と記述集計 |

## 元の手順を実行する

モデル測定には [Linux CPUのロック](../lrc00b/requirements.lock) と当時の重み・トークナイザーを使う。各段階は表にある元の版で行う。学習済みモデルを読み込むときは差分のない作業ツリーから、W と T に検証対象ファイルの絶対パスを設定し、新規出力先を使う。再実行は別の試行として保存する。

~~~sh
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
D=experiments/lrc08
mkdir -p runs
python3 -I -S "$D/plan08.py" runs/inputs08.json
cmp runs/inputs08.json "$D/inputs.json"
python3 -I "$D/smoke08.py" --preview runs/vectors08.json
# 測定版で、観測前にベクトルを照合する
cmp runs/vectors08.json "$D/vectors.json"
python3 -I -S -m unittest discover -s "$D"
python3 -I "$D/measure08.py" "$W" "$T" runs/new08
python3 -I -S "$D/score08.py" predict runs/new08 runs/new08
# 予測を保存してから採点する
python3 -I -S "$D/score08.py" score runs/new08 runs/new08
# 以下は補助集計を含む版を使う
python3 -I -S "$D/audit08.py" runs/new08
python3 -I -S "$D/secondary08.py" runs/new08 runs/new08
~~~

元の計測に含めたのは66万3,552の問い。1バッチ中の36入力を全文計算する追加照合は48回、計1,728入力。プレフィックスの共有は同じ例示の問い間のみ。検証のための再計算は問い数の分母に含めない。配布時は出力と予測を gzip -n で圧縮。図は Matplotlib 3.10.6 を使い、リポジトリ直下で次のように再生成できる。

~~~sh
python3 -I experiments/lrc08/figure08.py --out runs/distance08.png
~~~
