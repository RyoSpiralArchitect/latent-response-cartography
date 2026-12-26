# LRC-03H ｜ 測定と再現の記録

[着想の元になった03Iの実行版](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/232201d1d1a10b8093fe95d0eeaf2a7193c15720/experiments/lrc03i) · [実験計画と抽出 0b116a6](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/0b116a6a72b0c7c60698792e6d8f6c702279011c/experiments/lrc03h) · [実行・集計版 e857b99](https://github.com/RyoSpiralArchitect/latent-response-cartography/tree/e857b99785215ef68a92b28e6bce18dda7ca3b21/experiments/lrc03h) · [実行版のCI](https://github.com/RyoSpiralArchitect/latent-response-cartography/actions/runs/50847258870)

## 測定前

03I の主判定が保留となり、4語条件で第3ブロック末尾の効果が大きいことを確認した後に立てた計画。03Cの出力を開く前に対象、ヘッドの選択法、介入箇所と採否を公開した。実行と集計のコードの公開は03Cの集計後、03Hの測定前に行った。補助解析は後段に区別して記す。

- 測定前に両機で[テスト7件](test_heads.py)が通った。全入力で交換相手との ID 差が1か所であり、交換を2回行うと元に戻る。例示に従う正解をそのまま出力する場合と、その逆、共通のずれ、無関係語への応答、選択が同点の場合、判定境界を検査した。
- [未学習モデル](check_hooks.py)を用意し、全長とキャッシュ計算、交換した問いの全状態、注意の正規化の型、選択した1ヘッドの入力と出力の交換を照合した。キートークンの位置については第2ブロック後の状態を交換して第3ブロックの該当ヘッドだけを反映させる別の計算とも一致した。全語彙 logit の最大絶対差は1.0×10⁻¹⁵以下。
- 未学習モデルで実行用のバッチ処理も3配置それぞれ80入力ずつ照合した。別に全42,240入力に合成値を与え、2番のヘッドだけが正解を完全に反転させるようにした。指定のヘッドが選ばれ、判定の4量は1、0.5、0.5、1となった。この段階で測定対象の重みの出力は使っていない。

## 試行1

2026-12-21 16:35:53〜17:05:36 UTC、Furnace の Linux x86-64 CPU、8スレッド。Pythia-70M step143000。16:39:20 UTC に [h7 の選択](data/selection.json)を記録した。1試行で完走、終了コード0、全42,240入力を採用し、再試行と除外はない。[実行記録](data/run.json)と未圧縮の保存行を照合し、Linux と macOS で主集計の4ファイルがバイト単位で一致した。

- 22バッチ、1,760件の全長計算とキャッシュ計算の比較で、全語彙 logit 最大絶対差は8.67×10⁻¹³未満。528バッチ42,240入力で、問いの全6位置を交換した出力は相手と全 logit で一致した。4語条件の440バッチ35,200入力で h7 の全6位置の Q,K,V の交換と h7 の末尾の出力交換も全 logit で一致。いずれも単独首位が一致した。
- 未介入の42,240行は03B・03C、ブロック出力の末尾交換の14,080行は03Iの同じ条件と照合した。対数オッズの最大差はどちらも0、単独首位 ID の相違も0。
- 重み、残差状態と読出しは FP64。全ての注意 softmax 呼出しの型を検査した。注意 softmax のみを FP64 に替えると、通常の型との全語彙 logit の最大絶対差は未介入で0.0388532、h7 で0.0349020未満。これは異なる精度の比較で、同じ精度での全長計算とキャッシュ計算の照合とは区別する。

## 追加解析と検算

実行中に、03Cの結果から[一つの例示列の読み方](https://github.com/RyoSpiralArchitect/latent-response-cartography/blob/d63a2b7ff17e3699ddacd5017c5e72e073164d3c/experiments/lrc03c/single.md)と[4列の分解](https://github.com/RyoSpiralArchitect/latent-response-cartography/blob/b8e9988cd114e8518a88b229c7667b24e12593d0/experiments/lrc03h/factorial.md)を追加した。どちらも03Hの選択結果や介入結果を開く前に手順を記録した。4列のうち32問の二択が全て同じもの、さらに首位 ID も同じものは、03Cの例を見た後で追加した。主判定には使わない。

- [分解の試験5件](test_factorial.py)を追加。キーの置き方だけでも変更箇所は分かりうること、二択が一定でも交互作用が存在しうること、位置の加法的な変化だけなら交互作用が消えることを合成値で検査した。
- 測定と別に用意した検算プログラムで、親の読込み後に同名の別実験のモジュールを読み込んでしまう問題があった。保存データの照合用の下書きで verify、異常値試験で analyze の取り違えを検出した。実行時の検索順を直し、新しい Python プロセスで実際のパスを検査する[回帰試験](test_integrity.py)を加えた。測定と主集計コードの変更はない。合成データから20通りの不正入力を作り、選択用の先頭部分のハッシュ違い、欠損、重複、非有限値などを拒否した。
- [検算](verify.py)は[ハッシュ](evidence.sha256)、親の入力表とスクリプト、選択時と終了時の記録の一致、選択用7,040入力までのバイト列を調べる。ヘッドを選び直す手順も含めて派生表を作り直し、バイト単位で比較する。
- [独立の再計算](rebuild_heads.py)では、各問いのキーに一致する例示から正解 ID を直接探し、符号表を介さずに各交換の J と E、選択の変化を求める。選択用の J が最小のヘッドを求め、主判定の4区間を別計算で照合する。03Cの記録では log p、03H では保存した logit 差を使って、4列の交互作用と二択・首位不変の部分集合も検査する。全語彙の JS や logit 誤差を測り直すにはモデルが要る。
- 結果を開いた後で、[ヘッドの順位と同一入力での変化](compare_swaps.py)を追加した。主判定には使わない。[合成試験3件](test_compare.py)と、元の対数オッズと首位 ID から再抽出した全112組で方向と選択の照合を行った。単体試験は以上の合計19件。

## 保存した値

- [readouts.csv.gz](data/readouts.csv.gz) は42,240行。最初の7列は配置と親の行 ID。各交換の lo は X 対 Y の対数オッズ、top は単独首位 ID（同点は−1）、js は未介入分布との JS（nat）。計画外の欄は空にした。1行に near は12条件、他は19条件の出力を含む。
- [behavior.csv](data/behavior.csv) は課題キーの問いだけを集計する。n は near と far で各1,408、four_keys で11,264。hits は首位正答、correct は二択正答、flipped は二択反転、changed は首位交代、unchanged はどちらも不変、JS は平均。precision で始まる3欄だけは無関係語も含めた配置全体で、注意の正規化の精度だけを変えた場合を通常精度の同じ条件と比較する。
- [units.csv](data/units.csv) は22単位ごとの J と E。[effects.csv](data/effects.csv) は20,000回の再抽出区間、正の単位数、1単位を除外した場合の推定値の範囲。E_soft64 は通常精度からの差の半分。E_h_soft64 は注意の正規化を倍精度にした未介入と選択ヘッド交換の差の半分。
- [single.csv](data/single.csv) は[03C の1列と2列の読出し](../lrc03c/single.md)を four_keys の各介入で計算した結果。[factorial.csv](data/factorial.csv) と [quartets.csv](data/quartets.csv) は[4列の分解](placements.md)。unchanged は8問のそれぞれで列をまたいで選択が不変、fixed_choice は32問が同じ二択、fixed_both は同じ二択かつ同じ首位 ID を持つ。points は同点を半分数えた合計。
- [head_ranks.csv](data/head_ranks.csv) は22単位別に E が最大の単一ヘッドを記録する。[paired.csv](data/paired.csv) は未介入と各交換の照合。fixed は4列×8問で各々の選択が介入前後で同じ、across_lists はさらに同じ問いなら4列を通して同じもの。common は未介入、h7、h2、rest、all、terminal の全てで across_lists の条件を満たす共通部分。constant はさらに8問の間でも同じ二択と首位を取るもの。[stable.csv](data/stable.csv) はこの共通部分の ID と交互作用を保存した。

## 再現

リポジトリのルートから Python 3.12 標準ライブラリで実行。出力先には新しいディレクトリを使う。

~~~sh
python3 -I -m unittest discover -s experiments/lrc03h -v
python3 -I experiments/lrc03h/verify.py
python3 -I experiments/lrc03h/analyze.py experiments/lrc03h/data runs/score03h
python3 -I experiments/lrc03h/factorial.py experiments/lrc03h/data runs/score03h/factorial.csv
python3 -I experiments/lrc03h/compare_swaps.py experiments/lrc03h/data runs/score03h
python3 -I experiments/lrc03h/examples.py
~~~

重みから実行する場合は[実行版](https://github.com/RyoSpiralArchitect/latent-response-cartography/commit/e857b99785215ef68a92b28e6bce18dda7ca3b21)の新しい Linux x86-64 作業ツリーで[02の環境](../lrc02/attempts.md)と同じ依存ロック、重み、トークナイザーを使う。検証に用いた後続の解析用ファイルや親の測定値は実行版の入力には不要。別機種では数値が完全に一致しない場合がある。

~~~sh
.venv/bin/python -I experiments/lrc03h/check_hooks.py
.venv/bin/python -I experiments/lrc03h/run_heads.py runs/143000.safetensors runs/tokenizer.json runs/replay03h
.venv/bin/python -I experiments/lrc03h/analyze.py runs/replay03h runs/replay03h-score
~~~

報告版で文字の復号を照合するには、同じ環境で次を実行する。

~~~sh
.venv/bin/python -I experiments/lrc03h/examples.py --tokenizer runs/tokenizer.json
~~~
