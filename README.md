# hajimu_ml

Regression and classification for Hajimu · [v0.3.0](https://github.com/ReoShiozawa/hajimu_ml/releases/tag/v0.3.0) · [API](#api) · [技術資料](docs/usage.md) · [変更履歴](CHANGELOG.md)

単回帰、標準化、k近傍分類と評価指標を数値配列だけで利用できます。Pythonや外部の学習フレームワークは不要です。

v0.3.0: [分割、回帰、二値評価、重心分類、k-means、モデル保存・読込 / Training and persistence](docs/usage.md)。

v0.3.0の追加機能: [決定木・ランダムフォレスト、交差検証、主成分分析 / Trees, cross-validation and PCA](docs/usage.md)。

## 導入

[はじむ](https://github.com/ReoShiozawa/hajimu) v1.5.2 と最新の署名付き公式レジストリで確認しています。対象は macOS arm64、Ubuntu 24.04 x64、Windows x64 です。

```sh
# 新しいディレクトリでのみ初期化
hajimu pkg init
hajimu pkg add hajimu_ml
hajimu pkg audit
```

既存プロジェクトは初期化せず、更新時は `hajimu pkg update hajimu_ml` を実行します。名前が見つからない場合は[公式一覧の更新と実行環境の準備](https://github.com/ReoShiozawa/hajimu/blob/main/docs/PACKAGE_MANAGEMENT_V2.md)を確認してください。

追加のサードパーティーライブラリは不要です。Windowsでは公式本体に付属するランタイムを使用します。

## 最初のプログラム

回帰モデルは [傾き, 切片] です。評価データに学習時と同じ変換を適用するため、scale_fit は学習データだけで実行します。

[examples/quickstart.jp](examples/quickstart.jp) をプロジェクト直下で `hajimu quickstart.jp` として実行します。

```jp
取り込む "hajimu_ml" として P
変数 model = P["単回帰"]([1,2,3],[3,5,7])
表示(P["予測"](model,4))
表示(P["正解率"]([0,1,1,0],[0,1,0,0]))
```

出力例：

```text
9
0.75
```

## API

日本語名と英語名は同じ関数です。引数の順序も共通です。

| 日本語 | 英語と引数 |
|---|---|
| `近傍分類` | `knn(rows, labels, sample, k)` |
| `二乗平均平方根誤差` | `rmse(actual, predicted)` |
| `単回帰` | `linear_fit(x, y)` |
| `予測` | `predict(model, x)` |
| `標準化学習` | `scale_fit(values)` |
| `標準化` | `transform(values, model)` |
| `標準化解除` | `inverse_transform(values, model)` |
| `正解率` | `accuracy(actual, predicted)` |
| `平均絶対誤差` | `mae(actual, predicted)` |
| `決定係数` | `r2(actual, predicted)` |
| `エラー` | `last_error()` |

失敗時は次の操作の前に `P["エラー"]()` を確認してください。通常の戻り値が偽、空配列、0の場合と区別できます。制限とデータ形式は[技術資料](docs/usage.md)を参照してください。

## 開発とテスト

C++17、make、Python 3を使います。リポジトリ直下で実行してください。

```sh
make test HAJIMU=/path/to/nihongo
```

修正PRには、変更前に失敗して変更後に成功する最小の例を添えてください。[不具合報告](https://github.com/ReoShiozawa/hajimu_ml/issues/new)にはOS、はじむとパッケージの版、期待結果、実際の出力を記載し、認証情報や個人データは除いてください。

## ライセンス
[MIT License](LICENSE) © 2026 Reo Shiozawa。
[第三者の権利表示と再配布条件](THIRD_PARTY_NOTICES.txt)も参照してください。
