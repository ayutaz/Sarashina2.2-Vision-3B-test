# Sarashina2.2-Vision-3B

SB Intuitions が公開した日本語特化の視覚言語モデル（VLM）を動かすための環境です。

## モデルの特徴

- **3.8B パラメータ**の軽量モデル
- **MIT ライセンス**で商用利用可能
- 日本語に特化した視覚言語モデル
- HuggingFace Hub: [sbintuitions/sarashina2.2-vision-3b](https://huggingface.co/sbintuitions/sarashina2.2-vision-3b)

## 必要要件

- Python 3.13+
- CUDA 対応 GPU（必須）
- [uv](https://docs.astral.sh/uv/) パッケージマネージャ

## セットアップ

```bash
# 依存関係のインストール
uv sync

# スクリプトの実行
uv run python main.py
```

初回実行時にモデル（約7GB）が自動的にダウンロードされます。

## 使用例

```python
from main import load_model, load_image_from_url, generate_response

# モデルの読み込み
model, processor = load_model()

# 画像の読み込み
image = load_image_from_url("https://example.com/image.jpg")
# または
# image = load_image_from_file("path/to/image.jpg")

# 応答の生成
response = generate_response(
    model,
    processor,
    image,
    prompt="この画像に何が写っていますか？"
)
print(response)
```

## 依存関係

- transformers - モデル読み込み・推論
- accelerate - GPU 配置最適化
- torch - 深層学習フレームワーク（CUDA版）
- pillow - 画像処理
- requests - HTTP 通信
- sentencepiece - トークナイザー
- protobuf - プロトコルバッファ

## 参考リンク

- [SB Intuitions ブログ記事](https://www.sbintuitions.co.jp/blog/entry/2025/11/25/100000)
- [HuggingFace モデルページ](https://huggingface.co/sbintuitions/sarashina2.2-vision-3b)

## ライセンス

MIT License
