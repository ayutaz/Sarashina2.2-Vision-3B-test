# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## プロジェクト概要

Sarashina2.2-Vision-3B は SB Intuitions が公開した日本語特化の視覚言語モデル（VLM）を動かすための環境です。HuggingFace Hub から `sbintuitions/sarashina2.2-vision-3b` モデルを使用します。

## 環境構築・実行コマンド

```bash
# 依存関係のインストール
uv sync

# スクリプトの実行
uv run python main.py
```

## モデルの特徴

- 3.8B パラメータの軽量モデル
- MITライセンスで商用利用可能
- GPU（CUDA）必須

## 主要な依存関係

- transformers: モデル読み込み・推論
- accelerate: GPU配置最適化
- torch: 深層学習フレームワーク（CUDA版、pyproject.tomlでcu124インデックスを指定）
- pillow: 画像処理
- requests: HTTP通信（画像URL取得用）
- sentencepiece: トークナイザー
- protobuf: プロトコルバッファ

## コード構成

- `main.py`: モデル読み込み、画像処理、推論実行のサンプル実装
  - `load_model()`: HuggingFaceからモデルとプロセッサを読み込む
  - `generate_response()`: 画像とプロンプトから応答を生成

## モデル使用時の注意点

- `trust_remote_code=True` が必要
- `device_map="cuda"` でGPU配置を指定
- `torch_dtype="auto"` で自動型最適化
