# Helsinki-NLP to PyTorch Mobile Converter

A pipeline for converting Helsinki-NLP translation models from Hugging Face into PyTorch Mobile format for iOS, Android, and Flutter apps.

## Purpose

This repository provides scripts to:
- Download Helsinki-NLP OPUS-MT models from Hugging Face
- Convert them to PyTorch Mobile format (.pt files)
- Test the converted models
- Provide templates for mobile app integration

## Source Models

Download models from: **https://huggingface.co/Helsinki-NLP**

### Available Models (100+ language pairs):
- `Helsinki-NLP/opus-mt-en-id` - English to Indonesian
- `Helsinki-NLP/opus-mt-en-fr` - English to French
- `Helsinki-NLP/opus-mt-en-es` - English to Spanish
- `Helsinki-NLP/opus-mt-de-en` - German to English
- `Helsinki-NLP/opus-mt-zh-en` - Chinese to English
- And many more...

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Convert any Helsinki-NLP model to PyTorch Mobile format
# Note: Model will be automatically downloaded from Hugging Face
python full_mobile_translator.py Helsinki-NLP/opus-mt-en-id
```

### 2. Test Mobile Models
```bash
# Test the mobile models
python test_full_mobile_translator.py \
  ./Helsinki-NLP-opus-mt-en-id_full_mobile_encoder.pt \
  ./Helsinki-NLP-opus-mt-en-id_full_mobile_decoder.pt \
  ./Helsinki-NLP-opus-mt-en-id
```

## Output Files

After conversion, you'll have:
- `*_encoder.pt` - Mobile encoder model
- `*_decoder.pt` - Mobile decoder model
- Original model folder with tokenizer files

## Mobile Integration

### iOS
```swift
let encoder = try TorchModule(contentsOfFile: encoderPath)
let decoder = try TorchModule(contentsOfFile: decoderPath)
```
[LibTorch iOS Documentation](https://pytorch.org/mobile/ios/)

### Android
```kotlin
val encoder = Module.load(assetFilePath("encoder.pt"))
val decoder = Module.load(assetFilePath("decoder.pt"))
```
[PyTorch Mobile Android Documentation](https://pytorch.org/mobile/android/)

### Flutter
```dart
_encoder = await PytorchMobile.loadModel('assets/encoder.pt');
_decoder = await PytorchMobile.loadModel('assets/decoder.pt');
```
[pytorch_mobile Flutter Plugin](https://pub.dev/packages/pytorch_mobile)

## Supported Platforms
- ✅ iOS (PyTorch Mobile)
- ✅ Android (PyTorch Mobile)
- ✅ Flutter (pytorch_mobile plugin)

## Model Performance
- Hardware accelerated on mobile devices
- Optimized for inference
- Separate encoder/decoder for memory efficiency

## Example Language Pairs
| Model | Source | Target | Example |
|-------|--------|--------|---------|
| opus-mt-en-id | English | Indonesian | "Hello" → "Halo" |
| opus-mt-en-fr | English | French | "Hello" → "Bonjour" |
| opus-mt-en-es | English | Spanish | "Hello" → "Hola" |
| opus-mt-de-en | German | English | "Hallo" → "Hello" |

## License
Models are licensed under CC-BY 4.0 by the Helsinki-NLP team.