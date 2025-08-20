import sys
import torch
from transformers import MarianTokenizer

def translate_with_mobile_models(encoder_path, decoder_path, tokenizer_path, text, max_length=20):
    # Load models and tokenizer
    mobile_encoder = torch.jit.load(encoder_path)
    mobile_decoder = torch.jit.load(decoder_path)
    tokenizer = MarianTokenizer.from_pretrained(tokenizer_path)
    
    print(f"Translating: {text}")
    
    # Encode input
    input_tokens = tokenizer.encode(text, return_tensors="pt")
    
    with torch.no_grad():
        # Get encoder output
        encoder_output = mobile_encoder(input_tokens)
        
        # Initialize decoder with BOS token
        decoder_tokens = [tokenizer.pad_token_id]
        
        # Generate tokens one by one
        for _ in range(max_length):
            decoder_input = torch.tensor([decoder_tokens]).long()
            
            # Get next token prediction
            decoder_output = mobile_decoder(decoder_input, encoder_output)
            next_token = decoder_output[0, -1, :].argmax().item()
            
            # Stop if EOS token
            if next_token == tokenizer.eos_token_id:
                break
                
            decoder_tokens.append(next_token)
        
        # Decode result
        translation = tokenizer.decode(decoder_tokens, skip_special_tokens=True)
        
        print(f"Input: {text}")
        print(f"Translation: {translation}")
        return translation

def test_mobile_translator(encoder_path, decoder_path, tokenizer_path):
    test_texts = [
        "Hello world",
        "Good morning", 
        "How are you?",
        "Thank you"
    ]
    
    print("Testing full mobile translator:\n")
    
    for text in test_texts:
        try:
            translate_with_mobile_models(encoder_path, decoder_path, tokenizer_path, text)
            print()
        except Exception as e:
            print(f"Error translating '{text}': {e}\n")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python test_full_mobile_translator.py <encoder.pt> <decoder.pt> <tokenizer_path>")
        print("Example: python test_full_mobile_translator.py ./model_encoder.pt ./model_decoder.pt ./Helsinki-NLP-opus-mt-en-id")
        sys.exit(1)
    
    encoder_path = sys.argv[1]
    decoder_path = sys.argv[2] 
    tokenizer_path = sys.argv[3]
    
    test_mobile_translator(encoder_path, decoder_path, tokenizer_path)