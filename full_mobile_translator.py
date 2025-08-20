import sys
import torch
from transformers import MarianMTModel, MarianTokenizer

def create_full_mobile_translator(model_path, output_name=None):
    if output_name is None:
        output_name = model_path.split("/")[-1] + "_full_mobile"
    
    # Load model
    print(f"Loading PyTorch model: {model_path}")
    model = MarianMTModel.from_pretrained(model_path)
    tokenizer = MarianTokenizer.from_pretrained(model_path)
    model.eval()
    
    # Create encoder wrapper
    class EncoderWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.encoder = model.get_encoder()
        
        def forward(self, input_ids):
            return self.encoder(input_ids=input_ids).last_hidden_state
    
    # Create decoder wrapper
    class DecoderWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.decoder = model.get_decoder()
            self.lm_head = model.lm_head
        
        def forward(self, decoder_input_ids, encoder_hidden_states):
            decoder_outputs = self.decoder(
                input_ids=decoder_input_ids,
                encoder_hidden_states=encoder_hidden_states
            )
            return self.lm_head(decoder_outputs.last_hidden_state)
    
    encoder_wrapper = EncoderWrapper(model)
    decoder_wrapper = DecoderWrapper(model)
    
    # Trace encoder
    print("Tracing encoder...")
    dummy_encoder_input = torch.randint(0, 1000, (1, 10))
    traced_encoder = torch.jit.trace(encoder_wrapper, dummy_encoder_input)
    
    # Trace decoder
    print("Tracing decoder...")
    dummy_decoder_input = torch.randint(0, 1000, (1, 5))
    dummy_encoder_output = encoder_wrapper(dummy_encoder_input)
    traced_decoder = torch.jit.trace(decoder_wrapper, (dummy_decoder_input, dummy_encoder_output))
    
    # Optimize for mobile
    print("Optimizing for mobile...")
    optimized_encoder = torch.jit.optimize_for_inference(traced_encoder)
    optimized_decoder = torch.jit.optimize_for_inference(traced_decoder)
    
    # Save models
    encoder_path = f"{output_name}_encoder.pt"
    decoder_path = f"{output_name}_decoder.pt"
    
    optimized_encoder._save_for_lite_interpreter(encoder_path)
    optimized_decoder._save_for_lite_interpreter(decoder_path)
    
    print(f"Encoder saved to: {encoder_path}")
    print(f"Decoder saved to: {decoder_path}")
    
    # Test the mobile models
    test_full_mobile_translator(encoder_path, decoder_path, tokenizer)

def test_full_mobile_translator(encoder_path, decoder_path, tokenizer):
    print(f"\nTesting full mobile translator...")
    
    # Load mobile models
    mobile_encoder = torch.jit.load(encoder_path)
    mobile_decoder = torch.jit.load(decoder_path)
    
    test_texts = ["Hello world", "Good morning"]
    
    for text in test_texts:
        print(f"\nTranslating: {text}")
        
        # Encode input
        input_tokens = tokenizer.encode(text, return_tensors="pt")
        
        with torch.no_grad():
            # Get encoder output
            encoder_output = mobile_encoder(input_tokens)
            
            # Start with BOS token for decoder
            decoder_input = torch.tensor([[tokenizer.pad_token_id]])
            
            # Simple greedy decoding (one step)
            decoder_output = mobile_decoder(decoder_input, encoder_output)
            predicted_token = decoder_output.argmax(dim=-1)
            
            # Decode result
            result = tokenizer.decode(predicted_token[0], skip_special_tokens=True)
            
            print(f"Input: {text}")
            print(f"Encoder output shape: {encoder_output.shape}")
            print(f"Decoder prediction: {result}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python full_mobile_translator.py <model_path> [output_name]")
        print("Example: python full_mobile_translator.py ./Helsinki-NLP-opus-mt-en-id")
        sys.exit(1)
    
    model_path = sys.argv[1]
    output_name = sys.argv[2] if len(sys.argv) > 2 else None
    create_full_mobile_translator(model_path, output_name)