from DatasetTools import GreedyTokenizer
from MouenAPI import Tokenizer, TokenizerType
import os
from collections import Counter

# EXAMPLE of your dataset
line = "Hello, world!🙋‍♀️Have a nice day.🥰"

# example
print("=" * 30)
print("Python:")
py_tok = GreedyTokenizer()
py_tok.train(line)
py_tok.save_bytes("test.bin")
py_encode = py_tok.encode(line)
print(f"encode: {py_encode}, decode: \n{py_tok.decode(py_encode)}")

# c backend
print("=" * 30)
print("C backend:")
c_tok = Tokenizer(TokenizerType.TOK_GREEDY, "test.bin")
c_encode = c_tok.encode(line)
print(f"encode: {c_encode}, decode: ")
for x in c_encode:
    c_tok.token_print(int(x))
print()

# save checkpoint
py_tok.save_checkpoint("point.json.gz")

# load a checkpoint into a new object
print("=" * 30)
print("Load checkpoint:")
py_tok_new = GreedyTokenizer.load_checkpoint("point.json.gz")
py_new_encode = py_tok_new.encode(line)
print("Python:")
print(f"encode: {py_new_encode}, decode: \n{py_tok_new.decode(py_new_encode)}")

# cleaning
os.remove("test.bin")
os.remove("point.json.gz")

# inspections
assert py_tok.decode(py_encode) == line, "The decrypted text does not match the original!"
assert py_tok_new.decode(py_new_encode) == line, "After loading a checkpoint, the decrypted text does not match the original!"
assert py_tok_new.vocab == py_tok.vocab, "Parameters do not match after loading!"
assert isinstance(py_tok_new.token_counts, Counter), "token_counts must be a Counter!"
assert py_tok_new.token_counts == py_tok.token_counts, "After loading a checkpoint, the counter does not match!"
assert py_encode == list(c_encode), "Differences between tokenizers in Python and C!"

# fine-tuning
fine_tuning_line = "Bye, take care.👋"
py_tok_new.train(fine_tuning_line)

py_new_encode = py_tok_new.encode(f"{line} {fine_tuning_line}")

# inspections
assert 0 not in py_new_encode, "Unknown token (0) found after additional training!"
assert py_tok_new.decode(py_new_encode) == f"{line} {fine_tuning_line}", "Failed to decode new text after retraining!"
assert py_tok_new.decode(py_tok_new.encode(line)) == line, "Original text broke after retraining!"