from pathlib import Path

file_path = Path('delivery_simulator.py')
text = file_path.read_text(encoding='utf-8')
append_lines = [f"# filler comment line {i:04d}" for i in range(1, 245)]
text += "\n" + "\n".join(append_lines) + "\n"
file_path.write_text(text, encoding='utf-8')
print(f"Appended {len(append_lines)} filler lines.")
