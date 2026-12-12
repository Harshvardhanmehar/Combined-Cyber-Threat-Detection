from pathlib import Path
import re
from scipy.io import arff
from collections import Counter

source = Path("data/nsl-kdd/KDDTrain+.arff")
output = Path("data/nsl-kdd/KDDTrain_fixed.arff")

lines = source.read_text(encoding="utf-8").splitlines(keepends=True)

fixed_lines = []
for line in lines:
    if line.strip().lower() == "@data":
        fixed_lines.append(line)
        break

    # Remove extra spaces before quoted nominal values in the header
    line = re.sub(r"([,{])\s+(['\"])", r"\1\2", line)
    line = re.sub(r",\s+(['\"])", r",\1", line)
    fixed_lines.append(line)

# Keep all original data rows unchanged
data_index = next(i for i, line in enumerate(lines)
                  if line.strip().lower() == "@data")
fixed_lines.extend(lines[data_index + 1:])

output.write_text("".join(fixed_lines), encoding="utf-8")
print("Corrected file created:", output)

data, metadata = arff.loadarff(str(output))

print("\nDataset loaded successfully!")
print("Rows:", len(data))
print("Columns:", len(data.dtype.names))
print("Column names:", data.dtype.names)

labels = [
    x.decode("utf-8") if isinstance(x, bytes) else x
    for x in data["class"]
]
print("\nClass distribution:", Counter(labels))
