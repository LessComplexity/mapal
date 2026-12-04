# Write seven temperatures to temps.bin, as the raw f32 numbers read.mapal reads.
import struct

temps = [20, 22, 19, 25, 24, 18, 21]

with open("temps.bin", "wb") as f:
    f.write(struct.pack("<7f", *temps))
