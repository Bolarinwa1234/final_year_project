import os

print("File exists:", os.path.exists("jz_lstm.h5"))
print("File size:", os.path.getsize("jz_lstm.h5") / 1e6, "MB")